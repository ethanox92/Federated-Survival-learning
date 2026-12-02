import os, sys, time, json, hashlib, warnings
import numpy as np, pandas as pd
from scipy.special import ndtr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from shared.data import load as _guarded_load
sys.path.insert(0, os.path.join(HERE, 'vendor'))
import x1lib_orig as X

warnings.filterwarnings('ignore', category=RuntimeWarning)
SPECS = [f'Spec_{i}' for i in range(8)]
DROP_RO = ['ro_n', 'ro_tlast', 'ro_missing']


def sha256_file(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def load_role(role, protocol_path, ages):
    if role == 'eval':
        tte, specs, ro = _guarded_load('eval', protocol=protocol_path)
    else:
        assert role == 'dev'
        tte, specs, ro = _guarded_load('dev')
    tte = tte.sort_values('vehicle_id').reset_index(drop=True)
    specs = specs.set_index('vehicle_id').loc[tte.vehicle_id].reset_index()
    vids = tte.vehicle_id.values
    Xs = spec_X(specs)
    D = dict(role=role, n=len(tte), vids=vids, T=tte.length_of_study_time_step.values.astype(float),
             E=tte.in_study_repair.values.astype(float), fleet_split_random=tte.fleet_random.values.astype(int),
             spec3_label=tte.fleet_spec3.values, X={0: Xs.values.astype(float)}, cols={0: list(Xs.columns)})
    cats = sorted(pd.unique(tte.fleet_spec3))
    D['fleet_s3'] = np.array([cats.index(c) for c in tte.fleet_spec3]); D['s3_cats'] = cats
    for a in ages:
        F, _ = X.readout_features(ro, vids, float(a))
        F = F.drop(columns=DROP_RO)
        D['X'][a] = np.hstack([Xs.values.astype(float), F.values.astype(float)])
        D['cols'][a] = list(Xs.columns) + list(F.columns)
        D.setdefault('n_readout_features', F.shape[1])
    return D


def spec_X(d):
    cols = []
    for c in SPECS:
        vc = d[c].value_counts(); keep = vc[vc >= 30].index
        x = d[c].where(d[c].isin(keep), 'rare')
        g = pd.get_dummies(x, prefix=c, dtype=float)
        cols.append(g.drop(columns=[g.sum().idxmax()]))
    return pd.concat(cols, axis=1)


def folds(n, seed):
    f = np.empty(n, int); f[np.random.default_rng(seed).permutation(n)] = np.arange(n) % 5
    return f


def inner_folds(n, seed, base):
    f = np.empty(n, int); f[np.random.default_rng([base, seed]).permutation(n)] = np.arange(n) % 3
    return f


def random_fleets(n, K, seed):
    return np.random.default_rng(seed + K).integers(0, K, n)


def prep_central(A, B):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        med = np.nanmedian(A, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    a = np.where(np.isnan(A), med, A); b = np.where(np.isnan(B), med, B)
    sd = a.std(0, ddof=1) if len(a) > 1 else np.zeros(a.shape[1])
    keep = np.nan_to_num(sd) > 1e-12
    mu = a.mean(0)
    return ((a - mu) / np.where(keep, sd, 1))[:, keep], ((b - mu) / np.where(keep, sd, 1))[:, keep]


def prep_fed(A, B, fleet):
    cnt = np.zeros(A.shape[1]); s1 = np.zeros(A.shape[1]); s2 = np.zeros(A.shape[1])
    for j in np.unique(fleet):
        q = A[fleet == j]; ok = ~np.isnan(q); cnt += ok.sum(0); s1 += np.nansum(q, 0); s2 += np.nansum(q * q, 0)
    mu = s1 / np.maximum(cnt, 1); var = s2 / np.maximum(cnt, 1) - mu ** 2
    keep = var > 1e-12; sd = np.sqrt(np.where(keep, var, 1))
    f = lambda z: ((np.where(np.isnan(z), mu, z) - mu) / sd)[:, keep]
    return f(A), f(B)


def _parts(A, t, e, fleet):
    return [(A[fleet == j], t[fleet == j], e[fleet == j]) for j in np.unique(fleet)]


def _fit(A, t, e, lam, fleet=None, th0=None):
    if fleet is None:
        return X.fit_aft(A, t, e, lam=lam, theta0=th0)
    return X.fit_aft(None, None, None, lam=lam, parts=_parts(A, t, e, fleet), theta0=th0)


def _nll(th, V, t, e):
    return X.aft_nll_grad(th, V, t, e, 'lognormal')[0]


def tuned_fit(Atr, t, e, inner, Ate, grid, fixed, fleet=None, tune=True):
    out = {}
    pp = (lambda a, b, fl: prep_central(a, b)) if fleet is None else prep_fed
    lam = None
    if tune:
        nll = np.zeros(len(grid))
        for k in range(3):
            a, v = inner != k, inner == k
            if a.sum() < 5 or v.sum() < 1: continue
            fl = None if fleet is None else fleet[a]
            A, V = pp(Atr[a], Atr[v], fl); th = None
            for g in range(len(grid) - 1, -1, -1):
                th = _fit(A, t[a], e[a], grid[g], fl, th); nll[g] += _nll(th, V, t[v], e[v])
        lam = float(grid[int(np.argmin(nll))])
    A, B = pp(Atr, Ate, fleet)
    if tune:
        th = _fit(A, t, e, lam, fleet); out['tuned'] = (th[0] + B @ th[1:-1], float(np.exp(th[-1])))
    if fixed is not None:
        th = _fit(A, t, e, fixed, fleet); out['fixed'] = (th[0] + B @ th[1:-1], float(np.exp(th[-1])))
    out['lam'] = lam; out['prep'] = (A, B)
    return out


def crossfit(D, P, idx, fold_seed, fleet_r, what):
    n = D['n']; m = len(idx); T, E = D['T'][idx], D['E'][idx]
    fo = folds(n, fold_seed)[idx]; inn = inner_folds(n, fold_seed, P['seeds']['inner_base'])[idx]
    fr = fleet_r[idx]; fs = D['fleet_s3'][idx]; K = int(fleet_r.max()) + 1; Ks = len(D['s3_cats'])
    grid, fixed = P['ridge']['grid'], P['ridge']['fixed_sensitivity']
    A70, A0 = D['X'][P['features']['age']][idx], D['X'][0][idx]
    SC, SG, LAM = {}, {}, {}

    def put(name, te, res, col=None, shape=None):
        for kind, suf in (('tuned', ''), ('fixed', '_fx')):
            if kind not in res: continue
            k = name + suf
            if k not in SC:
                SC[k] = np.full((m,) + (shape or ()), np.nan); SG[k] = np.full((m,) + (shape or ()), np.nan)
            if col is None: SC[k][te] = res[kind][0]; SG[k][te] = res[kind][1]
            else: SC[k][te, col] = res[kind][0]; SG[k][te, col] = res[kind][1]
        if res.get('lam') is not None: LAM.setdefault(name, []).append(res['lam'])

    for f in range(5):
        tr, te = fo != f, fo == f; t, e, ii = T[tr], E[tr], inn[tr]
        if 'main' in what or 'development' in what:
            sensitivity = fixed if 'main' in what else None
            r = tuned_fit(A70[tr], t, e, ii, A70[te], grid, sensitivity, fleet=fr[tr]); put('fed70', te, r)
            if 'avg' in what:
                A, B = r['prep']; parts = _parts(A, t, e, fr[tr])
                for nm, (R, li) in (('fedavg', (P['fedavg']['rounds'], P['fedavg']['local_steps'])), ('oneshot', (1, P['fedavg']['oneshot_local_steps']))):
                    th, _ = X.fedavg_aft(parts, lam=fixed, rounds=R, local_iter=li)
                    put(nm, te, {'fixed': (th[0] + B @ th[1:-1], float(np.exp(th[-1])))})
            put('fed0', te, tuned_fit(A0[tr], t, e, ii, A0[te], grid, sensitivity, fleet=fr[tr]))
            for j in range(K):
                mj = tr & (fr == j)
                put('single70', te, tuned_fit(A70[mj], T[mj], E[mj], inn[mj], A70[te], grid, sensitivity), col=j, shape=(K,))
        if 'age' in what:
            Ae = D['X'][P['features']['age_early']][idx]
            put(f"fed{P['features']['age_early']}", te, tuned_fit(Ae[tr], t, e, ii, Ae[te], grid, fixed, fleet=fr[tr]))
        if 's3' in what:
            put('feds3', te, tuned_fit(A70[tr], t, e, ii, A70[te], grid, fixed, fleet=fs[tr]))
            for j in range(Ks):
                mj = tr & (fs == j)
                if mj.sum() < 20: continue
                put('singles3', te, tuned_fit(A70[mj], T[mj], E[mj], inn[mj], A70[te], grid, fixed), col=j, shape=(Ks,))
        if 'pool' in what:
            put('pool70', te, tuned_fit(A70[tr], t, e, ii, A70[te], grid, fixed))
        if 'ksens' in what:
            for K2 in P['described']['K_sensitivity']:
                if K2 == K: continue
                f2 = random_fleets(n, K2, P['seeds']['fleet'])[idx]
                for j in range(K2):
                    mj = tr & (f2 == j)
                    r = tuned_fit(A70[mj], T[mj], E[mj], inn[mj], A70[te], grid, fixed); r.pop('fixed')
                    put(f'singleK{K2}', te, r, col=j, shape=(K2,))
    return SC, SG, LAM


class Surv:
    def __init__(self, T, E):
        self.T = np.asarray(T, float); self.E = np.asarray(E, float); self.n = len(T)
        self.uT, self.inv = np.unique(self.T, return_inverse=True); self.m = len(self.uT)

    def km_event(self, w, H):
        d = np.bincount(self.inv, w * self.E, self.m); c = np.bincount(self.inv, w, self.m)
        Y = np.cumsum(c[::-1])[::-1]
        s = np.cumprod(np.where(Y > 0, 1 - d / np.where(Y > 0, Y, 1), 1.0))
        i = np.searchsorted(self.uT, np.atleast_1d(H), side='right') - 1
        return 1 - np.where(i >= 0, s[np.maximum(i, 0)], 1.0)


def sel_top(o, w, b):
    cw = np.cumsum(w[o]); sel = np.zeros(len(w), bool); sel[o[cw <= b * w.sum() + 1e-9]] = True
    return sel


def sel_within(o, w, b, fleet):
    sel = np.zeros(len(w), bool); fo = fleet[o]
    for j in range(int(fleet.max()) + 1):
        oj = o[fo == j]; cw = np.cumsum(w[oj]); sel[oj[cw <= b * w[oj].sum() + 1e-9]] = True
    return sel


def km_capture(S, sel, w, Hs):
    a = (w * sel).sum() / w.sum(); F1 = S.km_event(w * sel, Hs); F0 = S.km_event(w * (~sel), Hs)
    den = a * F1 + (1 - a) * F0
    return np.where(den > 0, a * F1 / np.where(den > 0, den, 1), np.nan)


def ci(v, level=95):
    v = np.asarray(v, float); a = (100 - level) / 2
    return [float(np.nanpercentile(v, a)), float(np.nanpercentile(v, 100 - a))]


def point_run(D, P, log=print):
    n = D['n']; NS = P['seeds']['n_fold_seeds']; K = P['fleets']['K']
    fleet_r = D['fleet_split_random'] if P['fleets']['source'] == 'split_column' else random_fleets(n, K, P['seeds']['fleet'])
    assert int(fleet_r.max()) + 1 == K
    idx = np.arange(n); SC, SG, LAM = {}, {}, {}; t0 = time.time(); tim = []
    for s in range(NS):
        what = {'main', 'age', 's3', 'pool'}
        if s < P['described']['n_seeds_fedavg']: what.add('avg')
        if s < P['described']['n_seeds_K_sensitivity']: what.add('ksens')
        t1 = time.time()
        sc, sg, lam = crossfit(D, P, idx, P['seeds']['fold_seed_start'] + s, fleet_r, what)
        for k in sc: SC.setdefault(k, {})[s] = sc[k]; SG.setdefault(k, {})[s] = sg[k]
        for k in lam: LAM.setdefault(k, []).extend(lam[k])
        tim.append(time.time() - t1); log(f'[point] fold seed {s} done in {tim[-1]:.0f}s (total {time.time() - t0:.0f}s)')
    fo = folds(n, P['seeds']['fold_seed_start']); tr, te = fo != 0, fo == 0; A70 = D['X'][P['features']['age']]
    A, B = prep_fed(A70[tr], A70[te], fleet_r[tr]); lam = P['ridge']['fixed_sensitivity']
    th1 = _fit(A, D['T'][tr], D['E'][tr], lam, fleet_r[tr]); th2 = _fit(A, D['T'][tr], D['E'][tr], lam)
    exact = float(np.abs((th1[0] + B @ th1[1:-1]) - (th2[0] + B @ th2[1:-1])).max())
    return dict(SC=SC, SG=SG, LAM=LAM, fleet_r=fleet_r, sec_per_seed=tim, exactness_max_abs_mu=exact)


def _units(D, P, R):
    SC = R['SC']; fr = R['fleet_r']; fs = D['fleet_s3']; n = D['n']; b0 = P['measure']['budget']; U = {}
    ar = np.arange(n)
    def order(v): return np.argsort(v, kind='stable')
    for k, per in SC.items():
        for s, v in per.items():
            if v.ndim == 1:
                o = order(v); U[(k, s, b0)] = ('top', o)
                if k in ('fed70', 'fed0', 'pool70'):
                    for b in P['described']['budgets']: U[(k, s, b)] = ('top', o)
                if k == 'fed70': U[('fed70_wf', s, b0)] = ('within', o, fr); U[('fed70_wf_s3', s, b0)] = ('within', o, fs)
            else:
                for j in range(v.shape[1]):
                    if np.isnan(v[:, j]).any(): continue
                    o = order(v[:, j]); U[(f'{k}/{j}', s, b0)] = ('top', o)
                    if k == 'single70':
                        for b in P['described']['budgets']: U[(f'{k}/{j}', s, b)] = ('top', o)
                if k == 'single70': U[('own70', s, b0)] = ('within', order(v[ar, fr]), fr)
                if k == 'singles3' and not np.isnan(v[ar, fs]).any(): U[('owns3', s, b0)] = ('within', order(v[ar, fs]), fs)
    return U


def _stat(U, keys, S, w, Hs):
    out = np.empty((len(keys), len(Hs)))
    for i, k in enumerate(keys):
        u = U[k]; sel = sel_top(u[1], w, k[2]) if u[0] == 'top' else sel_within(u[1], w, k[2], u[2])
        out[i] = km_capture(S, sel, w, Hs)
    return out


class Captures:
    def __init__(self, D, P, R, B, log=print):
        self.P = P; self.Hs = np.array([P['measure']['H']] + list(P['described']['horizons']), float)
        self.S = Surv(D['T'], D['E']); self.U = _units(D, P, R); self.keys = list(self.U); n = D['n']
        self.NS = P['seeds']['n_fold_seeds']; t0 = time.time()
        self.pt = _stat(self.U, self.keys, self.S, np.ones(n), self.Hs)
        rng = np.random.default_rng(P['bootstrap']['cheap_seed']); self.B = B
        self.bs = np.empty((B,) + self.pt.shape)
        for i in range(B):
            self.bs[i] = _stat(self.U, self.keys, self.S, rng.multinomial(n, np.ones(n) / n).astype(float), self.Hs)
            if i % 100 == 0: log(f'[cheap bootstrap] draw {i}/{B} ({time.time() - t0:.0f}s)')
        self.sec = time.time() - t0
        self.ix = {k: i for i, k in enumerate(self.keys)}

    def arm(self, name, b=None, H=None):
        b = self.P['measure']['budget'] if b is None else b; h = list(self.Hs).index(float(self.P['measure']['H'] if H is None else H))
        p = np.full(self.NS, np.nan); q = np.full((self.B, self.NS), np.nan)
        for s in range(self.NS):
            if name.endswith('/*'):
                ii = [i for k, i in self.ix.items() if k[1] == s and k[2] == b and k[0].startswith(name[:-1]) and k[0][len(name) - 1:].isdigit()]
            else:
                ii = [self.ix[(name, s, b)]] if (name, s, b) in self.ix else []
            if ii: p[s] = self.pt[ii, h].mean(); q[:, s] = self.bs[:, ii, h].mean(1)
        return p, q

    def summary(self, a, c=None, b=None, H=None):
        p, q = self.arm(a, b, H)
        if c is not None:
            p2, q2 = self.arm(c, b, H); p = p - p2; q = q - q2
        ok = ~np.isnan(p)
        if not ok.any(): return None
        bsm = q[:, ok].mean(1); lo, hi = ci(bsm)
        return dict(est=float(p[ok].mean()), n_seeds=int(ok.sum()), seed_min=float(p[ok].min()), seed_max=float(p[ok].max()),
                    seeds_positive=int((p[ok] > 0).sum()), cheap_ci=[lo, hi], cheap_se=float(bsm.std(ddof=1)))


REFIT_COLS = ['fed70', 'fed0', 'single70', 'fedE', 'feds3', 'singles3',
              'fed70_fx', 'fed0_fx', 'single70_fx', 'fedE_fx', 'feds3_fx', 'singles3_fx']


def refit_draw(D, P, i):
    n = D['n']; rb = P['bootstrap']
    idx = np.sort(np.random.default_rng([rb['refit_seed'], i]).integers(0, n, n))
    fleet_r = random_fleets(n, P['fleets']['K'], rb['refit_fleet_seed_start'] + i) if rb['refit_redraw_fleets'] and P['fleets']['source'] != 'split_column' \
        else (D['fleet_split_random'] if P['fleets']['source'] == 'split_column' else random_fleets(n, P['fleets']['K'], P['seeds']['fleet']))
    SC, _, _ = crossfit(D, P, idx, rb['refit_fold_seed_start'] + i, fleet_r, {'main', 'age', 's3'})
    S = Surv(D['T'][idx], D['E'][idx]); w = np.ones(n); b = P['measure']['budget']; H = np.array([float(P['measure']['H'])])
    def cap(v): return float(km_capture(S, sel_top(np.argsort(v, kind='stable'), w, b), w, H)[0])
    def capm(M):
        ok = [j for j in range(M.shape[1]) if not np.isnan(M[:, j]).any()]
        return float(np.mean([cap(M[:, j]) for j in ok]))
    e = f"fed{P['features']['age_early']}"
    out = []
    for suf in ('', '_fx'):
        out += [cap(SC['fed70' + suf]), cap(SC['fed0' + suf]), capm(SC['single70' + suf]), cap(SC[e + suf]), cap(SC['feds3' + suf]), capm(SC['singles3' + suf])]
    return out


def refit_block(D, P, draws, log=print):
    t0 = time.time(); V = []
    for q, i in enumerate(draws):
        V.append(refit_draw(D, P, i))
        if q % 5 == 0: log(f'[refit] draw {i} ({q + 1}/{len(draws)}) {time.time() - t0:.0f}s')
    return np.array(V, float).reshape(len(draws), len(REFIT_COLS)), time.time() - t0


def calibration(D, P, R):
    H = float(P['measure']['H']); b = P['measure']['budget']; n = D['n']; S = Surv(D['T'], D['E']); w1 = np.ones(n)
    obs_all = float(S.km_event(w1, H)[0]); rows = []
    for s, mu in R['SC']['fed70'].items():
        p = ndtr((np.log(H) - mu) / R['SG']['fed70'][s]); o = np.argsort(mu, kind='stable')
        top = sel_top(o, w1, b); g = np.empty(n, int); g[o[::-1]] = np.arange(n) * 10 // n
        rows.append(dict(oe=obs_all / p.mean(), list_pred=p[top].mean(), list_obs=S.km_event(top.astype(float), H)[0],
                         pred=[p[g == q].mean() for q in range(10)], obs=[S.km_event((g == q).astype(float), H)[0] for q in range(10)]))
    pred = np.mean([r['pred'] for r in rows], 0); ob = np.mean([r['obs'] for r in rows], 0)
    rng = np.random.default_rng(P['bootstrap']['cheap_seed'] + 1); P_all = {s: ndtr((np.log(H) - mu) / R['SG']['fed70'][s]) for s, mu in R['SC']['fed70'].items()}
    oe_b = []
    for _ in range(300):
        w = rng.multinomial(n, np.ones(n) / n).astype(float); ob_w = S.km_event(w, H)[0]
        oe_b.append(np.mean([ob_w / ((w * p).sum() / n) for p in P_all.values()]))
    return dict(H=H, observed_all_km=obs_all, mean_predicted=float(np.mean([obs_all / r['oe'] for r in rows])),
                observed_over_expected=float(np.mean([r['oe'] for r in rows])), oe_cheap_ci=ci(oe_b),
                list_predicted=float(np.mean([r['list_pred'] for r in rows])), list_observed_km=float(np.mean([r['list_obs'] for r in rows])),
                tenths_predicted=[float(x) for x in pred], tenths_observed_km=[float(x) for x in ob],
                mean_abs_gap_tenths=float(np.abs(pred - ob).mean()))


def harrell(D, R, max_seeds=None):
    out = {}
    for k, per in R['SC'].items():
        v = []
        for s, m in per.items():
            if max_seeds is not None and s >= max_seeds: continue
            cols = [m] if m.ndim == 1 else [m[:, j] for j in range(m.shape[1]) if not np.isnan(m[:, j]).any()]
            v.append(np.mean([X.harrell_c(D['T'], D['E'], -c) for c in cols]))
        if v: out[k] = float(np.mean(v))
    return out


def cost_view(P, cap, obs_all):
    b = P['measure']['budget']; out = {}
    for k, c in cap.items():
        if c is None: continue
        hit = 1000 * obs_all * c
        out[k] = dict(inspections=1000 * b, repairs_by_H=round(1000 * obs_all, 1), repairs_on_list=round(hit, 1),
                      inspections_per_repair_found=round(1000 * b / hit, 1) if hit > 0 else None, lift_over_random=round(c / b, 2))
    return out


def assemble(D, P, R, C, RF, meta):
    b0, H0 = P['measure']['budget'], float(P['measure']['H']); K = P['fleets']['K']; e = f"fed{P['features']['age_early']}"
    res = dict(meta=meta, arms={}, contrasts={}, described={}, verdicts={})
    arm_names = ['fed70', 'pool70', 'fed0', e, 'single70/*', 'feds3', 'singles3/*', 'fed70_wf', 'own70', 'fed70_wf_s3', 'owns3']
    arm_names += [a + '_fx' if '/' not in a else a.replace('/', '_fx/') for a in ['fed70', 'pool70', 'fed0', e, 'single70/*', 'feds3', 'singles3/*']]
    arm_names += ['fedavg_fx', 'oneshot_fx'] + [f'singleK{k}/*' for k in P['described']['K_sensitivity'] if k != K]
    arm_names += [f'single70/{j}' for j in range(K)] + [f'singles3/{j}' for j in range(len(D['s3_cats']))]
    for a in arm_names:
        s = C.summary(a)
        if s: res['arms'][a] = s
    col = {k: i for i, k in enumerate(REFIT_COLS)}
    def refit(a, c):
        if RF is None or len(RF) == 0: return None
        d = RF[:, col[a]] - RF[:, col[c]]
        return dict(n_draws=int(len(d)), mean=float(d.mean()), sd=float(d.std(ddof=1)), pct_ci=ci(d), share_positive=float((d > 0).mean()))
    def contrast(name, a, c, ra=None, rc=None, **kw):
        s = C.summary(a, c, **kw)
        if s is None: return None
        s['definition'] = f'{a} minus {c}'
        infl = P['bootstrap']['cheap_inflation']; mid = s['est']
        s['cheap_ci_widened'] = [mid - infl * (mid - s['cheap_ci'][0]), mid + infl * (s['cheap_ci'][1] - mid)]
        if ra:
            r = refit(ra, rc)
            if r:
                z = P['bootstrap']['z']; r['normal_ci'] = [s['est'] - z * r['sd'], s['est'] + z * r['sd']]; r['sd_ratio_refit_over_cheap'] = r['sd'] / s['cheap_se'] if s['cheap_se'] > 0 else None
                s['refit'] = r; s['interval_of_record'] = r['normal_ci']; s['interval_kind'] = 'estimate +/- z * refit-bootstrap sd'
        if 'interval_of_record' not in s:
            s['interval_of_record'] = s['cheap_ci']; s['interval_kind'] = 'cheap bootstrap percentile (models fixed; no pass rule attached)'
        res['contrasts'][name] = s; return s
    cp = contrast('S1_fed_minus_single', 'fed70', 'single70/*', 'fed70', 'single70')
    c1 = contrast('PRIMARY_readouts_minus_settings', 'fed70', 'fed0', 'fed70', 'fed0')
    c2 = contrast('S2_fed_minus_single_spec3', 'feds3', 'singles3/*', 'feds3', 'singles3')
    c4 = contrast('S4_fed_minus_pooled', 'fed70', 'pool70')
    c5 = contrast('S5_age70_minus_early', 'fed70', e, 'fed70', 'fedE')
    contrast('SENS_fixed_ridge_S1', 'fed70_fx', 'single70_fx/*', 'fed70_fx', 'single70_fx')
    contrast('SENS_fixed_ridge_PRIMARY', 'fed70_fx', 'fed0_fx', 'fed70_fx', 'fed0_fx')
    contrast('SENS_fixed_ridge_S2', 'feds3_fx', 'singles3_fx/*', 'feds3_fx', 'singles3_fx')
    contrast('SENS_fixed_ridge_S4', 'fed70_fx', 'pool70_fx')
    contrast('SENS_fixed_ridge_S5', 'fed70_fx', e + '_fx', 'fed70_fx', 'fedE_fx')
    sizes = np.bincount(R['fleet_r'], minlength=K); big = int(np.argmax(sizes)); s3sizes = np.bincount(D['fleet_s3']); big3 = int(np.argmax(s3sizes))
    contrast('DESC_fed_minus_ownfleet_perfleet_budget', 'fed70_wf', 'own70')
    contrast('DESC_fed_minus_ownfleet_perfleet_budget_spec3', 'fed70_wf_s3', 'owns3')
    contrast('DESC_fed_minus_largest_partner', 'fed70', f'single70/{big}')
    contrast('DESC_fed_minus_largest_partner_spec3', 'feds3', f'singles3/{big3}')
    contrast('DESC_fedavg_minus_exact_fixed_ridge', 'fedavg_fx', 'fed70_fx')
    contrast('DESC_oneshot_minus_exact_fixed_ridge', 'oneshot_fx', 'fed70_fx')
    contrast('DESC_feds3_minus_fed70', 'feds3', 'fed70')
    for k in P['described']['K_sensitivity']:
        if k != K: contrast(f'DESC_K{k}_fed_minus_single', 'fed70', f'singleK{k}/*')
    for b in P['described']['budgets']:
        contrast(f'DESC_budget{int(b * 100)}_S1', 'fed70', 'single70/*', b=b); contrast(f'DESC_budget{int(b * 100)}_PRIMARY', 'fed70', 'fed0', b=b)
    for H in P['described']['horizons']:
        contrast(f'DESC_H{int(H)}_S1', 'fed70', 'single70/*', H=H); contrast(f'DESC_H{int(H)}_PRIMARY', 'fed70', 'fed0', H=H)
    res['described']['fleet_sizes_random'] = sizes.tolist(); res['described']['fleet_sizes_spec3'] = dict(zip(D['s3_cats'], s3sizes.tolist()))
    res['described']['largest_partner'] = dict(random=big, spec3=D['s3_cats'][big3])
    res['described']['exactness_same_preprocessing_max_abs_mu'] = R['exactness_max_abs_mu']
    res['described']['harrell_c'] = harrell(D, R, P['described']['n_seeds_harrell'])
    res['described']['ridge_chosen_counts'] = {k: {str(g): v.count(g) for g in P['ridge']['grid'] if v.count(g)} for k, v in R['LAM'].items()}
    cal = calibration(D, P, R); res['calibration'] = cal
    res['described']['cost_view_per_1000_trucks'] = cost_view(P, {k: (res['arms'][k]['est'] if k in res['arms'] else None) for k in ['fed70', 'single70/*', 'fed0', 'pool70']}, cal['observed_all_km'])
    V = res['verdicts']
    def above0(c): return bool(c['interval_of_record'][0] > 0)
    has_refit = c1 is not None and 'refit' in c1
    V['interval_of_record_available'] = bool(has_refit)
    V['PRIMARY'] = dict(rule=P['hypotheses']['PRIMARY']['rule'], estimate=c1['est'], interval=c1['interval_of_record'],
                        verdict=('PASS' if above0(c1) else 'FAIL') if has_refit else 'NOT EVALUATED (no refit bootstrap in this run)')
    for nm, c in (('S1', cp), ('S2', c2)):
        V[nm] = dict(rule=P['hypotheses'][nm]['rule'], estimate=c['est'], interval=c['interval_of_record'],
                     verdict=('PASS' if above0(c) else 'FAIL') if 'refit' in c else 'NOT EVALUATED (no refit bootstrap in this run)')
    lo, hi = P['hypotheses']['S3']['oe_range']
    V['S3'] = dict(rule=P['hypotheses']['S3']['rule'], estimate=cal['observed_over_expected'], interval=cal['oe_cheap_ci'], verdict='PASS' if lo <= cal['observed_over_expected'] <= hi else 'FAIL')
    V['S4'] = dict(rule=P['hypotheses']['S4']['rule'], estimate=c4['est'], interval=c4['cheap_ci'], verdict='PASS' if abs(c4['est']) <= P['hypotheses']['S4']['tolerance'] else 'FAIL')
    V['S5'] = dict(rule=P['hypotheses']['S5']['rule'], estimate=c5['est'], interval=c5['interval_of_record'], verdict='NO PASS RULE (estimate with interval)')
    for nm, key in (('PRIMARY', 'SENS_fixed_ridge_PRIMARY'), ('S1', 'SENS_fixed_ridge_S1'), ('S2', 'SENS_fixed_ridge_S2')):
        c = res['contrasts'][key]; V[nm]['fixed_ridge_sensitivity'] = dict(estimate=c['est'], interval=c['interval_of_record'], same_sign_and_above_zero=above0(c) if 'refit' in c else None)
    return res


def results_text(res):
    m = res['meta']; L = []
    L.append(f"Decide on trucks - results ({m['role']} role, {m['n_trucks']} trucks, {m['n_repairs']} repairs, K = {m['K']} fleets, {m['n_fold_seeds']} fold seeds)")
    L.append(f"protocol {m['protocol_file']} sha256 {m['protocol_sha256'][:16]}  run {m['finished']}")
    if m['role'] == 'dev': L.append('DEVELOPMENT trucks: dry run only, optimistic, not evidence.')
    L.append(f"KM capture at H = {m['H']}, budget {m['budget']}; cheap bootstrap {m['B_cheap']} draws; refit bootstrap {m['B_refit']} draws")
    L.append('')
    L.append('Verdicts by the frozen rules')
    for k, v in res['verdicts'].items():
        if not isinstance(v, dict): continue
        L.append(f"  {k:8s} {v['estimate']:+.3f} [{v['interval'][0]:+.3f}, {v['interval'][1]:+.3f}]  {v['verdict']}")
        if 'fixed_ridge_sensitivity' in v:
            f = v['fixed_ridge_sensitivity']; L.append(f"           fixed ridge 1e-2: {f['estimate']:+.3f} [{f['interval'][0]:+.3f}, {f['interval'][1]:+.3f}]")
    L.append('')
    L.append('Arms (KM capture; mean of fold seeds; cheap bootstrap interval, models fixed)')
    for k, a in res['arms'].items():
        L.append(f"  {k:18s} {a['est']:.3f} [{a['cheap_ci'][0]:.3f}, {a['cheap_ci'][1]:.3f}]  seeds {a['n_seeds']} (min {a['seed_min']:.3f}, max {a['seed_max']:.3f})")
    L.append('')
    L.append('Contrasts: estimate | interval of record | cheap interval | refit sd, refit/cheap sd ratio, refit percentile interval')
    for k, c in res['contrasts'].items():
        s = f"  {k:46s} {c['est']:+.3f} | [{c['interval_of_record'][0]:+.3f}, {c['interval_of_record'][1]:+.3f}] | [{c['cheap_ci'][0]:+.3f}, {c['cheap_ci'][1]:+.3f}]"
        if 'refit' in c:
            r = c['refit']; s += f" | sd {r['sd']:.3f}, x{r['sd_ratio_refit_over_cheap']:.2f}, [{r['pct_ci'][0]:+.3f}, {r['pct_ci'][1]:+.3f}] ({r['n_draws']} draws, mean {r['mean']:+.3f})"
        s += f"  seeds>0 {c['seeds_positive']}/{c['n_seeds']}"
        L.append(s)
    cal = res['calibration']; L.append('')
    L.append(f"Calibration at H = {cal['H']:.0f} (federated forecast): observed/expected {cal['observed_over_expected']:.3f} [{cal['oe_cheap_ci'][0]:.3f}, {cal['oe_cheap_ci'][1]:.3f}]; "
             f"list predicted {cal['list_predicted']:.3f} vs observed {cal['list_observed_km']:.3f}; mean gap over tenths {cal['mean_abs_gap_tenths']:.4f}")
    L.append('  tenths predicted: ' + ' '.join(f'{x:.3f}' for x in cal['tenths_predicted']))
    L.append('  tenths observed : ' + ' '.join(f'{x:.3f}' for x in cal['tenths_observed_km']))
    L.append('')
    L.append('Harrell C: ' + ', '.join(f'{k} {v:.3f}' for k, v in res['described']['harrell_c'].items()))
    L.append('Ridge chosen (counts): ' + '; '.join(f"{k}: " + ','.join(f'{g}x{c}' for g, c in v.items()) for k, v in res['described']['ridge_chosen_counts'].items()))
    L.append('Cost view per 1,000 trucks: ' + json.dumps(res['described']['cost_view_per_1000_trucks']))
    L.append(f"Timing (s): {json.dumps(m['timing_seconds'])}")
    return '\n'.join(L) + '\n'
