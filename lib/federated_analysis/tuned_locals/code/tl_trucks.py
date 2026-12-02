import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); TL = os.path.dirname(HERE); OUT = os.path.join(TL, 'out', os.environ.get('TL_OUT_SUB', '')); os.makedirs(OUT, exist_ok=True)
ROOT = os.path.dirname(os.path.dirname(TL))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'capture_and_workload', 'trucks', 'code'))
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
import tl_lib as TLL
import lib as L
Hn = L.Hn; X = Hn.X
GRID, K10, H, B0, NS = L.GRID, L.K10, L.H, L.B0, L.NS
G2OUT = os.path.join(ROOT, 'capture_and_workload', 'trucks', 'out')
RECORD_MAXITER = 500


def fit_aft_audited(A, t, e, lam, fleet, th0, log, arm, ctx, ladder=True):
    parts = [(A, t, e)] if fleet is None else Hn._parts(A, t, e, fleet)
    n = sum(len(p[1]) for p in parts); p = parts[0][0].shape[1]
    cold = np.r_[np.log(np.concatenate([q[1] for q in parts])).mean() + 1.0, np.zeros(p), 0.0]

    def solver(start, mi):
        r = minimize(X._obj, start, args=(parts, lam, n, 'lognormal'), jac=True, method='L-BFGS-B',
                     options={'maxiter': mi, 'gtol': 1e-9, 'ftol': 1e-13})
        return r.x, r.nit, r.success, r.message, r.fun, float(np.max(np.abs(r.jac)))
    return TLL.ladder_fit(solver, RECORD_MAXITER, th0, cold, log, arm, ctx, ladder)


def tuned_g2_strict(Atr, t, e, inner, Ate, fleet, log, arm, ctx, ladder=True, return_curve=False, adm=None):
    pp = (lambda a, b, fl: Hn.prep_central(a, b)) if fleet is None else Hn.prep_fed
    m = len(t); G = len(GRID); pin = np.full((G, m), np.nan); prep = {}
    for k in range(3):
        a, v = inner != k, inner == k
        if a.sum() < 5 or v.sum() < 1:
            raise TLL.NumericalFailure(f'structural: inner fold {k} has {a.sum()} train / {v.sum()} validation rows ({arm} {ctx})')
        fl = None if fleet is None else fleet[a]; A, V = pp(Atr[a], Atr[v], fl); prep[k] = (a, v, fl, A, V)

    def inner_fit(k, g, prev):
        a, v, fl, A, V = prep[k]
        return fit_aft_audited(A, t[a], e[a], GRID[g], fl, prev, log, arm, f'{ctx}|inner{k}|g{g}', ladder)

    def inner_score(k, g, th):
        a, v, fl, A, V = prep[k]; pin[g, v] = L.cond_p(th[0] + V @ th[1:-1], float(np.exp(th[-1])))
    Af, Bf = pp(Atr, Ate, fleet)
    bad, finals = TLL.tune_grid(G, 3, inner_fit, inner_score, lambda g: fit_aft_audited(Af, t, e, GRID[g], fleet, None, log, arm, f'{ctx}|final|g{g}', ladder))
    icap = np.full(G, np.nan); ok = np.isin(inner, [0, 1, 2]); S = Hn.Surv(t[ok], e[ok]); w = np.ones(ok.sum())
    for g in range(G):
        if not bad[g]: icap[g] = L.cap_list(S, -pin[g, ok], w)
    try:
        gs = TLL.select_admissible(icap, [not x for x in bad], 'max')
    except TLL.UnavailableCell:
        if adm is not None: adm.add(arm, ctx, G, bad, True)
        raise
    if adm is not None: adm.add(arm, ctx, G, bad, False)
    th = finals[gs]; out = (th[0] + Bf @ th[1:-1], float(np.exp(th[-1])), float(GRID[gs]))
    return out + (icap,) if return_curve else out


class Role:
    def __init__(self, T, E):
        self.T, self.E, self.n = T, E, len(T)
        uT, inv = np.unique(T, return_inverse=True); self.tH = int(np.searchsorted(uT, H, side='right'))
        self.Am = sparse.csr_matrix((np.ones(self.n), (np.minimum(inv, self.tH), np.arange(self.n))), shape=(self.tH + 1, self.n))

    def km_cols(self, Wm):
        cnt = self.Am @ Wm; d = self.Am @ (Wm * self.E[:, None])
        Y = np.cumsum(cnt[::-1], 0)[::-1][:self.tH]; d = d[:self.tH]
        return 1 - np.prod(np.where(Y > 0, 1 - d / np.where(Y > 0, Y, 1), 1.0), 0)

    def km(self, o, w, q=B0):
        n = self.n; pos = np.empty(n, int); pos[o] = np.arange(n); cwi = np.cumsum(w[o])[pos]; W = w.sum()
        mem = (cwi[:, None] <= np.array([q])[None, :] * W + 1e-9).astype(float)
        Wl = w[:, None] * mem; Wr = w[:, None] * (1 - mem)
        a = Wl.sum(0) / W; F1 = self.km_cols(Wl); F0 = self.km_cols(Wr); den = a * F1 + (1 - a) * F0
        return float(np.where(den > 0, a * F1 / np.where(den > 0, den, 1), np.nan)[0])


def order_of(mu, sg):
    return np.argsort(-L.cond_p(mu, sg), kind='stable')


def crossfit(D, s, arms, log, ladder=True, adm=None):
    n = D['n']; T, E, A = D['T'], D['E'], D['A70']; fr, fs = D['fr'], D['fs']; Ks = len(D['s3_cats'])
    fo = Hn.folds(n, s); inn = Hn.inner_folds(n, s, L.P['seeds']['inner_base'])
    R, LAM, UN = {}, {}, []

    def put(name, te, fn, col=None, shape=(), ctx=''):
        if name not in R: R[name] = (np.full((n,) + shape, np.nan), np.full((n,) + shape, np.nan))
        try:
            mu, sg, lam = fn()
        except TLL.UnavailableCell:
            UN.append((name, ctx)); LAM.setdefault(name, []).append(None); return
        if col is None: R[name][0][te] = mu; R[name][1][te] = sg
        else: R[name][0][te, col] = mu; R[name][1][te, col] = sg
        LAM.setdefault(name, []).append(lam)
    for f in range(5):
        tr, te = fo != f, fo == f
        if 'fed70' in arms: put('fed70', te, lambda: tuned_g2_strict(A[tr], T[tr], E[tr], inn[tr], A[te], fr[tr], log, 'fed70', f's{s}f{f}', ladder, adm=adm), ctx=f's{s}f{f}')
        if 'single70' in arms:
            for j in range(K10):
                mj = tr & (fr == j)
                put('single70', te, lambda: tuned_g2_strict(A[mj], T[mj], E[mj], inn[mj], A[te], None, log, 'single70', f's{s}f{f}j{j}', ladder, adm=adm), j, (K10,), f's{s}f{f}j{j}')
        if 'feds3' in arms: put('feds3', te, lambda: tuned_g2_strict(A[tr], T[tr], E[tr], inn[tr], A[te], fs[tr], log, 'feds3', f's{s}f{f}', ladder, adm=adm), ctx=f's{s}f{f}')
        if 'singles3' in arms:
            for j in range(Ks):
                mj = tr & (fs == j)
                if mj.sum() < 20:
                    raise TLL.NumericalFailure(f'structural: Spec_3 fleet {j} has {mj.sum()} training trucks')
                put('singles3', te, lambda: tuned_g2_strict(A[mj], T[mj], E[mj], inn[mj], A[te], None, log, 'singles3', f's{s}f{f}j{j}', ladder, adm=adm), j, (Ks,), f's{s}f{f}j{j}')
    R['_unavailable'] = UN
    return R, LAM


def gate(seeds):
    t0 = time.time(); D = L.load('eval'); n = D['n']; Ev = Role(D['T'], D['E']); log = TLL.FitLog()
    arms = ['fed70', 'single70', 'feds3', 'singles3']
    st = json.load(open(os.path.join(G2OUT, 'g2_trucks.json')))['g2']['arms']
    mx = {a: 0.0 for a in arms}; lam_ok = True; cap = {a: [] for a in arms + ['single70/7', 'singles3/0']}; big = int(np.argmax(np.bincount(D['fr']))); big3 = int(np.argmax(np.bincount(D['fs'])))
    for s in seeds:
        R, LAM = crossfit(D, s, arms, log, ladder=False)
        z = np.load(os.path.join(G2OUT, 'g2_fits_eval', f'seed{s}.npz')); meta = json.loads(str(z['meta']))
        for a in arms:
            for i, k in enumerate(('mu', 'sg')):
                mx[a] = max(mx[a], float(np.nanmax(np.abs(R[a][i] - z[f'{k}__{a}__g2']))))
            if LAM[a] != meta['lam'][f'{a}|g2']: lam_ok = False
            mu, sg = R[a]
            if mu.ndim == 1: cap[a].append(Ev.km(order_of(mu, sg), np.ones(n)))
            else:
                cs = [Ev.km(order_of(mu[:, j], sg[:, j]), np.ones(n)) for j in range(mu.shape[1])]
                cap[a].append(float(np.mean(cs)))
                if a == 'single70': cap['single70/7'].append(cs[big])
                if a == 'singles3': cap['singles3/0'].append(cs[big3])
        print(f'seed {s} {time.time() - t0:.0f}s max|dmu,dsg| so far {max(mx.values()):.2e} penalties equal: {lam_ok}', flush=True)
    key = {'fed70': 'fed70', 'single70': 'single70/*', 'feds3': 'feds3', 'singles3': 'singles3/*', 'single70/7': 'single70/7', 'singles3/0': 'singles3/0'}
    capdiff = {a: float(np.max(np.abs(np.array(cap[a]) - np.array(st[key[a]]['seed_values'])[:len(seeds)]))) for a in cap}
    est = {a: float(np.mean(cap[a])) for a in cap}
    res = dict(gate='G-T', seeds=list(seeds), max_abs_mu_sigma_diff=mx, penalties_equal_stored=lam_ok, per_seed_capture_max_abs_diff=capdiff, capture_mean=est,
               rung1_fits=log.n_fits(), rung1_failures_D017a=log.n_rung1_flagged(), rung1_success_false=log.n_rung1_not_success(), rung1_accepted_abnormal=log.n_rung1_accepted_abnormal(),
               sec=time.time() - t0)
    if len(seeds) == NS:
        res['capture_gate_fed70_vs_0.5727724020421368'] = abs(est['fed70'] - 0.5727724020421368)
        res['capture_gate_single70_vs_0.5110578122377495'] = abs(est['single70'] - 0.5110578122377495)
    ok = max(mx.values()) < 1e-9 and lam_ok and max(capdiff.values()) < 1e-9 and (len(seeds) < NS or (res['capture_gate_fed70_vs_0.5727724020421368'] < 1e-9 and res['capture_gate_single70_vs_0.5110578122377495'] < 1e-9))
    res['PASS'] = bool(ok)
    json.dump(res, open(os.path.join(OUT, 'gate_T.json' if len(seeds) == NS else 'gate_T_partial.json'), 'w'), indent=1)
    log.write(os.path.join(OUT, 'fit_attempts_gate_T.csv'))
    print(json.dumps(res, indent=1)); sys.exit(0 if ok else 1)


def provenance():
    res = {}
    for s in range(NS):
        meta = json.loads(str(np.load(os.path.join(G2OUT, 'g2_fits_eval', f'seed{s}.npz'))['meta']))
        for a in ('fed70', 'single70', 'feds3', 'singles3'):
            res.setdefault(a, []).extend(meta['lam'][f'{a}|g2'])
    out = {a: dict(n=len(v), counts={str(g): int(sum(1 for x in v if x == g)) for g in GRID}, lower_edge_share=float(np.mean([x == GRID[0] for x in v])),
                   upper_edge_share=float(np.mean([x == GRID[-1] for x in v]))) for a, v in res.items()}
    json.dump(out, open(os.path.join(OUT, 'provenance_trucks.json'), 'w'), indent=1); print(json.dumps(out, indent=1))


def gridmax_fits(seeds):
    D = L.load('eval'); n = D['n']; T, E, A = D['T'], D['E'], D['A70']; fr = D['fr']; log = TLL.FitLog(); od = os.path.join(OUT, 'gridmax_trucks'); os.makedirs(od, exist_ok=True); G = len(GRID); fails = []
    for s in seeds:
        t0 = time.time(); fo = Hn.folds(n, s)
        M = dict(mu_fed=np.full((n, G), np.nan), sg_fed=np.full((n, G), np.nan), mu_s70=np.full((n, K10, G), np.nan), sg_s70=np.full((n, K10, G), np.nan))
        for f in range(5):
            tr, te = fo != f, fo == f
            Af, Bf = Hn.prep_fed(A[tr], A[te], fr[tr])
            for g in range(G):
                try:
                    th = fit_aft_audited(Af, T[tr], E[tr], GRID[g], fr[tr], None, log, 'fed70_grid', f's{s}f{f}g{g}')
                    M['mu_fed'][te, g] = th[0] + Bf @ th[1:-1]; M['sg_fed'][te, g] = float(np.exp(th[-1]))
                except TLL.NumericalFailure: fails.append(('fed70_grid', s, f, -1, g))
            for j in range(K10):
                mj = tr & (fr == j); Aj, Bj = Hn.prep_central(A[mj], A[te])
                for g in range(G):
                    try:
                        th = fit_aft_audited(Aj, T[mj], E[mj], GRID[g], None, None, log, 'single_s70_grid', f's{s}f{f}j{j}g{g}')
                        M['mu_s70'][te, j, g] = th[0] + Bj @ th[1:-1]; M['sg_s70'][te, j, g] = float(np.exp(th[-1]))
                    except TLL.NumericalFailure: fails.append(('single70_grid', s, f, j, g))
        np.savez(os.path.join(od, f'seed{s}.npz'), **M); print(f'seed {s} {time.time() - t0:.0f}s failed grid fits so far {len(fails)}', flush=True)
    json.dump(dict(failed_grid_fits=[list(x) for x in fails], n_failed=len(fails)), open(os.path.join(OUT, 'gridmax_trucks_failures.json'), 'w'), indent=1); log.write(os.path.join(OUT, 'fit_attempts_gridmax_trucks.csv'))


def caps_cols(Ev, O, w, b=B0):
    n, Ln = O.shape; W = w.sum(); cw = np.cumsum(w[O], 0)
    mem = np.zeros((n, Ln)); mem[O, np.arange(Ln)[None, :]] = (cw <= b * W + 1e-9)
    Wl = w[:, None] * mem; Wr = w[:, None] * (1 - mem); a = Wl.sum(0) / W; F1 = Ev.km_cols(Wl); F0 = Ev.km_cols(Wr); den = a * F1 + (1 - a) * F0
    return np.where(den > 0, a * F1 / np.where(den > 0, den, 1), np.nan)


def boot(B=1000, seeds=range(NS)):
    D = L.load('eval'); n = D['n']; Ev = Role(D['T'], D['E']); seeds = list(seeds); G = len(GRID); ORD = []; VALID = []
    for s in seeds:
        z = np.load(os.path.join(OUT, 'refit_trucks', f'seed{s}.npz')); g = np.load(os.path.join(OUT, 'gridmax_trucks', f'seed{s}.npz')); cols = []; val = []
        def add(mu, sg):
            ok = bool(np.isfinite(mu).all() and np.isfinite(sg).all()); val.append(ok); cols.append(order_of(mu, sg) if ok else np.arange(n))
        add(z['mu__fed70'], z['sg__fed70'])
        for j in range(K10): add(z['mu__single70'][:, j], z['sg__single70'][:, j])
        for k in range(G): add(g['mu_fed'][:, k], g['sg_fed'][:, k])
        for j in range(K10):
            for k in range(G): add(g['mu_s70'][:, j, k], g['sg_s70'][:, j, k])
        ORD.append(np.stack(cols, 1)); VALID.append(np.array(val))

    def stat(w):
        out = np.full((len(seeds), 3), np.nan)
        for i, O in enumerate(ORD):
            c = caps_cols(Ev, O, w); c = np.where(VALID[i], c, np.nan); fed_t = c[0]; lt = c[1:1 + K10]; fed_g = c[1 + K10:1 + K10 + G]; loc_g = c[1 + K10 + G:].reshape(K10, G)
            okg = ~np.isnan(loc_g).all(1); okt = ~np.isnan(lt)
            if np.isnan(fed_t) or np.isnan(fed_g).all() or not okg.any() or not okt.any(): continue
            fg = np.nanmax(fed_g); lg = np.nanmax(loc_g[okg], 1).mean()
            out[i] = [fed_t - lg, fg - lg, fed_t - lt[okt].mean()]
        return np.nanmean(out, 0)
    pt = stat(np.ones(n)); rng = np.random.default_rng(L.P['bootstrap']['cheap_seed']); BS = np.empty((B, 3)); t0 = time.time()
    for b in range(B):
        BS[b] = stat(rng.multinomial(n, np.ones(n) / n).astype(float))
        if b % 50 == 0: print(f'draw {b}/{B} {time.time() - t0:.0f}s', flush=True)
    names = ['fed_tuned_minus_local_gridmax', 'fed_gridmax_minus_local_gridmax', 'fed_tuned_minus_local_tuned']
    inval = {int(s): int((~v[1:1 + K10]).sum()) for s, v in zip(seeds, VALID)}
    res = dict(B=B, seeds=seeds, invalid_tuned_local_columns_per_seed=inval, label='evaluation-selected grid sensitivity; conditional on fitted models; exploratory; no confirmatory label',
               **{k: dict(est=float(pt[i]), pct95=L.pct(BS[:, i])) for i, k in enumerate(names)})
    json.dump(res, open(os.path.join(OUT, 'gridmax_boot_trucks.json'), 'w'), indent=1); print(json.dumps(res, indent=1))


def pilot_fit(s=0):
    t0 = time.time(); D = L.load('eval'); log = TLL.FitLog(); arms = ['fed70', 'single70', 'feds3', 'singles3']
    adm = TLL.AdmLog(); R, LAM = crossfit(D, s, arms, log, ladder=True, adm=adm)
    z = np.load(os.path.join(G2OUT, 'g2_fits_eval', f'seed{s}.npz')); meta = json.loads(str(z['meta']))
    res = dict(pilot=True, seed=s, sec=time.time() - t0, fits=log.n_fits(), rung2_attempts=sum(1 for r in log.rows if r['rung'] == 2), rung3_attempts=sum(1 for r in log.rows if r['rung'] == 3),
               rung1_failures_D017a=log.n_rung1_flagged(), rung1_accepted_abnormal=log.n_rung1_accepted_abnormal(), rung1_success_false=log.n_rung1_not_success(),
               changed_penalties={a: int(sum(1 for x, y in zip(LAM[a], meta['lam'][f'{a}|g2']) if x != y)) for a in arms}, admissibility=adm.summary(), unavailable_cells=[list(u) for u in R['_unavailable']],
               max_abs_mu_diff_vs_stored={a: (float(np.nanmax(np.abs(R[a][0] - z[f'mu__{a}__g2']))) if not np.isnan(R[a][0]).all() else None) for a in arms})
    json.dump(res, open(os.path.join(OUT, 'pilot_fit_trucks.json'), 'w'), indent=1); log.write(os.path.join(OUT, 'fit_attempts_pilot_trucks.csv')); print(json.dumps(res, indent=1))


def refit_all(seeds=range(NS)):
    D = L.load('eval'); log = TLL.FitLog(); adm = TLL.AdmLog(); arms = ['fed70', 'single70', 'feds3', 'singles3']; od = os.path.join(OUT, 'refit_trucks'); os.makedirs(od, exist_ok=True); UN = []
    for s in seeds:
        t0 = time.time(); R, LAM = crossfit(D, s, arms, log, ladder=True, adm=adm); store = {}
        for a in arms: store[f'mu__{a}'], store[f'sg__{a}'] = R[a]
        np.savez(os.path.join(od, f'seed{s}.npz'), meta=json.dumps(dict(seed=s, lam=LAM, unavailable=[list(u) for u in R['_unavailable']])), **store)
        UN.extend([s] + list(u) for u in R['_unavailable'])
        print(f'seed {s} {time.time() - t0:.0f}s unavailable cells so far {len(UN)}', flush=True)
    json.dump(adm.summary(), open(os.path.join(OUT, 'admissibility_trucks.json'), 'w'), indent=1); json.dump(UN, open(os.path.join(OUT, 'refit_trucks_unavailable.json'), 'w'), indent=1)
    log.write(os.path.join(OUT, 'fit_attempts_refit_trucks.csv')); print(json.dumps(adm.summary(), indent=1))


if __name__ == '__main__':
    mode = sys.argv[1]
    seeds = [int(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 and mode != 'boot' else list(range(NS))
    if mode != 'gate' and not os.path.exists(os.path.join(TL, 'FREEZE_DONE')):
        raise SystemExit('refused: freeze-time mode; create tuned_locals/FREEZE_DONE only after the coordinator says "freeze done"')
    if mode == 'gate': gate(seeds)
    elif mode == 'pilot_fit': pilot_fit(0)
    elif mode == 'refit': refit_all(seeds)
    elif mode == 'fit': provenance()
    elif mode == 'gridmax': gridmax_fits(seeds)
    elif mode == 'boot': boot(int(sys.argv[2]) if len(sys.argv) > 2 else 1000)
    else: raise SystemExit(f'unknown mode {mode}')
