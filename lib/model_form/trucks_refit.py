import argparse, json, os, sys, time, types
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import log_ndtr
from sklearn.model_selection import KFold

from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import fleetpaths

VT = fleetpaths.require("scania_prepared", "splits/split.csv")
stub = types.ModuleType('shared'); stub_d = types.ModuleType('shared.data')
stub_d.load = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('not used in this refit'))
stub.data = stub_d; sys.modules['shared'] = stub; sys.modules['shared.data'] = stub_d
sys.path.insert(0, str(HERE.parent / 'ranking_sensitivity/vendor/trucks'))
import harness as hz
x2lib = hz.x2lib

ap = argparse.ArgumentParser(); ap.add_argument('--dist', required=True, choices=['lognormal', 'weibull'])
ap.add_argument('--B', type=int, default=2000)
ap.add_argument('--compare-contrasts', type=Path, help='optionally compare the log-normal fit with a ranking contrasts CSV')
A = ap.parse_args()
T0 = time.time()
CS = [150, 200]
LOG2PI = np.log(2 * np.pi)
ZMAX = 50.0


def nll_sum(th, X, T, E, dist):
    p = X.shape[1]
    b0, b, ls = th[0], th[1:p + 1], th[p + 1]; s = np.exp(ls)
    z = (np.log(T) - b0 - X @ b) / s
    if dist == 'lognormal':
        ll_c = log_ndtr(-z)
        ll = np.where(E == 1, -ls - 0.5 * z ** 2 - 0.5 * LOG2PI, ll_c)
        h = np.exp(-0.5 * z ** 2 - 0.5 * LOG2PI - ll_c)
        dz = np.where(E == 1, -z, -h)
        dls = np.where(E == 1, -1.0, 0.0) + dz * (-z)
    else:
        z = np.clip(z, -ZMAX, ZMAX); ez = np.exp(z)
        ll = E * (z - ls) - ez
        dz = E - ez
        dls = -E + dz * (-z)
    dmu = -dz / s
    g = np.concatenate([[-dmu.sum()], X.T @ (-dmu), [-dls.sum()]])
    return -ll.sum(), g


def fit_weibull(X, T, E, lam=1e-2, alpha=0.0, target=None, w=None):
    assert alpha == 0.0
    n, p = X.shape; y = np.log(T)

    def f(th):
        v, g = nll_sum(th, X, T, E, 'weibull')
        b = th[1:p + 1]
        g = g / n; g[1:p + 1] += 2 * lam * b
        return v / n + lam * (b @ b), g
    th0 = np.zeros(p + 2); th0[0] = y.mean() + 1.0; th0[-1] = np.log(max(y.std(), 0.3))
    res = minimize(f, th0, jac=True, method='L-BFGS-B', options={'maxiter': 3000})
    return dict(b0=res.x[0], b=res.x[1:p + 1], sigma=float(np.exp(res.x[-1])), ok=res.success)


def fit_fed(parts, lam, dist):
    n = sum(len(P[1]) for P in parts); p = parts[0][0].shape[1]
    s1 = sum(np.log(P[1]).sum() for P in parts); s2 = sum((np.log(P[1]) ** 2).sum() for P in parts)
    m = s1 / n; sd = np.sqrt(max(s2 / n - m * m, 0.0))
    th0 = np.zeros(p + 2); th0[0] = m + 1.0; th0[-1] = np.log(max(sd, 0.3))

    def f(th):
        v, g = 0.0, np.zeros_like(th)
        for X, T, E in parts:
            vk, gk = nll_sum(th, X, T, E, dist); v += vk; g += gk
        b = th[1:p + 1]
        g = g / n; g[1:p + 1] += 2 * lam * b
        return v / n + lam * (b @ b), g
    res = minimize(f, th0, jac=True, method='L-BFGS-B', options={'maxiter': 3000})
    return res.x, bool(res.success)


rng = np.random.default_rng(0)
Xc = rng.normal(size=(200, 3)); Tt = rng.uniform(5, 300, 200); Ee = (rng.random(200) < .3).astype(int)
thc = np.r_[5.0, .2, -.1, .3, -.3]
gnum = np.array([(nll_sum(thc + h, Xc, Tt, Ee, 'weibull')[0] - nll_sum(thc - h, Xc, Tt, Ee, 'weibull')[0]) / 2e-6
                 for h in np.eye(5) * 1e-6])
gerr = float(np.abs(gnum - nll_sum(thc, Xc, Tt, Ee, 'weibull')[1]).max())
print('weibull gradient check abs err', gerr, flush=True)
if A.dist == 'weibull':
    x2lib.fit_lognormal = fit_weibull

DV = os.path.join(VT, 'data')
split = pd.read_csv(VT / 'splits/split.csv')
ids = split.loc[split.role == 'eval', ['vehicle_id', 'fleet_random', 'fleet_spec3']]
tte = pd.read_parquet(os.path.join(DV, 'tte.parquet')).merge(ids, on='vehicle_id')
specs = pd.read_parquet(os.path.join(DV, 'specs.parquet')).merge(ids[['vehicle_id']], on='vehicle_id')
d = tte.merge(specs, on='vehicle_id').sort_values('vehicle_id').reset_index(drop=True)
d = d.rename(columns={'length_of_study_time_step': 'T', 'in_study_repair': 'E'})
d['fold'] = -1
for k, (_, te) in enumerate(KFold(hz.N_FOLDS, shuffle=True, random_state=hz.FOLD_SEED).split(d.vehicle_id.values)):
    d.loc[te, 'fold'] = k
print('trucks', len(d), 'repairs', int(d.E.sum()), flush=True)

fold = d.fold.values; fl = d.fleet_random.values
fits = {c: [] for c in CS}; stats = []
for c in CS:
    Tc, Ec = x2lib.censor(d, c)
    for k in range(hz.N_FOLDS):
        tr = np.where(fold != k)[0]; te = np.where(fold == k)[0]
        r = hz._s1_fit(d, tr, te, Tc, Ec)
        risks = {'S1': r['risk']}
        hinfo = {}
        for g in sorted(np.unique(fl)):
            rk, inf = hz._holder(d, tr[fl[tr] == g], te, Tc, Ec)
            risks[f'S1_one|{g}'] = rk; hinfo[str(g)] = inf
        Xtr = r['Xtr']; parts = [(Xtr[fl[tr] == g], Tc[tr][fl[tr] == g], Ec[tr][fl[tr] == g]) for g in sorted(np.unique(fl))]
        thf, okf = fit_fed(parts, hz.S1_LAM, A.dist)
        risks['S1_fed'] = -(thf[0] + r['Xte'] @ thf[1:-1])
        th = r['theta']
        nll, _ = nll_sum(th, Xtr, Tc[tr], Ec[tr], A.dist)
        # Restore the event-time Jacobian omitted by nll_sum before reporting likelihood and AIC.
        nll_full = nll + float((Ec[tr] * np.log(Tc[tr])).sum())
        Tte, Ete = x2lib.censor(d.iloc[te], c)
        nllv = nll_sum(th, r['Xte'], Tte, Ete, A.dist)[0] + float((Ete * np.log(Tte)).sum())
        stats.append(dict(c=c, fold=k, n=len(tr), events=int(Ec[tr].sum()), k=len(th), ok=r['ok'], fed_ok=okf,
                          train_loglik=-nll_full, train_AIC=2 * nll_full + 2 * len(th), heldout_loglik=-nllv,
                          sigma=float(np.exp(th[-1])), max_abs_theta_fed_minus_pooled=float(np.abs(thf - th).max()),
                          holders=hinfo))
        fits[c].append(dict(te=te, risks=risks))
print('fits done', round(time.time() - T0, 1), flush=True)

res = {}
for c in CS:
    n_per = [len(f['te']) for f in fits[c]]
    W = hz.boot_counts(n_per, A.B)
    W = [np.hstack([np.ones((n, 1), np.float32), w]) for n, w in zip(n_per, W)]
    per = {}
    for k, f in enumerate(fits[c]):
        te = f['te']; T = d['T'].values[te].astype(float); E = d['E'].values[te].astype(int)
        for arm, risk in f['risks'].items():
            if risk is None:
                vals = np.full(A.B + 1, hz.FALLBACK_C)
            else:
                ev, comp, conc = hz.conc_parts(T, E, risk)
                vals = hz.weighted_c(ev, comp, conc, W[k])
            per.setdefault(arm, np.full((len(fits[c]), A.B + 1), np.nan))[k] = vals
    arms = {a: M.mean(0) for a, M in per.items()}
    arms['S1_one'] = np.mean([arms[a] for a in arms if a.startswith('S1_one|')], 0)
    dl = arms['S1'] - arms['S1_one']; lo, hi = np.percentile(dl[1:], [2.5, 97.5])
    res[c] = dict(C_pooled=float(arms['S1'][0]), C_fed=float(arms['S1_fed'][0]), C_avg_single=float(arms['S1_one'][0]),
                  C_single={a.split('|')[1]: float(arms[a][0]) for a in arms if a.startswith('S1_one|')},
                  H1=dict(est=float(dl[0]), ci95=[float(lo), float(hi)]),
                  fed_minus_pooled=dict(C_diff=float(arms['S1_fed'][0] - arms['S1'][0]),
                                        max_abs_theta_diff=float(max(s['max_abs_theta_fed_minus_pooled'] for s in stats if s['c'] == c))),
                  train_loglik_sum=float(sum(s['train_loglik'] for s in stats if s['c'] == c)),
                  train_AIC_sum=float(sum(s['train_AIC'] for s in stats if s['c'] == c)),
                  heldout_loglik_sum=float(sum(s['heldout_loglik'] for s in stats if s['c'] == c)),
                  fallbacks=int(sum(h['fallback'] for s in stats if s['c'] == c for h in s['holders'].values())))
print('boot done', round(time.time() - T0, 1), flush=True)

out = dict(dist=A.dist, post_hoc=True, lam=hz.S1_LAM, B=A.B, boot_seed=hz.BOOT_SEED, grad_check=gerr,
           results={str(c): v for c, v in res.items()}, fit_stats=stats, runtime_s=round(time.time() - T0, 1))
if A.dist == 'lognormal' and A.compare_contrasts:
    rec = pd.read_csv(A.compare_contrasts).set_index('id')
    out['repro'] = {str(c): dict(record_est=float(rec.loc[f'H1_c{c}', 'est']), record_lo=float(rec.loc[f'H1_c{c}', 'lo']),
                                 record_hi=float(rec.loc[f'H1_c{c}', 'hi']), record_A=float(rec.loc[f'H1_c{c}', 'A_est']),
                                 record_B=float(rec.loc[f'H1_c{c}', 'B_est']),
                                 abs_diff=float(max(abs(rec.loc[f'H1_c{c}', 'est'] - res[c]['H1']['est']),
                                                    abs(rec.loc[f'H1_c{c}', 'lo'] - res[c]['H1']['ci95'][0]),
                                                    abs(rec.loc[f'H1_c{c}', 'hi'] - res[c]['H1']['ci95'][1]))))
                    for c in CS}
TIGHT = {'maxiter': 20000, 'gtol': 1e-11, 'ftol': 1e-15, 'maxls': 50}
tight = []; tight_mu = []; tight_msg = []; tight_obj = []
for c in CS:
    Tc, Ec = x2lib.censor(d, c)
    for k in range(hz.N_FOLDS):
        tr = np.where(fold != k)[0]
        Xtr, _ = x2lib.onehot(d.iloc[tr]); p = Xtr.shape[1]; n = len(tr)
        G_ = sorted(np.unique(fl)); parts = [(Xtr[fl[tr] == g], Tc[tr][fl[tr] == g], Ec[tr][fl[tr] == g]) for g in G_]
        def fobj(th, prts):
            v, g = 0.0, np.zeros_like(th)
            for X, T, E in prts:
                vk, gk = nll_sum(th, X, T, E, A.dist); v += vk; g += gk
            b = th[1:p + 1]; g = g / n; g[1:p + 1] += 2 * hz.S1_LAM * b
            return v / n + hz.S1_LAM * (b @ b), g
        y = np.log(Tc[tr]); th0 = np.zeros(p + 2); th0[0] = y.mean() + 1.0; th0[-1] = np.log(max(y.std(), 0.3))
        rp = minimize(fobj, th0, args=([(Xtr, Tc[tr], Ec[tr])],), jac=True, method='L-BFGS-B', options=TIGHT)
        rf = minimize(fobj, th0, args=(parts,), jac=True, method='L-BFGS-B', options=TIGHT)
        tight.append(float(np.abs(rp.x - rf.x).max()))
        vp, gp = fobj(rp.x, [(Xtr, Tc[tr], Ec[tr])]); vf, gf = fobj(rp.x, parts)
        tight_obj.append(max(abs(vp - vf), float(np.abs(gp - gf).max())))
        tight_mu.append(float(np.abs((rp.x[0] + Xtr @ rp.x[1:-1]) - (rf.x[0] + Xtr @ rf.x[1:-1])).max()))
        tight_msg.append((rp.message, rf.message, float(np.abs(rp.jac).max()), float(np.abs(rf.jac).max()), int(rp.nit), int(rf.nit)))
out['fed_vs_pooled_tight_max_abs_theta_diff'] = max(tight)
out['fed_vs_pooled_tight_max_abs_mu_diff'] = max(tight_mu)
out['fed_vs_pooled_same_theta_max_abs_value_or_grad_diff'] = max(tight_obj)
print('same-theta objective/gradient diff', max(tight_obj), flush=True)
print('tight fed-vs-pooled max coef diff', max(tight), 'max mu diff', max(tight_mu), tight_msg[:2], flush=True)
json.dump(out, open(os.path.join(fleetpaths.out_dir('model_form'), f'trucks_{A.dist}.json'), 'w'), indent=1, default=float)
print(json.dumps({'results': {c: {k: v for k, v in r.items() if k != 'C_single'} for c, r in out['results'].items()},
                  'repro': out.get('repro'), 'runtime_s': out['runtime_s']}, indent=1))
