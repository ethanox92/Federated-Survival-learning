import sys
from pathlib import Path
if "fleetpaths" not in sys.modules:
    project = next(parent for parent in Path(__file__).resolve().parents if (parent / "scripts" / "fleetpaths.py").is_file())
    sys.path.insert(0, str(project / "scripts"))
import fleetpaths
import json, os, sys, time, types
import numpy as np, pandas as pd
from scipy.stats import norm, rankdata, spearmanr
from scipy.special import log_ndtr
from sklearn.model_selection import KFold

HERE = os.path.dirname(os.path.abspath(__file__))
T4 = str(fleetpaths.get("scania_prepared"))
stub = types.ModuleType('shared'); stub_d = types.ModuleType('shared.data')
stub_d.load = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('not used'))
stub.data = stub_d; sys.modules['shared'] = stub; sys.modules['shared.data'] = stub_d
sys.path.insert(0, os.path.join(HERE, 'vendor', 'trucks'))
import harness as hz
x2lib = hz.x2lib
sys.path.insert(0, HERE)
import hess, sigmafit

T0 = time.time(); C_ = 150; LAM = hz.S1_LAM
split = pd.read_csv(os.path.join(T4, 'splits', 'split.csv'))
ids = split.loc[split.role == 'eval', ['vehicle_id', 'fleet_random', 'fleet_spec3']]
tte = pd.read_parquet(os.path.join(T4, 'data', 'tte.parquet')).merge(ids, on='vehicle_id')
specs = pd.read_parquet(os.path.join(T4, 'data', 'specs.parquet')).merge(ids[['vehicle_id']], on='vehicle_id')
d = tte.merge(specs, on='vehicle_id').sort_values('vehicle_id').reset_index(drop=True)
d = d.rename(columns={'length_of_study_time_step': 'T', 'in_study_repair': 'E'})
d['fold'] = -1
for k, (_, te) in enumerate(KFold(hz.N_FOLDS, shuffle=True, random_state=hz.FOLD_SEED).split(d.vehicle_id.values)):
    d.loc[te, 'fold'] = k
n = len(d); fold = d.fold.values; fl = d.fleet_random.values
G3 = sorted(d.Spec_3.unique()); g3 = np.searchsorted(G3, d.Spec_3.values)
print('trucks', n, 'repairs', int(d.E.sum()), 'Spec_3 groups', G3, np.bincount(g3).tolist(),
      'same as fleet_spec3:', bool(pd.crosstab(d.Spec_3, d.fleet_spec3).astype(bool).sum(1).max() == 1), flush=True)
Tc, Ec = x2lib.censor(d, C_)
Tfull, Efull = d['T'].values.astype(float), d['E'].values.astype(int)

fits = []; stats = []
A_REF = 300.0
for k in range(hz.N_FOLDS):
    tr = np.where(fold != k)[0]; te = np.where(fold == k)[0]
    r = hz._s1_fit(d, tr, te, Tc, Ec)
    risks = {'S1': r['risk']}
    for g in sorted(np.unique(fl)):
        rk, inf = hz._holder(d, tr[fl[tr] == g], te, Tc, Ec)
        risks[f'S1_one|{g}'] = rk
    th = r['theta']; p = r['Xtr'].shape[1]
    w1 = np.ones(len(tr))
    nll0 = sigmafit.nll_grad(th, r['Xtr'], Tc[tr], Ec[tr].astype(float), None, w1, np.zeros(len(tr), int), 1)[0]
    gtr = g3[tr]; th0 = np.r_[th[:-1], np.full(len(G3), th[-1])]
    thS, ok, msg = sigmafit.fit(r['Xtr'], Tc[tr], Ec[tr].astype(float), None, w1, gtr, len(G3), LAM, th0, penalty='full')
    nllS = sigmafit.nll_grad(thS, r['Xtr'], Tc[tr], Ec[tr].astype(float), None, w1, gtr, len(G3))[0]
    mu_te = thS[0] + r['Xte'] @ thS[1:p + 1]; s_te = np.exp(thS[p + 1:][g3[te]])
    risks['S1_sigma3'] = -mu_te
    risks['S1_sigma3_p300'] = norm.cdf((np.log(A_REF) - mu_te) / s_te)
    jac = float((Ec[tr] * np.log(Tc[tr])).sum())
    stats.append(dict(fold=k, k_record=len(th), k_sigma=len(thS), AIC_record=2 * (nll0 + jac) + 2 * len(th),
                      AIC_sigma=2 * (nllS + jac) + 2 * len(thS), sigma_record=float(np.exp(th[-1])),
                      sigma_by_spec3=dict(zip([str(x) for x in G3], np.exp(thS[p + 1:]).tolist())), ok=ok, msg=msg))
    fits.append(dict(te=te, risks=risks, mu_rec=-r['risk'], mu_sig=mu_te))
    print(f"fold {k}: dAIC sigma {stats[-1]['AIC_sigma'] - stats[-1]['AIC_record']:+.1f} ok {ok} "
          f"sigmas {[round(v, 2) for v in stats[-1]['sigma_by_spec3'].values()]} (record {stats[-1]['sigma_record']:.2f})", flush=True)

Bt = 200
n_per = [len(f['te']) for f in fits]
W = hz.boot_counts(n_per, Bt)
W = [np.hstack([np.ones((m, 1), np.float32), w]) for m, w in zip(n_per, W)]
per = {}
for k, f in enumerate(fits):
    te = f['te']
    for arm, risk in f['risks'].items():
        if risk is None:
            vals = np.full(Bt + 1, hz.FALLBACK_C)
        else:
            ev, comp, conc = hz.conc_parts(Tfull[te], Efull[te], risk)
            vals = hz.weighted_c(ev, comp, conc, W[k])
        per.setdefault(arm, np.zeros((len(fits), Bt + 1)))[k] = vals
arms = {a: v.mean(0) for a, v in per.items()}
one = np.mean([arms[a] for a in arms if a.startswith('S1_one|')], 0)
rec = pd.read_csv(os.path.join(T4, 'eval', 'results_eval', 'contrasts.csv')).drop_duplicates('id').set_index('id').loc['H1_c150']
repro = dict(C_pooled=float(arms['S1'][0]), record_C_pooled=float(rec.A_est), C_avg_single=float(one[0]),
             record_C_avg_single=float(rec.B_est), abs_diff=float(max(abs(arms['S1'][0] - rec.A_est), abs(one[0] - rec.B_est))))
print('repro', repro, flush=True)
assert repro['abs_diff'] < 1e-12
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
grp = lambda key: np.array([np.mean([fits[k][key][g3[fits[k]['te']] == j].mean() for k in range(5)]) for j in range(len(G3))])
m5 = {}
for a in ['S1', 'S1_sigma3', 'S1_sigma3_p300']:
    m5[a] = dict(C=float(arms[a][0]), H1=float(arms[a][0] - one[0]), H1_range=ci(arms[a][1:] - one[1:]),
                 C_minus_record=float(arms[a][0] - arms['S1'][0]), C_minus_record_range=ci(arms[a][1:] - arms['S1'][1:]))
m5['group_mu_record'] = dict(zip([str(x) for x in G3], grp('mu_rec').tolist()))
m5['group_mu_sigma3'] = dict(zip([str(x) for x in G3], grp('mu_sig').tolist()))
m5['group_order_spearman'] = float(spearmanr(grp('mu_rec'), grp('mu_sig')).correlation)
m5['dAIC'] = float(sum(s['AIC_sigma'] - s['AIC_record'] for s in stats))
m5['dAIC_per_fold'] = [s['AIC_sigma'] - s['AIC_record'] for s in stats]
m5['AIC_record_sum'] = float(sum(s['AIC_record'] for s in stats))
print('M5 trucks', json.dumps(m5, indent=1), flush=True)

X, cats = x2lib.onehot(d)
m_ = x2lib.fit_lognormal(X, Tc, Ec, lam=LAM)
th_x2 = np.r_[m_['b0'], m_['b'], np.log(m_['sigma'])]
z0 = np.zeros(n, int); w = np.ones(n); E = Ec.astype(float)
th, ok, msg = sigmafit.fit(X, Tc, E, None, w, z0, 1, LAM, th_x2, penalty='full',
                           opts={'maxiter': 20000, 'gtol': 1e-11, 'ftol': 1e-15, 'maxls': 50})
parts = [np.where(fl == g)[0] for g in sorted(np.unique(fl))]
thF, okF, _ = sigmafit.fit(X, Tc, E, None, w, z0, 1, LAM, th_x2, penalty='full',
                           opts={'maxiter': 20000, 'gtol': 1e-11, 'ftol': 1e-15, 'maxls': 50})
H = hess.hessian(th, X, Tc, E, None, w)
pen = np.zeros(len(th)); pen[1:-1] = 2 * n * LAM
Hp = H + np.diag(pen)
Hfd = hess.fd_hessian(lambda x: sigmafit.nll_grad(x, X, Tc, E, None, w, z0, 1)[1], th)
fd_rel = float(np.abs(H - Hfd).max() / np.abs(H).max())
Hsum = sum(hess.hessian(th, X[i], Tc[i], E[i], None) for i in parts)
sum_rel = float(np.abs(H - Hsum).max() / np.abs(H).max())
def fobj(x):
    v, g = 0.0, np.zeros_like(x)
    for i in parts:
        vk, gk = sigmafit.nll_grad(x, X[i], Tc[i], E[i], None, w[i], z0[i], 1); v += vk; g += gk
    b = x[1:-1]; g = g / n; g[1:-1] += 2 * LAM * b
    return v / n + LAM * (b @ b), g
from scipy.optimize import minimize
rF = minimize(fobj, th_x2, jac=True, method='L-BFGS-B', options={'maxiter': 20000, 'gtol': 1e-11, 'ftol': 1e-15, 'maxls': 50})
print('trucks M2: x2lib vs polished max |dtheta|', float(np.abs(th - th_x2).max()), ' fed vs pooled', float(np.abs(rF.x - th).max()),
      ' Hessian FD rel', fd_rel, ' sum over fleets rel', sum_rel, flush=True)
Cov = np.linalg.inv(Hp)
z10 = norm.ppf(0.10); s = float(np.exp(th[-1]))
rows = []
for j, gname in enumerate(G3):
    c = np.r_[1.0, X[g3 == j].mean(0)]
    mu = float(c @ th[:-1]); g_mu = np.r_[c, 0.0]; se_mu = float(np.sqrt(g_mu @ Cov @ g_mu))
    gb = np.r_[c, z10 * s]; lb = mu + z10 * s; se_lb = float(np.sqrt(gb @ Cov @ gb))
    rows.append(dict(spec3=str(gname), n=int((g3 == j).sum()), repairs_by_150=int(Ec[g3 == j].sum()),
                     repairs_total=int(Efull[g3 == j].sum()), mu=mu, se_mu=se_mu, median=float(np.exp(mu)),
                     median_ci=[float(np.exp(mu - 1.96 * se_mu)), float(np.exp(mu + 1.96 * se_mu))],
                     B10=float(np.exp(lb)), B10_ci=[float(np.exp(lb - 1.96 * se_lb)), float(np.exp(lb + 1.96 * se_lb))],
                     se_log_B10=se_lb))
    print(rows[-1], flush=True)
big = int(np.argmax(np.bincount(g3)))
cb = np.r_[1.0, X[g3 == big].mean(0)]
for j, r_ in enumerate(rows):
    gdiff = np.r_[np.r_[1.0, X[g3 == j].mean(0)] - cb, 0.0]
    r_['diff_mu_vs_largest'] = float(gdiff[:-1] @ th[:-1]); r_['se_diff_mu_vs_largest'] = float(np.sqrt(gdiff @ Cov @ gdiff))
m2 = dict(fit=f'pooled S1 on all {n} evaluation trucks, labels cut at t_dec = 150, lambda 1e-3 (x2lib: mean NLL + lam ||b||^2)',
          n=n, repairs_by_150=int(Ec.sum()), sigma=s, x2lib_vs_polished_max_abs_theta=float(np.abs(th - th_x2).max()),
          fed_vs_pooled_max_abs_theta=float(np.abs(rF.x - th).max()), hessian_fd_rel_err=fd_rel,
          hessian_sum_over_fleets_rel_err=sum_rel, min_eig_penalised=float(np.linalg.eigvalsh(Hp).min()),
          min_eig_unpenalised=float(np.linalg.eigvalsh(H).min()), ridge_per_slope=2 * n * LAM,
          groups=rows, largest_group=str(G3[big]), units='anonymized time steps of the SCANIA data')
out = dict(post_hoc=True, t_dec=C_, lam=LAM, repro=repro, M2=m2, M5=m5, fold_stats=stats, B=Bt,
           boot='hz.boot_counts (seed 20261005) with B = 200, paired, within test fold; fixed predictions',
           runtime_s=round(time.time() - T0, 1))
json.dump(out, open(os.path.join(HERE, 'out', 'trucks_m2_m5.json'), 'w'), indent=1, default=float)
print('done', out['runtime_s'])
