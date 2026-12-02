import argparse, json, os, sys, time
import numpy as np, pandas as pd

from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import fleetpaths

V = HERE.parent / "ranking_sensitivity/vendor/drives"
sys.path.insert(0, str(V))
import lib, use1, weibull

ap = argparse.ArgumentParser(); ap.add_argument('--dist', required=True, choices=['lognormal', 'weibull'])
ap.add_argument('--B', type=int, default=None)
ap.add_argument('--compare-bootstrap', type=Path, help='optionally compare the log-normal fit with an existing drive bootstrap JSON')
A = ap.parse_args()
T0 = time.time()
P = json.load(open(os.path.join(V, 'settings.json')))
U1 = P['use1']; DD = U1['primary_day']; LAM = U1['lam']
B = A.B or P['boot']['use1_B']
if A.dist == 'weibull':
    lib.nll_grad = weibull.nll_grad
    print('weibull gradient check (max rel err):', weibull.check_grad(), flush=True)
NLL = lib.nll_grad

D = pd.read_parquet(fleetpaths.require('backblaze_cache') / 'drives_eval.parquet')
D = D[D.age0.notna()].reset_index(drop=True)
CEN = use1.CENTRES

R, LOG = use1.crossfit(D, DD, LAM, arms=('pooled', 'fed', 'one'), seed=U1['sm_seed'])
print('fits done', round(time.time() - T0), flush=True)

hold = pd.Categorical(D.dc0.values, categories=CEN).codes
fit_stats = []
for f in range(5):
    tr = np.where(D.fold.values != f)[0]; te = np.where(D.fold.values == f)[0]
    Dtr, Dte = D.iloc[tr], D.iloc[te]; w = np.ones(len(tr))
    cats = use1.catalogue(Dtr, w, None)
    Xa, Xb, _ = lib.prep_fed(use1.design(Dtr, cats), use1.design(Dte, cats), None, w)
    t, e = use1.labels(Dtr, DD)
    th = R['_theta_pooled'][f]
    nll = NLL(th, Xa, t, e, Dtr.age0.values, w)[0] + float((e * np.log(t)).sum())
    tv, ev = use1.labels(Dte, DD)
    nllv = NLL(th, Xb, tv, ev, Dte.age0.values, np.ones(len(te)))[0] + float((ev * np.log(tv)).sum())
    k = len(th)
    fit_stats.append(dict(fold=f, n=len(tr), events=float(e.sum()), k=k, train_loglik=-nll, train_AIC=2 * nll + 2 * k,
                          heldout_loglik=-nllv, sigma=float(np.exp(th[-1])),
                          max_abs_theta_fed_minus_pooled=float(np.abs(R['_theta_fed'][f] - th).max())))

pt = use1.score(D, R)
W = lib.strat_boot(D.dc0.values, B, P['boot']['use1_seed'])
bs = {k: [] for k in R if not k.startswith('_')}
for c0 in range(0, B, 250):
    s = use1.score(D, R, W[c0:c0 + 250])
    for k in bs:
        bs[k].append(s[k])
bs = {k: np.concatenate(v) for k, v in bs.items()}
print('boot done', round(time.time() - T0), flush=True)

one_pt = float(np.mean([pt[f'one_{c}'][0] for c in CEN])); one_bs = np.mean([bs[f'one_{c}'] for c in CEN], axis=0)
con = bs['pooled'] - one_bs
out = dict(
    dist=A.dist, post_hoc=True, decision_day=DD, lam=LAM, B=B, boot_seed=P['boot']['use1_seed'],
    C_pooled=float(pt['pooled'][0]), C_fed=float(pt['fed'][0]), C_avg_single=one_pt,
    C_single={c: float(pt[f'one_{c}'][0]) for c in CEN},
    H1=dict(est=float(pt['pooled'][0]) - one_pt, ci95=lib.ci(con)),
    fed_minus_pooled=dict(C_diff=float(pt['fed'][0] - pt['pooled'][0]),
                          max_abs_theta_diff=float(max(s['max_abs_theta_fed_minus_pooled'] for s in fit_stats))),
    fit_stats=fit_stats,
    train_loglik_sum=float(sum(s['train_loglik'] for s in fit_stats)),
    train_AIC_sum=float(sum(s['train_AIC'] for s in fit_stats)),
    heldout_loglik_sum=float(sum(s['heldout_loglik'] for s in fit_stats)),
    fit_log=[{k: v for k, v in L.items()} for L in LOG],
    runtime_s=round(time.time() - T0, 1))

if A.dist == 'lognormal' and A.compare_bootstrap:
    rec = json.load(open(A.compare_bootstrap))['use1_dd90_harrell']
    rc = {k: np.array(rec[k]['boot']) for k in ['pooled', 'fed'] + [f'one_{c}' for c in CEN]}
    rone = np.mean([rc[f'one_{c}'] for c in CEN], axis=0)
    out['repro'] = dict(
        record_C_pooled=rec['pooled']['point'],
        record_H1=rec['pooled']['point'] - float(np.mean([rec[f'one_{c}']['point'] for c in CEN])),
        record_ci95=lib.ci(rc['pooled'] - rone),
        max_abs_point_diff=float(max(abs(rec[k]['point'] - float(pt[k][0])) for k in rc)),
        max_abs_boot_diff=float(max(np.abs(rc[k] - bs[k]).max() for k in rc)))
json.dump(out, open(os.path.join(fleetpaths.out_dir('model_form'), f'drives_{A.dist}.json'), 'w'), indent=1, default=float)
print(json.dumps({k: out[k] for k in ['C_pooled', 'C_fed', 'C_avg_single', 'H1', 'fed_minus_pooled', 'train_AIC_sum',
                                      'heldout_loglik_sum', 'runtime_s'] + (['repro'] if 'repro' in out else [])}, indent=1))
