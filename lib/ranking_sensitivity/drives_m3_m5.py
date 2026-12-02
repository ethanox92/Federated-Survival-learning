import json, os, time
import numpy as np
from dcommon import (lib, use1, load, models, per_model_fold_mean, spearman, fold_fit, aic_parts, DD, LAM, CEN, HERE,
                     REC_NPZ, P)
import sigmafit

T0 = time.time()
D = load(); M = models(D); n = len(D)
print('sigmafit gradient check (max rel err)', sigmafit.num_grad_check(), flush=True)
z = np.load(REC_NPZ)
REC = {k: z[k] for k in ['pooled'] + [f'one_{c}' for c in CEN]}
cen_raw = lambda d: (np.asarray(d.dc0.values, dtype=object)[:, None] == np.array(CEN)[None, :]).astype(float)
cen_mean = lambda d: np.full((len(d), len(CEN)), 1.0 / len(CEN))
midx = {m: i for i, m in enumerate(M)}

new = {'record_refit': np.full(n, np.nan), 'centre_mean': np.full(n, np.nan), 'centre_own': np.full(n, np.nan),
       'sigma_model': np.full(n, np.nan), 'sigma_model_risk': np.full(n, np.nan)}
A_REF = float(np.median(D.age0.values)) + 1.0
stats = []
for f in range(5):
    F0 = fold_fit(D, f)
    th0 = lib.fit([(F0['A'], F0['t'], F0['e'], F0['a'], np.ones(len(F0['t'])))], LAM)
    new['record_refit'][F0['te']] = -lib.mu_of(th0, F0['B'])
    nll0 = lib.nll_grad(th0, F0['A'], F0['t'], F0['e'], F0['a'])[0]
    ll0, aic0 = aic_parts(nll0, F0['e'], F0['t'], len(th0))
    F1 = fold_fit(D, f, extra=cen_raw, extra_te=cen_mean)
    th1 = lib.fit([(F1['A'], F1['t'], F1['e'], F1['a'], np.ones(len(F1['t'])))], LAM)
    new['centre_mean'][F1['te']] = -lib.mu_of(th1, F1['B'])
    F1o = fold_fit(D, f, extra=cen_raw)
    assert np.allclose(F1o['A'], F1['A'])
    new['centre_own'][F1o['te']] = -lib.mu_of(th1, F1o['B'])
    nll1 = lib.nll_grad(th1, F1['A'], F1['t'], F1['e'], F1['a'])[0]
    ll1, aic1 = aic_parts(nll1, F1['e'], F1['t'], len(th1))
    k_cen = int(F1['keep'][-len(CEN):].sum())
    gtr = np.array([midx[m] for m in D.model0.values[F0['tr']]])
    thS0 = np.r_[th0[:-1], np.full(len(M), th0[-1])]
    thS, okS, msgS = sigmafit.fit(F0['A'], F0['t'], F0['e'], F0['a'], np.ones(len(F0['t'])), gtr, len(M), LAM, thS0)
    k = F0['A'].shape[1]
    new['sigma_model'][F0['te']] = -(thS[0] + F0['B'] @ thS[1:k + 1])
    gte = np.array([midx[m] for m in D.model0.values[F0['te']]])
    mu_te = thS[0] + F0['B'] @ thS[1:k + 1]; s_te = np.exp(thS[k + 1:][gte])
    from scipy.special import log_ndtr as _lN
    la = _lN(-(np.log(A_REF) - mu_te) / s_te); lb = _lN(-(np.log(A_REF + 182.0) - mu_te) / s_te)
    new['sigma_model_risk'][F0['te']] = -np.expm1(lb - la)
    nllS = sigmafit.nll_grad(thS, F0['A'], F0['t'], F0['e'], F0['a'], np.ones(len(F0['t'])), gtr, len(M))[0]
    llS, aicS = aic_parts(nllS, F0['e'], F0['t'], len(thS))
    stats.append(dict(fold=f, k_record=len(th0), k_centre=len(th1), centre_cols_kept=k_cen, k_sigma=len(thS),
                      AIC_record=aic0, AIC_centre=aic1, AIC_sigma=aicS, loglik_record=ll0, loglik_centre=ll1,
                      loglik_sigma=llS, sigma_record=float(np.exp(th0[-1])), sigma_by_model=dict(zip(M, np.exp(thS[k + 1:]).tolist())),
                      sigma_fit_ok=okS, sigma_fit_msg=msgS,
                      centre_coefs_std=th1[-1 - len(CEN):-1].tolist()))
    print(f'fold {f}: dAIC centre {aic1 - aic0:+.1f}  dAIC sigma {aicS - aic0:+.1f}  ok {okS}', flush=True)

rep = float(np.nanmax(np.abs(new['record_refit'] - REC['pooled'])))
print('record refit vs stored record max abs', rep, flush=True)
assert rep < 1e-9
arms = dict(REC); arms.update({k: v for k, v in new.items() if k != 'record_refit'})
pt = use1.score(D, arms)
W = lib.strat_boot(D.dc0.values, 200, P['boot']['use1_seed'])
bs = use1.score(D, arms, W)
one_pt = float(np.mean([pt[f'one_{c}'][0] for c in CEN])); one_bs = np.mean([bs[f'one_{c}'] for c in CEN], 0)
res = {}
eff_rec = -per_model_fold_mean(D, REC['pooled'])
from scipy.stats import rankdata
for k in ['pooled', 'centre_mean', 'centre_own', 'sigma_model', 'sigma_model_risk']:
    eff = -per_model_fold_mean(D, arms[k]) if k != 'sigma_model_risk' else -np.array([np.mean([arms[k][(D.model0.values == m) & (D.fold.values == f)].mean() for f in range(5)]) for m in M])
    rk_rec = rankdata(-eff_rec); rk = rankdata(-eff)
    res[k] = dict(C=float(pt[k][0]), H1=float(pt[k][0] - one_pt), H1_range=lib.ci(bs[k] - one_bs),
                  C_minus_record=float(pt[k][0] - pt['pooled'][0]), C_minus_record_range=lib.ci(bs[k] - bs['pooled']),
                  model_mu=dict(zip(M, eff.tolist())), spearman_vs_record=spearman(eff, eff_rec),
                  max_rank_change=float(np.abs(rk - rk_rec).max()),
                  max_rank_change_model=M[int(np.argmax(np.abs(rk - rk_rec)))],
                  ranks=dict(zip(M, rk.tolist())))
res['record_ranks'] = dict(zip(M, rankdata(-eff_rec).tolist()))
sumAIC = {x: float(sum(s[f'AIC_{x}'] for s in stats)) for x in ['record', 'centre', 'sigma']}
out = dict(post_hoc=True, A_REF_days=A_REF, decision_day=DD, lam=LAM, B=200, boot='fixed predictions, lib.strat_boot seed 11, B = 200',
           record_refit_max_abs_diff=rep, C_avg_single_record=one_pt, results=res, train_AIC_sum=sumAIC,
           dAIC_centre=sumAIC['centre'] - sumAIC['record'], dAIC_sigma=sumAIC['sigma'] - sumAIC['record'],
           dAIC_per_fold_centre=[s['AIC_centre'] - s['AIC_record'] for s in stats],
           dAIC_per_fold_sigma=[s['AIC_sigma'] - s['AIC_record'] for s in stats],
           fold_stats=stats, runtime_s=round(time.time() - T0, 1))
json.dump(out, open(os.path.join(HERE, 'out', 'drives_m3_m5.json'), 'w'), indent=1)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ('model_mu', 'ranks')} for k, v in res.items() if k != 'record_ranks'}, indent=1))
print(json.dumps({k: out[k] for k in ['train_AIC_sum', 'dAIC_centre', 'dAIC_sigma', 'dAIC_per_fold_centre', 'dAIC_per_fold_sigma', 'runtime_s']}, indent=1))
