import os, sys
import numpy as np, pandas as pd
from scipy import optimize, stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from shared.data import load

SPECS = [f'Spec_{i}' for i in range(8)]
MIN_CAT = 200
OUT = os.path.join(HERE, 'out')
os.makedirs(OUT, exist_ok=True)


def get_dev():
    tte, specs, ro = load('dev')
    d = tte.merge(specs, on='vehicle_id').sort_values('vehicle_id').reset_index(drop=True)
    d = d.rename(columns={'length_of_study_time_step': 'T', 'in_study_repair': 'E'})
    return d, ro


MIN_ATRISK = 50


def ranked_levels(d, h=300):
    out = {}
    for f in SPECS:
        vc = d[f].value_counts()
        ar = d.loc[d['T'] >= h, f].value_counts().reindex(vc.index).fillna(0)
        keep = sorted(vc[(vc >= MIN_CAT) & (ar >= MIN_ATRISK)].index.tolist())
        if len(keep) >= 2:
            out[f] = keep
    return out


def spec_design(d, levels_all):
    cols = []
    for f in SPECS:
        lv = levels_all[f]
        for k in lv[1:]:
            cols.append((d[f] == k).astype(float).rename(f'{f}={k}'))
        other = (~d[f].isin(lv)).astype(float)
        cols.append(other.rename(f'{f}=other'))
    return pd.concat(cols, axis=1)


def model_levels(d, min_n=50):
    lv = {}
    for f in SPECS:
        vc = d[f].value_counts()
        lv[f] = vc[vc >= min_n].index.tolist()
    return lv


def censor_at(d, c):
    t = np.minimum(d['T'].values, c)
    e = ((d['E'].values == 1) & (d['T'].values <= c)).astype(float)
    return t, e


def aft_nll_grad(theta, X, logt, e, w=None):
    n, p = X.shape
    if w is None:
        w = np.ones(n)
    b0, b, ls = theta[0], theta[1:p + 1], theta[p + 1]
    s = np.exp(ls)
    mu = b0 + X @ b
    z = (logt - mu) / s
    logS = stats.norm.logsf(z)
    nll = np.sum(w * np.where(e == 1, 0.5 * z ** 2 + ls, -logS))
    haz = np.exp(np.clip(stats.norm.logpdf(z) - logS, -700, 700))
    dz = np.where(e == 1, z, haz)
    dmu = -dz / s * w
    g0 = dmu.sum()
    gb = X.T @ dmu
    gls = np.sum(w * (np.where(e == 1, 1.0, 0.0) - dz * z))
    return nll, np.concatenate([[g0], gb, [gls]])


def ridge_pen(theta, p, lam):
    b = theta[1:p + 1]
    g = np.zeros_like(theta); g[1:p + 1] = lam * b
    return 0.5 * lam * b @ b, g


def fit_aft(X, t, e, lam=1.0, w=None, theta0=None, tol=1e-10, oracle=None, gtol=1e-8):
    X = np.asarray(X, float); p = X.shape[1]
    logt = np.log(t)
    if theta0 is None:
        ev = e == 1
        m0 = logt.mean() + (1.0 if ev.sum() < 5 else 0.0)
        theta0 = np.concatenate([[m0], np.zeros(p), [np.log(max(logt.std(), 0.1))]])
    def f(th):
        nll, g = oracle(th) if oracle is not None else aft_nll_grad(th, X, logt, e, w)
        pn, pg = ridge_pen(th, p, lam)
        return nll + pn, g + pg
    r = optimize.minimize(f, theta0, jac=True, method='L-BFGS-B',
                          options=dict(maxiter=20000, ftol=tol, gtol=gtol, maxcor=20 if gtol < 1e-8 else 10))
    return r.x, r


def aft_cdf(theta, X, h):
    p = X.shape[1]
    mu = theta[0] + X @ theta[1:p + 1]
    return stats.norm.cdf((np.log(h) - mu) / np.exp(theta[p + 1]))


def aft_cond_risk(theta, X, h, t_obs, e_obs):
    p = X.shape[1]
    mu = theta[0] + X @ theta[1:p + 1]; s = np.exp(theta[p + 1])
    Fh = stats.norm.cdf((np.log(h) - mu) / s)
    St = stats.norm.sf((np.log(t_obs) - mu) / s)
    r = np.clip((Fh - (1 - St)) / np.maximum(St, 1e-300), 0, 1)
    r = np.where(t_obs >= h, 0.0, r)
    return np.where(e_obs == 1, (t_obs <= h).astype(float), r)


def km_risk(t, e, h):
    order = np.argsort(t, kind='mergesort')
    t, e = t[order], e[order]
    ut, idx = np.unique(t, return_index=True)
    n = len(t)
    d = np.add.reduceat(e, idx)
    atrisk = n - idx
    m = ut <= h
    S = np.prod(1 - d[m] / atrisk[m])
    return 1 - S


def truth_table(d, levels, h, T=None, E=None):
    T = d['T'].values if T is None else T
    E = d['E'].values.astype(float) if E is None else E
    out = {}
    for f, cats in levels.items():
        col = d[f].values
        out[f] = np.array([km_risk(T[col == k], E[col == k], h) for k in cats])
    return out


def cat_pred(d, levels, risk):
    out = {}
    for f, cats in levels.items():
        col = d[f].values
        out[f] = np.array([risk[col == k].mean() for k in cats])
    return out


def measures(pred, truth):
    sp, reg, regrel, conc, wconc_n, wconc_d, l1 = [], [], [], 0, 0.0, 0.0, []
    npair = 0
    for f in truth:
        p, t = pred[f], truth[f]
        if len(t) >= 3:
            sp.append(stats.spearmanr(p, t)[0])
        elif len(t) == 2:
            sp.append(np.sign(p[1] - p[0]) * np.sign(t[1] - t[0]))
        pick = np.argmin(p)
        reg.append(t[pick] - t.min())
        for i in range(len(t)):
            for j in range(i + 1, len(t)):
                ok = 1.0 if (p[i] - p[j]) * (t[i] - t[j]) > 0 else (0.5 if p[i] == p[j] else 0.0)
                conc += ok; npair += 1
                wconc_n += ok * abs(t[i] - t[j]); wconc_d += abs(t[i] - t[j])
        l1.append(np.mean(np.abs(p - t)))
    return dict(spearman_mean=float(np.nanmean(sp)), regret_mean=float(np.mean(reg)),
                regret_sum=float(np.sum(reg)), pair_conc=conc / npair, wpair_conc=wconc_n / wconc_d,
                cat_mae=float(np.mean(l1)))


def harrell_c(risk, T, E):
    from lifelines.utils import concordance_index
    return concordance_index(T, -risk, E)


def boot_idx(n, rng, size=None):
    return rng.integers(0, n, n if size is None else size)


def readout_features(d, ro, c):
    lim = pd.Series(np.minimum(d['T'].values, c), index=d['vehicle_id'].values)
    r = ro[ro.time_step <= ro.vehicle_id.map(lim)]
    last = r.sort_values(['vehicle_id', 'time_step']).groupby('vehicle_id').tail(1).set_index('vehicle_id')
    last = last.reindex(d['vehicle_id'].values)
    cols = [x for x in ro.columns if x not in ('vehicle_id', 'time_step')]
    ts = last['time_step'].clip(lower=1.0).values[:, None]
    F = np.log1p(np.clip(last[cols].values, 0, None) / ts)
    return pd.DataFrame(F, columns=cols)


def impute_scale(F, stats_=None):
    F = np.asarray(F, float)
    miss = np.isnan(F).any(axis=1).astype(float)
    if stats_ is None:
        cnt = (~np.isnan(F)).sum(0); s1 = np.nansum(F, 0)
        mean = s1 / np.maximum(cnt, 1)
        G = np.where(np.isnan(F), mean, F)
        sd = G.std(0); sd[sd < 1e-9] = 1.0
        stats_ = (mean, sd)
    mean, sd = stats_
    G = (np.where(np.isnan(F), mean, F) - mean) / sd
    return np.column_stack([G, miss]), stats_
