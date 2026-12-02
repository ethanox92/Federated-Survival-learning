import os, sys
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtr
from sklearn.model_selection import KFold

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from shared.data import load

SINGLE = ['171_0', '666_0', '427_0', '837_0', '309_0', '835_0', '370_0', '100_0']
FAMS = ['167', '272', '291', '158', '459', '397']
HORIZON = 300.0
LM = 70.0
SEED_FOLD = 7


def load_dev():
    tte, specs, ro = load('dev')
    tte = tte.sort_values('vehicle_id').reset_index(drop=True)
    specs = specs.set_index('vehicle_id').loc[tte.vehicle_id].reset_index()
    return tte, specs, ro


def folds(vids):
    v = np.sort(np.unique(vids))
    f = pd.Series(-1, index=v)
    for k, (_, te) in enumerate(KFold(5, shuffle=True, random_state=SEED_FOLD).split(v)):
        f.iloc[te] = k
    return f.loc[vids].values


def spec_design(specs, min_count=30):
    cols = []
    for s in [f'Spec_{i}' for i in range(8)]:
        vc = specs[s].value_counts()
        keep = vc[vc >= min_count].index
        x = specs[s].where(specs[s].isin(keep), 'rare')
        d = pd.get_dummies(x, prefix=s, dtype=float)
        d = d.drop(columns=[d.sum().idxmax()])
        cols.append(d)
    return pd.concat(cols, axis=1)


def readout_features(ro, vids, c, window=30.0):
    r = ro[ro.time_step <= c].sort_values(['vehicle_id', 'time_step'])
    vcols = [x for x in ro.columns if x not in ('vehicle_id', 'time_step')]
    g = r.groupby('vehicle_id')
    last = g[vcols].last()
    tl = g.time_step.max()
    n = g.size()
    r2 = r.merge(tl.rename('tl'), left_on='vehicle_id', right_index=True)
    early = r2[r2.time_step <= r2.tl - window].groupby('vehicle_id')
    e_last = early[vcols].last(); e_t = early.time_step.max()
    F = pd.DataFrame(index=pd.Index(vids, name='vehicle_id'))
    F['ro_n'] = n.reindex(vids).fillna(0).values
    F['ro_tlast'] = tl.reindex(vids).values
    F['ro_missing'] = F.ro_tlast.isna().astype(float)
    tlv = np.maximum(F.ro_tlast.values, 1.0)
    full = {}
    for col in SINGLE:
        L = last[col].reindex(vids).values
        full[f'rate_{col}'] = np.log1p(np.maximum(L, 0) / tlv)
        E = e_last[col].reindex(vids).values; te = e_t.reindex(vids).values
        full[f'slope_{col}'] = np.log1p(np.maximum(L - E, 0) / np.maximum(tlv - te, 1.0))
    shares = {}
    for fam in FAMS:
        bc = sorted([x for x in vcols if x.split('_')[0] == fam], key=lambda s: int(s.split('_')[1]))
        M = last[bc].reindex(vids).values.astype(float)
        tot = np.nansum(M, axis=1)
        sh = M / np.where(tot > 0, tot, np.nan)[:, None]
        idx = np.arange(len(bc)) / (len(bc) - 1)
        full[f'tot_{fam}'] = np.log1p(np.maximum(tot, 0) / tlv)
        ok = tot > 0
        top = idx >= 0.75
        full[f'meanbin_{fam}'] = np.where(ok, np.nansum(sh * idx, axis=1), np.nan)
        full[f'top_{fam}'] = np.where(ok, np.nansum(sh[:, top], axis=1), np.nan)
        for j, b in enumerate(bc):
            shares[f'share_{b}'] = sh[:, j]
    for k, v in full.items():
        F[k] = v
    S = pd.DataFrame(shares, index=F.index)
    return F, S


def feature_sets(specs, ro, vids, c):
    Xs = spec_design(specs); Xs.index = pd.Index(vids, name='vehicle_id')
    F, S = readout_features(ro, vids, c)
    base = ['ro_n', 'ro_tlast', 'ro_missing']
    compact = base + [f'rate_{x}' for x in SINGLE] + [f'{p}_{f}' for f in FAMS for p in ('tot', 'meanbin', 'top')]
    slopes = [f'slope_{x}' for x in SINGLE]
    sets = {
        'specs': Xs,
        'specs+compact': pd.concat([Xs, F[compact]], axis=1),
        'specs+compact+slope': pd.concat([Xs, F[compact + slopes]], axis=1),
        'specs+full': pd.concat([Xs, F[compact + slopes], S], axis=1),
        'ro_compact_only': F[compact],
    }
    noT = [x for x in compact if x not in base]
    sets['specs+compact_noT'] = pd.concat([Xs, F[noT]], axis=1)
    sets['specs+compact+slope_noT'] = pd.concat([Xs, F[noT + slopes]], axis=1)
    sets['ro_compact_noT'] = F[noT]
    Fl, _ = readout_features(ro, vids, min(c, LM))
    sets['specs+lm70'] = pd.concat([Xs, Fl[noT + slopes]], axis=1)
    sets['ro_lm70'] = Fl[noT + slopes]
    return sets


def prep(Xtr, Xte):
    med = Xtr.median()
    a, b = Xtr.fillna(med), Xte.fillna(med)
    keep = a.std().fillna(0) > 1e-12
    a, b = a.loc[:, keep], b.loc[:, keep]
    mu, sd = a.mean(), a.std()
    return ((a - mu) / sd).values, ((b - mu) / sd).values


def aft_nll_grad(theta, X, t, e, dist):
    b0, beta, ls = theta[0], theta[1:-1], theta[-1]
    s = np.exp(ls)
    mu = b0 + X @ beta
    z = (np.log(t) - mu) / s
    if dist == 'lognormal':
        logS = log_ndtr(-z)
        nll = np.sum(e * (0.5 * z * z + ls)) - np.sum((1 - e) * logS)
        haz = np.exp(-0.5 * z * z - 0.5 * np.log(2 * np.pi) - logS)
        gz = np.where(e == 1, z, haz)
    else:
        ew = np.exp(np.clip(z, -50, 50))
        nll = np.sum(e * (-(z - ew) + ls)) + np.sum((1 - e) * ew)
        gz = np.where(e == 1, -1 + ew, ew)
    gmu = -gz / s
    g = np.empty_like(theta)
    g[0] = gmu.sum(); g[1:-1] = X.T @ gmu
    g[-1] = np.sum(e) + np.sum(gz * -z)
    return nll, g


def _obj(theta, parts, lam, n, dist):
    tot, gt = 0.0, np.zeros_like(theta)
    for X, t, e in parts:
        f, g = aft_nll_grad(theta, X, t, e, dist)
        tot += f; gt += g
    beta = theta[1:-1]
    tot = tot / n + 0.5 * lam * beta @ beta
    gt = gt / n; gt[1:-1] += lam * beta
    return tot, gt


def fit_aft(X, t, e, lam=1e-2, dist='lognormal', parts=None, theta0=None, maxiter=500):
    if parts is None:
        parts = [(X, t, e)]
    n = sum(len(p[1]) for p in parts)
    p = parts[0][0].shape[1]
    if theta0 is None:
        lt = np.concatenate([q[1] for q in parts])
        theta0 = np.r_[np.log(lt).mean() + 1.0, np.zeros(p), 0.0]
    r = minimize(_obj, theta0, args=(parts, lam, n, dist), jac=True, method='L-BFGS-B',
                 options={'maxiter': maxiter, 'gtol': 1e-9, 'ftol': 1e-13})
    return r.x


def fedavg_aft(parts, lam=1e-2, dist='lognormal', rounds=50, local_iter=5, theta0=None):
    n = sum(len(q[1]) for q in parts)
    p = parts[0][0].shape[1]
    if theta0 is None:
        lt = np.concatenate([q[1] for q in parts])
        theta0 = np.r_[np.log(lt).mean() + 1.0, np.zeros(p), 0.0]
    th = theta0.copy(); hist = []
    for _ in range(rounds):
        new = np.zeros_like(th)
        for q in parts:
            r = minimize(_obj, th, args=([q], lam, len(q[1]), dist), jac=True, method='L-BFGS-B',
                         options={'maxiter': local_iter})
            new += r.x * len(q[1]) / n
        th = new; hist.append(th.copy())
    return th, hist


def aft_predict(theta, X, dist, horizon=HORIZON):
    mu = theta[0] + X @ theta[1:-1]; s = np.exp(theta[-1])
    z = (np.log(horizon) - mu) / s
    if dist == 'lognormal':
        p = ndtr(z); med = mu
    else:
        p = 1 - np.exp(-np.exp(z)); med = mu + s * np.log(np.log(2))
    return dict(lp=mu, median_loglife=med, p_by_h=p)


def censor_at(T, E, c):
    return np.minimum(T, c), ((E == 1) & (T <= c)).astype(float)


def harrell_c(T, E, risk):
    from lifelines.utils import concordance_index
    return concordance_index(T, -risk, E)


def km_censor(T, E):
    from lifelines import KaplanMeierFitter
    k = KaplanMeierFitter().fit(T, 1 - E)
    tt = k.survival_function_.index.values; ss = k.survival_function_.iloc[:, 0].values
    def G(x):
        i = np.searchsorted(tt, x, side='left') - 1
        return np.where(i >= 0, ss[np.maximum(i, 0)], 1.0)
    return G


def brier_ipcw(T, E, p, h, G):
    ev = (T <= h) & (E == 1); surv = T > h
    w = np.zeros(len(T)); w[ev] = 1 / np.maximum(G(T[ev]), 1e-6); w[surv] = 1 / np.maximum(G(np.full(surv.sum(), h)), 1e-6)
    y = ev.astype(float)
    return np.sum(w * (y - p) ** 2) / len(T)


def km_risk(T, E, h):
    from lifelines import KaplanMeierFitter
    return 1 - KaplanMeierFitter().fit(T, E).predict(h)


def leak_probe(T, E, c, risk):
    from scipy.stats import spearmanr
    m = (E == 0) & (T < c)
    return spearmanr(risk[m], T[m])[0] if m.sum() > 10 else np.nan


def boot_ci(fn, n, B=300, seed=11):
    rng = np.random.default_rng(seed)
    vals = [fn(rng.integers(0, n, n)) for _ in range(B)]
    return np.percentile(vals, [2.5, 97.5])
