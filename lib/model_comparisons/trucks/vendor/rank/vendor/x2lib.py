import os, sys
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtr
from sklearn.model_selection import KFold

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from shared.data import load

SPECS = [f'Spec_{i}' for i in range(8)]
LOG2PI = np.log(2 * np.pi)


def get_data():
    tte, specs, ro = load('dev')
    d = tte.merge(specs, on='vehicle_id').sort_values('vehicle_id').reset_index(drop=True)
    d = d.rename(columns={'length_of_study_time_step': 'T', 'in_study_repair': 'E'})
    kf = KFold(5, shuffle=True, random_state=7)
    d['fold'] = -1
    for k, (_, te) in enumerate(kf.split(d.vehicle_id.values)):
        d.loc[te, 'fold'] = k
    return d, ro


def censor(d, c):
    Tc = np.minimum(d['T'].values, c).astype(float)
    Ec = ((d['E'].values == 1) & (d['T'].values <= c)).astype(int)
    return Tc, Ec


def readout_feats(ro, ids, c, mode='full'):
    cut = min(c, 70.0) if mode == 'lm70' else c
    r = ro[ro.time_step <= cut].sort_values(['vehicle_id', 'time_step']).groupby('vehicle_id').tail(1)
    r = r.set_index('vehicle_id').reindex(ids)
    cols = [x for x in r.columns if x != 'time_step']
    X = np.log1p(np.clip(r[cols].values.astype(float), 0, None))
    t_last = r['time_step'].values.astype(float)
    rate = X - np.log1p(np.nan_to_num(t_last, nan=0.0))[:, None]
    miss = np.isnan(X).any(1).astype(float)[:, None]
    if mode == 'rate':
        F = np.hstack([rate, miss])
    else:
        F = np.hstack([X, rate, t_last[:, None], miss])
    return np.nan_to_num(F, nan=0.0)


def onehot(d, cats=None, min_n=5):
    if cats is None:
        cats = {}
        for s in SPECS:
            vc = d[s].value_counts()
            cats[s] = sorted(vc[vc >= min_n].index.tolist())
    blocks = []
    for s in SPECS:
        v = d[s].values
        M = np.stack([(v == k) for k in cats[s]], 1).astype(float)
        blocks.append(M)
    return np.hstack(blocks), cats


class Std:
    def fit(self, X):
        self.m = X.mean(0); self.s = X.std(0); self.s[self.s < 1e-9] = 1.0; return self
    def __call__(self, X):
        return (X - self.m) / self.s


def fit_lognormal(X, T, E, lam=1e-2, alpha=0.0, target=None, w=None):
    n, p = X.shape
    y = np.log(T)
    w = np.ones(n) if w is None else w
    def f(th):
        b0, b, ls = th[0], th[1:p + 1], th[p + 1]
        s = np.exp(ls)
        mu = b0 + X @ b
        z = (y - mu) / s
        ll_e = -ls - 0.5 * z ** 2 - 0.5 * LOG2PI
        ll_c = log_ndtr(-z)
        ll = np.where(E == 1, ll_e, ll_c)
        h = np.exp(-0.5 * z ** 2 - 0.5 * LOG2PI - ll_c)
        dz = np.where(E == 1, -z, -h)
        dmu = -dz / s
        dls = np.where(E == 1, -1.0, 0.0) + dz * (-z)
        L = -ll.mean() + lam * (b @ b)
        g_mu = -dmu / n
        g_ls = -dls.mean()
        if alpha > 0:
            r = mu - target
            L += alpha * np.mean(w * r ** 2)
            g_mu = g_mu + alpha * 2 * w * r / n
        g = np.concatenate([[g_mu.sum()], X.T @ g_mu + 2 * lam * b, [g_ls]])
        return L, g
    th0 = np.zeros(p + 2); th0[0] = y.mean() + 1.0; th0[-1] = np.log(max(y.std(), 0.3))
    res = minimize(f, th0, jac=True, method='L-BFGS-B', options={'maxiter': 3000})
    return dict(b0=res.x[0], b=res.x[1:p + 1], sigma=float(np.exp(res.x[-1])), ok=res.success)


def ln_mu(m, X):
    return m['b0'] + X @ m['b']


def fit_cox(X, T, E, lam=1e-2):
    n, p = X.shape
    o = np.argsort(-T, kind='mergesort'); X = X[o]; T = T[o]; E = E[o]
    _, inv = np.unique(-T, return_inverse=True)
    last = np.zeros(inv.max() + 1, int)
    last[inv] = np.arange(n)
    idx = last[inv]
    ne = max(E.sum(), 1)
    def f(b):
        eta = X @ b
        mx = eta.max()
        ex = np.exp(eta - mx)
        S0 = np.cumsum(ex)[idx]
        S1 = np.cumsum(ex[:, None] * X, 0)[idx]
        ll = (E * (eta - mx - np.log(S0))).sum()
        g = (E[:, None] * (X - S1 / S0[:, None])).sum(0)
        return -ll / ne + lam * b @ b, -g / ne + 2 * lam * b
    res = minimize(f, np.zeros(p), jac=True, method='L-BFGS-B', options={'maxiter': 3000})
    return dict(b=res.x, ok=res.success)


def harrell_c(T, E, risk):
    T = np.asarray(T, float); E = np.asarray(E, int); r = np.asarray(risk, float)
    ev = np.where(E == 1)[0]
    if len(ev) == 0:
        return np.nan
    Ti = T[ev][:, None]; ri = r[ev][:, None]
    comp = T[None, :] > Ti
    conc = ((ri > r[None, :]) & comp).sum() + 0.5 * ((ri == r[None, :]) & comp).sum()
    return conc / comp.sum()


def km_at(T, E, t):
    o = np.argsort(T); T = T[o]; E = E[o]
    n = len(T)
    at_risk = n - np.arange(n)
    m = T <= t
    S = np.prod(1 - E[m] / at_risk[m])
    return 1 - S
