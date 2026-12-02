import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit

FLOOR = 0.05


def km_censor_minus(Ttr, Etr, fleet_tr, t):
    ut = np.unique(Ttr)
    c = np.zeros(len(ut)); y = np.zeros(len(ut))
    for j in np.unique(fleet_tr):
        m = fleet_tr == j
        i = np.searchsorted(ut, Ttr[m])
        c += np.bincount(i, (Etr[m] == 0).astype(float), len(ut))
        cnt = np.bincount(i, np.ones(m.sum()), len(ut))
        y += np.cumsum(cnt[::-1])[::-1]
    surv_after = np.cumprod(1 - c / np.where(y > 0, y, 1))
    i = np.searchsorted(ut, np.asarray(t, float), side='left') - 1
    return np.where(i >= 0, surv_after[np.maximum(i, 0)], 1.0)


def km_censor_minus_pooled(Ttr, Etr, t):
    return km_censor_minus(Ttr, Etr, np.zeros(len(Ttr), int), t)


def ipcw_label_weight(Ttr, Etr, H, fleet_tr):
    y = ((Etr == 1) & (Ttr <= H)).astype(float)
    known = (y == 1) | (Ttr >= H)
    G = km_censor_minus(Ttr, Etr, fleet_tr, np.minimum(Ttr, H))
    w = np.where(known, 1.0 / np.maximum(G, FLOOR), 0.0)
    return y, w, dict(n=int(len(y)), events_by_H=int(y.sum()), censored_before_H=int((~known).sum()),
                      G_at_H_minus=float(km_censor_minus(Ttr, Etr, fleet_tr, [H])[0]),
                      floored=int(((G < FLOOR) & known).sum()), w_max=float(w.max()), w_sum=float(w.sum()))


def _part(theta, X, y, w):
    eta = theta[0] + X @ theta[1:]
    loss = -np.sum(w * (y * log_expit(eta) + (1 - y) * log_expit(-eta)))
    r = w * (expit(eta) - y)
    return loss, np.r_[r.sum(), X.T @ r]


def _obj(theta, parts, lam, n, form):
    tot, g = 0.0, np.zeros_like(theta)
    for X, y, w in parts:
        f, gk = _part(theta, X, y, w); tot += f; g += gk
    b = theta[1:]; k = 0.5 if form == 'x1' else 1.0
    tot = tot / n + k * lam * (b @ b); g = g / n; g[1:] += 2 * k * lam * b
    return tot, g


def fit_logistic(X, y, w, lam, form, fleet=None, theta0=None):
    parts = [(X, y, w)] if fleet is None else [(X[fleet == j], y[fleet == j], w[fleet == j]) for j in np.unique(fleet)]
    n = len(y)
    if theta0 is None:
        pbar = np.clip(np.sum(w * y) / max(np.sum(w), 1e-12), 1e-6, 1 - 1e-6)
        theta0 = np.r_[np.log(pbar / (1 - pbar)), np.zeros(X.shape[1])]
    r = minimize(_obj, theta0, args=(parts, lam, n, form), jac=True, method='L-BFGS-B',
                 options={'maxiter': 2000, 'gtol': 1e-9, 'ftol': 1e-13})
    return r.x


def wlogloss(theta, X, y, w):
    return _part(theta, X, y, w)[0]
