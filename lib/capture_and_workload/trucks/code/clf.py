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


def ipcw_label_weight(Ttr, Etr, H, fleet_tr):
    y = ((Etr == 1) & (Ttr <= H)).astype(float)
    known = (y == 1) | (Ttr >= H)
    G = km_censor_minus(Ttr, Etr, fleet_tr, np.minimum(Ttr, H))
    w = np.where(known, 1.0 / np.maximum(G, FLOOR), 0.0)
    return y, w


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


class CoxCens:
    def __init__(self, Z, T, E, h, lam=0.01):
        t = np.minimum(T, h); d = ((E == 0) & (T < h)).astype(float)
        self.mz = Z.mean(0); Zc = Z - self.mz
        o = np.argsort(t, kind='mergesort'); self.t, self.d, self.Z = t[o], d[o], Zc[o]
        self.ut = np.unique(self.t[self.d == 1])
        self.start = np.searchsorted(self.t, self.ut, side='left')
        self.dk = np.array([self.d[self.t == u].sum() for u in self.ut]); self.n = len(t); self.lam = lam
        self.sz = self.Z[self.d == 1].sum(0)
        r = minimize(self._f, np.zeros(Z.shape[1]), jac=True, method='L-BFGS-B', options={'maxiter': 2000, 'gtol': 1e-9, 'ftol': 1e-13})
        self.b = r.x; self.ok = bool(r.success)
        e = np.exp(self.Z @ self.b); S0 = np.cumsum(e[::-1])[::-1][self.start]
        self.L0 = np.cumsum(self.dk / S0)
        self.n_events = int(self.d.sum())

    def _f(self, b):
        eta = self.Z @ b; m = eta.max(); e = np.exp(eta - m)
        cs = np.cumsum(e[::-1])[::-1]; cz = np.cumsum((e[:, None] * self.Z)[::-1], 0)[::-1]
        S0 = cs[self.start]; S1 = cz[self.start]
        ll = (eta * self.d).sum() - np.sum(self.dk * (np.log(S0) + m))
        g = self.sz - (self.dk[:, None] * S1 / S0[:, None]).sum(0)
        return -ll / self.n + 0.5 * self.lam * b @ b, -g / self.n + self.lam * b

    def G_minus(self, Z, t):
        i = np.searchsorted(self.ut, np.asarray(t, float), side='left') - 1
        L = np.where(i >= 0, self.L0[np.maximum(i, 0)], 0.0)
        return np.exp(-L * np.exp((Z - self.mz) @ self.b))


def ipcw_cox(Z, Ttr, Etr, H, lam=0.01):
    y = ((Etr == 1) & (Ttr <= H)).astype(float)
    known = (y == 1) | (Ttr >= H)
    cm = CoxCens(Z, Ttr, Etr, H, lam)
    G = cm.G_minus(Z, np.minimum(Ttr, H))
    w = np.where(known, 1.0 / np.maximum(G, FLOOR), 0.0)
    return y, w, dict(n=int(len(y)), censor_events=cm.n_events, converged=cm.ok, floored=int(((G < FLOOR) & known).sum()),
                      w_max=float(w.max()), G_min_known=float(G[known].min()), coef_abs_max=float(np.abs(cm.b).max()))
