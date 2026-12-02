import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtr

LOG2PI = np.log(2 * np.pi)


def nll_grad(theta, X, t, e, a, w=None):
    if w is None:
        w = np.ones(len(t))
    b0, beta, ls = theta[0], theta[1:-1], theta[-1]
    s = np.exp(ls)
    mu = b0 + X @ beta
    z = np.clip((np.log(t) - mu) / s, -1e4, 1e4)
    za = np.clip((np.log(a) - mu) / s, -1e4, 1e4)
    logS = log_ndtr(-z)
    logSa = log_ndtr(-za)
    # Adding log S(a) conditions each likelihood on survival to entry age (left truncation).
    nll = np.sum(w * (e * (0.5 * z * z + ls + 0.5 * LOG2PI) - (1 - e) * logS + logSa))
    haz = np.exp(-0.5 * z * z - 0.5 * LOG2PI - logS)
    haza = np.exp(-0.5 * za * za - 0.5 * LOG2PI - logSa)
    gz = np.where(e == 1, z, haz)
    gmu = w * (-gz / s + haza / s)
    g = np.empty_like(theta)
    g[0] = gmu.sum()
    g[1:-1] = X.T @ gmu
    g[-1] = np.sum(w * e) + np.sum(w * (gz * -z)) + np.sum(w * haza * za)
    return nll, g


def _obj(theta, parts, lam, n):
    tot, gt = 0.0, np.zeros_like(theta)
    for p in parts:
        f, g = nll_grad(theta, *p)
        tot += f
        gt += g
    beta = theta[1:-1]
    tot = tot / n + 0.5 * lam * beta @ beta
    gt = gt / n
    gt[1:-1] += lam * beta
    return tot, gt


def start_value(parts):
    n = sum(p[4].sum() for p in parts)
    s1 = sum((p[4] * np.log(p[1])).sum() for p in parts)
    k = parts[0][0].shape[1]
    return np.r_[s1 / n + 1.0, np.zeros(k), 0.0]


def fit(parts, lam, theta0=None, maxiter=1000, log=None):
    n = sum(p[4].sum() for p in parts)
    if theta0 is None:
        theta0 = start_value(parts)
    calls = [0]

    def f(th):
        calls[0] += 1
        return _obj(th, parts, lam, n)
    r = minimize(f, theta0, jac=True, method='L-BFGS-B',
                 options={'maxiter': maxiter, 'gtol': 1e-9, 'ftol': 1e-13, 'maxls': 50})
    if log is not None:
        log.update(nit=int(r.nit), nfev=calls[0], ok=bool(r.success), msg=str(r.message))
    return r.x


def make_parts(X, t, e, a, w, holder):
    if holder is None:
        return [(X, t, e, a, w)]
    return [(X[holder == j], t[holder == j], e[holder == j], a[holder == j], w[holder == j])
            for j in np.unique(holder)]


def prep_fed(A, B, holder, w=None):
    if w is None:
        w = np.ones(len(A))
    hs = np.zeros(len(A), int) if holder is None else holder
    cnt = np.zeros(A.shape[1]); s1 = np.zeros(A.shape[1]); s2 = np.zeros(A.shape[1])
    # Per-holder counts and sums reconstruct the pooled mean and variance of observed values.
    for j in np.unique(hs):
        q = A[hs == j]; ww = w[hs == j][:, None]; ok = ~np.isnan(q)
        cnt += (ok * ww).sum(0); s1 += np.nansum(q * ww, 0); s2 += np.nansum(q * q * ww, 0)
    mu = s1 / np.maximum(cnt, 1e-12); var = s2 / np.maximum(cnt, 1e-12) - mu ** 2
    keep = (var > 1e-10) & (cnt > 0)
    sd = np.sqrt(np.where(keep, var, 1))
    f = lambda z: ((np.where(np.isnan(z), mu, z) - mu) / sd)[:, keep]
    return f(A), f(B), keep


def prep_central(A, B, w=None):
    if w is None:
        w = np.ones(len(A))
    med = np.array([np.nanmedian(A[:, j]) if np.isfinite(A[:, j]).any() else 0.0 for j in range(A.shape[1])])
    a = np.where(np.isnan(A), med, A); b = np.where(np.isnan(B), med, B)
    mu = np.average(a, axis=0, weights=w); sd = np.sqrt(np.average((a - mu) ** 2, axis=0, weights=w))
    keep = sd > 1e-5
    return ((a - mu) / np.where(keep, sd, 1))[:, keep], ((b - mu) / np.where(keep, sd, 1))[:, keep], keep


def mu_of(theta, X):
    return theta[0] + X @ theta[1:-1]


def cond_risk(theta, X, a, horizon_days):
    mu = mu_of(theta, X); s = np.exp(theta[-1])
    la = log_ndtr(-(np.log(a) - mu) / s); lb = log_ndtr(-(np.log(a + horizon_days) - mu) / s)
    return -np.expm1(lb - la)


class AgeC:

    def __init__(self, t, e, a, W=None, uno=False):
        self.t, self.e, self.a = t, e, a
        self.ev = np.where(e == 1)[0]
        ti = t[self.ev][:, None]
        self.comp = ((a[None, :] < ti) & (t[None, :] > ti)).astype(np.float64)
        self.W = np.ones((1, len(t))) if W is None else W.astype(np.float64)
        g = np.ones(len(self.ev))
        if uno:
            G = delayed_entry_km(t, 1 - e, a, t[self.ev])
            g = 1.0 / np.maximum(G, 0.05) ** 2
        self.g = g
        self.den = (self.W[:, self.ev] * g[None, :] * (self.comp @ self.W.T).T).sum(1)

    def series(self, risk):
        ri = risk[self.ev][:, None]
        conc = ((ri > risk[None, :]) + 0.5 * (ri == risk[None, :])) * self.comp
        num = (self.W[:, self.ev] * self.g[None, :] * (conc @ self.W.T).T).sum(1)
        return num / self.den


def delayed_entry_km(t, d, a, at):
    order = np.argsort(t)
    ut = np.unique(t[d == 1])
    if len(ut) == 0:
        return np.ones(len(at))
    sa = np.sort(a); st = np.sort(t)
    nrisk = np.searchsorted(sa, ut, side='left') - np.searchsorted(st, ut, side='left')
    nd = np.bincount(np.searchsorted(ut, t[d == 1]), minlength=len(ut))
    S = np.cumprod(1 - nd / np.maximum(nrisk, 1))
    i = np.searchsorted(ut, at, side='left') - 1
    return np.where(i >= 0, S[np.maximum(i, 0)], 1.0)


class Surv:

    def __init__(self, T, E):
        self.T = np.asarray(T, float); self.E = np.asarray(E, float)
        self.uT, self.inv = np.unique(self.T, return_inverse=True); self.m = len(self.uT)

    def km_event(self, w, H):
        d = np.bincount(self.inv, w * self.E, self.m); c = np.bincount(self.inv, w, self.m)
        Y = np.cumsum(c[::-1])[::-1]
        s = np.cumprod(np.where(Y > 0, 1 - d / np.where(Y > 0, Y, 1), 1.0))
        i = np.searchsorted(self.uT, np.atleast_1d(H), side='right') - 1
        return 1 - np.where(i >= 0, s[np.maximum(i, 0)], 1.0)


def sel_top(o, w, b):
    cw = np.cumsum(w[o]); sel = np.zeros(len(w), bool); sel[o[cw <= b * w.sum() + 1e-9]] = True
    return sel


def km_capture(S, sel, w, H):
    # Capture is the listed share of estimated events, using separate KM curves on and off the list.
    b = (w * sel).sum() / w.sum(); F1 = S.km_event(w * sel, H); F0 = S.km_event(w * (~sel), H)
    den = b * F1 + (1 - b) * F0
    return float(np.where(den > 0, b * F1 / np.where(den > 0, den, 1), np.nan)[0])


def ipcw_capture(T, E, sel, w, H, strata):
    wt = np.zeros(len(T))
    for g in np.unique(strata):
        m = strata == g
        Sg = Surv(T[m], 1 - E[m])
        idx = np.where(m & (E == 1) & (T <= H))[0]
        if len(idx) == 0:
            continue
        G = 1 - Sg.km_event(w[m], T[idx] - 1e-9)
        wt[idx] = 1.0 / np.maximum(G, 0.05)
    ev = (E == 1) & (T <= H)
    tot = (w * wt * ev).sum()
    return float((w * wt * ev * sel).sum() / tot) if tot > 0 else np.nan


def ci(v, level=95):
    v = np.asarray(v, float); a = (100 - level) / 2
    return [float(np.nanpercentile(v, a)), float(np.nanpercentile(v, 100 - a))]


def strat_boot(groups, B, seed):
    rng = np.random.default_rng(seed)
    n = len(groups); W = np.zeros((B, n), np.float32)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        for b in range(B):
            W[b, idx] = np.bincount(rng.integers(0, len(idx), len(idx)), minlength=len(idx))
    return W
