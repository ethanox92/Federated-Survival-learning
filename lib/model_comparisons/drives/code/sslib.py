import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr

LOG2PI = np.log(2 * np.pi)


def _core(mu, lsi, t, e, a):
    s = np.exp(lsi)
    z = np.clip((np.log(t) - mu) / s, -1e4, 1e4); za = np.clip((np.log(a) - mu) / s, -1e4, 1e4)
    logS = log_ndtr(-z); logSa = log_ndtr(-za)
    li = e * (0.5 * z * z + lsi + 0.5 * LOG2PI) - (1 - e) * logS + logSa
    haz = np.exp(-0.5 * z * z - 0.5 * LOG2PI - logS); haza = np.exp(-0.5 * za * za - 0.5 * LOG2PI - logSa)
    gz = np.where(e == 1, z, haz)
    gmu = -gz / s + haza / s
    gls = e + gz * -z + haza * za
    return li, gmu, gls


def nll_grad_ss(theta, X, Z, t, e, a, w):
    k = X.shape[1]
    mu = theta[0] + X @ theta[1:1 + k]; lsi = theta[1 + k] + (Z @ theta[2 + k:] if Z.shape[1] else 0.0)
    li, gmu, gls = _core(mu, lsi, t, e, a)
    g = np.empty_like(theta)
    g[0] = (w * gmu).sum(); g[1:1 + k] = X.T @ (w * gmu); g[1 + k] = (w * gls).sum()
    if Z.shape[1]:
        g[2 + k:] = Z.T @ (w * gls)
    return float((w * li).sum()), g


def fit_ss(parts, lam, lam_d, theta0, k):
    n = sum(p[5].sum() for p in parts)

    def f(th):
        tot, gt = 0.0, np.zeros_like(th)
        for p in parts:
            v, g = nll_grad_ss(th, *p); tot += v; gt += g
        beta = th[1:1 + k]; dl = th[2 + k:]
        tot = tot / n + 0.5 * lam * beta @ beta + 0.5 * lam_d * dl @ dl
        gt = gt / n; gt[1:1 + k] += lam * beta; gt[2 + k:] += lam_d * dl
        return tot, gt
    r = minimize(f, theta0, jac=True, method='L-BFGS-B', options={'maxiter': 1000, 'gtol': 1e-9, 'ftol': 1e-13, 'maxls': 50})
    return r.x, dict(nit=int(r.nit), ok=bool(r.success), msg=str(r.message))


def cond_p(mu, lsi, a, h):
    s = np.exp(lsi)
    la = log_ndtr(-(np.log(a) - mu) / s); lb = log_ndtr(-(np.log(a + h) - mu) / s)
    return -np.expm1(lb - la)
