import numpy as np
from scipy.special import log_ndtr
from scipy.optimize import minimize

LOG2PI = np.log(2 * np.pi)


def nll_grad(theta, X, t, e, a, w, g, G):
    k = X.shape[1]
    b0, beta, ls = theta[0], theta[1:k + 1], theta[k + 1:]
    lsu = ls[g]; s = np.exp(lsu)
    mu = b0 + X @ beta
    z = np.clip((np.log(t) - mu) / s, -1e4, 1e4)
    logS = log_ndtr(-z)
    nll = w * (e * (0.5 * z * z + lsu + 0.5 * LOG2PI) - (1 - e) * logS)
    haz = np.exp(-0.5 * z * z - 0.5 * LOG2PI - logS)
    gz = np.where(e == 1, z, haz)
    gmu = w * (-gz / s)
    gls = w * (e - gz * z)
    if a is not None:
        za = np.clip((np.log(a) - mu) / s, -1e4, 1e4)
        logSa = log_ndtr(-za)
        nll = nll + w * logSa
        haza = np.exp(-0.5 * za * za - 0.5 * LOG2PI - logSa)
        gmu = gmu + w * haza / s
        gls = gls + w * haza * za
    gr = np.empty_like(theta)
    gr[0] = gmu.sum(); gr[1:k + 1] = X.T @ gmu; gr[k + 1:] = np.bincount(g, gls, G)
    return float(nll.sum()), gr


def fit(X, t, e, a, w, g, G, lam, theta0, penalty='half', opts=None):
    n = w.sum(); k = X.shape[1]; c = 0.5 if penalty == 'half' else 1.0

    def f(th):
        v, gr = nll_grad(th, X, t, e, a, w, g, G)
        b = th[1:k + 1]
        gr = gr / n; gr[1:k + 1] += 2 * c * lam * b
        return v / n + c * lam * (b @ b), gr
    o = {'maxiter': 3000, 'gtol': 1e-9, 'ftol': 1e-13, 'maxls': 50} if opts is None else opts
    r = minimize(f, theta0, jac=True, method='L-BFGS-B', options=o)
    return r.x, bool(r.success), str(r.message)


def num_grad_check(seed=0, trunc=True):
    rng = np.random.default_rng(seed); n = 300
    X = rng.normal(size=(n, 3)); a = rng.uniform(50, 500, n) if trunc else None
    t = (a if trunc else 0) + rng.uniform(5, 800, n); e = (rng.random(n) < .3).astype(float)
    g = rng.integers(0, 3, n); w = rng.integers(1, 3, n).astype(float)
    th = np.r_[6.0, .2, -.1, .3, .1, -.2, .4]
    gn = np.array([(nll_grad(th + d, X, t, e, a, w, g, 3)[0] - nll_grad(th - d, X, t, e, a, w, g, 3)[0]) / 2e-6
                   for d in np.eye(len(th)) * 1e-6])
    ga = nll_grad(th, X, t, e, a, w, g, 3)[1]
    return float(np.abs(gn - ga).max() / np.abs(ga).max())
