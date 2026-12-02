import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr


def setup(Hn):
    global X, H_
    H_ = Hn; X = Hn.X


def nll_grad(theta, Xm, t, e, a):
    nll, g = X.aft_nll_grad(theta, Xm, t, e, 'lognormal')
    if a is None:
        return nll, g
    b0, beta, ls = theta[0], theta[1:-1], theta[-1]
    s = np.exp(ls); mu = b0 + Xm @ beta
    z0 = (np.log(a) - mu) / s
    logS0 = log_ndtr(-z0)
    h0 = np.exp(-0.5 * z0 * z0 - 0.5 * np.log(2 * np.pi) - logS0)
    nll = nll + np.sum(logS0)
    gmu = h0 / s
    g = g.copy(); g[0] += gmu.sum(); g[1:-1] += Xm.T @ gmu; g[-1] += np.sum(h0 * z0)
    return nll, g


def _obj(theta, parts, lam, n):
    tot, gt = 0.0, np.zeros_like(theta)
    for Xm, t, e, a in parts:
        f, g = nll_grad(theta, Xm, t, e, a); tot += f; gt += g
    beta = theta[1:-1]
    tot = tot / n + 0.5 * lam * beta @ beta
    gt = gt / n; gt[1:-1] += lam * beta
    return tot, gt


def fit_aft_trunc(parts, lam, theta0=None, maxiter=500):
    n = sum(len(p[1]) for p in parts); p = parts[0][0].shape[1]
    if theta0 is None:
        lt = np.concatenate([q[1] for q in parts])
        theta0 = np.r_[np.log(lt).mean() + 1.0, np.zeros(p), 0.0]
    r = minimize(_obj, theta0, args=(parts, lam, n), jac=True, method='L-BFGS-B',
                 options={'maxiter': maxiter, 'gtol': 1e-9, 'ftol': 1e-13})
    return r.x


def _fit(A, t, e, a, lam, fleet=None, th0=None):
    if a is None:
        return H_._fit(A, t, e, lam, fleet, th0)
    if fleet is None:
        return fit_aft_trunc([(A, t, e, a)], lam, th0)
    return fit_aft_trunc([(A[fleet == j], t[fleet == j], e[fleet == j], a[fleet == j]) for j in np.unique(fleet)], lam, th0)


def tuned_fit(Atr, t, e, a, inner, Ate, grid, fixed, fleet=None):
    if a is None:
        return H_.tuned_fit(Atr, t, e, inner, Ate, grid, fixed, fleet=fleet)
    out = {}
    pp = (lambda x, y, fl: H_.prep_central(x, y)) if fleet is None else H_.prep_fed
    nll = np.zeros(len(grid))
    for k in range(3):
        tr_, v = inner != k, inner == k
        if tr_.sum() < 5 or v.sum() < 1: continue
        fl = None if fleet is None else fleet[tr_]
        A, V = pp(Atr[tr_], Atr[v], fl); th = None
        for g in range(len(grid) - 1, -1, -1):
            th = _fit(A, t[tr_], e[tr_], a[tr_], grid[g], fl, th); nll[g] += nll_grad(th, V, t[v], e[v], a[v])[0]
    lam = float(grid[int(np.argmin(nll))])
    A, B = pp(Atr, Ate, fleet)
    th = _fit(A, t, e, a, lam, fleet); out['tuned'] = (th[0] + B @ th[1:-1], float(np.exp(th[-1])))
    th = _fit(A, t, e, a, fixed, fleet); out['fixed'] = (th[0] + B @ th[1:-1], float(np.exp(th[-1])))
    out['lam'] = lam
    return out
