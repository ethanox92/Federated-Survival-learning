import numpy as np
from scipy.special import log_ndtr

LOG2PI = np.log(2 * np.pi)



def theta0(X, T):
    y = np.log(T); th = np.zeros(X.shape[1] + 2); th[0] = y.mean() + 1.0; th[-1] = np.log(max(y.std(), 0.3))
    return th


def unit_terms(th, X, T, E):
    p = X.shape[1]; b0, b, ls = th[0], th[1:p + 1], th[p + 1]; s = np.exp(ls)
    z = (np.log(T) - (b0 + X @ b)) / s
    ll_c = log_ndtr(-z)
    ll = np.where(E == 1, -ls - 0.5 * z ** 2 - 0.5 * LOG2PI, ll_c)
    h = np.exp(-0.5 * z ** 2 - 0.5 * LOG2PI - ll_c)
    dz = np.where(E == 1, -z, -h)
    dmu = -dz / s
    dls = np.where(E == 1, -1.0, 0.0) + dz * (-z)
    G = np.empty((len(T), p + 2)); G[:, 0] = -dmu; G[:, 1:p + 1] = -dmu[:, None] * X; G[:, -1] = -dls
    return -ll, G


def obj(th, X, T, E, lam):
    p = X.shape[1]; nl, G = unit_terms(th, X, T, E); b = th[1:p + 1]
    g = G.mean(0); g[1:p + 1] += 2 * lam * b
    return nl.mean() + lam * b @ b, g
