import numpy as np
from scipy.special import log_ndtr

LOG2PI = np.log(2 * np.pi)


def _h(z):
    return np.exp(-0.5 * z * z - 0.5 * LOG2PI - log_ndtr(-z))


def unit_terms(theta, X, t, e, a=None, s_unit=None):
    mu = theta[0] + X @ theta[1:-1]
    s = np.exp(theta[-1]) if s_unit is None else s_unit
    z = (np.log(t) - mu) / s
    hz = _h(z)
    F1 = np.where(e == 1, z, hz); F2 = np.where(e == 1, 1.0, hz * (hz - z))
    Hmm = F2 / s ** 2; Hml = (F2 * z + F1) / s; Hll = F2 * z * z + F1 * z
    if a is not None:
        za = (np.log(a) - mu) / s; ha = _h(za)
        G1 = -ha; G2 = -ha * (ha - za)
        Hmm = Hmm + G2 / s ** 2; Hml = Hml + (G2 * za + G1) / s; Hll = Hll + G2 * za * za + G1 * za
    return Hmm, Hml, Hll


def hessian(theta, X, t, e, a=None, w=None):
    w = np.ones(len(t)) if w is None else w
    Hmm, Hml, Hll = unit_terms(theta, X, t, e, a)
    C = np.hstack([np.ones((len(t), 1)), X])
    p = C.shape[1]; H = np.empty((p + 1, p + 1))
    H[:p, :p] = C.T @ (C * (w * Hmm)[:, None])
    H[:p, p] = H[p, :p] = C.T @ (w * Hml)
    H[p, p] = np.sum(w * Hll)
    return H


def fd_hessian(grad, theta, h=1e-5):
    k = len(theta); H = np.empty((k, k))
    for j in range(k):
        d = np.zeros(k); d[j] = h
        H[:, j] = (grad(theta + d) - grad(theta - d)) / (2 * h)
    return 0.5 * (H + H.T)
