import numpy as np

ZMAX = 50.0


def nll_grad(theta, X, t, e, a, w=None):
    if w is None:
        w = np.ones(len(t))
    b0, beta, ls = theta[0], theta[1:-1], theta[-1]
    s = np.exp(ls)
    mu = b0 + X @ beta
    z = np.clip((np.log(t) - mu) / s, -ZMAX, ZMAX)
    za = np.clip((np.log(a) - mu) / s, -ZMAX, ZMAX)
    ez, eza = np.exp(z), np.exp(za)
    nll = np.sum(w * (e * (ls - z) + ez - eza))
    gmu = w * (e - ez + eza) / s
    g = np.empty_like(theta)
    g[0] = gmu.sum()
    g[1:-1] = X.T @ gmu
    g[-1] = np.sum(w * (e + e * z - z * ez + za * eza))
    return nll, g


def check_grad(seed=0):
    rng = np.random.default_rng(seed)
    n, k = 300, 4
    X = rng.normal(size=(n, k)); a = rng.uniform(10, 500, n); t = a + rng.uniform(1, 400, n)
    e = (rng.random(n) < 0.3).astype(float); w = rng.integers(0, 3, n).astype(float)
    th = np.r_[6.0, rng.normal(scale=0.3, size=k), -0.2]
    f0, g = nll_grad(th, X, t, e, a, w)
    num = np.array([(nll_grad(th + h, X, t, e, a, w)[0] - nll_grad(th - h, X, t, e, a, w)[0]) / 2e-6
                    for h in np.eye(len(th)) * 1e-6])
    return float(np.abs(num - g).max() / max(1.0, np.abs(g).max()))
