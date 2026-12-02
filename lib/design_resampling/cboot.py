import numpy as np
from scipy.stats import spearmanr, kendalltau

DEGEN = {'const_truth': 0}


def corr(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 2 or np.ptp(x) == 0:
        return 0.0, 0.0
    if np.ptp(y) == 0:
        DEGEN['const_truth'] += 1
        return 0.0, 0.0
    return float(spearmanr(x, y)[0]), float(kendalltau(x, y)[0])


def ci(v):
    v = np.asarray(v, float)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def summ(point, draws):
    draws = np.asarray(draws, float)
    return dict(est=float(point), ci95=ci(draws), share_draws_le0=float(np.mean(draws <= 0)), sd=float(draws.std(ddof=1)))


class Blocks:

    def __init__(self, g, s):
        self.g = np.asarray(g); self.s = np.asarray(s); self.n = len(self.g); self.G = int(self.g.max()) + 1
        key = self.g.astype(np.int64) * (int(self.s.max()) + 1) + self.s
        self.order = np.lexsort((self.s, self.g))
        ks = key[self.order]
        self.bstart = np.r_[0, np.where(np.diff(ks) != 0)[0] + 1]
        self.bsize = np.diff(np.r_[self.bstart, self.n])
        self.bdesign = self.g[self.order][self.bstart]
        self.design_blocks = [np.where(self.bdesign == j)[0] for j in range(self.G)]

    def one_stage(self, idx):
        return np.bincount(idx, minlength=self.G)[self.g].astype(np.float64)

    def copy_weights(self, rng, j):
        b = self.design_blocks[j]
        sz = self.bsize[b]; st = self.bstart[b]
        u = (rng.random(sz.sum()) * np.repeat(sz, sz)).astype(np.int64) + np.repeat(st, sz)
        w = np.zeros(self.n); w[self.order] = np.bincount(u, minlength=self.n)
        return w

    def two_stage(self, rng, idx):
        b = np.concatenate([self.design_blocks[j] for j in idx])
        sz = self.bsize[b]; st = self.bstart[b]
        # Resample within each design-fold block; repeated designs draw again and add to the weights.
        u = (rng.random(sz.sum()) * np.repeat(sz, sz)).astype(np.int64) + np.repeat(st, sz)
        w = np.zeros(self.n); w[self.order] = np.bincount(u, minlength=self.n)
        return w
