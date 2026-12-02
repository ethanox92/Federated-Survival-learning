import json, os, sys, hashlib
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.dirname(HERE)
BASE = os.path.dirname(os.path.dirname(TOP))
sys.path.insert(0, os.path.join(TOP, 'vendor'))
import lib, use1, use2

import data
data.CACHE = os.path.join(BASE, 'backblaze', 'cache')
P = json.load(open(os.path.join(TOP, 'vendor', 'settings.json')))
CEN = use1.CENTRES
OUT = os.path.join(TOP, 'out'); os.makedirs(OUT, exist_ok=True)
F_DRIVES = os.path.join(BASE, 'backblaze', 'cache', 'drives_eval.parquet')
F_U2 = os.path.join(BASE, 'drive_capture', 'frozen', 'record', 'eval', 'point_use2.npz')
F_U1 = os.path.join(BASE, 'backblaze', 'out', 'eval', 'point_use1_dd90.npz')
F_BOOT1 = os.path.join(BASE, 'backblaze', 'out', 'eval', 'boot.json')
F_BOOT2 = os.path.join(BASE, 'drive_capture', 'fixed', 'out', 'eval', 'boot.json')
B_DRAWS = 2000
SEED_U1 = P['boot']['use1_seed']
SEED_U2 = P['boot']['use2_seed']
BUD = P['use2']['budget_primary']
GRID = P['use2']['grid']
GFLOOR = 0.05
ONE = [f'one_{c}|tuned' for c in CEN]


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def load_drives():
    D = pd.read_parquet(F_DRIVES)
    return D[D.age0.notna()].reset_index(drop=True)


def load_npz(p):
    z = np.load(p); return {k: z[k] for k in z.files}


def ci(v):
    v = np.asarray(v, float)
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def strat_boot_u8(groups, B, seed):
    rng = np.random.default_rng(seed); n = len(groups); W = np.zeros((B, n), np.uint8)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        for b in range(B):
            c = np.bincount(rng.integers(0, len(idx), len(idx)), minlength=len(idx))
            assert c.max() < 256
            W[b, idx] = c
    return W


def censor_G(T, E, w, at):
    S = lib.Surv(T, 1 - E)
    return 1 - S.km_event(w, np.asarray(at, float) - 1e-9)


def censor_G_fed(T, E, w, at, hold):
    uT = np.unique(T)
    d = np.zeros(len(uT)); c = np.zeros(len(uT))
    for j in np.unique(hold):
        m = hold == j
        ii = np.searchsorted(uT, T[m])
        d += np.bincount(ii, w[m] * (1 - E[m]), len(uT)); c += np.bincount(ii, w[m], len(uT))
    Y = np.cumsum(c[::-1])[::-1]
    s = np.cumprod(np.where(Y > 0, 1 - d / np.where(Y > 0, Y, 1), 1.0))
    i = np.searchsorted(uT, np.asarray(at, float) - 1e-9, side='right') - 1
    return np.where(i >= 0, s[np.maximum(i, 0)], 1.0)


def ipcw_weights(T, E, H, G_at):
    y = ((E == 1) & (T <= H)).astype(float)
    cens_early = (E == 0) & (T < H)
    v = np.where(cens_early, 0.0, 1.0 / np.maximum(G_at(np.minimum(T, H)), GFLOOR))
    return y, v


class FastCap:

    def __init__(self, T, E, fold, H, D):
        self.T, self.E, self.H = T, E, H
        self.uT, self.inv = np.unique(T, return_inverse=True); self.m = len(self.uT)
        self.iH = np.searchsorted(self.uT, H, side='right') - 1
        self.fold = fold; self.D = D
        self.lots = [np.where(fold == f)[0] for f in range(5)]

    def orders(self, r):
        return [idx[use2.order_of(r[idx], {'D': self.D.iloc[idx]})] for idx in self.lots]

    def sel(self, orders, w, b):
        s = np.zeros(len(w), bool)
        for o in orders:
            cw = np.cumsum(w[o]); s[o[cw <= b * cw[-1] + 1e-9]] = True
        return s

    def sel_multi(self, orders, w, bs):
        out = {b: np.zeros(len(w), bool) for b in bs}
        for o in orders:
            cw = np.cumsum(w[o])
            for b in bs:
                out[b][o[cw <= b * cw[-1] + 1e-9]] = True
        return out

    def F(self, w, ev=None):
        ev = self.E if ev is None else ev
        d = np.bincount(self.inv, w * ev, self.m); c = np.bincount(self.inv, w, self.m)
        Y = np.cumsum(c[::-1])[::-1]
        s = np.cumprod(np.where(Y > 0, 1 - d / np.where(Y > 0, Y, 1), 1.0))
        return 1 - s[self.iH]

    def cap(self, sel, w):
        b = (w * sel).sum() / w.sum(); F1 = self.F(w * sel); F0 = self.F(w * ~sel)
        den = b * F1 + (1 - b) * F0
        return float(b * F1 / den) if den > 0 else np.nan, float(F1), float(b)


def ipcw_cap_fast(T, E, sel, w, H, sid, nS, uT_inv, m):
    key = sid * m + uT_inv
    d = np.bincount(key, w * (1 - E), nS * m).reshape(nS, m); c = np.bincount(key, w, nS * m).reshape(nS, m)
    Y = np.cumsum(c[:, ::-1], 1)[:, ::-1]
    s = np.cumprod(np.where(Y > 0, 1 - d / np.where(Y > 0, Y, 1), 1.0), 1)
    prev = uT_inv - 1
    G = np.where(prev >= 0, s[sid, np.maximum(prev, 0)], 1.0)
    ev = (E == 1) & (T <= H)
    wt = np.where(ev, 1.0 / np.maximum(G, 0.05), 0.0)
    tot = (w * wt).sum()
    return float((w * wt * sel).sum() / tot) if tot > 0 else np.nan


def wauc(score, y, w):
    o = np.argsort(score, kind='mergesort'); s = score[o]; yy = y[o]; ww = w[o]
    _, start = np.unique(s, return_index=True)
    grp = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(s)]))
    wn = np.bincount(grp, ww * (1 - yy)); wp = np.bincount(grp, ww * yy)
    below = np.cumsum(wn) - wn
    num = (wp * (below + 0.5 * wn)).sum()
    return float(num / (wp.sum() * wn.sum()))
