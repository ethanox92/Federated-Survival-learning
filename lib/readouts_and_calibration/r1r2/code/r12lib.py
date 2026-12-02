import os, sys, json, time
import numpy as np, pandas as pd
from scipy import sparse
from scipy.special import ndtr

HERE = os.path.dirname(os.path.abspath(__file__)); R12 = os.path.dirname(HERE)
OUT = os.path.join(R12, 'out'); os.makedirs(OUT, exist_ok=True)
J = os.path.dirname(os.path.dirname(R12))
G2OUT = os.path.join(J, 'capture_and_workload', 'trucks', 'out')
sys.path.insert(0, os.path.join(J, 'capture_and_workload', 'trucks', 'code'))
import lib as L
Hn = L.Hn; X = Hn.X
GRID, K10, H, B0, NS = L.GRID, L.K10, L.H, L.B0, L.NS
LAM_CENS = 0.01
FLOOR = 0.05


def load():
    D = L.load('eval')
    split = pd.read_csv(os.path.join(L.T6, 'splits', 'split.csv'))
    ids = split.loc[split.role == 'eval', 'vehicle_id'].tolist()
    ro = pd.read_parquet(os.path.join(L.T6, 'data', 'readouts.parquet'), filters=[('vehicle_id', 'in', ids)])
    F, _ = X.readout_features(ro, D['vids'], 30.0); F = F.drop(columns=Hn.DROP_RO)
    n0 = D['A0'].shape[1]
    D['A30'] = np.hstack([D['A0'], F.values.astype(float)])
    assert D['A30'].shape[1] == D['A70'].shape[1] and np.array_equal(D['A70'][:, :n0], D['A30'][:, :n0])
    D['n_no_readout30'] = int(np.isnan(F.values).all(1).sum())
    return D


def tuned_g2(Atr, t, e, inner, Ate, fleet=None):
    pp = (lambda a, b, fl: Hn.prep_central(a, b)) if fleet is None else Hn.prep_fed
    m = len(t); pin = np.full((len(GRID), m), np.nan)
    for k in range(3):
        a, v = inner != k, inner == k
        if a.sum() < 5 or v.sum() < 1: continue
        fl = None if fleet is None else fleet[a]
        A, V = pp(Atr[a], Atr[v], fl); th = None
        for g in range(len(GRID) - 1, -1, -1):
            th = Hn._fit(A, t[a], e[a], GRID[g], fl, th)
            pin[g, v] = L.cond_p(th[0] + V @ th[1:-1], float(np.exp(th[-1])))
    ok = ~np.isnan(pin[0]); S = Hn.Surv(t[ok], e[ok]); w = np.ones(ok.sum())
    icap = np.array([L.cap_list(S, -pin[g, ok], w) for g in range(len(GRID))])
    lam = float(GRID[int(np.argmax(icap))])
    A, B = pp(Atr, Ate, fleet); th = Hn._fit(A, t, e, lam, fleet)
    return th[0] + B @ th[1:-1], float(np.exp(th[-1])), lam


FEAT = {'70': 'A70', '0': 'A0', '30': 'A30'}


def crossfit(D, fold, inn, idx, fr, fs, arms, T, E):
    m = len(T); Ks = len(D['s3_cats']); R = {}; LAM = {}
    A = {k: D[v][idx] for k, v in FEAT.items()}
    G = {c: np.full(m, np.nan) for c in ('C1', 'C2')}

    def put(name, te, r, col=None, shape=()):
        if name not in R: R[name] = (np.full((m,) + shape, np.nan), np.full((m,) + shape, np.nan))
        mu, sg, lam = r
        if col is None: R[name][0][te] = mu; R[name][1][te] = sg
        else: R[name][0][te, col] = mu; R[name][1][te, col] = sg
        LAM.setdefault(name, []).append(lam)

    for f in range(5):
        tr, te = fold != f, fold == f
        for a in arms:
            if a.startswith('fed') and a != 'feds3':
                Ax = A[a[3:]]; put(a, te, tuned_g2(Ax[tr], T[tr], E[tr], inn[tr], Ax[te], fleet=fr[tr]))
            elif a.startswith('single') and a != 'singles3':
                Ax = A[a[6:]]
                for j in range(K10):
                    mj = tr & (fr == j)
                    put(a, te, tuned_g2(Ax[mj], T[mj], E[mj], inn[mj], Ax[te]), col=j, shape=(K10,))
            elif a == 'feds3': put(a, te, tuned_g2(A['70'][tr], T[tr], E[tr], inn[tr], A['70'][te], fleet=fs[tr]))
            elif a == 'singles3':
                for j in range(Ks):
                    mj = tr & (fs == j)
                    if mj.sum() < 20: continue
                    put(a, te, tuned_g2(A['70'][mj], T[mj], E[mj], inn[mj], A['70'][te]), col=j, shape=(Ks,))
        for c, k in (('C1', '0'), ('C2', '70')):
            G[c][te] = cens_G(A[k][tr], T[tr], E[tr], A[k][te], T[te])
    return R, LAM, G


def cens_G(Atr, Ttr, Etr, Ate, Tte):
    Ztr, Zte = Hn.prep_central(Atr, Ate)
    th = X.fit_aft(Ztr, Ttr, 1 - Etr, lam=LAM_CENS)
    mu = th[0] + Zte @ th[1:-1]; s = float(np.exp(th[-1]))
    return 1 - ndtr((np.log(Tte) - mu) / s)


def rvec(T, E, G, floor=FLOOR):
    return np.where((E == 1) & (T <= H), 1.0 / np.maximum(G, floor), 0.0)


def ipcw_cap(order, r, w=None, b=B0):
    w = np.ones(len(r)) if w is None else w
    sel = Hn.sel_top(order, w, b)
    return float((w * r)[sel].sum() / (w * r).sum())


class Role:
    def __init__(self, T, E):
        self.T, self.E, self.n = T, E, len(T); self.S = Hn.Surv(T, E)
        uT, inv = np.unique(T, return_inverse=True); self.tH = int(np.searchsorted(uT, H, side='right'))
        self.Am = sparse.csr_matrix((np.ones(self.n), (np.minimum(inv, self.tH), np.arange(self.n))), shape=(self.tH + 1, self.n))

    def km_cols(self, Wm):
        cnt = self.Am @ Wm; d = self.Am @ (Wm * self.E[:, None])
        Y = np.cumsum(cnt[::-1], 0)[::-1][:self.tH]; d = d[:self.tH]
        return 1 - np.prod(np.where(Y > 0, 1 - d / np.where(Y > 0, Y, 1), 1.0), 0)

    def km(self, o, w, q=B0):
        n = self.n; pos = np.empty(n, int); pos[o] = np.arange(n); cwi = np.cumsum(w[o])[pos]; W = w.sum()
        mem = (cwi[:, None] <= np.array([q])[None, :] * W + 1e-9).astype(float)
        Wl = w[:, None] * mem; Wr = w[:, None] * (1 - mem)
        a = Wl.sum(0) / W; F1 = self.km_cols(Wl); F0 = self.km_cols(Wr); den = a * F1 + (1 - a) * F0
        return float(np.where(den > 0, a * F1 / np.where(den > 0, den, 1), np.nan)[0])


def arm_cols(R, name):
    mu, sg = R[name]
    if mu.ndim == 1: return [(mu, sg)]
    return [(mu[:, j], sg[:, j]) for j in range(mu.shape[1]) if not np.isnan(mu[:, j]).any()]


def order_of(mu, sg):
    return np.argsort(-L.cond_p(mu, sg), kind='stable')
