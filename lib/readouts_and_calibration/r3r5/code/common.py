import os, sys, json, time
import numpy as np
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__)); R35 = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(R35))
sys.path.insert(0, os.path.join(ROOT, 'capture_and_workload', 'trucks', 'code'))
import lib as L
Hn = L.Hn
OUT = os.path.join(R35, 'out'); os.makedirs(OUT, exist_ok=True)
V10OUT = os.path.join(ROOT, 'capture_and_workload', 'trucks', 'out')
V96OUT = os.path.join(ROOT, 'model_comparisons', 'trucks', 'out')
NS, K10, H, B0 = L.NS, L.K10, L.H, L.B0
Z = 1.959964
BASE_SM = 20261020
BASE_FX = 20261103
FIXED_RIDGE = float(L.P['ridge']['fixed_sensitivity'])
RB = L.P['bootstrap']


def load_stored_fits(seed):
    z = np.load(os.path.join(V10OUT, 'g2_fits_eval', f'seed{seed}.npz'))
    return z, json.loads(str(z['meta']))


class Role:
    def __init__(self, T, E, H=H):
        self.T, self.E, self.n = T, E, len(T); self.S = Hn.Surv(T, E)
        uT, inv = np.unique(T, return_inverse=True); self.tH = int(np.searchsorted(uT, H, side='right'))
        self.Am = sparse.csr_matrix((np.ones(self.n), (np.minimum(inv, self.tH), np.arange(self.n))), shape=(self.tH + 1, self.n))

    def km_cols(self, Wm):
        cnt = self.Am @ Wm; d = self.Am @ (Wm * self.E[:, None])
        Y = np.cumsum(cnt[::-1], 0)[::-1][:self.tH]; d = d[:self.tH]
        return 1 - np.prod(np.where(Y > 0, 1 - d / np.where(Y > 0, Y, 1), 1.0), 0)

    def caps(self, O, w, b=B0):
        Ln = O.shape[1]; W = w.sum(); cw = np.cumsum(w[O], 0)
        mem = np.zeros((self.n, Ln)); mem[O, np.arange(Ln)[None, :]] = (cw <= b * W + 1e-9)
        Wl = w[:, None] * mem; Wr = w[:, None] * (1 - mem)
        a = Wl.sum(0) / W; F1 = self.km_cols(Wl); F0 = self.km_cols(Wr); den = a * F1 + (1 - a) * F0
        return np.where(den > 0, a * F1 / np.where(den > 0, den, 1), np.nan)


def order(v): return np.argsort(v, kind='stable')


def cap_of(S, v, w=None, b=B0):
    return L.cap_list(S, v, np.ones(S.n) if w is None else w, b)


def key_cond(mu, sg): return -L.cond_p(mu, sg)


def fixed_fit(Atr, t, e, Ate, lam=FIXED_RIDGE):
    A, B = Hn.prep_central(Atr, Ate); th = Hn._fit(A, t, e, lam)
    return th[0] + B @ th[1:-1], float(np.exp(th[-1]))


def summ_refit(est, d):
    d = np.asarray(d, float); ok = ~np.isnan(d); sd = float(d[ok].std(ddof=1))
    return dict(est=float(est), refit_sd=sd, interval=[float(est - Z * sd), float(est + Z * sd)], refit_mean=float(d[ok].mean()),
                refit_pct=L.pct(d[ok]), share_positive=float((d[ok] > 0).mean()), n_draws=int(ok.sum()))
