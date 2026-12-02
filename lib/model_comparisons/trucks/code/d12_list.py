import json, os, sys, time
import numpy as np
from scipy import sparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ls
Hn = ls.Hn

CELLS = [('k1', 1), ('k2', 1), ('kall', 1), ('k2', 2), ('kall', 2)]; PENS = ['tuned', 'fixed']
OUT = os.path.join(ls.BASE, 'out', 'd12_list'); os.makedirs(OUT, exist_ok=True)
D = ls.load_eval(); n = D['n']; A70, T, E = D['A70'], D['T'], D['E']
PARTS = [D['fr'], D['fs']]


class Role:
    def __init__(self, T, E, H):
        self.T, self.E, self.n = T, E, len(T); self.S = Hn.Surv(T, E)
        uT, inv = np.unique(T, return_inverse=True); self.tH = int(np.searchsorted(uT, H, side='right'))
        self.Am = sparse.csr_matrix((np.ones(self.n), (np.minimum(inv, self.tH), np.arange(self.n))), shape=(self.tH + 1, self.n))

    def km_cols(self, Wm):
        cnt = self.Am @ Wm; d = self.Am @ (Wm * self.E[:, None])
        Y = np.cumsum(cnt[::-1], 0)[::-1][:self.tH]; d = d[:self.tH]
        return 1 - np.prod(np.where(Y > 0, 1 - d / np.where(Y > 0, Y, 1), 1.0), 0)

    def caps(self, O, w, b):
        L = O.shape[1]; W = w.sum(); cw = np.cumsum(w[O], 0)
        mem = np.zeros((self.n, L)); mem[O, np.arange(L)[None, :]] = (cw <= b * W + 1e-9)
        Wl = w[:, None] * mem; Wr = w[:, None] * (1 - mem)
        a = Wl.sum(0) / W; F1 = self.km_cols(Wl); F0 = self.km_cols(Wr); den = a * F1 + (1 - a) * F0
        return np.where(den > 0, a * F1 / np.where(den > 0, den, 1), np.nan)


RO = Role(T, E, ls.H)


def draws_for_split(s):
    fo = Hn.folds(n, s); TR = [np.where(fo != k)[0] for k in range(5)]
    picks, gsel = {}, {}
    for part, fl in enumerate(PARTS):
        K = int(fl.max()) + 1
        cnt = lambda tr, j, st: int(((fl[tr] == j) & (E[tr] == st)).sum())
        for f in range(K):
            el1 = [g for g in range(K) if g != f and all(cnt(tr, g, st) >= cnt(tr, f, st) - cnt(tr, f, st) // 2 for tr in TR for st in (0, 1))]
            g = int(np.random.default_rng([20261103, 2, part, s, f]).choice(el1)) if el1 else None
            g2ok = g is not None and all(cnt(tr, g, st) >= cnt(tr, f, st) for tr in TR for st in (0, 1))
            gsel[(part, f)] = dict(g=g, eligible=el1, g_ok_2nf=bool(g2ok))
            for ci, (kind, m) in enumerate(CELLS):
                L = []
                for k, tr in enumerate(TR):
                    own = tr[fl[tr] == f]
                    if kind == 'k1': L.append(own); continue
                    pk = []
                    for st in (0, 1):
                        c = cnt(tr, f, st); rng = np.random.default_rng([20261103, 2, part, s, k, f, ci, st])
                        if kind == 'kall':
                            pool = tr[E[tr] == st]
                            if m * c > len(pool): L = None; break
                            pk.append(rng.choice(pool, m * c, replace=False))
                        else:
                            if g is None or (m == 2 and not g2ok): L = None; break
                            fo_ = own[E[own] == st]; gp = tr[(fl[tr] == g) & (E[tr] == st)]
                            a = c // 2 if m == 1 else c
                            pk.append(rng.choice(fo_, a, replace=False) if a < c else fo_)
                            pk.append(rng.choice(gp, m * c - a, replace=False))
                    if L is None: break
                    L.append(np.sort(np.concatenate(pk)))
                picks[(part, f, ci)] = L
    return fo, picks, gsel


def run_split(s, B):
    f_out = os.path.join(OUT, f'split{s}.npz')
    if os.path.exists(f_out): return
    t0 = time.time(); inn = Hn.inner_folds(n, s, ls.P['seeds']['inner_base'])
    fo, picks, gsel = draws_for_split(s)
    MU, infos = {}, []
    for (part, f, ci), L in picks.items():
        if L is None: continue
        mu = {p: np.full(n, np.nan) for p in PENS}
        for k, pick in enumerate(L):
            te = fo == k
            r = Hn.tuned_fit(A70[pick], T[pick], E[pick], inn[pick], A70[te], ls.GRID, ls.FIX)
            mu['tuned'][te] = r['tuned'][0]; mu['fixed'][te] = r['fixed'][0]
            infos.append(dict(part=part, f=f, cell=ci, fold=k, n=int(len(pick)), events=int(E[pick].sum()), lam=r['lam']))
        for p in PENS: MU[f'{p}|{part}|{f}|{ci}'] = mu[p]
    t1 = time.time(); keys = list(MU)
    O = np.stack([np.argsort(MU[k], kind='stable') for k in keys], 1)
    pt = RO.caps(O, np.ones(n), ls.B0)
    bs = np.empty((B, len(keys)))
    for i, w in enumerate(ls.cheap_draws(n, B, seed=[ls.P['bootstrap']['cheap_seed'], s])):
        bs[i] = RO.caps(O, w, ls.B0)
    np.savez_compressed(f_out, keys=np.array(keys), pt=pt, bs=bs,
                        meta=json.dumps(dict(split=s, B=B, fit_s=t1 - t0, boot_s=time.time() - t1,
                                             gsel={f'{a}|{b}': v for (a, b), v in gsel.items()}, fits=infos), default=int))
    print(f'split {s}: fits {t1 - t0:.0f}s boot {time.time() - t1:.0f}s lists {len(keys)}', flush=True)


if __name__ == '__main__':
    if sys.argv[1:2] != ['run']:
        sys.exit('Usage: d12_list.py run B [s0 s1]')
    B = int(sys.argv[2]); s0, s1 = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 20)
    for s in range(s0, s1): run_split(s, B)
    print('done')
