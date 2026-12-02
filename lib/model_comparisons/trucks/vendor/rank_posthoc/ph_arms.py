import time
import numpy as np
from scipy.stats import norm

import harness as hz
from harness import x2lib

TAU = 300.0
K1_LAM = 1e-2
K3_SEED = 20261040
P1_SEED = 20261041
FLEET_KEYS = (('fleet_random', 'S1_one', 'P1_one'), ('fleet_spec3', 'S1_spec3', 'P1_spec3'))
BEYOND_ARMS = ('S1', 'T', 'S3')


def set_folds(d, split_seed):
    from sklearn.model_selection import KFold
    d = d.copy()
    d['fold'] = -1
    v = d.vehicle_id.values
    for k, (_, te) in enumerate(KFold(hz.N_FOLDS, shuffle=True, random_state=split_seed).split(v)):
        d.loc[te, 'fold'] = k
    return d


def _s3_student(Xtr, Xte, Tc, Ec, tr, nmu, c):
    ok = ~np.isnan(nmu)
    if ok.sum() < 50:
        return None, None, dict(n_teacher_ok=int(ok.sum()))
    tmu = np.clip(nmu[ok], np.log(c) - 2, np.log(c) + 8)
    m = x2lib.fit_lognormal(Xtr[ok], Tc[tr[ok]], Ec[tr[ok]], lam=hz.S3_LAM, alpha=hz.S3_ALPHA, target=tmu)
    mu = x2lib.ln_mu(m, Xte)
    return -mu, norm.cdf((np.log(hz.H) - mu) / m['sigma']), dict(n_teacher_ok=int(ok.sum()), ok=bool(m['ok']))


def fit_fold_ph(c, k, split_seed):
    r = hz.fit_fold(c, k)
    t0 = time.time()
    d = hz.G['d']
    Tc, Ec = x2lib.censor(d, c)
    fold = d.fold.values
    tr = np.where(fold != k)[0]; te = np.where(fold == k)[0]
    cats, Xtr, Xte = r['_cats'], r['_Xtr'], r['_Xte']
    risks, info = r['risks'], r['info']

    m = x2lib.fit_lognormal(Xtr, Tc[tr], Ec[tr], lam=K1_LAM)
    risks['K1'] = -x2lib.ln_mu(m, Xte); info['K1'] = dict(ok=bool(m['ok']))

    nmu2 = np.zeros(len(tr))
    for g in np.unique(fold[tr]):
        gi = fold[tr] == g
        if Ec[tr[~gi]].sum() < 3:
            nmu2[gi] = np.nan; continue
        a_, b_ = tr[~gi], tr[gi]
        Ftr, _ = x2lib.onehot(d.iloc[a_], cats); Fte, _ = x2lib.onehot(d.iloc[b_], cats)
        st = x2lib.Std().fit(Ftr)
        mt = x2lib.fit_lognormal(st(Ftr), Tc[a_], Ec[a_], lam=hz.X2_TLAM)
        nmu2[gi] = x2lib.ln_mu(mt, st(Fte))
    rk, _, inf = _s3_student(Xtr, Xte, Tc, Ec, tr, nmu2, c)
    risks['K2'] = rk; info['K2'] = inf

    nmu = r['_nmu'].copy()
    ok = ~np.isnan(nmu)
    rng = np.random.default_rng([K3_SEED, split_seed, c, k])
    nmu[ok] = nmu[ok][rng.permutation(int(ok.sum()))]
    rk, _, inf = _s3_student(Xtr, Xte, Tc, Ec, tr, nmu, c)
    risks['K3'] = rk; info['K3'] = inf

    for fid, (fk, _, tag) in enumerate(FLEET_KEYS):
        fl = d[fk].values
        for gi_, g in enumerate(sorted(np.unique(fl))):
            n_g = int((fl[tr] == g).sum())
            rngp = np.random.default_rng([P1_SEED, split_seed, k, fid, gi_])
            idx = np.sort(rngp.choice(tr, n_g, replace=False))
            rk, inf = hz._holder(d, idx, te, Tc, Ec)
            risks[f'{tag}|{g}'] = rk; info[f'{tag}|{g}'] = inf
    r['timing']['posthoc_arms'] = time.time() - t0
    for key in ('_nmu', '_cats', '_Xtr', '_Xte'):
        r.pop(key)
    return r


def cens_G_at(T, E, W, t_eval):
    o = np.argsort(T, kind='mergesort')
    Ts, Es, Ws = T[o], E[o], W[o].astype(np.float64)
    ut, idx = np.unique(Ts, return_index=True)
    tot = np.add.reduceat(Ws, idx, axis=0)
    ev = np.add.reduceat(Ws * Es[:, None], idx, axis=0)
    cens = tot - ev
    n_ge = np.cumsum(tot[::-1], axis=0)[::-1]
    atrisk = n_ge - ev
    ratio = np.divide(cens, atrisk, out=np.zeros_like(cens), where=cens > 0)
    G = np.cumprod(1.0 - ratio, axis=0)
    pos = np.searchsorted(ut, t_eval, side='right') - 1
    out = np.ones((len(t_eval), W.shape[1]))
    m = pos >= 0
    out[m] = G[pos[m]]
    return out


def uno_weights(T, E, W, tau=TAU):
    ev = np.where(E == 1)[0]
    G = cens_G_at(T, E, W, T[ev])
    keep = (T[ev] < tau)[:, None]
    bad = keep & (G <= 0) & (W[ev] > 0)
    if bad.any():
        raise ValueError('censoring survival is zero at an event time < tau')
    with np.errstate(divide='ignore'):
        g = np.where(keep & (G > 0), 1.0 / np.maximum(G, 1e-300) ** 2, 0.0)
    return g


def uno_c_simple(T, E, risk, tau=TAU, sksurv_ties=False):
    T = np.asarray(T, float); E = np.asarray(E, int); r = np.asarray(risk, float)
    G = cens_G_at(T, E, np.ones((len(T), 1)), T)[:, 0]
    num = den = 0.0
    for i in np.where((E == 1) & (T < tau))[0]:
        comp = T > T[i]
        if sksurv_ties:
            comp = comp | ((T == T[i]) & (E == 0))
        w = 1.0 / G[i] ** 2
        num += w * (((r[i] > r) & comp).sum() + 0.5 * ((r[i] == r) & comp).sum())
        den += w * comp.sum()
    return num / den


class FoldKernel:

    def __init__(self, T, E, W, c):
        self.T, self.E = T, E
        self.W = W.astype(np.float64)
        self.ev = np.where(E == 1)[0]
        self.comp = (T[None, :] > T[self.ev][:, None])
        self.we = self.W[self.ev]
        self.g = uno_weights(T, E, self.W)
        beyond = (T > c).astype(np.float64)
        self.mb = beyond[self.ev][:, None] * beyond[None, :]
        self.Acomp = self.comp.astype(np.float64) @ self.W
        self.Acomp_b = (self.comp * self.mb) @ self.W

    def series(self, risk, beyond=False):
        if risk is None:
            return None
        ri = risk[self.ev][:, None]
        conc = ((ri > risk[None, :]) + 0.5 * (ri == risk[None, :])) * self.comp
        if beyond:
            conc = conc * self.mb; Acomp = self.Acomp_b
        else:
            Acomp = self.Acomp
        Aconc = conc @ self.W
        harrell = (self.we * Aconc).sum(0) / (self.we * Acomp).sum(0)
        wg = self.we * self.g
        uno = (wg * Aconc).sum(0) / (wg * Acomp).sum(0)
        return harrell, uno
