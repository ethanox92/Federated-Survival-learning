import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from pcommon import *

T0 = time.time()
LOGD = {}


def logit_fit(A, y, v, lam):
    m = v > 0
    c = LogisticRegression(C=1.0 / (lam * v[m].sum()), max_iter=20000, tol=1e-8)
    c.fit(A[m], y[m], sample_weight=v[m])
    return c


def wlogloss(c, V, y, v):
    p = np.clip(c.predict_proba(V)[:, 1], 1e-15, 1 - 1e-15)
    return float(-(v * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum())


def G_study(T, E, hold):
    return lambda at: censor_G_fed(T, E, np.ones(len(T)), at, hold)


def weights_age(t_exit, a_entry, removed, t_eval):
    def G(at):
        return lib.delayed_entry_km(t_exit, removed.astype(int), a_entry, at)
    g = G(t_eval) / np.maximum(G(a_entry), 1e-12)
    return np.where(removed, 0.0, 1.0 / np.maximum(g, GFLOOR))


D = load_drives()
DD = P['use1']['primary_day']; LAM1 = P['use1']['lam']
hold1 = pd.Categorical(D.dc0.values, categories=CEN).codes
n = len(D)
R1 = {'ipcw_clf': np.full(n, np.nan), 'ipcw_clf_age': np.full(n, np.nan)}
for f in range(5):
    tr = np.where(D.fold.values != f)[0]; te = np.where(D.fold.values == f)[0]
    Dtr, Dte = D.iloc[tr], D.iloc[te]; w1 = np.ones(len(tr))
    cats = use1.catalogue(Dtr, w1, None)
    A, B, _ = lib.prep_fed(use1.design(Dtr, cats), use1.design(Dte, cats), None, w1)
    T = Dtr.exit_day.values.astype(float); E = Dtr.event.values.astype(float)
    Tc = np.minimum(T, DD); Ec = ((E == 1) & (T <= DD)).astype(float)
    G = G_study(Tc, Ec, hold1[tr])
    gchk = float(np.abs(G(np.arange(0, DD + 1.0)) - censor_G(Tc, Ec, np.ones(len(Tc)), np.arange(0, DD + 1.0))).max())
    y, v = ipcw_weights(Tc, Ec, DD, G)
    c = logit_fit(A, y, v, LAM1)
    R1['ipcw_clf'][te] = c.decision_function(B)
    t_cut, e_cut = use1.labels(Dtr, DD); a0 = Dtr.age0.values
    removed = (E == 0) & (T < DD)
    va = weights_age(t_cut, a0, removed, t_cut)
    ca = logit_fit(A, y, va, LAM1)
    R1['ipcw_clf_age'][te] = ca.decision_function(B)
    LOGD[f'use1_fold{f}'] = dict(n_train=int(len(tr)), events_by_dd=int(y.sum()), zero_weight=int((v == 0).sum()),
                                 w_max=float(v.max()), w_sum=float(v.sum()), G_fed_vs_pooled_maxdiff=gchk,
                                 min_G=float(G(np.array([float(DD)]))[0]), w_age_max=float(va.max()))
    print('use1 fold', f, LOGD[f'use1_fold{f}'], round(time.time() - T0), 's', flush=True)

S = use2.build(D, P['use2']['landmark'], P['use2']['features'])
H = S['H']; T2 = S['T']; E2 = S['e']; m2 = len(T2)
X = np.hstack([S['Xc'], S['Xr']]); Xr = S['Xr']
early = (E2 == 0) & (T2 < H)
R2 = {'ipcw_clf': np.full(m2, np.nan), 'ipcw_clf_age': np.full(m2, np.nan), 'removal': np.full(m2, np.nan)}
LAMS = {}


def tune_and_fit(A_all, tr, te, ylab, wfun, name, f):
    inner = S['inner'][tr]; loss = np.zeros(len(GRID))
    for k in range(3):
        itr, iva = tr[inner != k], tr[inner == k]
        Ak, Vk, _ = lib.prep_fed(A_all[itr], A_all[iva], S['hold'][itr])
        y_tr, v_tr, y_va, v_va = wfun(itr, iva)
        for gi, lam in enumerate(GRID):
            c = logit_fit(Ak, y_tr, v_tr, lam)
            loss[gi] += wlogloss(c, Vk, y_va, v_va)
    lam = float(GRID[int(np.argmin(loss))]); LAMS[f'{f}|{name}'] = lam
    As, Bs, _ = lib.prep_fed(A_all[tr], A_all[te], S['hold'][tr])
    y_tr, v_tr, _, _ = wfun(tr, te[:0])
    c = logit_fit(As, y_tr, v_tr, lam)
    return c.predict_proba(Bs)[:, 1], lam, loss.tolist()


def w_study(itr, iva):
    G = G_study(T2[itr], E2[itr], S['hold'][itr])
    y1, v1 = ipcw_weights(T2[itr], E2[itr], H, G); y2, v2 = ipcw_weights(T2[iva], E2[iva], H, G)
    return y1, v1, y2, v2


def w_age(itr, iva):
    t = S['t']; a = S['a']
    def G(at):
        return lib.delayed_entry_km(t[itr], early[itr].astype(int), a[itr], at)
    out = []
    for idx in (itr, iva):
        y = ((E2[idx] == 1) & (T2[idx] <= H)).astype(float)
        g = G(t[idx]) / np.maximum(G(a[idx]), 1e-12)
        out += [y, np.where(early[idx], 0.0, 1.0 / np.maximum(g, GFLOOR))]
    return out


def w_removal(itr, iva):
    return early[itr].astype(float), np.ones(len(itr)), early[iva].astype(float), np.ones(len(iva))


for f in range(5):
    tr = np.where(S['fold'] != f)[0]; te = np.where(S['fold'] == f)[0]
    for name, A_all, wf in (('ipcw_clf', X, w_study), ('ipcw_clf_age', X, w_age), ('removal', Xr, w_removal)):
        p, lam, loss = tune_and_fit(A_all, tr, te, None, wf, name, f)
        R2[name][te] = p
        print('use2 fold', f, name, 'lam', lam, round(time.time() - T0), 's', flush=True)
    G = G_study(T2[tr], E2[tr], S['hold'][tr])
    y, v = ipcw_weights(T2[tr], E2[tr], H, G)
    LOGD[f'use2_fold{f}'] = dict(n_train=int(len(tr)), events_by_H=int(y.sum()), zero_weight=int((v == 0).sum()),
                                 w_max=float(v.max()), min_G=float(G(np.array([H]))[0]))

np.savez(os.path.join(OUT, 'fits.npz'), **{f'use1_{k}': v for k, v in R1.items()}, **{f'use2_{k}': v for k, v in R2.items()})
json.dump(dict(log=LOGD, lams=LAMS, n_use1=int(n), n_use2=int(m2), early_leavers=int(early.sum()),
               failures_by_H=int(((E2 == 1) & (T2 <= H)).sum()), runtime_s=round(time.time() - T0, 1)),
          open(os.path.join(OUT, 'fits_meta.json'), 'w'), indent=1)
print('done', round(time.time() - T0, 1), 's')
