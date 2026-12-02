import numpy as np, pandas as pd
import lib, use1
from data import panel

CENTRES = use1.CENTRES
END = 181
GRID = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
ERR = [5, 187, 188, 197, 198, 199]


def at_risk(D, L):
    ok = ((D.event.values == 0) & (D.last_day.values >= L)) | ((D.event.values == 1) & (D.exit_day.values > L))
    return D[ok].reset_index(drop=True)


def readout_features(D, L, fset='A'):
    P = panel(D.serial_number.values, L).sort_values(['serial_number', 'day'])
    g = P.groupby('serial_number')
    last = g.last(); first = g.first()
    last = last.reindex(D.serial_number.values); first = first.reindex(D.serial_number.values)
    F = {}
    for k in ERR:
        c = f'smart_{k}_raw'
        v1 = last[c].values.astype(float); v0 = first[c].values.astype(float)
        v1 = np.where(v1 < 0, np.nan, v1); v0 = np.where(v0 < 0, np.nan, v0)
        F[f'lvl_{k}'] = np.log1p(v1)
        F[f'grow_{k}'] = np.log1p(np.maximum(v1 - v0, 0))
    sec = np.nan_to_num(last['smart_5_raw'].values) + np.nan_to_num(last['smart_197_raw'].values) + np.nan_to_num(last['smart_198_raw'].values)
    F['any_sector'] = (sec > 0).astype(float)
    tmp = P[['serial_number', 'smart_194_raw']].copy(); tmp.loc[(tmp.smart_194_raw <= 0) | (tmp.smart_194_raw > 80), 'smart_194_raw'] = np.nan
    F['temp_mean'] = tmp.groupby('serial_number').smart_194_raw.mean().reindex(D.serial_number.values).values
    F['temp_last'] = np.where((last['smart_194_raw'].values > 0) & (last['smart_194_raw'].values <= 80), last['smart_194_raw'].values, np.nan)
    if fset == 'B':
        for k in (12, 241, 242):
            c = f'smart_{k}_raw'
            F[f'rate_{k}'] = np.log1p(np.maximum(last[c].values - first[c].values, 0) / max(L, 1))
    return pd.DataFrame(F)


def build(D, L, fset='A'):
    C = at_risk(D, L)
    cats = {'model0': sorted(C.model0.unique()), 'mfr': sorted(C.mfr.unique())}
    Xc = use1.design(C, cats)
    Fr = readout_features(C, L, fset)
    a = C.age0.values + L + 1.0
    t = C.age0.values + C.exit_day.values + 1.0
    e = C.event.values.astype(float)
    T = (C.exit_day.values - L).astype(float)
    return dict(D=C, Xc=Xc, Xr=Fr.values.astype(float), rcols=list(Fr.columns), a=a, t=t, e=e, T=T, H=float(END - L),
                hold=pd.Categorical(C.dc0.values, categories=CENTRES).codes,
                inner=((C.h.values // 15) % 3), fold=C.fold.values, L=L)


def _prep(A, B, holder, w, central):
    if central:
        return lib.prep_central(A, B, w)[:2]
    return lib.prep_fed(A, B, holder, w)[:2]


def tuned(A, B, t, e, a, w, inner, holder, central, fixed, tune=True, grid=GRID, lam=None):
    if tune and lam is None:
        nll = np.zeros(len(grid))
        for k in range(3):
            tr, va = inner != k, inner == k
            hk = None if holder is None else holder[tr]
            Ak, Vk = _prep(A[tr], A[va], hk, w[tr], central)
            th = None
            # Warm-start from strongest to weakest penalty and accumulate held-out likelihood.
            for gi in range(len(grid) - 1, -1, -1):
                th = lib.fit(lib.make_parts(Ak, t[tr], e[tr], a[tr], w[tr], hk), grid[gi], theta0=th)
                nll[gi] += lib.nll_grad(th, Vk, t[va], e[va], a[va], w[va])[0]
        lam = float(grid[int(np.argmin(nll))])
    As, Bs = _prep(A, B, holder, w, central)
    out = {}
    if lam is not None:
        out['tuned'] = lib.fit(lib.make_parts(As, t, e, a, w, holder), lam)
    out['fixed'] = lib.fit(lib.make_parts(As, t, e, a, w, holder), fixed)
    return out, lam, Bs


def crossfit(S, fixed, w=None, arms=('fed', 'pooled', 'cfg', 'one', 'sm'), seed=20261023, lams=None, tune=True):
    n = len(S['t']); w = np.ones(n) if w is None else w
    X = np.hstack([S['Xc'], S['Xr']]); Xc = S['Xc']
    R = {}; LAM = {}; TH = {}
    for f in range(5):
        tr = np.where((S['fold'] != f) & (w > 0))[0]; te = np.where(S['fold'] == f)[0]
        args = lambda idx: (S['t'][idx], S['e'][idx], S['a'][idx], w[idx], S['inner'][idx])
        def run(name, A, idx, holder, central):
            lam0 = None if lams is None else lams.get((f, name))
            out, lam, Bs = tuned(A[idx], A[te], *args(idx), holder, central, fixed, tune=tune, lam=lam0)
            LAM[(f, name)] = lam
            for kind, th in out.items():
                r = lib.cond_risk(th, Bs, S['a'][te], S['H'])
                R.setdefault(f'{name}|{kind}', np.full(n, np.nan))[te] = r
                TH[(f, name, kind)] = th
        if 'fed' in arms:
            run('fed', X, tr, S['hold'][tr], False)
        if 'pooled' in arms:
            run('pooled', X, tr, None, True)
        if 'cfg' in arms:
            run('cfg', Xc, tr, S['hold'][tr], False)
        for j, c in enumerate(CENTRES):
            if 'one' in arms:
                run(f'one_{c}', X, tr[S['hold'][tr] == j], None, True)
            if 'sm' in arms:
                nj = int((S['hold'][tr] == j).sum())
                pick = np.sort(np.random.default_rng([seed, S['L'], f, j]).choice(len(tr), nj, replace=False))
                run(f'sm_{c}', X, tr[pick], None, True)
    return R, LAM, TH


def order_of(r, S):
    return np.lexsort((S['D'].h.values, -r))


def captures(S, R, b, W=None, H=None, mask=None):
    H = S['H'] if H is None else H
    Sv = lib.Surv(S['T'], S['e'])
    Ws = np.ones((1, len(S['T']))) if W is None else W
    if mask is not None:
        Ws = Ws * mask[None, :]
    out = {}
    fm = [(S['fold'] == f).astype(float) for f in range(5)]
    orders = {k: [np.where(S['fold'] == f)[0][order_of(r[S['fold'] == f], {'D': S['D'].iloc[np.where(S['fold'] == f)[0]]})] for f in range(5)]
              for k, r in R.items()}
    for k in R:
        vals = []
        for w in Ws:
            sel = np.zeros(len(w), bool)
            for f, o in enumerate(orders[k]):
                sel |= lib.sel_top(o, w * fm[f], b)
            vals.append(lib.km_capture(Sv, sel, w, H))
        out[k] = np.array(vals)
    return out


def lists(S, r, b):
    o = [np.where(S['fold'] == f)[0][order_of(r[S['fold'] == f], {'D': S['D'].iloc[np.where(S['fold'] == f)[0]]})] for f in range(5)]
    sel = np.zeros(len(r), bool); w = np.ones(len(r))
    for f, oo in enumerate(o):
        sel |= lib.sel_top(oo, w * (S['fold'] == f), b)
    return sel
