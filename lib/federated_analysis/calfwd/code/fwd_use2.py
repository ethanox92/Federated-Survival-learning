import numpy as np, pandas as pd
from common import *
import ladder
from ladder import NumericalFailure


def readout_features_panel(D, Pn, fset='A'):
    ERR = use2.ERR
    Pn = Pn.sort_values(['serial_number', 'day'])
    g = Pn.groupby('serial_number')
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
    tmp = Pn[['serial_number', 'smart_194_raw']].copy(); tmp.loc[(tmp.smart_194_raw <= 0) | (tmp.smart_194_raw > 80), 'smart_194_raw'] = np.nan
    F['temp_mean'] = tmp.groupby('serial_number').smart_194_raw.mean().reindex(D.serial_number.values).values
    F['temp_last'] = np.where((last['smart_194_raw'].values > 0) & (last['smart_194_raw'].values <= 80), last['smart_194_raw'].values, np.nan)
    return pd.DataFrame(F)


def cats_of(R):
    return {'model0': sorted(R.model0.unique()), 'mfr': sorted(R.mfr.unique())}


def _tab(R, cats, Fr, a, t, e, T, H, L, pos):
    return dict(D=R.reset_index(drop=True), pos=np.asarray(pos), Xc=use1.design(R, cats), Xr=Fr.values.astype(float), rcols=list(Fr.columns),
                a=a, t=t, e=e, T=T, H=H, hold=pd.Categorical(R.dc0.values, categories=CEN).codes, inner=R.inner.values, fold=R.fold.values, L=L, cats=cats)


def build_train(C, view, s, mode, outcomes=None):
    fd = C.fail_day.values
    el = C.present30.values & ~((fd >= 0) & (fd <= L0)) & C.age0.notna().values
    pos = np.where(el)[0]; R = C.iloc[pos]; fdr = fd[pos]
    if mode == 'fwd':
        e = (fdr >= 0).astype(float); exit_day = np.where(fdr >= 0, fdr, R.last_seen.values).astype(float)
    elif mode == 'retro':
        O = outcomes.loc[R.serial_number.values]
        e = O.event.values.astype(float); exit_day = O.exit_day.values.astype(float)
    else:
        raise ValueError(mode)
    cats = cats_of(R)
    Fr = readout_features_panel(R, view.panel(R.serial_number.values, 0, L0))
    return _tab(R, cats, Fr, R.age0.values + L0 + 1.0, R.age0.values + exit_day + 1.0, e, exit_day - L0, None, L0, pos)


def build_score(C, view, s, cats, window=None):
    el = C.present_s.values & (C.fail_day.values < 0) & C.age0.notna().values
    pos = np.where(el)[0]; R = C.iloc[pos]
    lo, hi = window if window else (s - 30, s)
    Fr = readout_features_panel(R, view.panel(R.serial_number.values, lo, hi))
    return _tab(R, cats, Fr, R.age0.values + s + 1.0, None, None, None, float(END - s), s, pos)


def attach_outcomes(S, O):
    X = O.loc[S['D'].serial_number.values]
    S['e'] = X.event.values.astype(float); S['T'] = (X.exit_day.values - S['L']).astype(float)
    S['t'] = S['D'].age0.values + X.exit_day.values + 1.0
    return S


def tuned_strict(A, B, t, e, a, w, inner, holder, central, fixed, tune=True, grid=GRID, lam=None, fixed_fit=True):
    LF = ladder.ladder_fit
    ctx = ladder.STATE['context']
    As, Bs = use2._prep(A, B, holder, w, central)
    out = {}
    if tune and lam is None:
        nll = np.zeros(len(grid)); adm = np.ones(len(grid), bool)
        for k in range(3):
            tr, va = inner != k, inner == k
            hk = None if holder is None else holder[tr]
            Ak, Vk = use2._prep(A[tr], A[va], hk, w[tr], central)
            th = None
            for gi in range(len(grid) - 1, -1, -1):
                try:
                    th = LF(lib.make_parts(Ak, t[tr], e[tr], a[tr], w[tr], hk), grid[gi], theta0=th)
                except NumericalFailure:
                    if adm[gi]:
                        ladder.INADMISSIBLE.append(dict(context=ctx, grid=gi, lam=grid[gi], reason='inner'))
                    adm[gi] = False; th = None
                    continue
                v = lib.nll_grad(th, Vk, t[va], e[va], a[va], w[va])[0]
                if not np.isfinite(v):
                    if adm[gi]:
                        ladder.INADMISSIBLE.append(dict(context=ctx, grid=gi, lam=grid[gi], reason='inner (non-finite criterion)'))
                    adm[gi] = False; continue
                nll[gi] += v
        chosen = None
        while adm.any():
            gi = int(np.flatnonzero(adm)[np.argmin(nll[adm])])
            try:
                th_final = LF(lib.make_parts(As, t, e, a, w, holder), grid[gi])
            except NumericalFailure:
                ladder.INADMISSIBLE.append(dict(context=ctx, grid=gi, lam=grid[gi], reason='final'))
                adm[gi] = False; continue
            chosen = gi; out['tuned'] = th_final; break
        if chosen is None:
            raise NumericalFailure(f'no admissible penalty ({ctx})')
        lam = float(grid[chosen])
    elif lam is not None:
        out['tuned'] = LF(lib.make_parts(As, t, e, a, w, holder), lam)
    if fixed_fit:
        try:
            out['fixed'] = LF(lib.make_parts(As, t, e, a, w, holder), fixed)
        except NumericalFailure:
            pass
    return out, lam, Bs


def crossfit_forward(Str, Ssc, arms=('fed', 'pooled', 'cfg', 'one', 'sm'), sm_rng=None, lams=None, tune=True, fixed_fit=True, quiet=True):
    n = len(Ssc['a']); R = {}; LAM = {}; TH = {}; FAIL = []
    Xtr = np.hstack([Str['Xc'], Str['Xr']]); Xsc = np.hstack([Ssc['Xc'], Ssc['Xr']])
    for f in range(5):
        tr = np.where(Str['fold'] != f)[0]; te = np.where(Ssc['fold'] == f)[0]
        def args(idx):
            return (Str['t'][idx], Str['e'][idx], Str['a'][idx], np.ones(len(idx)), Str['inner'][idx])
        def run(name, Atr, Asc, idx, holder, central):
            ladder.STATE['context'] = f'{name}|fold{f}'
            lam0 = None if lams is None else lams.get((f, name))
            try:
                out, lam, Bs = tuned_strict(Atr[idx], Asc[te], *args(idx), holder, central, FIXED, tune=tune, lam=lam0, fixed_fit=fixed_fit)
            except NumericalFailure as ex:
                FAIL.append(dict(fold=f, arm=name, n_train=int(len(idx)), events=float(Str['e'][idx].sum()), msg=str(ex)))
                for kind in (('tuned', 'fixed') if fixed_fit else ('tuned',)):
                    R.setdefault(f'{name}|{kind}', np.full(n, np.nan))
                return
            LAM[(f, name)] = lam
            for kind, th in out.items():
                r = lib.cond_risk(th, Bs, Ssc['a'][te], Ssc['H'])
                R.setdefault(f'{name}|{kind}', np.full(n, np.nan))[te] = r
                TH[(f, name, kind)] = th
        hold = Str['hold']
        if 'fed' in arms:
            run('fed', Xtr, Xsc, tr, hold[tr], False)
        if 'pooled' in arms:
            run('pooled', Xtr, Xsc, tr, None, True)
        if 'cfg' in arms:
            run('cfg', Str['Xc'], Ssc['Xc'], tr, hold[tr], False)
        for j, c in enumerate(CEN):
            if 'one' in arms:
                run(f'one_{c}', Xtr, Xsc, tr[hold[tr] == j], None, True)
            if 'sm' in arms:
                nj = int((hold[tr] == j).sum())
                pick = np.sort(sm_rng(f, j).choice(len(tr), nj, replace=False))
                run(f'sm_{c}', Xtr, Xsc, tr[pick], None, True)
    return R, LAM, TH, FAIL


def sm_rng_record(seed, L):
    return lambda f, j: np.random.default_rng([seed, L, f, j])


def sm_rng_draw(i, L=L0):
    return lambda f, j: np.random.default_rng([SM_SEED, 1000, i, L, f, j])


def concordance_use2(Ssc, R, keys):
    out = np.full((5, len(keys)), np.nan)
    for f in range(5):
        te = np.where(Ssc['fold'] == f)[0]
        K = lib.AgeC(Ssc['t'][te], Ssc['e'][te], Ssc['a'][te])
        for j, k in enumerate(keys):
            r = R[k][te]
            if np.all(np.isfinite(r)):
                out[f, j] = K.series(r)[0]
    return out
