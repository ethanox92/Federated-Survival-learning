import os, sys, hashlib, json
import numpy as np, pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c_common as C
VD = os.path.join(C.FULL, 'vendor', 'drives', 'code')
sys.path.insert(0, VD)
import lib, use1, use2
import data
data.CACHE = str(C.fleetpaths.get("backblaze_cache"))
from data import drives
P = json.load(open(os.path.join(VD, 'settings.json')))
U2 = P['use2']; CEN = use1.CENTRES
REC_OUT = os.path.join(C.J, 'drive_capture', 'fixed', 'out', 'eval')
V94 = os.path.join(C.J, 'validation', 'drives_posthoc', 'out')
BUDGETS = U2['budgets']
CTX = dict(i=None); FAILS = []; _LABELS = []; _CALL = [0]


def _label_next():
    j = _CALL[0]; _CALL[0] += 1
    if j < len(_LABELS): C.CTX_FIT.update(_LABELS[j])


def set_labels(arms, seed=None):
    _LABELS.clear(); _CALL[0] = 0; C.CTX_FIT.update(seed=seed, k=None)
    for f in range(5):
        for a in ('fed', 'pooled', 'cfg'):
            if a in arms: _LABELS.append(dict(fold=f, arm=a, fleet=None))
        for c in CEN:
            if 'one' in arms: _LABELS.append(dict(fold=f, arm=f'one_{c}', fleet=None))
            if 'sm' in arms: _LABELS.append(dict(fold=f, arm=f'sm_{c}', fleet=None))

_orig_fit = lib.fit


def fit_audited(parts, lam, theta0=None, maxiter=1000, log=None):
    n = sum(p[4].sum() for p in parts); cold = lib.start_value(parts)

    def run(th0, mi):
        def f(th): return lib._obj(th, parts, lam, n)
        return minimize(f, th0, jac=True, method='L-BFGS-B', options={'maxiter': mi, 'gtol': 1e-9, 'ftol': 1e-13, 'maxls': 50})
    r = C.ladder(run, cold, theta0, maxiter, 'drive')
    if log is not None: log.update(nit=int(r.nit), ok=bool(r.success), msg=str(r.message))
    return r.x


lib.fit = fit_audited


def _strict(a, f):
    if np.isnan(a).any(): raise C.FitFailed('NaN in tuning curve (strict argmin)')
    return int(f(a))


INADM = []


def tuned_strict(A, B, t, e, a, w, inner, holder, central, fixed, tune=True, grid=use2.GRID, lam=None):
    _label_next(); lab = dict(C.CTX_FIT)
    note = lambda gi, why: INADM.append(dict(draw=lab.get('seed'), fold=lab.get('fold'), arm=lab.get('arm'), lam=float(grid[gi]), reason=why))
    As, Bs = use2._prep(A, B, holder, w, central)
    out = {}
    def final(l):
        out['tuned'] = lib.fit(lib.make_parts(As, t, e, a, w, holder), l)
    if tune and lam is None:
        nll = np.zeros(len(grid)); bad = np.zeros(len(grid), bool)
        for k in range(3):
            tr, va = inner != k, inner == k
            hk = None if holder is None else holder[tr]
            Ak, Vk = use2._prep(A[tr], A[va], hk, w[tr], central)
            th = None
            for gi in range(len(grid) - 1, -1, -1):
                try: th_g = lib.fit(lib.make_parts(Ak, t[tr], e[tr], a[tr], w[tr], hk), grid[gi], theta0=th)
                except C.FitFailed: bad[gi] = True; th = None; continue
                th = th_g; nll[gi] += lib.nll_grad(th, Vk, t[va], e[va], a[va], w[va])[0]
        for gi in np.where(bad)[0]: note(int(gi), 'inner')
        if np.isnan(nll[~bad]).any(): raise C.FitFailed('NaN in tuning curve (strict argmin)')
        for gi in sorted((g for g in range(len(grid)) if not bad[g]), key=lambda g: (nll[g], g)):
            try: final(grid[gi]); lam = float(grid[gi]); break
            except C.FitFailed: note(gi, 'final')
        if lam is None: raise C.FitFailed('no admissible penalty grid point')
    elif lam is not None:
        final(lam)
    try: out['fixed'] = lib.fit(lib.make_parts(As, t, e, a, w, holder), fixed)
    except C.FitFailed: pass
    return out, lam, Bs


use2.tuned = tuned_strict


def record_h(serials): return np.array([int(hashlib.sha256(s.encode()).hexdigest()[:12], 16) for s in serials])
def salted_h(serials, salt): return np.array([int(hashlib.sha256(f'{salt}|{s}'.encode()).hexdigest()[:12], 16) for s in serials])
def folds_from_h(h): return (h // 3) % 5, (h // 15) % 3


def load_eval():
    D = drives('eval'); S0 = use2.build(D, U2['landmark'], U2['features'])
    pos = pd.Series(np.arange(len(D)), index=D.serial_number.values)
    return D, S0, pos


TAKE = ('Xc', 'Xr', 'a', 't', 'e', 'T', 'hold', 'inner', 'fold')


def resample_plan(D, S0, pos, i):
    sd = C.drive_seeds(i)
    w = lib.strat_boot(D.dc0.values, 1, sd['weights'])[0].astype(float)
    w2 = w[pos.loc[S0['D'].serial_number.values].values]
    idx = np.repeat(np.arange(len(w2)), w2.astype(int))
    fold, inner = folds_from_h(salted_h(S0['D'].serial_number.values, sd['salt']))
    return dict(w=w, w2=w2, idx=idx, fold=fold, inner=inner)


def take(S0, idx, fold=None, inner=None):
    S = dict(S0)
    for k in TAKE: S[k] = S0[k][idx]
    if fold is not None: S['fold'] = fold[idx]; S['inner'] = inner[idx]
    S['D'] = S0['D'].iloc[idx].reset_index(drop=True)
    return S


def groups_crossfit(S, groups=('fed', 'cfg', 'one'), lams=None, w=None):
    R, LAM, fail = {}, {}, []
    for g in groups:
        try:
            set_labels((g,), seed=CTX['i'])
            Rg, Lg, _ = use2.crossfit(S, U2['fixed_ridge'], w=w, arms=(g,), lams=lams, tune=True)
            R.update({k: v for k, v in Rg.items() if k.endswith('|tuned')}); LAM.update(Lg)
        except C.FitFailed as ex:
            fail.append(dict(i=CTX['i'], group=g, reason=str(ex)))
    return R, LAM, fail


def F_aj(T, inv, uT, cause, w, iH):
    d1 = np.bincount(inv, w * (cause == 1), len(uT)); d2 = np.bincount(inv, w * (cause == 2), len(uT))
    c = np.bincount(inv, w, len(uT)); Y = np.cumsum(c[::-1])[::-1]; Ys = np.where(Y > 0, Y, 1)
    s = np.cumprod(np.where(Y > 0, 1 - (d1 + d2) / Ys, 1.0)); sb = np.concatenate([[1.0], s[:-1]])
    return float(np.cumsum(sb * np.where(Y > 0, d1 / Ys, 0.0))[iH])


def d7_values(S, R, w, keys, b=0.02):
    T, E, H = S['T'], S['e'], S['H']; early = (E == 0) & (T < H); cause = np.where(E == 1, 1, np.where(early, 2, 0))
    uT, inv = np.unique(T, return_inverse=True); iH = np.searchsorted(uT, H, side='right') - 1
    strata = S['D'].dc0.values + '|' + S['D'].model0.values
    comp = lib.Surv(T, (cause > 0).astype(float))
    def cap_with(Fn, sel):
        bb = (w * sel).sum() / w.sum(); F1 = Fn(w * sel); F0 = Fn(w * ~sel); den = bb * F1 + (1 - bb) * F0
        return float(bb * F1 / den) if den > 0 else np.nan
    out = {}
    for k in keys:
        sel = use2.lists(S, R[k], b)
        out[k] = dict(rf=cap_with(lambda ww: float(comp.km_event(ww, H)[0]), sel),
                      aj=cap_with(lambda ww: F_aj(T, inv, uT, cause, ww, iH), sel),
                      ipcw_cm=float(lib.ipcw_capture(T, E, sel, w, H, strata)))
    return out


def draw_statistics(S, R, w=None):
    m = len(S['T']); w = np.ones(m) if w is None else w
    out = dict(caps={}, within={}, d7={})
    for b in BUDGETS:
        c = use2.captures(S, R, b, w[None, :]); out['caps'][str(b)] = {k: float(v[0]) for k, v in c.items()}
    for j, c in enumerate(CEN):
        ks = ('fed|tuned', f'one_{c}|tuned')
        if not all(k in R for k in ks): continue
        mk = (S['hold'] == j).astype(float)
        v = use2.captures(S, {k: R[k] for k in ks}, U2['budget_primary'], w[None, :], mask=mk)
        out['within'][c] = {k: float(x[0]) for k, x in v.items()}
    keys = [k for k in R if k.endswith('|tuned') and (k.startswith('fed') or k.startswith('one_'))]
    try: out['d7'] = d7_values(S, R, w, keys)
    except Exception as ex: out['d7_error'] = repr(ex)
    return out
