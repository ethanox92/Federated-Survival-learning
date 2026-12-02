import os, sys, types
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c_common as C

_path = os.path.join(C.FULL, 'vendor', 'r12', 'code', 'r12lib.py')
_ns = {'__file__': _path, '__name__': 'r12lib'}
exec(compile(open(_path).read(), _path, 'exec'), _ns)
_stray = os.path.join(C.FULL, 'vendor', 'r12', 'out')
if os.path.isdir(_stray) and not os.listdir(_stray): os.rmdir(_stray)
Q = types.SimpleNamespace(**{k: v for k, v in _ns.items() if not k.startswith('__')})
L, Hn = _ns['L'], _ns['Hn']; X = Hn.X
G2OUT = os.path.join(C.J, 'capture_and_workload', 'trucks', 'out')
R12OUT = os.path.join(C.J, 'readouts_and_calibration', 'r1r2', 'out')
GRID, K10, H, B0, NS = L.GRID, L.K10, L.H, L.B0, L.NS
CTX = dict(i=None, k=None); FAILS = []; _LABELS = []; _CALL = [0]


def _label_next():
    j = _CALL[0]; _CALL[0] += 1
    if j < len(_LABELS): C.CTX_FIT.update(_LABELS[j])


def set_labels(arms, ks=None, Ks=4):
    _LABELS.clear(); _CALL[0] = 0
    for f in range(5):
        for a in arms:
            if a in ('fed70', 'fed0', 'fed30', 'feds3'): _LABELS.append(dict(fold=f, arm=a, fleet=None))
            elif a == 'single70': _LABELS.extend(dict(fold=f, arm=a, fleet=j) for j in range(10))
            elif a == 'singles3': _LABELS.extend(dict(fold=f, arm=a, fleet=j) for j in range(Ks))

_orig_fit_aft = X.fit_aft


def fit_aft_audited(X_, t, e, lam=1e-2, dist='lognormal', parts=None, theta0=None, maxiter=500):
    if parts is None: parts = [(X_, t, e)]
    n = sum(len(p[1]) for p in parts); p = parts[0][0].shape[1]
    lt = np.concatenate([q[1] for q in parts]); cold = np.r_[np.log(lt).mean() + 1.0, np.zeros(p), 0.0]
    run = lambda th0, mi: minimize(X._obj, th0, args=(parts, lam, n, dist), jac=True, method='L-BFGS-B',
                                   options={'maxiter': mi, 'gtol': 1e-9, 'ftol': 1e-13})
    return C.ladder(run, cold, theta0, maxiter, f'truck lam={lam} n={n} parts={len(parts)} warm={theta0 is not None}').x


X.fit_aft = fit_aft_audited


def _strict(a, f):
    if np.isnan(a).any(): raise C.FitFailed('NaN in tuning curve (strict argmax/argmin)')
    return int(f(a))


INADM = []


def tuned_g2_strict(Atr, t, e, inner, Ate, fleet=None):
    _label_next(); lab = dict(C.CTX_FIT); note = lambda g, why: INADM.append(dict(draw=lab.get('draw'), k=lab.get('k'), fold=lab.get('fold'), arm=lab.get('arm'), fleet=lab.get('fleet'), lam=float(GRID[g]), reason=why))
    try:
        pp = (lambda a, b, fl: Hn.prep_central(a, b)) if fleet is None else Hn.prep_fed
        m = len(t); G = len(GRID); pin = np.full((G, m), np.nan); covered = np.zeros(m, bool); bad = np.zeros(G, bool)
        for k in range(3):
            a, v = inner != k, inner == k
            if a.sum() < 5 or v.sum() < 1: continue
            fl = None if fleet is None else fleet[a]
            A, V = pp(Atr[a], Atr[v], fl); th = None; covered |= v
            for g in range(G - 1, -1, -1):
                try: th_g = Hn._fit(A, t[a], e[a], GRID[g], fl, th)
                except C.FitFailed: bad[g] = True; th = None; continue
                th = th_g; pin[g, v] = L.cond_p(th[0] + V @ th[1:-1], float(np.exp(th[-1])))
        for g in np.where(bad)[0]: note(int(g), 'inner')
        S = Hn.Surv(t[covered], e[covered]); w = np.ones(covered.sum())
        icap = np.full(G, -np.inf)
        for g in range(G):
            if not bad[g]: icap[g] = L.cap_list(S, -pin[g, covered], w)
        if np.isnan(icap).any(): raise C.FitFailed('NaN in tuning curve (strict argmax)')
        A, B = pp(Atr, Ate, fleet)
        # Try penalties in order of inner held-out capture until a final fit succeeds.
        for g in sorted((g for g in range(G) if not bad[g]), key=lambda g: (-icap[g], g)):
            try: th = Hn._fit(A, t, e, GRID[g], fleet)
            except C.FitFailed: note(g, 'final'); continue
            return th[0] + B @ th[1:-1], float(np.exp(th[-1])), float(GRID[g])
        raise C.FitFailed('no admissible penalty grid point')
    except C.FitFailed as ex:
        FAILS.append(dict(i=CTX['i'], k=CTX['k'], fleet_fit=fleet is not None, n_train=int(len(t)), events=int(np.sum(e)), arm=lab.get('arm'), fold=lab.get('fold'), fleet=lab.get('fleet'), reason=str(ex)))
        return np.full(len(Ate), np.nan), np.nan, np.nan


_orig_cens_G = _ns['cens_G']


def cens_G_safe(Atr, Ttr, Etr, Ate, Tte):
    try: return _orig_cens_G(Atr, Ttr, Etr, Ate, Tte)
    except C.FitFailed as ex:
        FAILS.append(dict(i=CTX['i'], k=CTX['k'], fleet_fit=None, n_train=int(len(Ttr)), events=int(np.sum(1 - Etr)), reason='censoring model: ' + str(ex)))
        return np.full(len(Tte), np.nan)


_ns['tuned_g2'] = tuned_g2_strict
_ns['cens_G'] = cens_G_safe

ARMS = ['fed70', 'fed0', 'fed30', 'single70', 'feds3', 'singles3']
COLS = ['fed70', 'fed0', 'fed30', 'single70', 'feds3', 'singles3', 'singles3_largest', 'single70_largest']
QUOTAS = [0.05, 0.10, 0.25, 0.40]


def arm_column_values(mu, sg, f):
    return [np.nan if (np.isnan(mu[:, j]).any() or np.isnan(sg[:, j]).any()) else f(mu[:, j], sg[:, j]) for j in range(mu.shape[1])]


def own_pair(S, w, fed, loc, fleet, K):
    (f_mu, f_sg), (mu, sg) = fed, loc
    if np.isnan(mu).any() or np.isnan(sg).any() or np.isnan(f_mu).any(): return [np.nan, np.nan]
    key = lambda a_, b_: -L.cond_p(a_, b_); m = len(f_mu)
    M = np.stack([key(mu[:, j], sg[:, j]) for j in range(K)], 1)
    def within(order_key):
        o = np.argsort(order_key, kind='stable'); sel = Hn.sel_within(o, w, B0, fleet)
        return float(Hn.km_capture(S, sel, w, np.array([H]))[0])
    return [within(key(f_mu, f_sg)), within(M[np.arange(m), fleet])]


def split_table(D, idx, fleet_r, R, G, T, E):
    n = D['n']; S = Hn.Surv(T, E); ones = np.ones(n)
    r = {'c1': Q.rvec(T, E, G['C1']), 'c2': Q.rvec(T, E, G['C2'])}
    big3 = int(np.argmax(np.bincount(D['fs']))); bigr = int(np.argmax(np.bincount(fleet_r)))
    out = {}; key = lambda mu_, sg_: -L.cond_p(mu_, sg_)
    for en in ('km', 'c1', 'c2'):
        def cap(mu, sg):
            if np.isnan(mu).any() or np.isnan(sg).any(): return np.nan
            o = Q.order_of(mu, sg)
            return L.cap_list(S, -L.cond_p(mu, sg), ones) if en == 'km' else Q.ipcw_cap(o, r[en])
        v = {}
        for a in ('fed70', 'fed0', 'fed30', 'feds3'): v[a] = cap(*R[a]) if a in R else np.nan
        for a in ('single70', 'singles3'):
            if a not in R: v[a] = v[a + '_largest'] = np.nan; continue
            mu, sg = R[a]; caps = arm_column_values(mu, sg, cap)
            v[a] = float(np.mean(caps)) if not np.isnan(caps).any() else np.nan
            v[a + '_largest'] = caps[big3 if a == 'singles3' else bigr]
        out[en] = [float(v[c]) for c in COLS]
    fr_i, fs_i = fleet_r[idx], D['fs'][idx]
    for nm, fa, la, fl, K in (('rand', 'fed70', 'single70', fr_i, K10), ('cfg', 'fed70', 'singles3', fs_i, len(D['s3_cats']))):
        out['own_' + nm] = own_pair(S, ones, R[fa], R[la], fl, K) if (fa in R and la in R) else [np.nan, np.nan]
    q = {}
    for b in QUOTAS if ('fed70' in R and 'single70' in R) else []:
        fm, fg = R['fed70']; mu, sg = R['single70']
        fedq = np.nan if np.isnan(fm).any() else L.cap_list(S, key(fm, fg), ones, b)
        cols = arm_column_values(mu, sg, lambda a_, b_: L.cap_list(S, key(a_, b_), ones, b))
        q[str(b)] = [float(fedq), float(np.mean(cols)) if not np.isnan(cols).any() else np.nan]
    out['quota'] = q
    ev = (E == 1) & (T <= Q.H)
    out['minG'] = [float(np.nanmin(G['C1'][ev])), float(np.nanmin(G['C2'][ev]))]
    return out


def truck_split(D, i, k, idx=None, fleet_r=None, arms=ARMS, fold_seed=None):
    n = D['n']; sd = C.truck_seeds(i, k); CTX.update(i=i, k=k)
    if idx is None: idx = np.sort(np.random.default_rng(sd['resample']).integers(0, n, n))
    if fleet_r is None: fleet_r = Hn.random_fleets(n, K10, sd['fleet'])
    fs_ = sd['fold'] if fold_seed is None else fold_seed
    set_labels(arms); C.CTX_FIT.update(draw=i, k=k, seed=fs_); del INADM[:]
    fo = Hn.folds(n, fs_)[idx]; inn = Hn.inner_folds(n, fs_, L.P['seeds']['inner_base'])[idx]
    T, E = D['T'][idx], D['E'][idx]
    R, LAM, G = Q.crossfit(D, fo, inn, idx, fleet_r[idx], D['fs'][idx], arms, T, E)
    tb = split_table(D, idx, fleet_r, R, G, T, E)
    tb['lam'] = {a: [float(x) for x in v] for a, v in LAM.items()}
    tb['inadmissible'] = list(INADM); tb['unavailable_cells'] = [dict(f) for f in FAILS if f.get('i') == i and f.get('k') == k]
    return tb, (R, G, idx, fleet_r)
