import sys
from pathlib import Path
if "fleetpaths" not in sys.modules:
    project = next(parent for parent in Path(__file__).resolve().parents if (parent / "scripts" / "fleetpaths.py").is_file())
    sys.path.insert(0, str(project / "scripts"))
import fleetpaths
import json, os, sys, types, hashlib
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    assert os.environ.get(_v) == '1', f'{_v} must be 1'
import numpy as np, pandas as pd
from scipy.special import log_ndtr

HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
OUT = os.path.join(BASE, 'out'); PAPER = os.path.dirname(os.path.dirname(BASE))
T6 = str(fleetpaths.get("scania_prepared"))
if 'shared.data' not in sys.modules:
    stub = types.ModuleType('shared'); stub_d = types.ModuleType('shared.data')
    stub_d.load = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('not used'))
    stub.data = stub_d; sys.modules['shared'] = stub; sys.modules['shared.data'] = stub_d
sys.path.insert(0, os.path.join(BASE, 'vendor', 'list', 'vendor')); sys.path.insert(0, os.path.join(BASE, 'vendor', 'list'))
import harness as Hn
X = Hn.X
P = json.load(open(os.path.join(BASE, 'vendor', 'list', 'PROTOCOL.json')))['settings']
GRID = P['ridge']['grid']; NS = P['seeds']['n_fold_seeds']; K10 = P['fleets']['K']
H = float(P['measure']['H']); B0 = P['measure']['budget']; AGE = float(P['features']['age'])
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
pct = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def load(role):
    split = pd.read_csv(os.path.join(T6, 'splits', 'split.csv'))
    ids = split.loc[split.role == role, ['vehicle_id', 'fleet_random', 'fleet_spec3']]
    tte = pd.read_parquet(os.path.join(T6, 'data', 'tte.parquet')).merge(ids, on='vehicle_id').sort_values('vehicle_id').reset_index(drop=True)
    specs = pd.read_parquet(os.path.join(T6, 'data', 'specs.parquet')).merge(ids[['vehicle_id']], on='vehicle_id').set_index('vehicle_id').loc[tte.vehicle_id].reset_index()
    ro = pd.read_parquet(os.path.join(T6, 'data', 'readouts.parquet'), filters=[('vehicle_id', 'in', ids.vehicle_id.tolist())])
    vids = tte.vehicle_id.values
    Xs = Hn.spec_X(specs).values.astype(float)
    F, _ = X.readout_features(ro, vids, AGE); F = F.drop(columns=Hn.DROP_RO); del ro
    D = dict(role=role, vids=vids, A0=Xs, A70=np.hstack([Xs, F.values.astype(float)]),
             T=tte.length_of_study_time_step.values.astype(float), E=tte.in_study_repair.values.astype(float))
    cats = sorted(pd.unique(tte.fleet_spec3)); D['fs'] = np.array([cats.index(c) for c in tte.fleet_spec3]); D['s3_cats'] = cats
    D['n'] = len(vids); D['fr'] = Hn.random_fleets(D['n'], K10, P['seeds']['fleet'])
    return D


def cond_p(mu, sg, a=AGE, h=H):
    z_h = (np.log(h) - mu) / sg; z_a = (np.log(a) - mu) / sg
    return -np.expm1(log_ndtr(-z_h) - log_ndtr(-z_a))


def p_by(mu, sg, h=H):
    from scipy.special import ndtr
    return ndtr((np.log(h) - mu) / sg)


def cap_list(S, key, w, b=B0):
    return float(Hn.km_capture(S, Hn.sel_top(np.argsort(key, kind='stable'), w, b), w, np.array([H]))[0])


def tuned_fit2(Atr, t, e, inner, Ate, fleet=None):
    pp = (lambda a, b, fl: Hn.prep_central(a, b)) if fleet is None else Hn.prep_fed
    nll = np.zeros(len(GRID)); m = len(t)
    pin = np.full((len(GRID), m), np.nan)
    for k in range(3):
        a, v = inner != k, inner == k
        if a.sum() < 5 or v.sum() < 1: continue
        fl = None if fleet is None else fleet[a]
        A, V = pp(Atr[a], Atr[v], fl); th = None
        for g in range(len(GRID) - 1, -1, -1):
            th = Hn._fit(A, t[a], e[a], GRID[g], fl, th); nll[g] += Hn._nll(th, V, t[v], e[v])
            pin[g, v] = cond_p(th[0] + V @ th[1:-1], float(np.exp(th[-1])))
    ok = ~np.isnan(pin[0]); S = Hn.Surv(t[ok], e[ok]); w = np.ones(ok.sum())
    icap = np.array([cap_list(S, -pin[g, ok], w) for g in range(len(GRID))])
    lam_rec = float(GRID[int(np.argmin(nll))]); lam_g2 = float(GRID[int(np.argmax(icap))])
    A, B = pp(Atr, Ate, fleet); out = dict(inner_capture=icap.tolist(), inner_nll=nll.tolist())
    th = Hn._fit(A, t, e, lam_rec, fleet); out['rec'] = (th[0] + B @ th[1:-1], float(np.exp(th[-1])), lam_rec)
    if lam_g2 == lam_rec: out['g2'] = out['rec']
    else:
        th = Hn._fit(A, t, e, lam_g2, fleet); out['g2'] = (th[0] + B @ th[1:-1], float(np.exp(th[-1])), lam_g2)
    return out


def crossfit2(D, fold_seed, arms):
    n = D['n']; T, E = D['T'], D['E']; fo = Hn.folds(n, fold_seed); inn = Hn.inner_folds(n, fold_seed, P['seeds']['inner_base'])
    fr, fs, A70 = D['fr'], D['fs'], D['A70']; Ks = len(D['s3_cats'])
    R = {}; LAM = {}; INNER = {}

    def put(name, te, r, col=None, shape=()):
        for rule in ('rec', 'g2'):
            k = (name, rule)
            if k not in R: R[k] = (np.full((n,) + shape, np.nan), np.full((n,) + shape, np.nan))
            mu, sg, lam = r[rule]
            if col is None: R[k][0][te] = mu; R[k][1][te] = sg
            else: R[k][0][te, col] = mu; R[k][1][te, col] = sg
            LAM.setdefault(k, []).append(lam)
        INNER.setdefault(name, []).append(dict(capture=r['inner_capture'], nll=r['inner_nll']))

    for f in range(5):
        tr, te = fo != f, fo == f
        if 'fed70' in arms: put('fed70', te, tuned_fit2(A70[tr], T[tr], E[tr], inn[tr], A70[te], fleet=fr[tr]))
        if 'single70' in arms:
            for j in range(K10):
                mj = tr & (fr == j)
                put('single70', te, tuned_fit2(A70[mj], T[mj], E[mj], inn[mj], A70[te]), col=j, shape=(K10,))
        if 'feds3' in arms: put('feds3', te, tuned_fit2(A70[tr], T[tr], E[tr], inn[tr], A70[te], fleet=fs[tr]))
        if 'singles3' in arms:
            for j in range(Ks):
                mj = tr & (fs == j)
                if mj.sum() < 20: continue
                put('singles3', te, tuned_fit2(A70[mj], T[mj], E[mj], inn[mj], A70[te]), col=j, shape=(Ks,))
    return R, LAM, INNER
