import sys
from pathlib import Path
if "fleetpaths" not in sys.modules:
    project = next(parent for parent in Path(__file__).resolve().parents if (parent / "scripts" / "fleetpaths.py").is_file())
    sys.path.insert(0, str(project / "scripts"))
import fleetpaths
import os, sys, time, json, types
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from scipy.special import log_ndtr
from sklearn.model_selection import KFold
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    assert os.environ.get(_v) == '1'
HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE); OUT = os.path.join(BASE, 'out')
stub = types.ModuleType('shared'); stub_d = types.ModuleType('shared.data')
stub_d.load = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('not used'))
stub.data = stub_d; sys.modules['shared'] = stub; sys.modules['shared.data'] = stub_d
sys.path.insert(0, os.path.join(BASE, 'vendor', 'rank'))
import harness as hz
x2lib = hz.x2lib
T0 = time.time(); B = 2000; SEED = 20261024; C_ = 150
T4 = str(fleetpaths.get("scania_prepared"))
pct = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

split = pd.read_csv(os.path.join(T4, 'splits', 'split.csv'))
ids = split.loc[split.role == 'eval', ['vehicle_id', 'fleet_random', 'fleet_spec3']]
tte = pd.read_parquet(os.path.join(T4, 'data', 'tte.parquet')).merge(ids, on='vehicle_id')
specs = pd.read_parquet(os.path.join(T4, 'data', 'specs.parquet')).merge(ids[['vehicle_id']], on='vehicle_id')
d = tte.merge(specs, on='vehicle_id').sort_values('vehicle_id').reset_index(drop=True).rename(columns={'length_of_study_time_step': 'T', 'in_study_repair': 'E'})
d['fold'] = -1
for k, (_, te) in enumerate(KFold(hz.N_FOLDS, shuffle=True, random_state=hz.FOLD_SEED).split(d.vehicle_id.values)): d.loc[te, 'fold'] = k
fold = d.fold.values; fl = d.fleet_random.values; FLEETS = sorted(np.unique(fl))
Tall = d['T'].values.astype(float); Eall = d['E'].values.astype(float)
SPECS = [f'Spec_{i}' for i in range(8)]
cell = d[SPECS].astype(str).agg('|'.join, axis=1).values
vc = pd.Series(cell).value_counts(); CELLS = sorted(vc[vc >= 100].index); G = len(CELLS)
ARMS = ['S1'] + [f'S1_one|{g}' for g in FLEETS]

Tc, Ec = x2lib.censor(d, C_)
MU = {a: np.full(len(d), np.nan) for a in ARMS}; SG = {a: np.full(len(d), np.nan) for a in ARMS}; fb = 0
for k in range(hz.N_FOLDS):
    tr = np.where(fold != k)[0]; te = np.where(fold == k)[0]
    r = hz._s1_fit(d, tr, te, Tc, Ec); MU['S1'][te] = -r['risk']; SG['S1'][te] = float(np.exp(r['theta'][-1]))
    for g in FLEETS:
        idx = tr[fl[tr] == g]
        rk, inf = hz._holder(d, idx, te, Tc, Ec)
        if rk is None: fb += 1; continue
        r1 = hz._s1_fit(d, idx, te, Tc, Ec); assert np.array_equal(r1['risk'], rk)
        MU[f'S1_one|{g}'][te] = -r1['risk']; SG[f'S1_one|{g}'][te] = float(np.exp(r1['theta'][-1]))
print('fits', round(time.time() - T0, 1), 's; fallbacks', fb, flush=True); assert fb == 0

masks = [cell == c for c in CELLS]


def km_surv(m, t):
    return 1 - hz.km_risk_w(Tall[m], Eall[m], np.ones(m.sum()), t)


def cond_model(mu, sg, a0, h):
    za = (np.log(a0) - mu) / sg; zh = (np.log(a0 + h) - mu) / sg
    return -np.expm1(log_ndtr(-zh) - log_ndtr(-za))


def conc(score, target):
    s = np.asarray(score); t = np.asarray(target)
    ds = np.sign(s[:, None] - s[None, :]); dt = np.sign(t[:, None] - t[None, :])
    iu = np.triu_indices(len(s), 1); ds, dt = ds[iu], dt[iu]; use = dt != 0
    if use.sum() == 0: return np.nan
    return float(np.mean(np.where(ds[use] == 0, 0.5, (ds[use] == dt[use]).astype(float))))


def spear(score, target):
    if np.ptp(score) == 0 or np.ptp(target) == 0: return 0.0
    return float(spearmanr(score, target)[0])


truth200 = np.array([1 - km_surv(m, 200.0) for m in masks])
rec_sc = {a: np.array([-MU[a][m].mean() for m in masks]) for a in ARMS}
sp_pool = spear(rec_sc['S1'], truth200); sp_avg = float(np.mean([spear(rec_sc[a], truth200) for a in ARMS[1:]]))
rng = np.random.default_rng(SEED); IDX = rng.integers(0, G, (B, G))
dB = np.array([spear(rec_sc['S1'][ix], truth200[ix]) - np.mean([spear(rec_sc[a][ix], truth200[ix]) for a in ARMS[1:]]) for ix in IDX])
gate = dict(pooled=sp_pool, avg=sp_avg, diff=sp_pool - sp_avg, diff_ci=pct(dB), record=dict(pooled=0.8071, avg=0.7121, diff=0.0950, diff_ci=[-0.0401, 0.2563]))
gate['ok'] = bool(abs(sp_pool - 0.8071) < 5e-5 and abs(sp_avg - 0.7121) < 5e-5 and np.allclose(gate['diff_ci'], [-0.0401, 0.2563], atol=5e-5))
rj = json.load(open(fleetpaths.LIB / "design_resampling/out/trucks_cluster.json"))
rd = rj['design']['one_stage']['150']['spearman']
gate['record_json'] = rd
gate['max_abs_diff_json'] = float(max(abs(sp_pool - rd['pooled']['est']), abs(sp_avg - rd['avg_single']['est']), abs(gate['diff'] - rd['diff']['est']),
                                      np.abs(np.subtract(gate['diff_ci'], rd['diff']['ci95'])).max()))
print('GATE', gate, flush=True); assert gate['max_abs_diff_json'] < 1e-12

res = dict(post_hoc=True, n_designs=G, trucks_in_designs=int(sum(m.sum() for m in masks)), B=B, seed=SEED, gate=gate, by_target={})
for a0, h, lab in ((150.0, 50.0, 'primary a0=150 h=50'), (70.0, 130.0, 'secondary a0=70 h=130')):
    tgt = np.array([1 - km_surv(m, a0 + h) / km_surv(m, a0) for m in masks])
    nev = [int(((Tall[m] > a0) & (Tall[m] <= a0 + h) & (Eall[m] == 1)).sum()) for m in masks]
    nrisk = [int((Tall[m] > a0).sum()) for m in masks]
    sc = {a: np.array([cond_model(MU[a][m], SG[a][m], a0, h).mean() for m in masks]) for a in ARMS}
    pt = {}
    for nm, f in (('concordance', conc), ('spearman', spear)):
        fed = f(sc['S1'], tgt); avg = float(np.mean([f(sc[a], tgt) for a in ARMS[1:]]))
        bf = np.full(B, np.nan); ba = np.full(B, np.nan); skipped = 0
        for b, ix in enumerate(IDX):
            if len(np.unique(ix)) < 2 or np.ptp(tgt[ix]) == 0: skipped += 1; continue
            bf[b] = f(sc['S1'][ix], tgt[ix]); ba[b] = np.mean([f(sc[a][ix], tgt[ix]) for a in ARMS[1:]])
        ok = ~np.isnan(bf)
        pt[nm] = dict(federated=dict(est=fed, ci=pct(bf[ok])), avg_random_fleet=dict(est=avg, ci=pct(ba[ok])),
                      per_fleet=[f(sc[a], tgt) for a in ARMS[1:]],
                      difference=dict(est=fed - avg, ci=pct((bf - ba)[ok]), share_draws_le_0=float(((bf - ba)[ok] <= 0).mean())),
                      draws_used=int(ok.sum()), draws_skipped=skipped)
    res['by_target'][lab] = dict(metrics=pt, km_target=tgt.tolist(), events_in_window=nev, at_risk_at_a0=nrisk,
                                 score_federated=sc['S1'].tolist(), n_untied_target_pairs=int(sum(1 for i in range(G) for j in range(i + 1, G) if tgt[i] != tgt[j])))
    print(lab, json.dumps({k: (v['federated']['est'], v['avg_random_fleet']['est'], v['difference']) for k, v in pt.items()}), flush=True)
tgt = np.array(res['by_target']['primary a0=150 h=50']['km_target'])
res['described_location_score_vs_conditional_target_150_50'] = dict(
    concordance=dict(federated=conc(rec_sc['S1'], tgt), avg=float(np.mean([conc(rec_sc[a], tgt) for a in ARMS[1:]]))),
    spearman=dict(federated=spear(rec_sc['S1'], tgt), avg=float(np.mean([spear(rec_sc[a], tgt) for a in ARMS[1:]]))))
res['sigma'] = {a: sorted(set(np.round(SG[a], 6).tolist())) for a in ARMS}
res['runtime_s'] = round(time.time() - T0, 1)
json.dump(res, open(os.path.join(OUT, 'g1_trucks.json'), 'w'), indent=1); print('done', res['runtime_s'])
