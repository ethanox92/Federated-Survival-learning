import sys
from pathlib import Path
if "fleetpaths" not in sys.modules:
    project = next(parent for parent in Path(__file__).resolve().parents if (parent / "scripts" / "fleetpaths.py").is_file())
    sys.path.insert(0, str(project / "scripts"))
import fleetpaths
import json, os, sys, time, types
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
T6 = str(fleetpaths.get("scania_prepared"))
stub = types.ModuleType('shared'); stub_d = types.ModuleType('shared.data')
stub_d.load = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('not used'))
stub.data = stub_d; sys.modules['shared'] = stub; sys.modules['shared.data'] = stub_d
sys.path.insert(0, os.path.join(BASE, 'vendor', 'list', 'vendor')); sys.path.insert(0, os.path.join(BASE, 'vendor', 'list'))
import harness as Hn

T0 = time.time()
P = json.load(open(os.path.join(BASE, 'vendor', 'list', 'PROTOCOL.json')))['settings']
REC = json.load(open(os.path.join(T6, 'eval', 'final', 'results.json')))
AGE = P['features']['age']; GRID = P['ridge']['grid']; FIX = P['ridge']['fixed_sensitivity']; NS = P['seeds']['n_fold_seeds']; K = P['fleets']['K']
split = pd.read_csv(os.path.join(T6, 'splits', 'split.csv'))
ids = split.loc[split.role == 'eval', ['vehicle_id', 'fleet_random', 'fleet_spec3']]
tte = pd.read_parquet(os.path.join(T6, 'data', 'tte.parquet')).merge(ids, on='vehicle_id').sort_values('vehicle_id').reset_index(drop=True)
specs = pd.read_parquet(os.path.join(T6, 'data', 'specs.parquet')).merge(ids[['vehicle_id']], on='vehicle_id').set_index('vehicle_id').loc[tte.vehicle_id].reset_index()
ro = pd.read_parquet(os.path.join(T6, 'data', 'readouts.parquet'), filters=[('vehicle_id', 'in', ids.vehicle_id.tolist())])
vids = tte.vehicle_id.values
F, _ = Hn.X.readout_features(ro, vids, float(AGE)); F = F.drop(columns=Hn.DROP_RO)
A70 = np.hstack([Hn.spec_X(specs).values.astype(float), F.values.astype(float)])
T = tte.length_of_study_time_step.values.astype(float); E = tte.in_study_repair.values.astype(float); n = len(T)
fr = Hn.random_fleets(n, K, P['seeds']['fleet'])
z = np.load(os.path.join(T6, 'eval', 'final', 'scores.npz'))
assert np.array_equal(z['vehicle_id'], vids) and np.array_equal(z['fleet_random'], fr)

out = {}; dev = {}
for s in range(NS):
    fo = Hn.folds(n, P['seeds']['fold_seed_start'] + s); inn = Hn.inner_folds(n, P['seeds']['fold_seed_start'] + s, P['seeds']['inner_base'])
    mf = np.full(n, np.nan); ml = np.full((n, K), np.nan)
    for f in range(5):
        tr, te = fo != f, fo == f
        mf[te] = Hn.tuned_fit(A70[tr], T[tr], E[tr], inn[tr], A70[te], GRID, FIX, fleet=fr[tr])['tuned'][0]
        for j in range(K):
            mj = tr & (fr == j)
            ml[te, j] = Hn.tuned_fit(A70[mj], T[mj], E[mj], inn[mj], A70[te], GRID, FIX)['tuned'][0]
    out[f'fed70__seed{s}'] = mf; out[f'single70__seed{s}'] = ml
    dev[s] = dict(fed70=float(np.abs(mf - z[f'mu__fed70__seed{s}']).max()), single70=float(np.abs(ml - z[f'mu__single70__seed{s}']).max()))
    print(f'seed {s} {time.time() - T0:.0f}s max |mu - stored float32|', dev[s], flush=True)

S = Hn.Surv(T, E); w = np.ones(n); Hs = np.array([float(P['measure']['H'])]); b = P['measure']['budget']
cap = lambda v: float(Hn.km_capture(S, Hn.sel_top(np.argsort(v, kind='stable'), w, b), w, Hs)[0])
fed = np.mean([cap(out[f'fed70__seed{s}']) for s in range(NS)])
per_j = [np.mean([cap(out[f'single70__seed{s}'][:, j]) for s in range(NS)]) for j in range(K)]
chk = dict(fed70=fed, fed70_record=REC['arms']['fed70']['est'], single70_avg=float(np.mean(per_j)), single70_avg_record=REC['arms']['single70/*']['est'],
           per_fleet_max_abs_diff=float(max(abs(per_j[j] - REC['arms'][f'single70/{j}']['est']) for j in range(K))))
chk['max_abs_diff'] = float(max(abs(chk['fed70'] - chk['fed70_record']), abs(chk['single70_avg'] - chk['single70_avg_record']), chk['per_fleet_max_abs_diff']))
print('refit gate', chk, flush=True)
np.savez_compressed(os.path.join(BASE, 'out', 'scores_refit_f64.npz'), vehicle_id=vids, **out)
json.dump(dict(post_hoc=True, max_abs_mu_vs_stored_float32=dev, gate=chk, runtime_s=round(time.time() - T0, 1)),
          open(os.path.join(BASE, 'out', 'refit_scores.json'), 'w'), indent=1)
assert chk['max_abs_diff'] < 1e-12, 'float64 refit does not reproduce the record'
print('done')
