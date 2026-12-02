import sys
from pathlib import Path
if "fleetpaths" not in sys.modules:
    project = next(parent for parent in Path(__file__).resolve().parents if (parent / "scripts" / "fleetpaths.py").is_file())
    sys.path.insert(0, str(project / "scripts"))
import fleetpaths
import json, os, sys, types
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
PAPER = os.path.dirname(os.path.dirname(BASE))
T6 = str(fleetpaths.get("scania_prepared"))
if 'shared.data' not in sys.modules:
    stub = types.ModuleType('shared'); stub_d = types.ModuleType('shared.data')
    stub_d.load = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('not used'))
    stub.data = stub_d; sys.modules['shared'] = stub; sys.modules['shared.data'] = stub_d
sys.path.insert(0, os.path.join(BASE, 'vendor', 'list', 'vendor')); sys.path.insert(0, os.path.join(BASE, 'vendor', 'list'))
import harness as Hn
P = json.load(open(os.path.join(BASE, 'vendor', 'list', 'PROTOCOL.json')))['settings']
REC = json.load(open(os.path.join(T6, 'eval', 'final', 'results.json')))
GRID = P['ridge']['grid']; FIX = P['ridge']['fixed_sensitivity']; NS = P['seeds']['n_fold_seeds']; K10 = P['fleets']['K']
H = float(P['measure']['H']); B0 = P['measure']['budget']
pct = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
F64 = os.path.join(PAPER, 'validation', 'trucks_posthoc', 'out', 'scores_refit_f64.npz')


def load_eval(age=True):
    split = pd.read_csv(os.path.join(T6, 'splits', 'split.csv'))
    ids = split.loc[split.role == 'eval', ['vehicle_id', 'fleet_random', 'fleet_spec3']]
    tte = pd.read_parquet(os.path.join(T6, 'data', 'tte.parquet')).merge(ids, on='vehicle_id').sort_values('vehicle_id').reset_index(drop=True)
    specs = pd.read_parquet(os.path.join(T6, 'data', 'specs.parquet')).merge(ids[['vehicle_id']], on='vehicle_id').set_index('vehicle_id').loc[tte.vehicle_id].reset_index()
    vids = tte.vehicle_id.values
    Xs = Hn.spec_X(specs).values.astype(float)
    D = dict(vids=vids, A0=Xs, T=tte.length_of_study_time_step.values.astype(float), E=tte.in_study_repair.values.astype(float))
    if age:
        ro = pd.read_parquet(os.path.join(T6, 'data', 'readouts.parquet'), filters=[('vehicle_id', 'in', ids.vehicle_id.tolist())])
        F, _ = Hn.X.readout_features(ro, vids, float(P['features']['age'])); F = F.drop(columns=Hn.DROP_RO); del ro
        D['A70'] = np.hstack([Xs, F.values.astype(float)])
    cats = sorted(pd.unique(tte.fleet_spec3)); D['fs'] = np.array([cats.index(c) for c in tte.fleet_spec3]); D['s3_cats'] = cats
    D['n'] = len(vids); D['fr'] = Hn.random_fleets(D['n'], K10, P['seeds']['fleet'])
    return D


def cap(S, v, w, b=B0, Hs=None):
    Hs = np.array([H]) if Hs is None else Hs
    return float(Hn.km_capture(S, Hn.sel_top(np.argsort(v, kind='stable'), w, b), w, Hs)[0])


def cheap_draws(n, B, seed=None):
    rng = np.random.default_rng(P['bootstrap']['cheap_seed'] if seed is None else seed)
    for _ in range(B):
        yield rng.multinomial(n, np.ones(n) / n).astype(float)
