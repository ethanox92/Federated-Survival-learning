import sys
from pathlib import Path
if "fleetpaths" not in sys.modules:
    project = next(parent for parent in Path(__file__).resolve().parents if (parent / "scripts" / "fleetpaths.py").is_file())
    sys.path.insert(0, str(project / "scripts"))
import fleetpaths
import json, os, sys, types
import numpy as np, pandas as pd
from sklearn.model_selection import KFold

HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
ranking_records = fleetpaths.get("thesis_records") / "4" / "cc_v08_scania"
prepared = fleetpaths.get("scania_prepared")
T4 = str(prepared if (prepared / "eval/results_eval/oof.parquet").is_file() else ranking_records)
if 'shared.data' not in sys.modules:
    stub = types.ModuleType('shared'); stub_d = types.ModuleType('shared.data')
    stub_d.load = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('not used'))
    stub.data = stub_d; sys.modules['shared'] = stub; sys.modules['shared.data'] = stub_d
sys.path.insert(0, os.path.join(BASE, 'vendor', 'rank'))
import harness as hz
x2lib = hz.x2lib
pct = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
FLEET_SEED = 20261004


def load_eval():
    split = pd.read_csv(os.path.join(T4, 'splits', 'split.csv'))
    ids = split.loc[split.role == 'eval', ['vehicle_id', 'fleet_random', 'fleet_spec3']]
    tte = pd.read_parquet(os.path.join(T4, 'data', 'tte.parquet')).merge(ids, on='vehicle_id')
    specs = pd.read_parquet(os.path.join(T4, 'data', 'specs.parquet')).merge(ids[['vehicle_id']], on='vehicle_id')
    d = tte.merge(specs, on='vehicle_id').sort_values('vehicle_id').reset_index(drop=True)
    d = d.rename(columns={'length_of_study_time_step': 'T', 'in_study_repair': 'E'})
    return d, split


def set_folds(d, seed=hz.FOLD_SEED):
    d = d.copy(); d['fold'] = -1
    for k, (_, te) in enumerate(KFold(hz.N_FOLDS, shuffle=True, random_state=seed).split(d.vehicle_id.values)):
        d.loc[te, 'fold'] = k
    return d


def random_fleets_rank(d, split, K):
    t = pd.read_parquet(os.path.join(T4, 'data', 'tte.parquet'))[['vehicle_id', 'in_study_repair']]
    s = pd.read_parquet(os.path.join(T4, 'data', 'specs.parquet'))[['vehicle_id', 'Spec_3']]
    a = t.merge(s, on='vehicle_id').sort_values('vehicle_id')
    lab = pd.Series(np.random.default_rng(FLEET_SEED).integers(0, K, len(a)), index=a.vehicle_id.values)
    return lab.loc[d.vehicle_id.values].values


def boot_W(d, B, seed=hz.BOOT_SEED):
    fold = d.fold.values; TE = [np.where(fold == k)[0] for k in range(hz.N_FOLDS)]
    W = hz.boot_counts([len(t) for t in TE], B, seed)
    return TE, [np.hstack([np.ones((len(t), 1), np.float32), w]) for t, w in zip(TE, W)]


def fold_c(d, TE, W, risk_by_fold, B):
    out = np.empty((hz.N_FOLDS, B + 1))
    for k, te in enumerate(TE):
        r = risk_by_fold[k]
        if r is None: out[k] = hz.FALLBACK_C; continue
        T = d['T'].values[te].astype(float); E = d['E'].values[te].astype(int)
        ev, comp, conc = hz.conc_parts(T, E, r)
        out[k] = hz.weighted_c(ev, comp, conc, W[k])
    return out
