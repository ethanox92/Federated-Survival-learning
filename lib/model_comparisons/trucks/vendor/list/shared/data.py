import hashlib, os, pandas as pd
import sys
from pathlib import Path
project = next(p for p in Path(__file__).resolve().parents if (p / 'scripts/fleetpaths.py').is_file())
sys.path.insert(0, str(project / 'scripts'))
import fleetpaths
ROOT = str(fleetpaths.get('scania_prepared'))
def _p(*a): return os.path.join(ROOT, *a)
def load(role='dev', protocol=None, addendum=None):
    split = pd.read_csv(_p('splits', 'split.csv'))
    if role == 'eval':
        if addendum is not None:
            protocol = addendum
        pin = _p('freeze', 'ADDENDUM.sha256' if addendum is not None else 'PROTOCOL.sha256')
        assert protocol and os.path.exists(pin), 'GUARD: eval is locked until the protocol is frozen'
        assert hashlib.sha256(open(protocol, 'rb').read()).hexdigest() == open(pin).read().split()[0], 'GUARD: protocol hash mismatch'
    else:
        assert role == 'dev'
    ids = split.loc[split.role == role, ['vehicle_id', 'fleet_random', 'fleet_spec3']]
    tte = pd.read_parquet(_p('data', 'tte.parquet')).merge(ids, on='vehicle_id')
    specs = pd.read_parquet(_p('data', 'specs.parquet')).merge(ids[['vehicle_id']], on='vehicle_id')
    ro = pd.read_parquet(_p('data', 'readouts.parquet'), filters=[('vehicle_id', 'in', ids.vehicle_id.tolist())])
    return tte, specs, ro
