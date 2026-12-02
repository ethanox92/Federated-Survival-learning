import os, sys, json, time, resource, hashlib, glob
HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(TOP))
sys.path.insert(0, os.path.join(TOP, 'vendor')); sys.path.insert(0, HERE)
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    assert os.environ.get(_v) == '1', f'{_v} must be 1 (source code/env.sh)'
import numpy as np, pandas as pd
import lib, use1, use2
import data as _data
from pathlib import Path
sys.path.insert(0, str(Path(ROOT).parent / 'scripts'))
import fleetpaths
with open(os.path.join(os.path.dirname(TOP), 'resampling.json')) as source:
    CALENDAR_PLAN = json.load(source)['calendar_forward']
CACHE_REC = str(fleetpaths.get('backblaze_cache'))
_data.CACHE = CACHE_REC
DAYS_DIR = os.path.join(CACHE_REC, 'days')
P = json.load(open(os.path.join(TOP, 'vendor', 'settings.json')))
CEN = use1.CENTRES
OUT = os.path.join(TOP, 'out'); os.makedirs(OUT, exist_ok=True)
CACHE = os.path.join(TOP, 'cache'); os.makedirs(CACHE, exist_ok=True)
END = 181
L0 = 30
BUDGET = P['use2']['budget_primary']
GRID = P['use2']['grid']
FIXED = P['use2']['fixed_ridge']
SM_SEED = P['use2']['sm_seed']
LAM1 = P['use1']['lam']
BOOT_SEED2 = P['boot']['use2_seed']
REFIT_SEED = P['refit']['seed']


def sha_file(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def sha_arr(*arrs):
    h = hashlib.sha256()
    for a in arrs:
        a = np.ascontiguousarray(np.asarray(a))
        h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def cpu():
    r = resource.getrusage(resource.RUSAGE_SELF); c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return round(r.ru_utime + r.ru_stime + c.ru_utime + c.ru_stime, 1)


def load_npz(p):
    z = np.load(p, allow_pickle=True); return {k: z[k] for k in z.files}


def dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, 'w'), indent=1, default=lambda x: None if x is None else (x.tolist() if hasattr(x, 'tolist') else float(x)))


def hash_of_serial(serials):
    return np.array([int(hashlib.sha256(s.encode()).hexdigest()[:12], 16) for s in serials], dtype=np.int64)
