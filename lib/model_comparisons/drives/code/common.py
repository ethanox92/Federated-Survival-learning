import os, sys, json, time, resource
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'vendor'))
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    assert os.environ.get(_v) == '1', f'{_v} must be 1 (source code/env.sh)'
import numpy as np, pandas as pd
from pcommon import *
import data as _data
_data.CACHE = os.path.join(BASE, 'backblaze', 'cache')
RECORD_BOOT2 = os.path.join(BASE, 'drive_capture', 'fixed', 'out', 'eval', 'boot.json')
META = os.path.join(BASE, 'backblaze', 'out', 'eval', 'point_meta.json')
F_DEV_U2 = os.path.join(BASE, 'backblaze', 'out', 'dev', 'point_use2.npz')
L30 = P['use2']['landmark']


def cpu():
    r = resource.getrusage(resource.RUSAGE_SELF); c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return round(r.ru_utime + r.ru_stime + c.ru_utime + c.ru_stime, 1)


def outcome_S(D):
    C = use2.at_risk(D, L30)
    return dict(D=C, T=(C.exit_day.values - L30).astype(float), e=C.event.values.astype(float),
                H=float(use2.END - L30), fold=C.fold.values)


def dump(name, obj):
    json.dump(obj, open(os.path.join(OUT, name), 'w'), indent=1, default=lambda x: None if x is None else float(x))


def fold_C(D, R, keys, W=None, mask=None, pairmask=None):
    t, e, a = use1.full(D)
    B = 1 if W is None else W.shape[0]
    out = np.full((B, 5, len(keys)), np.nan)
    for f in range(5):
        te = np.where((D.fold.values == f) & (True if mask is None else mask))[0]
        K = lib.AgeC(t[te], e[te], a[te], None if W is None else W[:, te])
        if pairmask is not None:
            K.comp = K.comp * pairmask(te, K.ev)
            K.den = (K.W[:, K.ev] * K.g[None, :] * (K.comp @ K.W.T).T).sum(1)
        for j, k in enumerate(keys):
            out[:, f, j] = K.series(R[k][te])
    return out
