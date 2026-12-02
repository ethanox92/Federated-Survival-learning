import numpy as np, pandas as pd
from common import *
import ladder


def forward_table(C, dd):
    R = C[C.age0.notna()].copy()
    fd = R.fail_day.values
    R['event'] = (fd >= 0).astype(np.int8)
    R['exit_day'] = np.where(fd >= 0, fd, R.last_seen.values).astype(np.int32)
    return R.reset_index(drop=True)


def crossfit_forward(Dfwd, dd, arms=('pooled', 'fed', 'one', 'sm'), seed=SM_SEED):
    with ladder.patched_lib_fit():
        ladder.STATE['context'] = f'use1_dd{dd}'
        return use1.crossfit(Dfwd, dd, LAM1, arms=arms, seed=seed)


def attach_use1_outcomes(Dfwd, O, dd):
    X = O.loc[Dfwd.serial_number.values]
    cand = (Dfwd.present_s.values) & (Dfwd.fail_day.values < 0)
    t = Dfwd.age0.values + X.exit_day.values + 1.0
    e = X.event.values.astype(float)
    a = Dfwd.age0.values + dd + 1.0
    return dict(cand=cand, t=t, e=e, a=a, fold=Dfwd.fold.values, dc0=Dfwd.dc0.values)


def fold_C(V, R, keys, W=None, mask=None):
    out = np.full((5, len(keys)), np.nan)
    for f in range(5):
        te = np.where((V['fold'] == f) & V['cand'] & (True if mask is None else mask))[0]
        if len(te) == 0:
            continue
        K = lib.AgeC(V['t'][te], V['e'][te], V['a'][te])
        for j, k in enumerate(keys):
            out[f, j] = K.series(R[k][te])[0]
    return out


def brute_C(t, e, a, risk):
    num = den = 0.0
    for i in np.where(e == 1)[0]:
        m = (a < t[i]) & (t > t[i]); m[i] = False
        den += m.sum(); num += (risk[i] > risk[m]).sum() + 0.5 * (risk[i] == risk[m]).sum()
    return num / den
