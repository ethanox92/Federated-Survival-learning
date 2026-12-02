import numpy as np
import ladder, lib
import cells, fwd_use1c as F1
from common import *

_orig_run_use1 = cells.run_use1


def _soft_fit_factory():
    orig = ladder.ladder_fit
    def soft(parts, lam, theta0=None, maxiter=1000, log=None):
        try:
            return orig(parts, lam, theta0=theta0, maxiter=maxiter, log=log)
        except ladder.NumericalFailure:
            return np.full(parts[0][0].shape[1] + 2, np.nan)
    return soft


def run_use1_patched(Dfwd, make_V, dd, arms, seed):
    ladder.ATTEMPTS.clear()
    orig_fit = lib.fit
    lib.fit = _soft_fit_factory()
    try:
        ladder.STATE['context'] = f'use1_dd{dd}'
        R, LOG = use1.crossfit(Dfwd, dd, LAM1, arms=arms, seed=seed)
    finally:
        lib.fit = orig_fit
    keys = [k for k in R if not k.startswith('_')]
    fold = Dfwd.fold.values
    unav = [dict(fold=f, arm=k) for f in range(5) for k in keys if not np.all(np.isfinite(R[k][fold == f]))]
    bad = {(u['fold'], u['arm']) for u in unav}
    V = make_V()
    C = F1.fold_C(V, {k: np.nan_to_num(R[k]) for k in keys}, keys)
    for (f, k) in bad:
        C[f, keys.index(k)] = np.nan
    chance = [dict(fold=l['fold'], arm=l['arm']) for l in LOG if l.get('chance')]
    own = {}
    for c in CEN:
        if f'one_{c}' in R and 'pooled' in R:
            Rn = {k: np.nan_to_num(R[k]) for k in ('pooled', f'one_{c}')}
            o = F1.fold_C(V, Rn, ['pooled', f'one_{c}'], mask=(V['dc0'] == c))
            for (f, k) in bad:
                if k == 'pooled':
                    o[f, 0] = np.nan
                if k == f'one_{c}':
                    o[f, 1] = np.nan
            own[c] = o
    return dict(keys=keys, folds=C, chance=chance, own=own, attempts=len(ladder.ATTEMPTS), unavailable=unav), R


cells.run_use1 = run_use1_patched
