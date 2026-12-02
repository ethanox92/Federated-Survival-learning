import numpy as np
import lib
_FIT = lib.fit

ATTEMPTS = []
INADMISSIBLE = []
STATE = dict(ladder=True, context='')


class NumericalFailure(Exception):
    pass


GRAD_TOL = 1e-6
ACCEPTED = []


def _ok(x, info, parts=None, lam=None):
    if not (bool(np.all(np.isfinite(x))) and 1e-3 < float(np.exp(x[-1])) < 1e3):
        return False
    if info.get('ok', False):
        return True
    if parts is None:
        return False
    n = sum(p[4].sum() for p in parts)
    f, g = lib._obj(x, parts, lam, n)
    if np.isfinite(f) and np.all(np.isfinite(g)) and float(np.max(np.abs(g))) <= GRAD_TOL:
        ACCEPTED.append(dict(context=STATE['context'], lam=lam, max_abs_grad=float(np.max(np.abs(g))), msg=info.get('msg'), nit=info.get('nit')))
        return True
    return False


def ladder_fit(parts, lam, theta0=None, maxiter=1000, log=None):
    info = {}
    x = _FIT(parts, lam, theta0=theta0, maxiter=maxiter, log=info)
    good = _ok(x, info, parts, lam)
    ATTEMPTS.append(dict(context=STATE['context'], rung=1, ok=good, nit=info.get('nit'), msg=info.get('msg'), lam=lam))
    if log is not None:
        log.update(info)
    if good or not STATE['ladder']:
        return x
    for rung, mi in ((2, maxiter), (3, 5 * maxiter)):
        info = {}
        x = _FIT(parts, lam, theta0=None, maxiter=mi, log=info)
        good = _ok(x, info, parts, lam)
        ATTEMPTS.append(dict(context=STATE['context'], rung=rung, ok=good, nit=info.get('nit'), msg=info.get('msg'), lam=lam))
        if good:
            if log is not None:
                log.update(info)
            return x
    raise NumericalFailure(f'fit failed after rung 3 ({STATE["context"]}, lam={lam})')


class patched_lib_fit:
    def __enter__(self):
        self._orig = lib.fit; lib.fit = ladder_fit; return self
    def __exit__(self, *a):
        lib.fit = self._orig
