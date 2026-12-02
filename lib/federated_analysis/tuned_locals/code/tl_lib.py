import os, csv, json
import numpy as np

RANK_CRITERION = os.environ.get('TL_RANK_CRITERION', 'concordance_trucks_likelihood_drives')
assert RANK_CRITERION in ('concordance_trucks_likelihood_drives', 'likelihood_both'), RANK_CRITERION


class NumericalFailure(RuntimeError):
    pass


class UnavailableCell(NumericalFailure):
    pass


def select_admissible(curve, admissible, rule):
    idx = [g for g in range(len(curve)) if admissible[g]]
    if not idx:
        raise UnavailableCell('no admissible grid point')
    v = np.asarray([curve[g] for g in idx], float)
    j = strict_argmax(v) if rule == 'max' else strict_argmin(v)
    return idx[j]


def tune_grid(G, n_inner, inner_fit, inner_score, final_fit):
    bad = [False] * G; prev = {k: None for k in range(n_inner)}
    for k in range(n_inner):
        for g in reversed(range(G)):
            try:
                th = inner_fit(k, g, prev[k]); inner_score(k, g, th); prev[k] = th
            except UnavailableCell:
                raise
            except NumericalFailure:
                bad[g] = True
    finals = {}
    for g in range(G):
        if bad[g]:
            continue
        try:
            finals[g] = final_fit(g)
        except NumericalFailure:
            bad[g] = True
    return bad, finals


class AdmLog:

    def __init__(self):
        self.cells = []

    def add(self, arm, ctx, G, bad, unavailable):
        self.cells.append(dict(arm=arm, ctx=ctx, grid_points=G, inadmissible=int(sum(bad)), inadmissible_idx=[int(g) for g, b in enumerate(bad) if b], unavailable=bool(unavailable)))

    def summary(self):
        out = {}
        for c in self.cells:
            o = out.setdefault(c['arm'], dict(cells=0, grid_points=0, inadmissible_points=0, cells_with_any_inadmissible=0, unavailable_cells=0))
            o['cells'] += 1; o['grid_points'] += c['grid_points']; o['inadmissible_points'] += c['inadmissible']
            o['cells_with_any_inadmissible'] += int(c['inadmissible'] > 0); o['unavailable_cells'] += int(c['unavailable'])
        return out


def strict_argmax(x):
    x = np.asarray(x, float)
    if np.isnan(x).any():
        raise NumericalFailure(f'NaN in tuning curve {np.array2string(x, precision=4)}')
    return int(np.argmax(x))


def strict_argmin(x):
    x = np.asarray(x, float)
    if np.isnan(x).any():
        raise NumericalFailure(f'NaN in tuning curve {np.array2string(x, precision=4)}')
    return int(np.argmin(x))


class FitLog:
    FIELDS = ['arm', 'ctx', 'rung', 'warm', 'maxiter', 'nit', 'success', 'finite', 'gmax', 'accepted_abnormal', 'flagged', 'message']

    def __init__(self):
        self.rows = []

    def add(self, **kw):
        self.rows.append({k: kw.get(k) for k in self.FIELDS})

    def n_rung1_flagged(self):
        return sum(1 for r in self.rows if r['rung'] == 1 and r['flagged'])

    def n_rung1_not_success(self):
        return sum(1 for r in self.rows if r['rung'] == 1 and not r['success'])

    def n_rung1_accepted_abnormal(self):
        return sum(1 for r in self.rows if r['rung'] == 1 and r['accepted_abnormal'])

    def n_fits(self):
        return sum(1 for r in self.rows if r['rung'] == 1)

    def write(self, path):
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS); w.writeheader(); w.writerows(self.rows)


GMAX_TOL = 1e-6


def is_failure(x, success, fun, gmax):
    finite = bool(np.all(np.isfinite(x)) and np.isfinite(fun) and np.isfinite(gmax))
    if not finite:
        return True, False
    if success:
        return False, False
    ok = gmax <= GMAX_TOL
    return (not ok), ok


def ladder_fit(solver, record_maxiter, theta0, cold, log, arm, ctx, ladder=True):
    rungs = [(1, theta0, record_maxiter), (2, cold, record_maxiter), (3, cold, 5 * record_maxiter)]
    for rung, start, mi in rungs:
        th, nit, ok, msg, fun, gmax = solver(start if start is not None else cold, mi)
        bad, acc = is_failure(th, ok, fun, gmax)
        log.add(arm=arm, ctx=ctx, rung=rung, warm=bool(start is theta0 and theta0 is not None), maxiter=mi, nit=int(nit),
                success=bool(ok), finite=bool(np.all(np.isfinite(th))), gmax=float(gmax), accepted_abnormal=bool(acc), flagged=bool(bad), message=str(msg)[:60])
        if not bad:
            return th
        if not ladder:
            return th
    raise NumericalFailure(f'fit failed after the ladder: {arm} {ctx}')


class EligibilityTable:

    def __init__(self):
        self.cells = {}

    def set(self, arm, fold, unit, eligible, events, reason=''):
        self.cells[(arm, int(fold), int(unit))] = dict(eligible=bool(eligible), events=int(events), reason=reason)

    def eligible(self, arm, fold, unit):
        return self.cells[(arm, int(fold), int(unit))]['eligible']

    def matrix(self, arm, n_folds, n_units):
        M = np.zeros((n_folds, n_units), bool)
        for (a, f, u), v in self.cells.items():
            if a == arm:
                M[f, u] = v['eligible']
        return M

    def write(self, path):
        with open(path, 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['arm', 'fold', 'unit', 'eligible', 'events', 'reason'])
            for (a, fo, u), v in sorted(self.cells.items()):
                w.writerow([a, fo, u, int(v['eligible']), v['events'], v['reason']])


def rank_eligibility(train_events, inner_val_events, inner_val_pairs, min_events=10):
    if train_events < min_events:
        return False, f'<{min_events} training events'
    if any(v < 1 for v in inner_val_events):
        return False, 'inner validation fold without event'
    if any(p <= 0 for p in inner_val_pairs):
        return False, 'inner validation fold without comparable pair'
    return True, ''


def matched_cell_mean(fed, loc, elig):
    fed = np.asarray(fed, float); loc = np.asarray(loc, float); elig = np.asarray(elig, bool)
    per = np.full(len(fed), np.nan)
    for f in range(len(fed)):
        m = elig[f]
        if m.any():
            d = fed[f] - loc[f, m]
            if np.isnan(d).any():
                raise NumericalFailure('eligible cell without a local value')
            per[f] = d.mean()
    ok = ~np.isnan(per)
    if not ok.any():
        return np.nan, per, 0, int(elig.size)
    return float(per[ok].mean()), per, int(elig.sum()), int(elig.size)


def all_operator_available(elig):
    return bool(np.asarray(elig, bool).all())


def dump_json(path, obj):
    json.dump(obj, open(path, 'w'), indent=1, default=lambda x: float(x) if np.isscalar(x) else list(x))


def matched_cell_boot(fed, loc, elig):
    fed = np.asarray(fed, float); loc = np.asarray(loc, float); elig = np.asarray(elig, bool)
    num = np.zeros((fed.shape[0], fed.shape[1])); cnt = elig.sum(1)
    for u in range(elig.shape[1]):
        m = elig[:, u]
        num[m] += fed[m] - loc[m, u]
    per = np.where(cnt[:, None] > 0, num / np.maximum(cnt, 1)[:, None], np.nan)
    ok = cnt > 0
    if not ok.any():
        return np.full(fed.shape[1], np.nan)
    if np.isnan(per[ok]).any():
        raise NumericalFailure('eligible cell without a value')
    return per[ok].mean(0)
