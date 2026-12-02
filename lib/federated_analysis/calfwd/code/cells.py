import numpy as np, pandas as pd
from common import *
import ladder
from dataview import DataView, join_outcomes
import fwd_use2 as F2
import fwd_use1c as F1

ARMS_POINT = ('fed', 'pooled', 'cfg', 'one', 'sm')
ARMS_REFIT = ('fed', 'one')
BUDGETS = (0.02, 0.01, 0.05)


class Cell:
    def __init__(self, cohort, s, mode, days_dir=DAYS_DIR, subset_mod=None, outcome_tag='real', use_cache=True):
        assert cohort in ('A', 'E') and mode in ('fwd', 'retro', 'stale')
        self.cohort, self.s, self.mode = cohort, int(s), mode
        self.name = f'{cohort}{s}{mode}'
        self.days_dir, self.subset_mod = days_dir, subset_mod
        self.view = DataView(s, days_dir, subset_mod, use_cache=use_cache)
        C = self.view.table()
        if cohort == 'E':
            C = C[~C.is_dev].reset_index(drop=True)
        self.C = C
        self.outcome_tag = outcome_tag
        self._O = None

    @property
    def O(self):
        if self._O is None:
            tag = f'{self.outcome_tag}_{self.subset_mod}' if self.outcome_tag else None
            self._O = join_outcomes(self.C.serial_number.values, self.days_dir, self.subset_mod, cache_tag=tag)
        return self._O

    def tables(self, attach=False):
        s = self.s
        Str = F2.build_train(self.C, self.view, s, 'retro' if self.mode == 'retro' else 'fwd', outcomes=self.O if self.mode == 'retro' else None)
        Ssc = F2.build_score(self.C, self.view, s, Str['cats'], window=(0, L0) if self.mode == 'stale' else None)
        if attach:
            F2.attach_outcomes(Ssc, self.O)
        return Str, Ssc

    def use1_table(self):
        pos = np.where(self.C.age0.notna().values)[0]
        return dict(table=F1.forward_table(self.C, self.s), pos=pos)


def gather(S, idx):
    out = dict(S)
    n = len(S['a'])
    for k, v in S.items():
        if isinstance(v, np.ndarray) and v.shape[:1] == (n,):
            out[k] = v[idx]
    out['D'] = S['D'].iloc[idx].reset_index(drop=True)
    return out


def draw_counts(C, i):
    return lib.strat_boot(C.dc0.values, 1, [REFIT_SEED, i])[0]


def rep_index(counts, pos):
    return np.repeat(np.arange(len(pos)), counts[pos].astype(int))


def capture_table(Ssc, R, keys, budgets=BUDGETS):
    out = {}
    for b in budgets:
        c = use2.captures(Ssc, {k: R[k] for k in keys}, b)
        out[str(b)] = {k: float(v[0]) for k, v in c.items()}
    return out


def within_centre(Ssc, R, b=BUDGET):
    out = {}
    for j, c in enumerate(CEN):
        m = (Ssc['hold'] == j).astype(float)
        if m.sum() == 0:
            continue
        keys = [k for k in R if k.endswith('|tuned') and (k.startswith('fed') or k == f'one_{c}|tuned')]
        cc = use2.captures(Ssc, {k: R[k] for k in keys}, b, mask=m)
        out[c] = {k: float(v[0]) for k, v in cc.items()}
    return out


def run_use2(Str, Ssc, arms, sm_rng, tune=True, fixed_fit=True):
    ladder.ATTEMPTS.clear(); ladder.INADMISSIBLE.clear()
    R, LAM, TH, FAIL = F2.crossfit_forward(Str, Ssc, arms=arms, sm_rng=sm_rng, tune=tune, fixed_fit=fixed_fit)
    return R, LAM, TH, FAIL, list(ladder.ATTEMPTS)


def inadmissible_counts():
    out = {}
    for x in ladder.INADMISSIBLE:
        arm = x['context'].split('|fold')[0]
        out[arm] = out.get(arm, 0) + 1
    return out


def summarize_use2(Ssc, R, arms):
    ok = {k for k, v in R.items() if np.all(np.isfinite(v))}
    tuned = [k for k in R if k.endswith('|tuned')]
    cap = capture_table(Ssc, {k: R[k] for k in tuned if k in ok}, [k for k in tuned if k in ok])
    ck = [k for k in tuned if k in ok]
    cc = F2.concordance_use2(Ssc, R, ck)
    return dict(capture=cap, within=within_centre(Ssc, {k: R[k] for k in ok}), c2=dict(keys=ck, folds=cc), unavailable=sorted(set(tuned) - ok))


def run_use1(Dfwd, make_V, dd, arms, seed):
    ladder.ATTEMPTS.clear()
    R, LOG = F1.crossfit_forward(Dfwd, dd, arms=arms, seed=seed)
    keys = [k for k in R if not k.startswith('_')]
    V = make_V()
    C = F1.fold_C(V, R, keys)
    chance = [dict(fold=l['fold'], arm=l['arm']) for l in LOG if l.get('chance')]
    own = {}
    for c in CEN:
        if f'one_{c}' in R and 'pooled' in R:
            own[c] = F1.fold_C(V, R, ['pooled', f'one_{c}'], mask=(V['dc0'] == c))
    return dict(keys=keys, folds=C, chance=chance, own=own, attempts=len(ladder.ATTEMPTS)), R


def ca2_members(Str, min_events=20):
    mem = []
    for j, c in enumerate(CEN):
        ok = True
        for f in range(5):
            m = (Str['hold'] == j) & (Str['fold'] != f)
            if Str['e'][m].sum() < min_events:
                ok = False
        if ok:
            mem.append(c)
    return mem


def refit_draw(cell, i, Str, Ssc, D1):
    counts = draw_counts(cell.C, i)
    Str_i = gather(Str, rep_index(counts, Str['pos']))
    Ssc_i = gather(Ssc, rep_index(counts, Ssc['pos']))
    R, LAM, TH, FAIL, ATT = run_use2(Str_i, Ssc_i, ARMS_REFIT, F2.sm_rng_draw(i), tune=True, fixed_fit=False)
    F2.attach_outcomes(Ssc_i, cell.O)
    out = dict(cell=cell.name, i=i, seeds=dict(resample=[REFIT_SEED, i], sm=[SM_SEED, 1000, i, L0, 'f', 'j'], use1_sm=SM_SEED + 1000 + i),
               n_train=len(Str_i['a']), n_score=len(Ssc_i['a']), events_train=float(Str_i['e'].sum()), events_test=float(Ssc_i['e'].sum()),
               use2=summarize_use2(Ssc_i, R, ARMS_REFIT), lam={f'{f}|{a}': v for (f, a), v in LAM.items()}, fail=FAIL, attempts=len(ATT),
               attempts_failed=int(sum(not a['ok'] for a in ATT)), inadmissible=inadmissible_counts(), inadmissible_detail=list(ladder.INADMISSIBLE))
    if D1 is not None:
        pos1 = D1['pos']
        idx1 = rep_index(counts, pos1)
        Dg = D1['table'].iloc[idx1].reset_index(drop=True)
        u1, _ = run_use1(Dg, lambda: F1.attach_use1_outcomes(Dg, cell.O, cell.s), cell.s, ('pooled', 'one'), SM_SEED + 1000 + i)
        out['use1'] = u1
    return out


def point_run(cell, Str, Ssc, D1=None, arms=ARMS_POINT):
    R, LAM, TH, FAIL, ATT = run_use2(Str, Ssc, arms, F2.sm_rng_record(SM_SEED, L0), tune=True, fixed_fit=True)
    F2.attach_outcomes(Ssc, cell.O)
    res = dict(cell=cell.name, n_train=len(Str['a']), n_score=len(Ssc['a']), events_train=float(Str['e'].sum()), events_test=float(Ssc['e'].sum()),
               use2=summarize_use2(Ssc, R, arms), lam={f'{f}|{a}': v for (f, a), v in LAM.items()}, fail=FAIL,
               attempts=len(ATT), attempts_failed=int(sum(not a['ok'] for a in ATT)), ca2=ca2_members(Str),
               inadmissible=inadmissible_counts(), inadmissible_detail=list(ladder.INADMISSIBLE))
    U1 = None
    if D1 is not None:
        res['use1'], U1 = run_use1(D1['table'], lambda: F1.attach_use1_outcomes(D1['table'], cell.O, cell.s), cell.s, ('pooled', 'fed', 'one', 'sm'), SM_SEED)
    return res, R, U1
