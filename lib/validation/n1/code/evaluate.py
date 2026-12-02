import json, os, time
import numpy as np, pandas as pd
from scipy import sparse
from common import *

B = 2000; SEED = 2026; BUDGETS = [0.02, 0.01, 0.05]; H_EVAL = 60.0; CHUNK = 100
fc = json.load(open(os.path.join(N1, 'frozen_choices.json')))
for f, h in fc['files'].items():
    assert sha(os.path.join(FROZEN, f)) == h, f
U2 = json.load(open(os.path.join(FROZEN, 'use2_models.json')))
U1 = json.load(open(os.path.join(FROZEN, 'use1_models.json')))
BEST2, BEST1 = fc['best_centre_use2'], fc['best_centre_use1']
log = Log(os.path.join(OUT, 'n1.log'))
T0 = time.time()
log('N1 evaluate start; best centres (frozen): use2', BEST2, 'use1', BEST1)
ci95 = lambda v: lib.ci(v, 95)
ci99 = lambda v: lib.ci(v, 99)


def st_np(st):
    return {k: (v if k == 'kind' else np.array(v, bool if k == 'keep' else float)) for k, v in st.items()}


def summ(point, boot, rule=None):
    boot = np.asarray(boot, float)
    r = dict(estimate=float(point), ci95=ci95(boot), ci99=ci99(boot), boot_sd=float(np.nanstd(boot, ddof=1)), draws=int(np.isfinite(boot).sum()))
    if rule is not None:
        r['verdict'] = rule(r['ci95'])
    return r


Dn = pd.read_parquet(os.path.join(CACHE, 'new_drives.parquet'))
n_all = len(Dn)
Dn = Dn[Dn.age0.notna()].reset_index(drop=True)
counts = dict(cohort_day0=int(n_all), dropped_missing_poh=int(n_all - len(Dn)), drives=int(len(Dn)),
              failures_day0_90=int(Dn.event.sum()), new_serials=int((~Dn.in_old).sum()),
              failures_new_serials=int(Dn.event[~Dn.in_old].sum()),
              early_leavers_day0_90=int(((Dn.event == 0) & (Dn.last_day < 90)).sum()),
              by_centre={c: dict(drives=int((Dn.dc0 == c).sum()), failures=int(Dn.event[Dn.dc0 == c].sum()),
                                 new_serials=int(((Dn.dc0 == c) & ~Dn.in_old).sum())) for c in CEN},
              by_model={m: dict(drives=int((Dn.model0 == m).sum()), failures=int(Dn.event[Dn.model0 == m].sum())) for m in sorted(Dn.model0.unique())})
log('counts', json.dumps(counts))

use_new_panel()
S = use2.build(Dn, L, 'A')
assert S['rcols'] == U2['rcols']
assert (S['fold'] == 0).all()
S['H'] = H_EVAL
Xc = use1.design(S['D'], U2['cats'])
X = np.hstack([Xc, S['Xr']])
n2 = len(S['t'])
early = (S['e'] == 0) & (S['T'] < H_EVAL)
counts['use2'] = dict(candidates=int(n2), failures_day31_90=int(S['e'].sum()), early_leavers=int(early.sum()),
                      candidates_new_serials=int((~S['D'].in_old.values).sum()),
                      failures_new_serials=int(S['e'][~S['D'].in_old.values].sum()),
                      by_centre={c: dict(candidates=int((S['hold'] == j).sum()), failures=int(S['e'][S['hold'] == j].sum()))
                                 for j, c in enumerate(CEN)},
                      list_size={str(b): int(np.floor(b * n2 + 1e-9)) for b in BUDGETS})
log('use2', json.dumps(counts['use2']))
R = {}; R60 = {}
for name, arm in U2['arms'].items():
    Bm = apply_stats(st_np(arm['stats']), Xc if name == 'cfg' else X)
    R[name] = lib.cond_risk(np.array(arm['theta']), Bm, S['a'], H_SCORE)
    R[name + '|fixed'] = lib.cond_risk(np.array(arm['theta_fixed_ridge']), Bm, S['a'], H_SCORE)
    if name == 'fed':
        R60['fed'] = lib.cond_risk(np.array(arm['theta']), Bm, S['a'], H_EVAL)
arms2 = ['fed', 'cfg', 'pooled'] + [f'one_{c}' for c in CEN]
log('use2 scored', round(time.time() - T0), 's')

Wg = strat_boot_u8(S['D'].dc0.values, B, SEED)
log('use2 bootstrap weights', Wg.shape, round(time.time() - T0), 's')
newmask = (~S['D'].in_old.values).astype(float)


def cap_all(Rsub, b, mask=None):
    pt = use2.captures(S, Rsub, b, mask=mask)
    bs = {k: [] for k in Rsub}
    for c0 in range(0, B, CHUNK):
        x = use2.captures(S, Rsub, b, Wg[c0:c0 + CHUNK].astype(np.float64), mask=mask)
        for k in Rsub:
            bs[k].append(x[k])
    return {k: (float(pt[k][0]), np.concatenate(bs[k])) for k in Rsub}


res2 = {}
caps = {}
for b in BUDGETS:
    caps[b] = cap_all({k: R[k] for k in arms2 + ['fed|fixed'] + [f'one_{c}|fixed' for c in CEN]}, b)
    log('use2 captures b', b, {k: round(v[0], 5) for k, v in caps[b].items()}, round(time.time() - T0), 's')
above = lambda r: 'passed' if r[0] > 0 else 'not passed'
for b in BUDGETS:
    c = caps[b]
    fp, fb = c['fed']
    op = float(np.mean([c[f'one_{x}'][0] for x in CEN])); ob = np.mean([c[f'one_{x}'][1] for x in CEN], axis=0)
    key = f'b{b}'
    res2[key] = dict(
        captures={k: dict(point=v[0], ci95=ci95(v[1])) for k, v in c.items()},
        avg_one=dict(point=op, ci95=ci95(ob)),
        fed_minus_avg_one=summ(fp - op, fb - ob),
        fed_minus_best=summ(fp - c[f'one_{BEST2}'][0], fb - c[f'one_{BEST2}'][1]),
        fed_minus_cfg=summ(fp - c['cfg'][0], fb - c['cfg'][1]),
        fed_minus_pooled=summ(fp - c['pooled'][0], fb - c['pooled'][1]),
        fed_minus_one={x: summ(fp - c[f'one_{x}'][0], fb - c[f'one_{x}'][1]) for x in CEN},
        fixed_ridge_fed_minus_avg_one=summ(c['fed|fixed'][0] - np.mean([c[f'one_{x}|fixed'][0] for x in CEN]),
                                           c['fed|fixed'][1] - np.mean([c[f'one_{x}|fixed'][1] for x in CEN], axis=0)))
p2 = res2['b0.02']
hyp = {}
hyp['N1-H'] = dict(label='Use 2 capture, fed minus average of the 5 one_<c>, 2% list, failures days 31..90',
                   status='pre-registered (primary)', first=caps[0.02]['fed'][0], second=p2['avg_one']['point'],
                   **summ(p2['fed_minus_avg_one']['estimate'], caps[0.02]['fed'][1] - np.mean([caps[0.02][f'one_{x}'][1] for x in CEN], axis=0),
                          lambda r: 'Transfer holds' if r[0] > 0 else 'Transfer not shown'))
hyp['N1-S1'] = dict(label=f'Use 2 capture, fed minus best centre fixed on the old cohort ({BEST2}), 2%', status='pre-registered (described)',
                    first=caps[0.02]['fed'][0], second=caps[0.02][f'one_{BEST2}'][0], **p2['fed_minus_best'])
hyp['N1-S4'] = dict(label='Use 2 capture, fed with readouts minus cfg (model identity only), 2%', status='pre-registered',
                    first=caps[0.02]['fed'][0], second=caps[0.02]['cfg'][0],
                    **summ(p2['fed_minus_cfg']['estimate'], caps[0.02]['fed'][1] - caps[0.02]['cfg'][1], lambda r: 'passed' if r[0] > 0 else 'not passed'))
Sv = lib.Surv(S['T'], S['e']); r60 = R60['fed']
oe = lambda w: float(Sv.km_event(w, H_EVAL)[0] / (np.sum(w * r60) / np.sum(w)))
cal_b = np.array([oe(Wg[i].astype(np.float64)) for i in range(B)])
km = float(Sv.km_event(np.ones(n2), H_EVAL)[0])
hyp['N1-S5'] = dict(label='Calibration: observed KM failure share by day 90 among candidates / mean predicted risk (days 30..90, fed)',
                    status='pre-registered (described)', km_incidence=km, mean_pred=float(r60.mean()),
                    **summ(oe(np.ones(n2)), cal_b))
dec = pd.qcut(r60, 10, labels=False, duplicates='drop')
hyp['N1-S5']['by_tenth'] = [dict(pred=float(r60[dec == q].mean()),
                                 obs=float(lib.Surv(S['T'][dec == q], S['e'][dec == q]).km_event(np.ones(int((dec == q).sum())), H_EVAL)[0]))
                            for q in range(int(dec.max()) + 1)]
log('use2 done', round(time.time() - T0), 's')

sub = cap_all({k: R[k] for k in arms2}, 0.02, mask=newmask)
so = np.mean([sub[f'one_{x}'][1] for x in CEN], axis=0)
desc = dict(new_serials_use2_2pct=dict(captures={k: dict(point=v[0], ci95=ci95(v[1])) for k, v in sub.items()},
                                       fed_minus_avg_one=summ(sub['fed'][0] - np.mean([sub[f'one_{x}'][0] for x in CEN]), sub['fed'][1] - so),
                                       fed_minus_best=summ(sub['fed'][0] - sub[f'one_{BEST2}'][0], sub['fed'][1] - sub[f'one_{BEST2}'][1])))
within = {}
for j, c in enumerate(CEN):
    m = (S['hold'] == j).astype(float)
    x = cap_all({'fed': R['fed'], f'one_{c}': R[f'one_{c}']}, 0.02, mask=m)
    within[c] = dict(fed=x['fed'][0], own=x[f'one_{c}'][0], fed_minus_own=summ(x['fed'][0] - x[f'one_{c}'][0], x['fed'][1] - x[f'one_{c}'][1]))
desc['within_centre_lists_2pct'] = within
wc = {}
for k in arms2:
    sel = use2.lists(S, R[k], 0.02)
    ev = (S['e'] == 1) | (early & ~sel); ev2 = (S['e'] == 1) | (early & sel)
    wc[k] = dict(low=float((ev & sel).sum() / ev.sum()), high=float((ev2 & sel).sum() / ev2.sum()),
                 early_on_list=int((early & sel).sum()), early_off_list=int((early & ~sel).sum()), list_size=int(sel.sum()),
                 failures_on_list=int((sel & (S['e'] == 1)).sum()))
wc['avg_one'] = dict(low=float(np.mean([wc[f'one_{c}']['low'] for c in CEN])), high=float(np.mean([wc[f'one_{c}']['high'] for c in CEN])))
desc['worst_case_2pct'] = wc
sel = use2.lists(S, R['fed'], 0.02)
desc['early_leave_rate_fed_list'] = dict(on_list=float(early[sel].mean()), off_list=float(early[~sel].mean()))
log('use2 described done', round(time.time() - T0), 's')
del Wg

t1 = Dn.age0.values + Dn.exit_day.values + 1.0; e1 = Dn.event.values.astype(float); a1 = Dn.age0.values
S1 = {}
for name, arm in U1['arms'].items():
    if arm['chance']:
        S1[name] = np.zeros(len(Dn)); continue
    Bm = apply_stats(st_np(arm['stats']), use1.design(Dn, arm['cats']))
    S1[name] = -lib.mu_of(np.array(arm['theta']), Bm)
U1fed_max = float(np.abs(S1['fed'] - S1['pooled']).max())


class SparseAgeC:

    def __init__(self, t, e, a):
        self.ev = np.where(e == 1)[0]
        rows, cols = [], []
        for r_, i in enumerate(self.ev):
            j = np.where((a < t[i]) & (t > t[i]))[0]
            rows.append(np.full(len(j), r_)); cols.append(j)
        self.rows = np.concatenate(rows); self.cols = np.concatenate(cols); self.n = len(t)

    def series(self, risk, W):
        ri = risk[self.ev][self.rows]; rj = risk[self.cols]
        val = (ri > rj) + 0.5 * (ri == rj)
        M = sparse.csr_matrix((val, (self.rows, self.cols)), shape=(len(self.ev), self.n))
        C = sparse.csr_matrix((np.ones(len(self.rows)), (self.rows, self.cols)), shape=(len(self.ev), self.n))
        Wf = W.astype(np.float64)
        num = (Wf[:, self.ev] * (M @ Wf.T).T).sum(1); den = (Wf[:, self.ev] * (C @ Wf.T).T).sum(1)
        return num / den


Dr = load_record_drives('eval'); R1r = np.load(os.path.join(REC1, 'point_use1_dd90.npz'))['pooled']
te = np.where(Dr.fold.values == 0)[0]; tr_, er_, ar_ = use1.full(Dr.iloc[te])
Wt = lib.strat_boot(Dr.dc0.values[te], 3, 5)
chk1 = float(np.abs(lib.AgeC(tr_, er_, ar_, Wt).series(R1r[te]) - SparseAgeC(tr_, er_, ar_).series(R1r[te], Wt)).max())
m = np.where(Dn.dc0.values == 'ams5')[0]
chk2 = float(np.abs(lib.AgeC(t1[m], e1[m], a1[m]).series(S1['pooled'][m]) - SparseAgeC(t1[m], e1[m], a1[m]).series(S1['pooled'][m], np.ones((1, len(m))))).max())
log('sparse AgeC vs lib.AgeC max|diff|: record fold0', chk1, 'new ams5', chk2)
assert chk1 < 1e-12 and chk2 < 1e-12
del Dr

K = SparseAgeC(t1, e1, a1)
log('use1 comparable pairs', len(K.rows), 'failures', len(K.ev))
W1 = strat_boot_u8(Dn.dc0.values, B, SEED)
arms1 = ['pooled'] + [f'one_{c}' for c in CEN]
pt1 = {k: float(K.series(S1[k], np.ones((1, len(Dn))))[0]) for k in arms1}
bs1 = {k: np.concatenate([K.series(S1[k], W1[c0:c0 + CHUNK]) for c0 in range(0, B, CHUNK)]) for k in arms1}
log('use1 C', pt1, round(time.time() - T0), 's')
o1p = float(np.mean([pt1[f'one_{c}'] for c in CEN])); o1b = np.mean([bs1[f'one_{c}'] for c in CEN], axis=0)
hyp['N1-S2'] = dict(label='Use 1 C (age scale, delayed entry, to day 90), pooled minus average single centre', status='pre-registered',
                    first=pt1['pooled'], second=o1p,
                    **summ(pt1['pooled'] - o1p, bs1['pooled'] - o1b, lambda r: 'Ranking transfer holds' if r[0] > 0 else 'Ranking transfer not shown'))
hyp['N1-S3'] = dict(label=f'Use 1 C, pooled minus best centre fixed on the old cohort ({BEST1})', status='pre-registered (described)',
                    first=pt1['pooled'], second=pt1[f'one_{BEST1}'], **summ(pt1['pooled'] - pt1[f'one_{BEST1}'], bs1['pooled'] - bs1[f'one_{BEST1}']))
res1 = dict(C={k: dict(point=pt1[k], ci95=ci95(bs1[k])) for k in arms1}, avg_one=dict(point=o1p, ci95=ci95(o1b)),
            pooled_minus_one={c: summ(pt1['pooled'] - pt1[f'one_{c}'], bs1['pooled'] - bs1[f'one_{c}']) for c in CEN},
            fed_vs_pooled_max_abs_score=U1fed_max, chance_arms=[k for k, v in U1['arms'].items() if v['chance']],
            comparable_pairs=int(len(K.rows)), sparse_check=dict(record_fold0=chk1, new_ams5=chk2))
mn = np.where(~Dn.in_old.values)[0]
if Dn.event.values[mn].sum() > 0:
    Kn = SparseAgeC(t1[mn], e1[mn], a1[mn]); Wn = W1[:, mn]
    pn = {k: float(Kn.series(S1[k][mn], np.ones((1, len(mn))))[0]) for k in arms1}
    bn = {k: np.concatenate([Kn.series(S1[k][mn], Wn[c0:c0 + CHUNK]) for c0 in range(0, B, CHUNK)]) for k in arms1}
    desc['new_serials_use1'] = dict(C={k: dict(point=pn[k], ci95=ci95(bn[k])) for k in arms1}, failures=int(Dn.event.values[mn].sum()),
                                    pooled_minus_avg_one=summ(pn['pooled'] - np.mean([pn[f'one_{c}'] for c in CEN]),
                                                              bn['pooled'] - np.mean([bn[f'one_{c}'] for c in CEN], axis=0)))
else:
    desc['new_serials_use1'] = dict(failures=0, note='no failures among new serials; C undefined')

out = dict(status='pre-registered out-of-time test (protocol N1, validation/protocol.md)',
           recorded_protocol_sha256=recorded_protocol_hash(),
           frozen_choices_sha256=sha(os.path.join(N1, 'frozen_choices.json')), frozen_files=fc['files'],
           best_centre_use2=BEST2, best_centre_use1=BEST1,
           settings=dict(bootstrap_draws=B, seed=SEED, strata='data centre (day 0)', landmark=L, score_horizon_days=H_SCORE,
                         capture_horizon_days_after_landmark=H_EVAL, budgets=BUDGETS, one_lot='whole new cohort'),
           counts=counts, hypotheses=hyp, use2=res2, use1=res1, described=desc,
           use2_ridges={k: v['ridge'] for k, v in U2['arms'].items()},
           code_sha256={f: sha(os.path.join(HERE, f)) for f in ('common.py', 'evaluate.py', 'extract_new.py', 'train.py')},
           seconds=time.time() - T0)
json.dump(out, open(os.path.join(OUT, 'n1.json'), 'w'), indent=1)
for k, v in hyp.items():
    log(k, v['label'], '| est', v['estimate'], 'ci95', v['ci95'], '|', v.get('verdict', 'described'))
log('done', round(time.time() - T0), 's')
