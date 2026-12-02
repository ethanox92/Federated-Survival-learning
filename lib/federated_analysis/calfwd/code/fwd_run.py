import argparse
from common import *
import ladder, cells
import fwd_use2 as F2, fwd_use1c as F1

ap = argparse.ArgumentParser()
ap.add_argument('stage'); ap.add_argument('--cohort', default='A'); ap.add_argument('--s', type=int, default=90); ap.add_argument('--mode', default='fwd')
ap.add_argument('--draws', default='0:0'); ap.add_argument('--days-dir', default=DAYS_DIR); ap.add_argument('--out-root', default=OUT)
ap.add_argument('--no-guard', action='store_true'); ap.add_argument('--subset-mod', type=int, default=None)
A = ap.parse_args()

CODE_FILES = ['common.py', 'ladder.py', 'dataview.py', 'fwd_use2.py', 'fwd_use1c.py', 'cells.py', 'fwd_run.py', 'd014_patch.py', 'run_patched.py', 'assemble.py']


def manifest_key(cell):
    h = hashlib.sha256()
    h.update(sha_file(os.path.join(os.path.dirname(TOP), 'resampling.json')).encode())
    for f in sorted(os.listdir(os.path.join(TOP, 'vendor'))):
        p = os.path.join(TOP, 'vendor', f)
        if os.path.isfile(p):
            h.update(sha_file(p).encode())
    for f in CODE_FILES:
        h.update(sha_file(os.path.join(HERE, f)).encode())
    h.update(f'{cell.cohort}|{cell.s}|{cell.mode}|{A.subset_mod}'.encode())
    return h.hexdigest()


def guard():
    if A.no_guard:
        assert os.path.abspath(A.days_dir) != os.path.abspath(DAYS_DIR), '--no-guard only for synthetic data'
        return
    if not os.path.exists(os.path.join(TOP, 'FREEZE_DONE')):
        raise SystemExit('refused: calfwd/FREEZE_DONE does not exist (no forward number before the freeze)')


guard()
real = os.path.abspath(A.days_dir) == os.path.abspath(DAYS_DIR)
cell = cells.Cell(A.cohort, A.s, A.mode, days_dir=A.days_dir, subset_mod=A.subset_mod, outcome_tag='real' if real else None, use_cache=real)
CD = os.path.join(A.out_root, cell.name); os.makedirs(CD, exist_ok=True)
KEY = manifest_key(cell)
if A.stage == 'point' and real:
    plan = CALENDAR_PLAN
    if (A.cohort, A.s, A.mode) == (plan['cohort'], plan['decision_day'], plan['mode']):
        decision_path = os.path.join(CD, 'decision.json')
        if os.path.exists(decision_path):
            with open(decision_path) as source:
                if json.load(source).get('extend') is not plan['extend']:
                    raise ValueError('Calendar-forward extension decision differs from the study protocol')
        else:
            dump(decision_path, {'extend': plan['extend'], 'decision_date': plan['decision_date']})
T0 = time.time()


def cap_extra(Ssc, R):
    out = {}
    Sv = lib.Surv(Ssc['T'], Ssc['e']); r = R['fed|tuned']; H = Ssc['H']
    km = float(Sv.km_event(np.ones(len(r)), H)[0])
    out['calibration'] = dict(km_incidence=km, mean_pred=float(r.mean()), obs_over_pred=km / float(r.mean()))
    strata = Ssc['D'].dc0.values + '|' + Ssc['D'].model0.values
    early = (Ssc['e'] == 0) & (Ssc['T'] < H)
    ip, wc = {}, {}
    for k in [k for k in R if k.endswith('|tuned') and np.all(np.isfinite(R[k]))]:
        sel = use2.lists(Ssc, R[k], BUDGET)
        ip[k] = dict(cm=lib.ipcw_capture(Ssc['T'], Ssc['e'], sel, np.ones(len(sel)), H, strata),
                     cml=lib.ipcw_capture(Ssc['T'], Ssc['e'], sel, np.ones(len(sel)), H, strata + '|' + sel.astype(str)))
        ev = (Ssc['e'] == 1) | (early & ~sel); ev2 = (Ssc['e'] == 1) | (early & sel)
        wc[k] = dict(low=float((ev & sel).sum() / ev.sum()), high=float((ev2 & sel).sum() / ev2.sum()), early_on_list=int((early & sel).sum()), early_off_list=int((early & ~sel).sum()),
                     list_size=int(sel.sum()), failures_on_list=int(((Ssc['e'] == 1) & sel).sum()))
    out['ipcw'], out['worstcase'] = ip, wc
    out['per_centre_candidates'] = {c: int((Ssc['hold'] == j).sum()) for j, c in enumerate(CEN)}
    out['per_centre_test_events'] = {c: int(Ssc['e'][Ssc['hold'] == j].sum()) for j, c in enumerate(CEN)}
    return out


if A.stage == 'point':
    Str, Ssc = cell.tables(attach=False)
    mem_path = os.path.join(CD, 'ca2_members.json')
    mem = cells.ca2_members(Str)
    if os.path.exists(mem_path):
        assert json.load(open(mem_path))['members'] == mem
    else:
        dump(mem_path, dict(members=mem, rule='>= 20 training events in every fold training set', key=KEY))
    D1 = cell.use1_table()
    res, R, U1 = cells.point_run(cell, Str, Ssc, D1)
    res['extra'] = cap_extra(Ssc, R); res['key'] = KEY; res['ladder_attempts_log'] = ladder.ATTEMPTS[:200]; res['accepted_abnormal'] = ladder.ACCEPTED
    dump(os.path.join(CD, 'point.json'), res)
    np.savez(os.path.join(CD, 'point.npz'), **{k: v for k, v in R.items()}, ssc_serial=Ssc['D'].serial_number.values)
    print('point done', cell.name, round(time.time() - T0), 'cpu', cpu())

elif A.stage == 'fixed-capture':
    import pcommon
    point = json.load(open(os.path.join(CD, 'point.json')))
    members = json.load(open(os.path.join(CD, 'ca2_members.json')))
    if point['key'] != KEY or members['key'] != KEY:
        raise ValueError('Run the point fit for this version of the model first')
    centres = members['members']
    if not centres:
        raise ValueError('No centre meets the training event threshold')
    arms = ['fed|tuned'] + [f'one_{c}|tuned' for c in centres]
    _, scoring = cell.tables(attach=False)
    with np.load(os.path.join(CD, 'point.npz'), allow_pickle=True) as saved:
        if not np.array_equal(saved['ssc_serial'], scoring['D'].serial_number.values):
            raise ValueError('Stored predictions refer to different evaluation drives')
        risks = {arm: saved[arm] for arm in arms}
    if any(not np.isfinite(scores).all() for scores in risks.values()):
        raise ValueError('An eligible arm has missing predictions')
    F2.attach_outcomes(scoring, cell.O)
    count = 1000
    weights = pcommon.strat_boot_u8(scoring['D'].dc0.values, count, BOOT_SEED2)
    paired = []
    for start in range(0, count, 50):
        sample = weights[start:start + 50].astype(np.float32)
        captures = use2.captures(scoring, risks, BUDGET, sample)
        paired.extend(captures[arms[0]] - np.mean([captures[arm] for arm in arms[1:]], axis=0))
    caps = point['use2']['capture'][str(BUDGET)]
    gain = caps[arms[0]] - np.mean([caps[arm] for arm in arms[1:]])
    ci = np.percentile(paired, [2.5, 97.5])
    dump(os.path.join(CD, 'fixed_capture.json'), dict(
        cell=cell.name, centres=centres, quota=BUDGET, draws=count, seed=BOOT_SEED2,
        gain_pp=100 * gain, percentile_95_pp=(100 * ci).tolist(),
    ))

elif A.stage == 'boot':
    Str, Ssc = cell.tables(attach=False)
    z = load_npz(os.path.join(CD, 'point.npz')); R = {k: z[k] for k in z if k != 'ssc_serial'}
    assert np.array_equal(z['ssc_serial'], Ssc['D'].serial_number.values)
    F2.attach_outcomes(Ssc, cell.O)
    B = 1000; W = strat = None
    import pcommon
    W = pcommon.strat_boot_u8(Ssc['D'].dc0.values, B, BOOT_SEED2)
    keys = [k for k in R if k.endswith('|tuned') and np.all(np.isfinite(R[k]))]
    out = {}
    for b in (0.02, 0.01, 0.05):
        parts = {k: [] for k in keys}
        for c0 in range(0, B, 50):
            cc = use2.captures(Ssc, {k: R[k] for k in keys}, b, W[c0:c0 + 50].astype(np.float32))
            for k in keys:
                parts[k].append(cc[k])
        out[f'cap_{b}'] = {k: np.concatenate(v).tolist() for k, v in parts.items()}
    within = {}
    for j, c in enumerate(CEN):
        m = (Ssc['hold'] == j).astype(float); kk = [k for k in keys if k == 'fed|tuned' or k == f'one_{c}|tuned']
        parts = {k: [] for k in kk}
        for c0 in range(0, B, 50):
            cc = use2.captures(Ssc, {k: R[k] for k in kk}, BUDGET, W[c0:c0 + 50].astype(np.float32), mask=m)
            for k in kk:
                parts[k].append(cc[k])
        within[c] = {k: np.concatenate(v).tolist() for k, v in parts.items()}
    out['within'] = within
    dump(os.path.join(CD, 'boot.json'), dict(out=out, B=B, seed=BOOT_SEED2, key=KEY, status='descriptive, conditional on the fitted models'))
    print('boot done', round(time.time() - T0), 'cpu', cpu())

elif A.stage == 'refit':
    i0, i1 = map(int, A.draws.split(':'))
    dd = os.path.join(CD, 'draws'); os.makedirs(dd, exist_ok=True)
    if i1 > 200:
        dec = os.path.join(CD, 'decision.json')
        if not (os.path.exists(dec) and json.load(open(dec)).get('extend') is True):
            raise SystemExit('refused: draws 200..399 need decision.json with extend = true, recorded before any contrast is read')
    Str, Ssc = cell.tables(attach=False); D1 = cell.use1_table()
    for i in range(i0, i1):
        fn = os.path.join(dd, f'draw{i:03d}.json')
        if os.path.exists(fn):
            assert json.load(open(fn))['key'] == KEY, f'{fn}: manifest key differs (protocol or code changed); not reused'
            continue
        t = time.time()
        out = cells.refit_draw(cell, i, Str, Ssc, D1)
        out['key'] = KEY; out['wall_s'] = round(time.time() - t, 1)
        dump(fn, out)
        print('draw', i, out['wall_s'], 's', flush=True)
    print('refit done', cpu())

elif A.stage == 'assemble':
    import assemble
    assemble.main(cell, CD, KEY)

else:
    raise SystemExit('unknown stage')
