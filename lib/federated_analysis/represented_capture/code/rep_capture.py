import os, sys, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'vendor'))
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    assert os.environ.get(_v) == '1', f'{_v} must be 1'
import numpy as np, pandas as pd
from pcommon import *

L30 = P['use2']['landmark']; ARMS = ['fed|tuned'] + ONE
QS = [0.01, 0.02, 0.05]
M4 = os.path.join(BASE, 'ranking_sensitivity', 'out', 'drives_m1_m4.json')
FED_REC, AVG_REC = 0.5174703990365139, 0.44403661482251533

D = load_drives()
C = use2.at_risk(D, L30)
T = (C.exit_day.values - L30).astype(float); E = C.event.values.astype(float); H = float(use2.END - L30)
FC = FastCap(T, E, C.fold.values, H, C)
R = load_npz(F_U2); O = {k: FC.orders(R[k]) for k in ARMS}
N = len(C)
ev = (E == 1) & (T <= H)

HELD = {c: [sorted(use1.catalogue(D[(D.dc0.values == c) & (D.fold.values != f)], np.ones(int(((D.dc0.values == c) & (D.fold.values != f)).sum())), None)['model0'])
            for f in range(5)] for c in CEN}
MASK = {}
for c in CEN:
    m = np.zeros(N, bool)
    for f in range(5):
        m |= (C.fold.values == f) & C.model0.isin(HELD[c][f]).values
    MASK[c] = m.astype(float)
ONES = np.ones(N)


def cap_rebased(arm, w, mask, b):
    wm = w * mask
    sel = FC.sel(O[arm], wm, b)
    return FC.cap(sel, wm)[0]


def cap_notrebased(arm, w, mask, b):
    sel = FC.sel(O[arm], w, b)
    return FC.cap(sel, w * mask)[0]


def summary(w, qs, rebased=True, restricted=True, only2=False):
    fn = cap_rebased if rebased else cap_notrebased
    out = {}
    for q in qs:
        fed = []; loc = []
        for j, c in enumerate(CEN):
            mk = MASK[c] if restricted else ONES
            fed.append(fn('fed|tuned', w, mk, q)); loc.append(fn(f'one_{c}|tuned', w, mk, q))
        out[q] = dict(fed=float(np.mean(fed)), local=float(np.mean(loc)), diff=float(np.mean(fed) - np.mean(loc)),
                      fed_c=[float(x) for x in fed], local_c=[float(x) for x in loc], diff_c=[float(a - b) for a, b in zip(fed, loc)])
    return out


def unres_point(q):
    f = cap_rebased('fed|tuned', ONES, ONES, q); l = np.mean([cap_rebased(a, ONES, ONES, q) for a in ONE])
    return float(f), float(l)


def dump(name, obj):
    json.dump(obj, open(os.path.join(OUT, name), 'w'), indent=1, default=lambda x: float(x) if not isinstance(x, (list, dict)) else None)


mode = sys.argv[1]
T0 = time.time()
if mode == 'gate':
    z = json.load(open(M4))['M4']['per_centre']
    held_ok = all(z[c]['held_models_by_fold'][f] == HELD[c][f] for c in CEN for f in range(5))
    f2, l2 = unres_point(0.02)
    g = dict(held_equal_M4=held_ok, fed=f2, avg_local=l2, fed_rec=FED_REC, avg_rec=AVG_REC, d_fed=f2 - FED_REC, d_avg=l2 - AVG_REC,
             diff=f2 - l2, diff_rec=FED_REC - AVG_REC, n_candidates=N, held={c: HELD[c][0] for c in CEN},
             held_same_all_folds={c: all(HELD[c][f] == HELD[c][0] for f in range(5)) for c in CEN})
    g['passed'] = bool(held_ok and abs(g['d_fed']) < 1e-9 and abs(g['d_avg']) < 1e-9 and abs(g['diff'] - g['diff_rec']) < 1e-9)
    rb = json.load(open(RECORD_BOOT2 if 'RECORD_BOOT2' in globals() else F_BOOT2))['use2_b0.02']
    g['record_points_max_abs_diff'] = float(max(abs(cap_rebased(a, ONES, ONES, 0.02) - rb[a]['point']) for a in ARMS if a in rb))
    dump('gate.json', g); print(json.dumps(g, indent=1))
    sys.exit(0 if g['passed'] else 3)

assert json.load(open(os.path.join(OUT, 'gate.json')))['passed'], 'gate not passed'
if mode == 'point':
    res = dict(n_candidates=N, events_total=int(ev.sum()), retained={c: dict(candidates=int(MASK[c].sum()), events=int((ev * MASK[c]).sum()),
               share_candidates=float(MASK[c].mean())) for c in CEN}, held={c: HELD[c][0] for c in CEN})
    res['unrestricted'] = summary(ONES, QS, True, False)
    res['restricted_rebased'] = summary(ONES, QS, True, True)
    res['restricted_notrebased'] = summary(ONES, QS, False, True)
    dump('point.json', {str(k): v for k, v in res.items()} if False else res)
    print(json.dumps({k: v for k, v in res.items() if k != 'held'}, indent=1, default=float))
elif mode in ('boot200', 'boot2000'):
    B, seed = (200, 11) if mode == 'boot200' else (2000, 3)
    W = strat_boot_u8(C.dc0.values, B, seed)
    qs = QS if B == 200 else [0.02]
    rows = {k: [] for k in ('unres', 'res', 'nore')}
    for i in range(B):
        w = W[i].astype(float)
        rows['unres'].append(summary(w, qs, True, False)); rows['res'].append(summary(w, qs, True, True))
        if B == 200:
            rows['nore'].append(summary(w, [0.02], False, True))
        if i % 20 == 0:
            print(mode, i, round(time.time() - T0), 's', flush=True)
    out = dict(B=B, seed=seed, kind='fixed-model bootstrap, stored predictions, whole drives within centre, lists re-formed per draw')
    for key in rows:
        if not rows[key]: continue
        out[key] = {}
        for q in rows[key][0]:
            col = lambda f: np.array([r[q][f] for r in rows[key]], float)
            out[key][str(q)] = dict(fed=ci(col('fed')), local=ci(col('local')), diff=ci(col('diff')), diff_sd=float(np.nanstd(col('diff'), ddof=1)),
                                    n_nan=int(np.isnan(col('diff')).sum()), share_draws_gt0=float(np.nanmean(col('diff') > 0)),
                                    diff_c=[ci([r[q]['diff_c'][j] for r in rows[key]]) for j in range(5)])
    dump(f'{mode}.json', out); print(json.dumps(out, indent=1, default=float))
print('done', round(time.time() - T0), 's')
