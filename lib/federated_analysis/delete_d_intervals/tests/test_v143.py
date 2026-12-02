import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
import v143_common as V
import numpy as np
V.verify_vendor(); res = {}


def chk(name, cond): res[name] = bool(cond); print(('ok   ' if cond else 'FAIL ') + name, flush=True)


n = 15701; a = V.plan_truck(n, 5); np.random.seed(7); _ = [V.plan_truck(n, j) for j in (3, 9, 0)]; np.random.seed(1234); b = V.plan_truck(n, 5)
chk('truck plan identical after other draws and a changed global seed', np.array_equal(a['idx'], b['idx']))
chk('truck plan differs between draws', not np.array_equal(a['idx'], V.plan_truck(n, 6)['idx']))
chk('truck: d = 785 deleted, m = 14916, no duplicates, sorted', a['d'] == 785 and a['m'] == 14916 and len(a['idx']) == 14916 and len(np.unique(a['idx'])) == 14916 and np.all(np.diff(a['idx']) > 0))
chk('truck: scale s = sqrt(m/d) = 4.359', abs(a['s'] - np.sqrt(14916 / 785)) < 1e-12 and abs(a['s'] - 4.359) < 1e-3)
fr = np.random.default_rng(1).integers(0, 10, n); kept = np.zeros(n, bool); kept[a['idx']] = True
chk('truck: kept trucks keep their original fleet label (indexing, not reassignment)', np.array_equal(fr[a['idx']], fr[kept]))
cen = np.array(['ams5'] * 3000 + ['iad1'] * 4000 + ['phx1'] * 5000 + ['sac0'] * 2500 + ['sac2'] * 1999); rng = np.random.default_rng(3); cen = cen[rng.permutation(len(cen))]
p1 = V.plan_drive(cen, 4); np.random.seed(99); _ = V.plan_drive(cen, 8); p2 = V.plan_drive(cen, 4)
chk('drive plan identical after other draws', np.array_equal(p1['keep'], p2['keep']))
dd = {c: int((~p1['keep'][cen == c]).sum()) for c in sorted(set(cen))}
chk('drive deletion stratified: d_c = round(0.05 n_c) in every centre', all(dd[c] == int(round(0.05 * (cen == c).sum())) for c in dd))
chk('drive scale s = sqrt(m/d)', abs(p1['s'] - np.sqrt(p1['keep'].sum() / sum(dd.values()))) < 1e-12)
if '--drives-real' in sys.argv:
    import c_drive_lib as DL
    D, S0, pos = DL.load_eval(); pl = V.plan_drive(D.dc0.values, 0); w = pl['keep'][pos.loc[S0['D'].serial_number.values].values]; S = DL.take(S0, np.where(w)[0])
    chk('real drives: every centre in every training cell', all(((S['hold'] == j) & (S['fold'] != f)).sum() > 0 for j in range(len(DL.CEN)) for f in range(5)))
    chk('real drives: kept rows are unique units, record folds inherited', len(set(S['D'].serial_number)) == len(S['D']) and np.array_equal(S['fold'], S0['fold'][np.where(w)[0]]))
    chk('real drives: record tie hash inherited', np.array_equal(S['D'].h.values, S0['D'].h.values[np.where(w)[0]]))
rng = np.random.default_rng(11)
for nT in (40, 100, 200):
    T = rng.normal(0, 1, nT); iv = V.interval(0.0, T); lo, hi = np.quantile(T, [.025, .975], method='weibull')
    chk(f'no clamping at B={nT}: interval endpoints are inside the draw range', T.min() < lo and hi < T.max() and abs(iv['CI'][0] + hi) < 1e-12 and abs(iv['CI'][1] + lo) < 1e-12 and not iv['clamped'])
chk('B < 40 returns no interval', V.interval(0.0, rng.normal(0, 1, 39)).get('too_few', False))
n0 = 400; d0 = V.n_delete(n0); s0 = np.sqrt((n0 - d0) / d0); cover = 0; reps = 400
for r in range(reps):
    x = rng.normal(0.0, 1.0, n0); th = x.mean(); T = np.empty(200)
    for i in range(200): keep = np.ones(n0, bool); keep[rng.choice(n0, d0, replace=False)] = False; T[i] = s0 * (x[keep].mean() - th)
    iv = V.interval(th, T); cover += iv['CI'][0] <= 0.0 <= iv['CI'][1]
res['coverage_mean_n400'] = cover / reps; chk(f'coverage of delete-d interval for a mean, 400 replications: {cover / reps:.3f} (needs 0.93 to 0.97)', 0.93 <= cover / reps <= 0.97)
Tb = rng.normal(0, 1, 200); i0 = V.interval(0.0, Tb)['CI']; i1 = V.interval(0.0, Tb + 0.7)['CI']
chk('a shift of +0.7 in the draws moves the interval by -0.7', abs((i1[0] - i0[0]) + 0.7) < 1e-12 and abs((i1[1] - i0[1]) + 0.7) < 1e-12)
ok = all(v for k, v in res.items() if isinstance(v, bool)); res['pass_'] = ok
os.makedirs(os.path.join(V.OUT, 'gates'), exist_ok=True); json.dump(res, open(os.path.join(V.OUT, 'gates', 'g4_g5_tests.json'), 'w'), indent=1)
print('G4/G5', 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
