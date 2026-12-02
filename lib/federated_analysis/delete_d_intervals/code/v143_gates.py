import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v143_common as V
import numpy as np
V.verify_vendor()
mode = sys.argv[1]; RES = os.path.join(V.OUT, 'gates'); os.makedirs(RES, exist_ok=True)
save = lambda n, d: json.dump(d, open(os.path.join(RES, n), 'w'), indent=1, default=float)
import c_common as C
import c_assemble as A


def maxdiff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.isnan(a).any() != np.isnan(b).any() or (np.isnan(a) != np.isnan(b)).any(): return float('inf')
    return float(np.nanmax(np.abs(a - b))) if a.size else 0.0


if mode == 'g1':
    ref = V.read_draw('truck', 'ref', 0, ('splits',)); assert ref is not None, 'run v143_truck.py ref first'
    vals = A.truck_draw_values([dict(payload=ref)]); fx = json.load(open(os.path.join(C.J, 'readouts_and_calibration', 'r1r2', 'out', 'r12_fixed.json')))['contrasts']
    cols = ref['cols']; km = lambda a: float(np.mean([s['km'][cols.index(a)] for s in ref['splits']]))
    d_cap = dict(fed70=abs(km('fed70') - 0.5727724020421368), single70=abs(km('single70') - 0.5110578122377495))
    gated = ['km:R1a_fed70_minus_fed0', 'km:R1b_fed70_minus_fed30', 'km:R2a_fed_minus_avg_random', 'km:R2c_fed_minus_largest_random']
    d_g = {k: abs(float(vals[k][0]) - fx[k]['est']) for k in gated}
    d_other = {k: abs(float(vals[k][0]) - fx[k]['est']) for k in vals if k in fx and k not in gated and not k.startswith('_') and not np.isnan(vals[k][0])}
    clean = not any(f.get('arm') in ('fed70', 'fed0', 'fed30', 'single70') for f in ref['fails'])
    ok = d_cap['fed70'] < 1e-9 and d_cap['single70'] < 1e-9 and max(d_g.values()) < 1e-9 and clean
    save('g1.json', dict(pass_=bool(ok), capture_diff=d_cap, gated_diff=d_g, reported_diff_other=d_other, ladder_events=ref['attempts'], failed_cells=len(ref['fails']), failed_cell_arms=sorted({str(f.get('arm')) for f in ref['fails']}), fit_counts=ref['fit_counts']))
    print('GATE G1', 'PASS' if ok else 'FAIL', d_cap, max(d_g.values()), 'ladder events', ref['attempts'], 'failed cells', len(ref['fails'])); sys.exit(0 if ok else 1)

if mode == 'g2':
    ref = V.read_draw('drive', 'ref', 0, ('caps',)); assert ref is not None, 'run v143_drive.py ref first'
    cap = ref['caps']['0.02']; fed = cap['fed|tuned']; cen = ['ams5', 'iad1', 'phx1', 'sac0', 'sac2']; avg = float(np.mean([cap[f'one_{c}|tuned'] for c in cen]))
    ok = abs(fed - 0.51747) < 5e-6 and abs(avg - 0.44404) < 5e-6 and not ref['fails']
    P = json.loads((C.RECORD_OUT / 'drive_point.json').read_text())
    vals = A.drive_draw_values([dict(payload=ref)]); dd = {k: abs(float(vals[k][0]) - P[k]) for k in vals if k in P}
    ok = ok and max(dd.values()) < 1e-9
    save('g2.json', dict(pass_=bool(ok), fed=fed, avg_centre=avg, diff_vs_stored_point=dd)); print('GATE G2', 'PASS' if ok else 'FAIL', fed, avg, max(dd.values())); sys.exit(0 if ok else 1)

if mode == 'g3t':
    import c_truck_lib as TL
    D = TL.Q.load(); res = {}
    for i in (0, 1):
        st = C.primary_anchor('truck', i)['splits'][0]
        tb, _ = TL.truck_split(D, i, 0); d = 0.0
        for key in ('km', 'c1', 'c2', 'own_rand', 'own_cfg'): d = max(d, maxdiff(tb[key], st[key]))
        for q in st['quota']: d = max(d, maxdiff(tb['quota'][q], st['quota'][q]))
        res[i] = d; print('draw', i, 'max diff vs stored primary draw (split 0)', d, flush=True)
    ok = all(v < 1e-9 for v in res.values()); save('g3_truck.json', dict(pass_=bool(ok), diff=res)); print('GATE G3 trucks', 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)

if mode == 'g3d':
    import c_drive_lib as DL
    D, S0, pos = DL.load_eval(); st = C.primary_anchor('drive', 0)
    plan = DL.resample_plan(D, S0, pos, 0); S = DL.take(S0, plan['idx'], plan['fold'], plan['inner']); DL.CTX['i'] = 0
    R, LAM, fail = DL.groups_crossfit(S); new = DL.draw_statistics(S, R); d = 0.0
    for b in st['caps']: d = max(d, maxdiff([new['caps'][b][k] for k in sorted(st['caps'][b])], [st['caps'][b][k] for k in sorted(st['caps'][b])]))
    ok = d < 1e-9 and not fail; save('g3_drive.json', dict(pass_=bool(ok), diff=d)); print('GATE G3 drives', 'PASS' if ok else 'FAIL', d); sys.exit(0 if ok else 1)
