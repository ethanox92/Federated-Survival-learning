import os, sys, json, glob, tempfile, shutil
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c_common as C
import c_diag as DG


def load_all(cohort, mode, B):
    files = sorted(glob.glob(os.path.join(C.OUT, f'{cohort}_{mode}', 'draw*.json')))
    recs = [json.load(open(f)) for f in files]; ids = [r['manifest']['i'] for r in recs]
    if len(set(ids)) != len(ids): raise SystemExit('REJECT: duplicate draw ids')
    miss = sorted(set(range(B)) - set(ids)); extra = sorted(set(ids) - set(range(B)))
    if miss or extra: raise SystemExit(f'REJECT: missing draws {miss[:10]}... extra {extra[:10]}')
    ms = {(r['manifest']['protocol_sha'], r['manifest']['vendor_sha'], r['manifest']['code_sha'], r['manifest']['cohort'], r['manifest']['mode']) for r in recs}
    if len(ms) != 1: raise SystemExit(f'REJECT: mixed manifests ({len(ms)} different)')
    for r in recs:
        if r['key'] != C.key_of(r['manifest']): raise SystemExit('REJECT: key does not match manifest')
        if bool(r['payload'].get('fails')) != (len(r['payload'].get('fails', [])) > 0): raise SystemExit('REJECT: inconsistent failure status')
    return sorted(recs, key=lambda r: r['manifest']['i'])


TRUCK_C = {'R1a_fed70_minus_fed0': ('fed70', 'fed0'), 'R1b_fed70_minus_fed30': ('fed70', 'fed30'), 'R2a_fed_minus_avg_random': ('fed70', 'single70'),
           'R2b_feds3_minus_avg_config': ('feds3', 'singles3'), 'R2c_fed_minus_largest_random': ('fed70', 'single70_largest'),
           'R2d_feds3_minus_largest_config': ('feds3', 'singles3_largest')}


def truck_draw_values(recs):
    cols = recs[0]['payload']['cols']; V = {}
    def mean_over_splits(f): return np.array([np.mean([f(s) for s in r['payload']['splits']]) for r in recs])
    for en in ('km', 'c1', 'c2'):
        for nm, (a, b) in TRUCK_C.items():
            V[f'{en}:{nm}'] = mean_over_splits(lambda s, a=a, b=b, en=en: s[en][cols.index(a)] - s[en][cols.index(b)])
    V['km:T5_own_random_fleets'] = mean_over_splits(lambda s: s['own_rand'][0] - s['own_rand'][1])
    V['km:T6_own_config_fleets'] = mean_over_splits(lambda s: s['own_cfg'][0] - s['own_cfg'][1])
    for q in recs[0]['payload']['splits'][0]['quota']: V[f'km:T10_quota_{q}'] = mean_over_splits(lambda s, q=q: s['quota'][q][0] - s['quota'][q][1])
    V['_within_draw_sd_km:R2a'] = np.array([np.std([s['km'][cols.index('fed70')] - s['km'][cols.index('single70')] for s in r['payload']['splits']], ddof=1) for r in recs])
    return V


def drive_draw_values(recs):
    cen = ['ams5', 'iad1', 'phx1', 'sac0', 'sac2']; V = {}
    for b in recs[0]['payload']['caps']:
        g = lambda r, k, b=b: r['payload']['caps'][b][k]
        V[f'D1_fed_minus_avg_center_b{b}'] = np.array([g(r, 'fed|tuned') - np.mean([g(r, f'one_{c}|tuned') for c in cen]) for r in recs])
        V[f'D2_readouts_vs_identity_b{b}'] = np.array([g(r, 'fed|tuned') - g(r, 'cfg|tuned') for r in recs])
        V[f'D3a_fed_minus_sac2_b{b}'] = np.array([g(r, 'fed|tuned') - g(r, 'one_sac2|tuned') for r in recs])
        V[f'D3b_fed_minus_draw_best_center_b{b}'] = np.array([g(r, 'fed|tuned') - max(g(r, f'one_{c}|tuned') for c in cen) for r in recs])
    for c in cen: V[f'D4_within_{c}'] = np.array([r['payload']['within'][c]['fed|tuned'] - r['payload']['within'][c][f'one_{c}|tuned'] for r in recs])
    for m in ('rf', 'aj', 'ipcw_cm'):
        d7 = lambda r, k, m=m: r['payload']['d7'][k][m]
        V[f'D7_{m}_fed_minus_avg_center'] = np.array([d7(r, 'fed|tuned') - np.mean([d7(r, f'one_{c}|tuned') for c in cen]) for r in recs])
    return V


def estimates(kind, V):
    P = {}
    if kind == 'truck':
        fx = json.load(open(os.path.join(os.path.dirname(C.FULL), '..', 'readouts_and_calibration', 'r1r2', 'out', 'r12_fixed.json'))) if False else None
        fx = json.load(open(os.path.join(C.J, 'readouts_and_calibration', 'r1r2', 'out', 'r12_fixed.json')))
        for k in V:
            if k in fx['contrasts']: P[k] = fx['contrasts'][k]['est']
        tp = json.load(open(os.path.join(C.OUT, 'truck_point.json')))
        P.update(tp)
    else:
        P = json.load(open(os.path.join(C.OUT, 'drive_point.json')))
    return P


def run(kind, B):
    mode = 'primary'; recs = load_all(kind, mode, B); V = truck_draw_values(recs) if kind == 'truck' else drive_draw_values(recs)
    P = estimates(kind, V); res = dict(kind=kind, B=B, manifest=recs[0]['manifest'], contrasts={}, failures=[dict(i=r['manifest']['i'], fails=r['payload']['fails']) for r in recs if r['payload']['fails']])
    for k, d in V.items():
        if k.startswith('_'): continue
        if k not in P: res['contrasts'][k] = dict(skipped='no stored point estimate'); continue
        complete = not np.isnan(d).any(); iv = DG.interval(P[k], d); st = DG.stability(P[k], d) if (~np.isnan(d)).sum() > 100 else dict(unstable=True, why=['too few draws'], by_B={}, final={}, mc_se={}, sd_rel_se=float('nan'))
        res['contrasts'][k] = dict(interval=iv, shape=DG.shape(d) if (~np.isnan(d)).sum() > 3 else {}, stability=st, reading=DG.reading(iv, st, complete), complete=bool(complete))
    json.dump(res, open(os.path.join(C.OUT, f'c_results_{kind}.json'), 'w'), indent=1, default=float)
    lines = [f'# Part C {kind} full-procedure intervals (B = {B}); generated by c_assemble.py', '', '| contrast | est (pp) | N | P | Bc | draw mean - est | reading |', '|---|---|---|---|---|---|---|']
    pp = lambda a: f'[{100 * a[0]:.1f}, {100 * a[1]:.1f}]'
    for k, v in res['contrasts'].items():
        if 'interval' in v:
            iv = v['interval']; lines.append(f"| {k} | {100 * iv['est']:.1f} | {pp(iv['N'])} | {pp(iv['P'])} | {pp(iv['Bc'])} | {100 * iv['bias']:.1f} | {v['reading']} |")
    open(os.path.join(os.path.dirname(C.OUT) if 'C_OUT' not in os.environ else C.OUT, f'RESULTS_C_{kind}.md'), 'w').write('\n'.join(lines) + '\n')
    open(os.path.join(C.OUT, 'eligibility.csv'), 'w').write('arm_group,rule,cells_eligible\ncapture (trucks and drives),record rule no threshold,all\n')
    with open(os.path.join(C.OUT, 'fit_attempts.csv'), 'w') as f:
        f.write('draw,fits,retried,failed\n')
        for r in recs: fc = r['payload']['fit_counts']; f.write(f"{r['manifest']['i']},{fc['fits']},{fc['retried']},{fc['failed']}\n")
    print('assembled', kind, B, 'draws; wrote c_results_%s.json' % kind)


def selftest():
    tmp = tempfile.mkdtemp(); os.environ['C_OUT'] = tmp; import importlib; importlib.reload(C)
    rng = np.random.default_rng(0); cols = ['fed70', 'fed0', 'fed30', 'single70', 'feds3', 'singles3', 'singles3_largest', 'single70_largest']
    def fake(i): return dict(i=i, cols=cols, splits=[dict(km=list(rng.random(8)), c1=list(rng.random(8)), c2=list(rng.random(8)), own_rand=[.5, .4], own_cfg=[.5, .5],
                                                       quota={'0.25': [.5, .4]}) for _ in range(10)], fails=[], fit_counts=dict(fits=1, retried=0, failed=0))
    for i in range(3): C.write_draw('truck', 'primary', i, fake(i))
    try: load_all('truck', 'primary', 4); print('SELFTEST FAIL: missing draw accepted'); return 1
    except SystemExit as e: print('rejects missing draw:', e)
    C.write_draw('truck', 'primary', 3, fake(3)); r = load_all('truck', 'primary', 4); V = truck_draw_values(r); assert 'km:R2a_fed_minus_avg_random' in V
    fp = C.draw_path('truck', 'primary', 3); rec = json.load(open(fp)); rec['manifest']['code_sha'] = 'x' * 64; json.dump(rec, open(fp, 'w'))
    try: load_all('truck', 'primary', 4); print('SELFTEST FAIL: mixed manifest accepted'); return 1
    except SystemExit as e: print('rejects mixed manifest:', e)
    rec = json.load(open(C.draw_path('truck', 'primary', 2))); rec['manifest']['code_sha'] = 'x' * 64; json.dump(rec, open(C.draw_path('truck', 'primary', 2), 'w'))
    shutil.copy(C.draw_path('truck', 'primary', 1), C.draw_path('truck', 'primary', 1) + '.bak')
    d = rng.normal(0.05, 0.02, 400); iv = DG.interval(0.05, d); st = DG.stability(0.05, d); sh = DG.shape(d); print('interval/shape/stability ok', iv['N'], sh['shapiro_p'] > 0, st['unstable'], DG.reading(iv, st, True))
    shutil.rmtree(tmp); print('SELFTEST PASS'); return 0


if __name__ == '__main__':
    m = sys.argv[1]
    if m == 'selftest': sys.exit(selftest())
    run(m, C.B_TRUCK if m == 'truck' else C.B_DRIVE)
