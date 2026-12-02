import os, sys, json, glob
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v143_common as V
import numpy as np
V.verify_vendor()
import c_common as C
import c_assemble as A
import c_diag as DG

FLEET_DEP = [f'{en}:{c}' for en in ('km', 'c1', 'c2') for c in ('R2a_fed_minus_avg_random', 'R2c_fed_minus_largest_random')] + ['km:T5_own_random_fleets'] + [f'km:T10_quota_{q}' for q in (0.05, 0.1, 0.25, 0.4)]


def load(kind, mode, ids):
    recs = []
    for i in ids:
        p = V.read_draw(kind, mode, i)
        if p is None: raise SystemExit(f'REFUSED: missing or stale {kind} {mode} {i}')
        recs.append(dict(manifest=dict(i=i), payload=p))
    return recs


def optimizer_summary(kind, draws):
    counts = Counter()
    by_arm_and_fleet = Counter()
    for record in draws:
        payload = record['payload']
        counts.update(payload['fit_counts'])
        groups = payload['splits'] if kind == 'truck' else [payload]
        for group in groups:
            for penalty in group['inadmissible']:
                by_arm_and_fleet[(penalty['arm'], penalty.get('fleet'))] += 1
    return {
        'draws': len(draws),
        'fit_counts': dict(counts),
        'inadmissible_grid_points': sum(by_arm_and_fleet.values()),
        'inadmissible_by_arm_and_fleet': [
            {'arm': arm, 'fleet': fleet, 'count': count}
            for (arm, fleet), count in by_arm_and_fleet.items()
        ],
    }


def gates_ok():
    need = {'g1.json': 'truck', 'g2.json': 'drive', 'g3_truck.json': 'truck', 'g3_drive.json': 'drive', 'g4_g5_tests.json': 'both'}
    for f in need:
        p = os.path.join(V.OUT, 'gates', f)
        if not os.path.exists(p) or not json.load(open(p)).get('pass_'): raise SystemExit(f'REFUSED: gate file {f} missing or not passed')


def run(kind):
    gates_ok(); ids = range(V.B); recs = load(kind, 'primary', ids); ref = load(kind, 'ref', [0])
    fails = [dict(i=r['manifest']['i'], fails=r['payload']['fails']) for r in recs if r['payload']['fails']]
    if kind == 'truck':
        Vd = A.truck_draw_values(recs); V0 = A.truck_draw_values(ref)
        redraws = load('truck', 'fleetrep', range(V.R_FLEET))
        reps = [A.truck_draw_values([r]) for r in redraws]
        s = recs[0]['payload']['s']
    else:
        Vd = A.drive_draw_values(recs); V0 = A.drive_draw_values(ref); reps = []; s = recs[0]['payload']['s']
    _o = C.OUT; C.OUT = os.path.join(C.RECORD_OUT)
    try: est_stored = A.estimates(kind, Vd)
    finally: C.OUT = _o
    out = dict(kind=kind, B=V.B, g=V.G, s=s, manifest=V.manifest(kind, 'primary', 0), failures=fails, contrasts={})
    out['optimizer'] = optimizer_summary(kind, recs)
    if kind == 'truck':
        gains = [r['km:R2a_fed_minus_avg_random'][0] for r in reps]
        captures = []
        for r in redraws:
            payload = r['payload']
            col = payload['cols'].index('fed70')
            captures.append(float(np.mean([s['km'][col] for s in payload['splits']])))
        out['fleet_redraw'] = dict(n=len(redraws), mean_gain=float(np.mean(gains)), gain_range=[min(gains), max(gains)],
                                  federated_capture_range=[min(captures), max(captures)])
    for k, d in Vd.items():
        if k.startswith('_') or np.isnan(V0[k][0]): continue
        th = float(V0[k][0]); T = s * (np.asarray(d, float) - th); comp = dict(sampling_sd=float(np.nanstd(T, ddof=1)))
        # Add fleet-assignment variation by cycling centered redraw deviations across deletion draws.
        if k in FLEET_DEP and reps:
            rv = np.array([float(v[k][0]) for v in reps]); R = len(rv); e = np.sqrt(R / (R - 1)) * (rv - rv.mean()); comp['fleet_sd'] = float(e.std(ddof=1))
            T = T + e[np.arange(len(T)) % R]
        iv = V.interval(th, T); iv['mc'] = V.mc_flag(th, T) if not iv.get('too_few') else None; iv['shape'] = DG.shape(T[~np.isnan(T)]) if iv['n_draws'] > 3 else {}
        iv['components'] = comp; iv['stored_estimate'] = est_stored.get(k); iv['descriptive'] = bool(iv['n_draws'] < V.B)
        out['contrasts'][k] = iv
    json.dump(out, open(os.path.join(V.OUT, f'v143_results_{kind}.json'), 'w'), indent=1, default=float)
    print('assembled', kind)


def selftest():
    T = np.random.default_rng(0).normal(0.3, 1.0, 200); iv = V.interval(0.0, T); assert not iv['clamped'] and iv['n_draws'] == 200; print('assemble selftest ok')


if __name__ == '__main__':
    selftest() if sys.argv[1] == 'selftest' else run(sys.argv[1])
