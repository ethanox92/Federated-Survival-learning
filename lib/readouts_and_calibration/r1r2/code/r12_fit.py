import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r12lib as Q
L, Hn = Q.L, Q.Hn
mode = sys.argv[1]; seeds = [int(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else list(range(Q.NS))
D = Q.load(); n = D['n']; idx = np.arange(n); T, E = D['T'], D['E']
print('n', n, 'no readout by 30:', D['n_no_readout30'], flush=True)
od = os.path.join(Q.OUT, 'r12_fits_eval'); os.makedirs(od, exist_ok=True)
gate = {}
for s in seeds:
    t0 = time.time(); fo = Hn.folds(n, s); inn = Hn.inner_folds(n, s, L.P['seeds']['inner_base'])
    arms = ['fed70', 'single70'] if mode == 'gate' else ['fed0', 'single0', 'fed30', 'single30']
    R, LAM, G = Q.crossfit(D, fo, inn, idx, D['fr'], D['fs'], arms, T, E)
    if mode == 'gate':
        z = np.load(os.path.join(Q.G2OUT, 'g2_fits_eval', f'seed{s}.npz'))
        d = max(float(np.nanmax(np.abs(R[a][i] - z[f'{k}__{a}__g2']))) for a in arms for i, k in ((0, 'mu'), (1, 'sg')))
        gate[s] = d; print(f'seed {s} {time.time() - t0:.0f}s gate max|diff| {d:.2e}', flush=True)
        np.savez(os.path.join(Q.OUT, f'gate_seed{s}.npz'), **{f'{k}__{a}': R[a][i] for a in arms for i, k in ((0, 'mu'), (1, 'sg'))})
    else:
        arr = {f'{k}__{a}': R[a][i] for a in arms for i, k in ((0, 'mu'), (1, 'sg'))}
        arr['G_C1'] = G['C1']; arr['G_C2'] = G['C2']
        np.savez(os.path.join(od, f'seed{s}.npz'), vehicle_id=D['vids'], **arr,
                 meta=np.array(json.dumps(dict(seed=s, lam=LAM, sec=time.time() - t0))))
        r1 = Q.rvec(T, E, G['C1']); r2 = Q.rvec(T, E, G['C2']); ev = (E == 1) & (T <= Q.H)
        print(f'seed {s} {time.time() - t0:.0f}s minG C1 {G["C1"][ev].min():.3f} C2 {G["C2"][ev].min():.3f} maxw {r1.max():.1f} {r2.max():.1f}', flush=True)
if mode == 'gate':
    json.dump(dict(seeds=seeds, max_abs_diff=gate), open(os.path.join(Q.OUT, 'gate_fits.json' if len(seeds) == Q.NS else 'gate_fits_partial.json'), 'w'), indent=1)
    print('GATE fits max', max(gate.values()))
    assert max(gate.values()) < 1e-9
