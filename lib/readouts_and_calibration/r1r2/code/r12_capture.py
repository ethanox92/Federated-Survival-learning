import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r12lib as Q
L, Hn = Q.L, Q.Hn
B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
seeds = [int(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else list(range(Q.NS))
T0 = time.time(); D = Q.load(); n = D['n']; T, E = D['T'], D['E']; fr, fs = D['fr'], D['fs']
big = int(np.argmax(np.bincount(fr))); big3 = int(np.argmax(np.bincount(fs)))
Ev = Q.Role(T, E); EST = ('km', 'c1', 'c2')
U = []
RV = {}
for s in seeds:
    g = np.load(os.path.join(Q.OUT, f'gate_seed{s}.npz')); nw = np.load(os.path.join(Q.OUT, 'r12_fits_eval', f'seed{s}.npz')); st = np.load(os.path.join(Q.G2OUT, 'g2_fits_eval', f'seed{s}.npz'))
    assert np.array_equal(nw['vehicle_id'], D['vids']) and np.array_equal(st['vehicle_id'], D['vids'])
    RV[s] = (Q.rvec(T, E, nw['G_C1']), Q.rvec(T, E, nw['G_C2']))
    src = {a: (g[f'mu__{a}'], g[f'sg__{a}']) for a in ('fed70', 'single70')}
    src.update({a: (nw[f'mu__{a}'], nw[f'sg__{a}']) for a in ('fed0', 'single0', 'fed30', 'single30')})
    src.update({a: (st[f'mu__{a}__g2'], st[f'sg__{a}__g2']) for a in ('feds3', 'singles3')})
    for a, (mu, sg) in src.items():
        if mu.ndim == 1: U.append((s, a, None, Q.order_of(mu, sg)))
        else:
            for j in range(mu.shape[1]):
                if not np.isnan(mu[:, j]).any(): U.append((s, a, j, Q.order_of(mu[:, j], sg[:, j])))
print('units', len(U), flush=True)


def stat(w):
    out = np.empty((len(U), 3))
    for i, (s, a, j, o) in enumerate(U):
        out[i, 0] = Ev.km(o, w); out[i, 1] = Q.ipcw_cap(o, RV[s][0], w); out[i, 2] = Q.ipcw_cap(o, RV[s][1], w)
    return out


w1 = np.ones(n); PT = stat(w1); t1 = time.time()
rng = np.random.default_rng(L.P['bootstrap']['cheap_seed']); BS = np.empty((B,) + PT.shape)
for i in range(B):
    BS[i] = stat(rng.multinomial(n, np.ones(n) / n).astype(float))
    if i % 10 == 0: print(f'draw {i}/{B} {time.time() - t1:.0f}s', flush=True)
sec_boot = time.time() - t1
IX = {}
for i, (s, a, j, o) in enumerate(U): IX.setdefault((s, a), []).append((j, i))


def arm(a, e, only=None):
    p = np.empty(len(seeds)); q = np.empty((B, len(seeds)))
    for k, s in enumerate(seeds):
        ii = [i for j, i in IX[(s, a)] if only is None or j == only]
        p[k] = PT[ii, e].mean(); q[:, k] = BS[:, ii, e].mean(1)
    return p, q


def summ(p, q):
    est = float(p.mean()); sd = float(p.std(ddof=1)) if len(p) > 1 else float('nan'); bm = q.mean(1)
    return dict(est=est, fixed_ci=L.pct(bm), fixed_se=float(bm.std(ddof=1)), seed_values=p.tolist(), seed_interval=[est - 1.959964 * sd, est + 1.959964 * sd],
                seeds_positive=int((p > 0).sum()), n_seeds=len(seeds), B=B)


def diff(x, y):
    (p1, q1), (p2, q2) = x, y; return p1 - p2, q1 - q2


res = dict(post_hoc=True, B=B, seeds=seeds, largest_random_fleet=big, largest_spec3_fleet=big3, sec_boot=sec_boot, arms={}, contrasts={}, ipcw_minus_km={})
A = lambda a, e, only=None: arm(a, e, only)
for e, en in enumerate(EST):
    for a in ('fed70', 'fed0', 'fed30', 'single70', 'single0', 'single30', 'feds3', 'singles3'):
        res['arms'][f'{en}:{a}'] = summ(*A(a, e))
    res['arms'][f'{en}:single70_largest'] = summ(*A('single70', e, big)); res['arms'][f'{en}:singles3_largest'] = summ(*A('singles3', e, big3))
    C = {'R1a_fed70_minus_fed0': ('fed70', 'fed0'), 'R1b_fed70_minus_fed30': ('fed70', 'fed30'), 'R1c_single70_minus_single0': ('single70', 'single0'),
         'R1d_single70_minus_single30': ('single70', 'single30'), 'R1e_fed30_minus_fed0': ('fed30', 'fed0'), 'R1f_fed0_minus_single0': ('fed0', 'single0'),
         'R1g_fed30_minus_single30': ('fed30', 'single30'),
         'R2a_fed_minus_avg_random': ('fed70', 'single70'), 'R2b_feds3_minus_avg_config': ('feds3', 'singles3')}
    for nm, (x, y) in C.items(): res['contrasts'][f'{en}:{nm}'] = summ(*diff(A(x, e), A(y, e)))
    res['contrasts'][f'{en}:R2c_fed_minus_largest_random'] = summ(*diff(A('fed70', e), A('single70', e, big)))
    res['contrasts'][f'{en}:R2d_feds3_minus_largest_config'] = summ(*diff(A('feds3', e), A('singles3', e, big3)))
for nm in ('R2a_fed_minus_avg_random', 'R2b_feds3_minus_avg_config', 'R2c_fed_minus_largest_random', 'R2d_feds3_minus_largest_config'):
    for en in ('c1', 'c2'):
        def cp(en_):
            e = EST.index(en_)
            if nm.startswith('R2a'): return diff(A('fed70', e), A('single70', e))
            if nm.startswith('R2b'): return diff(A('feds3', e), A('singles3', e))
            if nm.startswith('R2c'): return diff(A('fed70', e), A('single70', e, big))
            return diff(A('feds3', e), A('singles3', e, big3))
        res['ipcw_minus_km'][f'{en}:{nm}'] = summ(*diff(cp(en), cp('km')))
res['runtime_s'] = time.time() - T0
fn = 'r12_fixed.json' if (B == 1000 and len(seeds) == Q.NS) else 'r12_fixed_pilot.json'
json.dump(res, open(os.path.join(Q.OUT, fn), 'w'), indent=1)
g = res['arms']
print('GATE point capture fed70', g['km:fed70']['est'], 'avg random', g['km:single70']['est'], flush=True)
for k in ('km:fed70', 'km:single70'): print(k, g[k]['est'])
if len(seeds) == Q.NS:
    assert abs(g['km:fed70']['est'] - 0.5727724020421368) < 1e-9 and abs(g['km:single70']['est'] - 0.5110578122377495) < 1e-9, 'CAPTURE GATE FAILED'
    print('capture gate ok')
print('done', res['runtime_s'], flush=True)
