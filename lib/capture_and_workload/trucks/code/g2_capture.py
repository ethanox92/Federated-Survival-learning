import sys
from pathlib import Path
if "fleetpaths" not in sys.modules:
    project = next(parent for parent in Path(__file__).resolve().parents if (parent / "scripts" / "fleetpaths.py").is_file())
    sys.path.insert(0, str(project / "scripts"))
import fleetpaths
import os, sys, time, json
import numpy as np
from scipy import sparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib as L
Hn = L.Hn
T0 = time.time(); B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
REC = json.load(open(os.path.join(L.T6, 'eval', 'final', 'results.json')))
z = np.load(os.path.join(L.T6, 'eval', 'final', 'scores.npz'))
rf64 = np.load(os.path.join(L.PAPER, 'validation', 'trucks_posthoc', 'out', 'scores_refit_f64.npz'))
T, E = z['T'].astype(float), z['E'].astype(float); n = len(T); w1 = np.ones(n)
fr = Hn.random_fleets(n, L.K10, L.P['seeds']['fleet']); assert np.array_equal(fr, z['fleet_random'])
fs = z['fleet_spec3'].astype(int); NS = L.NS; K = L.K10
big = int(np.argmax(np.bincount(fr))); big3 = int(np.argmax(np.bincount(fs)))
BUD = np.array([0.05, 0.10, 0.25, 0.40]); i25 = 2
FD = os.path.join(L.OUT, 'g2_fits_eval')
F = [np.load(os.path.join(FD, f'seed{s}.npz')) for s in range(NS)]
assert all(np.array_equal(f['vehicle_id'], z['vehicle_id']) for f in F)
meta = [json.loads(str(f['meta'])) for f in F]


class Role:
    def __init__(self, T, E):
        self.T, self.E, self.n = T, E, len(T); self.S = Hn.Surv(T, E)
        uT, inv = np.unique(T, return_inverse=True); self.tH = int(np.searchsorted(uT, L.H, side='right'))
        self.Am = sparse.csr_matrix((np.ones(self.n), (np.minimum(inv, self.tH), np.arange(self.n))), shape=(self.tH + 1, self.n))

    def km_cols(self, Wm):
        cnt = self.Am @ Wm; d = self.Am @ (Wm * self.E[:, None])
        Y = np.cumsum(cnt[::-1], 0)[::-1][:self.tH]; d = d[:self.tH]
        return 1 - np.prod(np.where(Y > 0, 1 - d / np.where(Y > 0, Y, 1), 1.0), 0)

    def parts(self, o, w, qs):
        n = self.n; pos = np.empty(n, int); pos[o] = np.arange(n); cwi = np.cumsum(w[o])[pos]; W = w.sum()
        mem = (cwi[:, None] <= qs[None, :] * W + 1e-9).astype(float)
        Wl = w[:, None] * mem; Wr = w[:, None] * (1 - mem)
        a = Wl.sum(0) / W; F1 = self.km_cols(Wl); F0 = self.km_cols(Wr); den = a * F1 + (1 - a) * F0
        cap = np.where(den > 0, a * F1 / np.where(den > 0, den, 1), np.nan)
        return np.stack([cap, a, F1, F0])


Ev = Role(T, E)
order = lambda v: np.argsort(v, kind='stable')


def key(s, arm, rule, score, col=None):
    mu = F[s][f'mu__{arm}__{rule}']; sg = F[s][f'sg__{arm}__{rule}']
    if col is not None: mu, sg = mu[:, col], sg[:, col]
    if score == 'loc': return mu
    if score == 'p200': return -L.p_by(mu, sg)
    return -L.cond_p(mu, sg)


g0 = max(max(float(np.abs(F[s]['mu__fed70__rec'] - rf64[f'fed70__seed{s}']).max()),
              float(np.nanmax(np.abs(F[s]['mu__single70__rec'] - rf64[f'single70__seed{s}'])))) for s in range(NS))
g0s = max(float(np.nanmax(np.abs(F[s]['mu__singles3__rec'] - z[f'mu__singles3__seed{s}'].astype(float)))) for s in range(NS))
lam_rec_counts = {}
for m in meta:
    for k, v in m['lam'].items():
        if k.endswith('|rec'):
            for x in v: lam_rec_counts.setdefault(k.split('|')[0], {}).setdefault(str(x), 0); lam_rec_counts[k.split('|')[0]][str(x)] += 1
rc = REC['described']['ridge_chosen_counts']
lam_gate = {a: lam_rec_counts[a] == {k: v for k, v in rc[a].items()} for a in ('fed70', 'single70', 'feds3', 'singles3')}
print('GATE0 mu rec vs float64 record', g0, 'singles3 vs float32', g0s, 'ridge counts equal', lam_gate, flush=True)
assert g0 < 1e-6 and all(lam_gate.values())

SCORES = {'g2': ('g2', 'cond'), 'loc': ('rec', 'loc'), 'p200': ('rec', 'p200'), 'cond_recpen': ('rec', 'cond')}
U = []
for sc, (rule, scr) in SCORES.items():
    for s in range(NS):
        U.append((sc, s, 'fed70', 'top', order(key(s, 'fed70', rule, scr)), None))
        for j in range(K): U.append((sc, s, f'single70/{j}', 'top', order(key(s, 'single70', rule, scr, j)), None))
        if sc in ('g2', 'loc'):
            U.append((sc, s, 'feds3', 'top', order(key(s, 'feds3', rule, scr)), None))
            for j in range(4): U.append((sc, s, f'singles3/{j}', 'top', order(key(s, 'singles3', rule, scr, j)), None))
            kf = key(s, 'fed70', rule, scr)
            U.append((sc, s, 'fed70_wf', 'within', order(kf), fr)); U.append((sc, s, 'fed70_wf_s3', 'within', order(kf), fs))
            M = np.stack([key(s, 'single70', rule, scr, j) for j in range(K)], 1)
            U.append((sc, s, 'own70', 'within', order(M[np.arange(n), fr]), fr))
            M3 = np.stack([key(s, 'singles3', rule, scr, j) for j in range(4)], 1)
            U.append((sc, s, 'owns3', 'within', order(M3[np.arange(n), fs]), fs))
print('units', len(U), flush=True)


def stat(w):
    out = np.full((len(U), len(BUD)), np.nan)
    for i, (sc, s, nm, kind, o, fl) in enumerate(U):
        if kind == 'top': out[i] = Ev.parts(o, w, BUD)[0]
        else: out[i, i25] = float(Hn.km_capture(Ev.S, Hn.sel_within(o, w, L.B0, fl), w, np.array([L.H]))[0])
    return out


PT = stat(w1)
CK = os.path.join(L.OUT, f'g2_draws_B{B}.npy')
if os.path.exists(CK): BS = np.load(CK); print('loaded', CK, flush=True)
else:
    rng = np.random.default_rng(L.P['bootstrap']['cheap_seed']); BS = np.empty((B,) + PT.shape); t1 = time.time()
    for i in range(B):
        BS[i] = stat(rng.multinomial(n, np.ones(n) / n).astype(float))
        if i % 100 == 0: print(f'draw {i}/{B} {time.time() - t1:.0f}s', flush=True)
    np.save(CK + '.tmp.npy', BS); os.replace(CK + '.tmp.npy', CK)
IX = {(u[0], u[1], u[2]): i for i, u in enumerate(U)}


def arm(sc, name, bi=i25):
    p = np.full(NS, np.nan); q = np.full((B, NS), np.nan)
    for s in range(NS):
        ii = [IX[(sc, s, f'{name[:-2]}/{j}')] for j in range(20) if (sc, s, f'{name[:-2]}/{j}') in IX] if name.endswith('/*') else [IX[(sc, s, name)]]
        p[s] = PT[ii, bi].mean(); q[:, s] = BS[:, ii, bi].mean(1)
    return p, q


def summ(sc, a, c=None, bi=i25):
    p, q = arm(sc, a, bi)
    if c is not None: p2, q2 = arm(sc, c, bi); p = p - p2; q = q - q2
    est = float(p.mean()); sd = float(p.std(ddof=1)); bm = q.mean(1)
    return dict(est=est, cheap_ci=L.pct(bm), cheap_se=float(bm.std(ddof=1)), seed_values=p.tolist(),
                seed_interval=[est - 1.959964 * sd, est + 1.959964 * sd], seed_sd=sd, seed_min=float(p.min()), seed_max=float(p.max()),
                seeds_positive=int((p > 0).sum()), n_seeds=NS, B=B)


g1 = dict(fed70=summ('loc', 'fed70')['est'], fed70_record=REC['arms']['fed70']['est'],
          single70=summ('loc', 'single70/*')['est'], single70_record=REC['arms']['single70/*']['est'])
s1loc = summ('loc', 'fed70', 'single70/*'); g1['S1'] = s1loc['est']; g1['S1_cheap_ci'] = s1loc['cheap_ci']
g1['S1_cheap_ci_record'] = REC['contrasts']['S1_fed_minus_single']['cheap_ci']
g1['max_abs_diff'] = float(max(abs(g1['fed70'] - g1['fed70_record']), abs(g1['single70'] - g1['single70_record']),
                               np.abs(np.subtract(g1['S1_cheap_ci'], g1['S1_cheap_ci_record'])).max() if B == 1000 else 0.0))
print('GATE1 location', g1, flush=True); assert g1['max_abs_diff'] < 1e-9
def f32cap(scr, arm_, reference=False):
    v = []
    for s in range(NS):
        mu = z[f'mu__{arm_}__seed{s}']; sg = z[f'sg__{arm_}__seed{s}']
        cols = [(mu, sg)] if mu.ndim == 1 else [(mu[:, j], sg[:, j]) for j in range(mu.shape[1])]
        rk = []
        for m, g in cols:
            if np.isnan(m).any():
                continue
            if scr == 'p200':
                rk.append(-L.p_by(m, g))
            elif reference:
                p70 = L.p_by(m, g, h=L.AGE)
                rk.append(-(L.p_by(m, g) - p70) / (1 - p70))
            else:
                rk.append(-L.cond_p(m, g))
        v.append(np.mean([L.cap_list(Ev.S, r, w1) for r in rk]))
    return float(np.mean(v))
g2 = {}
for scr, sc in (('p200', 'p200'), ('cond70', 'cond_recpen')):
    s1 = summ(sc, 'fed70', 'single70/*')
    f32 = f32cap(scr, 'fed70') - f32cap(scr, 'single70')
    reference = f32cap(scr, 'fed70', True) - f32cap(scr, 'single70', True)
    g2[scr] = dict(fed70=summ(sc, 'fed70')['est'], S1_float64=s1['est'], S1_float32_stored=f32,
                   S1_record=reference, diff_float64=abs(s1['est'] - reference),
                   diff_float32=abs(f32 - reference))
print('GATE2 F.8', g2, flush=True)
assert min(g2['p200']['diff_float64'], g2['p200']['diff_float32']) < 1e-9

LAB = {'fed70': 'federated', 'single70/*': 'average random fleet', 'singles3/*': 'average configuration-defined fleet',
       'feds3': 'federated (Spec_3 partition)'}
res = dict(post_hoc=True, B=B, budgets=BUD.tolist(), largest_random_fleet=big, largest_spec3_fleet=big3,
           fleet_sizes_random=np.bincount(fr).tolist(), fleet_sizes_spec3=np.bincount(fs).tolist(), gates=dict(g0=dict(max_abs_mu=g0, singles3_vs_float32=g0s, ridge_counts_equal=lam_gate), g1=g1, g2=g2))
for sc in ('g2', 'loc', 'p200', 'cond_recpen'):
    r = dict(arms={}, contrasts={})
    for a in ['fed70', 'single70/*'] + (['feds3', 'singles3/*', 'fed70_wf', 'own70', 'fed70_wf_s3', 'owns3', f'single70/{big}', f'singles3/{big3}'] if sc in ('g2', 'loc') else []):
        r['arms'][a] = summ(sc, a)
    C = [('fed_minus_avg_random_fleet', 'fed70', 'single70/*')]
    if sc in ('g2', 'loc'):
        C += [('fed_minus_avg_config_fleet', 'feds3', 'singles3/*'), ('fed_minus_largest_random_fleet', 'fed70', f'single70/{big}'),
              ('fed_minus_largest_config_fleet', 'feds3', f'singles3/{big3}'), ('own_population_random', 'fed70_wf', 'own70'),
              ('own_population_config', 'fed70_wf_s3', 'owns3')]
    for nm, a, c in C: r['contrasts'][nm] = summ(sc, a, c)
    r['by_capacity'] = {f'{int(b * 100)}%': dict(federated=summ(sc, 'fed70', bi=i)['est'], avg_random_fleet=summ(sc, 'single70/*', bi=i)['est'],
                                                 diff=summ(sc, 'fed70', 'single70/*', bi=i)) for i, b in enumerate(BUD)}
    if sc in ('g2', 'loc'):
        for i, b in enumerate(BUD):
            r['by_capacity'][f'{int(b * 100)}%']['avg_config_fleet'] = summ(sc, 'singles3/*', bi=i)['est']
            r['by_capacity'][f'{int(b * 100)}%']['diff_config'] = summ(sc, 'feds3', 'singles3/*', bi=i)
    res[sc] = r
pg, qg = arm('g2', 'fed70'); pl, ql = arm('loc', 'fed70'); pg2, qg2 = arm('g2', 'single70/*'); pl2, ql2 = arm('loc', 'single70/*')
res['g2_minus_loc'] = dict(federated=dict(est=float((pg - pl).mean()), cheap_ci=L.pct((qg - ql).mean(1))),
                           avg_random_fleet=dict(est=float((pg2 - pl2).mean()), cheap_ci=L.pct((qg2 - ql2).mean(1))),
                           S1=dict(est=float(((pg - pg2) - (pl - pl2)).mean()), cheap_ci=L.pct(((qg - qg2) - (ql - ql2)).mean(1))))
lc = {}
for m in meta:
    for k, v in m['lam'].items():
        a, rl = k.split('|')
        for x in v: lc.setdefault(rl, {}).setdefault(a, {}).setdefault(str(x), 0); lc[rl][a][str(x)] += 1
res['ridge_counts'] = lc
res['ridge_same_as_record_share'] = {a: float(np.mean([x == y for m in meta for x, y in zip(m['lam'][f'{a}|g2'], m['lam'][f'{a}|rec'])])) for a in ('fed70', 'single70', 'feds3', 'singles3')}
res['sigma_range'] = {f'{a}|{rl}': [float(np.nanmin([np.nanmin(f[f'sg__{a}__{rl}']) for f in F])), float(np.nanmax([np.nanmax(f[f'sg__{a}__{rl}']) for f in F]))]
                      for a in ('fed70', 'single70') for rl in ('rec', 'g2')}
res['runtime_s'] = round(time.time() - T0, 1)
json.dump(res, open(os.path.join(L.OUT, 'g2_trucks.json'), 'w'), indent=1)
np.savez(os.path.join(L.OUT, 'g2_scores.npz'), vehicle_id=z['vehicle_id'],
         **{f'p__fed70__seed{s}': L.cond_p(F[s]['mu__fed70__g2'], F[s]['sg__fed70__g2']) for s in range(NS)},
         **{f'p__single70__seed{s}': L.cond_p(F[s]['mu__single70__g2'], F[s]['sg__single70__g2']) for s in range(NS)},
         **{f'mu__fed70__seed{s}': F[s]['mu__fed70__rec'] for s in range(NS)}, **{f'mu__single70__seed{s}': F[s]['mu__single70__rec'] for s in range(NS)})
for sc in ('g2', 'loc', 'p200', 'cond_recpen'):
    c = res[sc]['contrasts']['fed_minus_avg_random_fleet']
    print(sc, 'fed', round(res[sc]['arms']['fed70']['est'], 4), 'avg', round(res[sc]['arms']['single70/*']['est'], 4), 'S1', round(c['est'], 4), c['cheap_ci'], c['seed_interval'], flush=True)
print(json.dumps({k: res['g2']['contrasts'][k]['est'] for k in res['g2']['contrasts']}), flush=True)
print('done', res['runtime_s'], flush=True)
