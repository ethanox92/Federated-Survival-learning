import os, sys, time, json
import numpy as np
from scipy import sparse
HERE = os.path.dirname(os.path.abspath(__file__))
V10 = os.path.abspath(os.path.join(HERE, '..', '..', '..', 'capture_and_workload', 'trucks'))
sys.path.insert(0, os.path.join(V10, 'code'))
import lib as L
Hn = L.Hn
OUT = os.path.join(HERE, '..', 'out')
T0 = time.time(); B = 1000
z = np.load(os.path.join(L.T6, 'eval', 'final', 'scores.npz'))
G2J = json.load(open(os.path.join(V10, 'out', 'g2_trucks.json')))
T, E = z['T'].astype(float), z['E'].astype(float); n = len(T); w1 = np.ones(n)
fr = Hn.random_fleets(n, L.K10, L.P['seeds']['fleet']); assert np.array_equal(fr, z['fleet_random'])
fs = z['fleet_spec3'].astype(int); NS = L.NS; K = L.K10
big = int(np.argmax(np.bincount(fr))); big3 = int(np.argmax(np.bincount(fs)))
assert big == G2J['largest_random_fleet'] and big3 == G2J['largest_spec3_fleet']
BUD = np.array([0.05, 0.10, 0.25, 0.40]); i25 = 2
FG = [np.load(os.path.join(V10, 'out', 'g2_fits_eval', f'seed{s}.npz')) for s in range(NS)]
FH = [np.load(os.path.join(OUT, 'h1_fits_eval', f'seed{s}.npz')) for s in range(NS)]
assert all(np.array_equal(f['vehicle_id'], z['vehicle_id']) for f in FG + FH)
metaH = [json.loads(str(f['meta'])) for f in FH]


def musg(spec, s, arm):
    if spec == 'g2': return FG[s][f'mu__{arm}__g2'], FG[s][f'sg__{arm}__g2']
    return FH[s][f'mu__{arm}'], FH[s][f'sg__{arm}']


def key(spec, s, arm, col=None):
    mu, sg = musg(spec, s, arm)
    if col is not None: mu, sg = mu[:, col], sg[:, col]
    return -L.cond_p(mu, sg)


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


Ev = Role(T, E); order = lambda v: np.argsort(v, kind='stable')
U = []
for sp in ('g2', 'h1'):
    for s in range(NS):
        U.append((sp, s, 'fed70', 'top', order(key(sp, s, 'fed70')), None))
        for j in range(K): U.append((sp, s, f'single70/{j}', 'top', order(key(sp, s, 'single70', j)), None))
        U.append((sp, s, 'feds3', 'top', order(key(sp, s, 'feds3')), None))
        for j in range(4): U.append((sp, s, f'singles3/{j}', 'top', order(key(sp, s, 'singles3', j)), None))
        kf = key(sp, s, 'fed70')
        U.append((sp, s, 'fed70_wf', 'within', order(kf), fr)); U.append((sp, s, 'fed70_wf_s3', 'within', order(kf), fs))
        M = np.stack([key(sp, s, 'single70', j) for j in range(K)], 1); U.append((sp, s, 'own70', 'within', order(M[np.arange(n), fr]), fr))
        M3 = np.stack([key(sp, s, 'singles3', j) for j in range(4)], 1); U.append((sp, s, 'owns3', 'within', order(M3[np.arange(n), fs]), fs))


def stat(w):
    out = np.full((len(U), len(BUD), 4), np.nan)
    for i, (sp, s, nm, kind, o, fl) in enumerate(U):
        if kind == 'top': out[i] = Ev.parts(o, w, BUD).T
        else: out[i, i25, 0] = float(Hn.km_capture(Ev.S, Hn.sel_within(o, w, L.B0, fl), w, np.array([L.H]))[0])
    return out


PT = stat(w1)
CK = os.path.join(OUT, f'h1_draws_B{B}.npy')
if os.path.exists(CK): BS = np.load(CK)
else:
    rng = np.random.default_rng(L.P['bootstrap']['cheap_seed']); BS = np.empty((B,) + PT.shape); t1 = time.time()
    for i in range(B):
        BS[i] = stat(rng.multinomial(n, np.ones(n) / n).astype(float))
        if i % 100 == 0: print(f'draw {i}/{B} {time.time() - t1:.0f}s', flush=True)
    np.save(CK + '.tmp.npy', BS); os.replace(CK + '.tmp.npy', CK)
IX = {(u[0], u[1], u[2]): i for i, u in enumerate(U)}


def arm(sp, name, bi=i25, c=0):
    p = np.full(NS, np.nan); q = np.full((B, NS), np.nan)
    for s in range(NS):
        ii = [IX[(sp, s, f'{name[:-2]}/{j}')] for j in range(20) if (sp, s, f'{name[:-2]}/{j}') in IX] if name.endswith('/*') else [IX[(sp, s, name)]]
        p[s] = PT[ii, bi, c].mean(); q[:, s] = BS[:, ii, bi, c].mean(1)
    return p, q


def contrast(sp, a, c=None, bi=i25):
    p, q = arm(sp, a, bi)
    if c is not None: p2, q2 = arm(sp, c, bi); p = p - p2; q = q - q2
    return p, q


def summ(p, q):
    est = float(p.mean()); sd = float(p.std(ddof=1)); bm = q.mean(1)
    return dict(est=est, cheap_ci=L.pct(bm), seed_interval=[est - 1.959964 * sd, est + 1.959964 * sd],
                seeds_positive=int((p > 0).sum()), n_seeds=NS, B=B)


C = [('fed_minus_avg_random_fleet', 'fed70', 'single70/*'), ('fed_minus_avg_config_fleet', 'feds3', 'singles3/*'),
     ('fed_minus_largest_random_fleet', 'fed70', f'single70/{big}'), ('fed_minus_largest_config_fleet', 'feds3', f'singles3/{big3}'),
     ('own_population_random', 'fed70_wf', 'own70'), ('own_population_config', 'fed70_wf_s3', 'owns3')]
ARMS = ['fed70', 'single70/*', 'feds3', 'singles3/*', 'fed70_wf', 'own70', 'fed70_wf_s3', 'owns3', f'single70/{big}', f'singles3/{big3}']
gate = {}
for nm, a, c in C:
    s = summ(*contrast('g2', a, c)); r = G2J['g2']['contrasts'][nm]
    gate[nm] = max(abs(s['est'] - r['est']), np.abs(np.subtract(s['cheap_ci'], r['cheap_ci'])).max())
for a in ARMS: gate['arm:' + a] = abs(summ(*arm('g2', a))['est'] - G2J['g2']['arms'][a]['est'])
gate['max_abs_diff'] = float(max(gate.values())); print('GATE', gate['max_abs_diff'], flush=True)
assert gate['max_abs_diff'] < 1e-12, gate
res = dict(post_hoc=True, check='H1 combined conditional fit (entry 70) + conditional score + inner-capture penalty', B=B,
           gate_vs_v10_g2=gate, arms={}, contrasts={}, change_h1_minus_g2={}, by_capacity={}, h1_ridge_counts={},
           excluded_training_T_le_70=sum(m['excluded_training_T_le_70'] for m in metaH))
for a in ARMS:
    res['arms'][a] = dict(g2=summ(*arm('g2', a)), h1=summ(*arm('h1', a)))
for nm, a, c in C:
    pg, qg = contrast('g2', a, c); ph, qh = contrast('h1', a, c)
    res['contrasts'][nm] = dict(g2=summ(pg, qg), h1=summ(ph, qh))
    res['change_h1_minus_g2'][nm] = summ(ph - pg, qh - qg)
for i, b in enumerate(BUD):
    pg, qg = contrast('g2', 'fed70', 'single70/*', i); ph, qh = contrast('h1', 'fed70', 'single70/*', i)
    res['by_capacity'][f'{int(b * 100)}%'] = dict(g2=summ(pg, qg), h1=summ(ph, qh), change=summ(ph - pg, qh - qg),
                                                  h1_fed=float(arm('h1', 'fed70', i)[0].mean()), h1_avg=float(arm('h1', 'single70/*', i)[0].mean()))
for m in metaH:
    for a, v in m['lam'].items():
        for x in v: res['h1_ridge_counts'].setdefault(a, {}).setdefault(str(x), 0); res['h1_ridge_counts'][a][str(x)] += 1
res['h1_sigma_range'] = {a: [float(np.nanmin([np.nanmin(f[f'sg__{a}']) for f in FH])), float(np.nanmax([np.nanmax(f[f'sg__{a}']) for f in FH]))] for a in ('fed70', 'single70')}
res['runtime_s'] = round(time.time() - T0, 1)
json.dump(res, open(os.path.join(OUT, 'h1_trucks.json'), 'w'), indent=1)
for nm in res['contrasts']:
    g, h, d = res['contrasts'][nm]['g2'], res['contrasts'][nm]['h1'], res['change_h1_minus_g2'][nm]
    print(f"{nm:34s} g2 {g['est']:+.4f} h1 {h['est']:+.4f} {np.round(h['cheap_ci'], 4)} seeds {np.round(h['seed_interval'], 4)} change {d['est']:+.4f} {np.round(d['cheap_ci'], 4)}", flush=True)
print('fed h1', res['arms']['fed70']['h1']['est'], 'avg h1', res['arms']['single70/*']['h1']['est'], 'done', res['runtime_s'], flush=True)
