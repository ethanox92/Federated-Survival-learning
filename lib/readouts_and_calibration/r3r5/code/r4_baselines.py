import sys, time
from common import *
X = Hn.X
OD = os.path.join(OUT, 'r4'); os.makedirs(OD, exist_ok=True)
GRID = L.GRID; ROUNDS, LOCAL_STEPS = 100, 5


def local_tuned(A, t, e, inner):
    nll = np.zeros(len(GRID)); m = len(t); pin = np.full((len(GRID), m), np.nan)
    for k in range(3):
        a, v = inner != k, inner == k
        if a.sum() < 5 or v.sum() < 1: continue
        th = None
        for g in range(len(GRID) - 1, -1, -1):
            th = X.fit_aft(A[a], t[a], e[a], lam=GRID[g], theta0=th); nll[g] += Hn._nll(th, A[v], t[v], e[v])
            pin[g, v] = L.cond_p(th[0] + A[v] @ th[1:-1], float(np.exp(th[-1])))
    ok = ~np.isnan(pin[0]); S = Hn.Surv(t[ok], e[ok]); w = np.ones(ok.sum())
    icap = np.array([L.cap_list(S, -pin[g, ok], w) for g in range(len(GRID))])
    out = {}
    for rule, lam in (('rec', float(GRID[int(np.argmin(nll))])), ('g2', float(GRID[int(np.argmax(icap))]))):
        out[rule] = (X.fit_aft(A, t, e, lam=lam), lam)
    return out


def one_shot(THs, WEs, PRs):
    TH, WE, PR = np.array(THs), np.array(WEs), np.array(PRs)
    th = np.empty(TH.shape[1]); th[0] = WE @ TH[:, 0] / WE.sum(); th[-1] = WE @ TH[:, -1] / WE.sum()
    wc = WE[:, None] * PR; th[1:-1] = np.where(wc.sum(0) > 0, (wc * TH[:, 1:-1]).sum(0) / np.maximum(wc.sum(0), 1e-300), 0.0)
    return th


def fedavg(parts, lam_f, A_dim):
    lt = np.concatenate([q[1] for q in parts]); th = np.r_[np.log(lt).mean() + 1.0, np.zeros(A_dim), 0.0]; steps = []
    for q in parts:
        f0, g0 = X._obj(th, [q], lam_f, len(q[1]), 'lognormal'); eta = 1.0
        while X._obj(th - eta * g0, [q], lam_f, len(q[1]), 'lognormal')[0] > f0 - 0.5 * eta * g0 @ g0 and eta > 1e-8: eta /= 2
        steps.append(eta)
    eta = min(steps); nk = np.array([len(q[1]) for q in parts]); hist = []
    for rnd in range(ROUNDS):
        new = np.zeros_like(th)
        for q, w_ in zip(parts, nk):
            t_ = th.copy()
            for _ in range(LOCAL_STEPS): t_ = t_ - eta * X._obj(t_, [q], lam_f, len(q[1]), 'lognormal')[1]
            new += t_ * w_ / nk.sum()
        th = new
        if rnd in (0, 9, 49, 99): hist.append(float(X._obj(th, parts, lam_f, len(lt), 'lognormal')[0]))
    return th, eta, hist


def fit_seed(D, s):
    t0 = time.time(); n = D['n']; T, E, A70, fr = D['T'], D['E'], D['A70'], D['fr']; z, meta = load_stored_fits(s)
    fo = Hn.folds(n, L.P['seeds']['fold_seed_start'] + s); inn = Hn.inner_folds(n, L.P['seeds']['fold_seed_start'] + s, L.P['seeds']['inner_base'])
    MU = {f'{a}__{r}': np.full(n, np.nan) for a in ('oneshot', 'fedavg') for r in ('rec', 'g2')}; SG = {k: np.full(n, np.nan) for k in MU}; info = []
    for k in range(5):
        tr, te = fo != k, fo == k; t, e = T[tr], E[tr]; flt = fr[tr]; innt = inn[tr]
        A, Bm = Hn.prep_fed(A70[tr], A70[te], flt)
        loc = [local_tuned(A[flt == j], t[flt == j], e[flt == j], innt[flt == j]) for j in range(K10)]
        WE = [float(e[flt == j].sum()) for j in range(K10)]; PR = [A[flt == j].std(0) > 1e-12 for j in range(K10)]
        for rule in ('rec', 'g2'):
            th = one_shot([x[rule][0] for x in loc], WE, PR)
            MU[f'oneshot__{rule}'][te] = th[0] + Bm @ th[1:-1]; SG[f'oneshot__{rule}'][te] = float(np.exp(th[-1]))
        parts = [(A[flt == j], t[flt == j], e[flt == j]) for j in range(K10)]; cache = {}
        for rule in ('rec', 'g2'):
            lam_f = meta['lam'][f'fed70|{rule}'][k]
            if lam_f not in cache: cache[lam_f] = fedavg(parts, lam_f, A.shape[1])
            th, eta, hist = cache[lam_f]
            MU[f'fedavg__{rule}'][te] = th[0] + Bm @ th[1:-1]; SG[f'fedavg__{rule}'][te] = float(np.exp(th[-1]))
            th_ex = Hn._fit(A, t, e, lam_f, flt)
            info.append(dict(seed=s, fold=k, rule=rule, fed_lam=lam_f, local_lams=[x[rule][1] for x in loc], event_weights=WE, fedavg_step=eta, fedavg_obj_rounds_1_10_50_100=hist,
                             exact_obj=float(X._obj(th_ex, parts, lam_f, len(t), 'lognormal')[0])))
    np.savez(os.path.join(OD, f'seed{s}.npz'), info=json.dumps(info), sec=time.time() - t0, **{f'mu__{k}': v for k, v in MU.items()}, **{f'sg__{k}': v for k, v in SG.items()})
    old = np.load(os.path.join(V96OUT, 'd10_list', f'seed{s}.npz')); g = {a: float(np.abs(MU[f'{a}__rec'] - old[a]).max()) for a in ('oneshot', 'fedavg')}
    print(f'seed {s} {time.time() - t0:.0f}s gate G-d max |dmu| vs v9.6 D10: {g}', flush=True)
    assert max(g.values()) < 1e-9, 'GATE G-d FAILED'
    return g


def boot(D, ns, B):
    n = D['n']; Ro = Role(D['T'], D['E']); t0 = time.time(); names = ['exact', 'oneshot', 'fedavg', 'avg_random_fleet']; Os, labs = [], []
    for s in range(ns):
        z, _ = load_stored_fits(s); r = np.load(os.path.join(OD, f'seed{s}.npz'))
        cols = [order(key_cond(z['mu__fed70__g2'], z['sg__fed70__g2'])), order(key_cond(r['mu__oneshot__g2'], r['sg__oneshot__g2'])), order(key_cond(r['mu__fedavg__g2'], r['sg__fedavg__g2']))]
        cols += [order(key_cond(z['mu__single70__g2'][:, j], z['sg__single70__g2'][:, j])) for j in range(K10)]
        Os.append(np.stack(cols, 1))
    def stat(w):
        out = np.empty((ns, 4))
        for s in range(ns):
            c = Ro.caps(Os[s], w); out[s] = [c[0], c[1], c[2], c[3:].mean()]
        return out
    PT = stat(np.ones(n)); rng = np.random.default_rng(L.P['bootstrap']['cheap_seed']); BS = np.empty((B, ns, 4))
    for b in range(B): BS[b] = stat(rng.multinomial(n, np.ones(n) / n).astype(float))
    ix = {a: k for k, a in enumerate(names)}
    def sm(a, c=None):
        p = PT[:, ix[a]] - (PT[:, ix[c]] if c else 0); q = (BS[:, :, ix[a]] - (BS[:, :, ix[c]] if c else 0)).mean(1); sd = p.std(ddof=1) if ns > 1 else np.nan
        return dict(est=float(p.mean()), fixed_model_ci=L.pct(q), seed_interval=[float(p.mean() - Z * sd), float(p.mean() + Z * sd)], seeds_positive=int((p > 0).sum()), n_seeds=ns, seed_values=p.tolist())
    info = [x for s in range(ns) for x in json.loads(str(np.load(os.path.join(OD, f'seed{s}.npz'))['info']))]; g2i = [x for x in info if x['rule'] == 'g2']
    res = dict(post_hoc=True, B=B, n_seeds=ns, arms={a: sm(a) for a in names},
               contrasts={'exact - one-shot': sm('exact', 'oneshot'), 'exact - FedAvg': sm('exact', 'fedavg'), 'one-shot - average random fleet': sm('oneshot', 'avg_random_fleet'),
                          'FedAvg - average random fleet': sm('fedavg', 'avg_random_fleet'), 'exact - average random fleet': sm('exact', 'avg_random_fleet')},
               fedavg_obj_gap_final_mean=float(np.mean([x['fedavg_obj_rounds_1_10_50_100'][-1] - x['exact_obj'] for x in g2i])),
               fedavg_obj_gap_round1_mean=float(np.mean([x['fedavg_obj_rounds_1_10_50_100'][0] - x['exact_obj'] for x in g2i])),
               fedavg_steps=sorted({x['fedavg_step'] for x in g2i}), oneshot_local_lam_counts={str(g): int(sum(x['local_lams'].count(g) for x in g2i)) for g in L.GRID},
               fit_cpu_s=[float(np.load(os.path.join(OD, f'seed{s}.npz'))['sec']) for s in range(ns)], boot_s=time.time() - t0)
    json.dump(res, open(os.path.join(OD, 'results.json' if ns == NS else f'results_{ns}seed_pilot.json'), 'w'), indent=1)
    print(f'boot {time.time() - t0:.0f}s'); print(json.dumps({k: (round(v['est'], 4), np.round(v['fixed_model_ci'], 4).tolist()) for k, v in {**res['arms'], **res['contrasts']}.items()}))


if __name__ == '__main__':
    D = L.load('eval')
    if sys.argv[1] == 'fit':
        for s in range(int(sys.argv[2]), int(sys.argv[3])): fit_seed(D, s)
    else: boot(D, int(sys.argv[2]) if len(sys.argv) > 2 else NS, int(sys.argv[3]) if len(sys.argv) > 3 else 1000)
