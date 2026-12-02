import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ls
Hn = ls.Hn; X = Hn.X

GRID_A = [1e-4, 3e-4, 1e-3, 3e-3] + list(ls.GRID) + [100.0, 300.0, 1000.0, 3000.0]
OUT = os.path.join(ls.BASE, 'out', 'd10_list'); os.makedirs(OUT, exist_ok=True)
K = ls.K10


def tuned_k(Atr, t, e, inner, Ate, grid, nfold, pp):
    nll = np.zeros(len(grid))
    for k in range(nfold):
        a, v = inner != k, inner == k
        if a.sum() < 5 or v.sum() < 1: continue
        A, V = pp(Atr[a], Atr[v]); th = None
        for g in range(len(grid) - 1, -1, -1):
            th = X.fit_aft(A, t[a], e[a], lam=grid[g], theta0=th); nll[g] += Hn._nll(th, V, t[v], e[v])
    lam = float(grid[int(np.argmin(nll))])
    A, B = pp(Atr, Ate); th = X.fit_aft(A, t, e, lam=lam)
    return th, lam, (A, B)


def fit(NS):
    D = ls.load_eval(); n = D['n']; A70, T, E, fr = D['A70'], D['T'], D['E'], D['fr']; f64 = np.load(ls.F64)
    ident = lambda a, b: (a, b)
    for s in range(NS):
        fo_ = os.path.join(OUT, f'seed{s}.npz')
        if os.path.exists(fo_): continue
        t0 = time.time(); fo = Hn.folds(n, s); inn = Hn.inner_folds(n, s, ls.P['seeds']['inner_base'])
        inn5 = np.empty(n, int); inn5[np.random.default_rng([ls.P['seeds']['inner_base'], s, 5]).permutation(n)] = np.arange(n) % 5
        MU = {'fed': np.full(n, np.nan), 'a': np.full((n, K), np.nan), 'oneshot': np.full(n, np.nan), 'fedavg': np.full(n, np.nan)}
        info = []
        for k in range(5):
            tr, te = fo != k, fo == k; t, e = T[tr], E[tr]
            r = Hn.tuned_fit(A70[tr], t, e, inn[tr], A70[te], ls.GRID, ls.FIX, fleet=fr[tr]); MU['fed'][te] = r['tuned'][0]; lam_f = r['lam']
            A, Bm = r['prep']
            for j in range(K):
                mj = tr & (fr == j)
                th, lam, (_, Bj) = tuned_k(A70[mj], T[mj], E[mj], inn5[mj], A70[te], GRID_A, 5, Hn.prep_central)
                MU['a'][te, j] = th[0] + Bj @ th[1:-1]; info.append(dict(seed=s, fold=k, arm='a', fleet=j, lam=lam))
            flt = fr[tr]; innt = inn[tr]; TH, WE, PR, LAMS = [], [], [], []
            for j in range(K):
                q = flt == j
                th, lam, _ = tuned_k(A[q], t[q], e[q], innt[q], A[q][:1], ls.GRID, 3, ident)
                TH.append(th); WE.append(float(e[q].sum())); PR.append(A[q].std(0) > 1e-12); LAMS.append(lam)
            TH, WE, PR = np.array(TH), np.array(WE), np.array(PR)
            th_os = np.empty(TH.shape[1]); th_os[0] = WE @ TH[:, 0] / WE.sum(); th_os[-1] = WE @ TH[:, -1] / WE.sum()
            wc = WE[:, None] * PR; th_os[1:-1] = np.where(wc.sum(0) > 0, (wc * TH[:, 1:-1]).sum(0) / np.maximum(wc.sum(0), 1e-300), 0.0)
            MU['oneshot'][te] = th_os[0] + Bm @ th_os[1:-1]
            parts = [(A[flt == j], t[flt == j], e[flt == j]) for j in range(K)]
            lt = np.concatenate([q[1] for q in parts]); th = np.r_[np.log(lt).mean() + 1.0, np.zeros(A.shape[1]), 0.0]
            steps = []
            for q in parts:
                f0, g0 = X._obj(th, [q], lam_f, len(q[1]), 'lognormal'); eta = 1.0
                while X._obj(th - eta * g0, [q], lam_f, len(q[1]), 'lognormal')[0] > f0 - 0.5 * eta * g0 @ g0 and eta > 1e-8: eta /= 2
                steps.append(eta)
            eta = min(steps); nk = np.array([len(q[1]) for q in parts]); hist = []
            for rnd in range(100):
                new = np.zeros_like(th)
                for q, w_ in zip(parts, nk):
                    t_ = th.copy()
                    for _ in range(5): t_ = t_ - eta * X._obj(t_, [q], lam_f, len(q[1]), 'lognormal')[1]
                    new += t_ * w_ / nk.sum()
                th = new
                if rnd in (0, 9, 49, 99): hist.append(float(X._obj(th, parts, lam_f, len(t), 'lognormal')[0]))
            th_ex = Hn._fit(A, t, e, lam_f, flt)
            MU['fedavg'][te] = th[0] + Bm @ th[1:-1]
            info.append(dict(seed=s, fold=k, arm='bc', fed_lam=lam_f, oneshot_lams=LAMS, oneshot_event_weights=WE.tolist(), fedavg_step=eta,
                             fedavg_obj_rounds_1_10_50_100=hist, exact_obj=float(X._obj(th_ex, parts, lam_f, len(t), 'lognormal')[0])))
        dev = float(np.abs(MU['fed'] - f64[f'fed70__seed{s}']).max())
        np.savez(fo_, info=json.dumps(info), fed_dev=dev, sec=time.time() - t0, **{k: v for k, v in MU.items()})
        print(f'seed {s} {time.time() - t0:.0f}s fed70 re-creation max|dmu| {dev:.1e}', flush=True)
        assert dev < 1e-12, 'fed70 re-creation differs from the float64 record'


def boot(NS):
    T0 = time.time(); B = 1000
    z = np.load(os.path.join(ls.T6, 'eval', 'final', 'scores.npz')); f64 = np.load(ls.F64)
    T = z['T'].astype(float); E = z['E'].astype(float); n = len(T); S = Hn.Surv(T, E); Hs = np.array([ls.H])
    o = lambda v: np.argsort(v, kind='stable')
    L = [np.load(os.path.join(OUT, f'seed{s}.npz')) for s in range(NS)]
    O = {'fed': [o(f64[f'fed70__seed{s}']) for s in range(NS)], 'rec': [[o(f64[f'single70__seed{s}'][:, j]) for j in range(K)] for s in range(NS)],
         'a': [[o(L[s]['a'][:, j]) for j in range(K)] for s in range(NS)], 'oneshot': [o(L[s]['oneshot']) for s in range(NS)],
         'fedavg': [o(L[s]['fedavg']) for s in range(NS)]}
    def stat(w):
        c = lambda oo: float(Hn.km_capture(S, Hn.sel_top(oo, w, ls.B0), w, Hs)[0])
        return {k: np.array([np.mean([c(x) for x in v[s]]) if isinstance(v[s], list) else c(v[s]) for s in range(NS)]) for k, v in O.items()}
    pt = stat(np.ones(n)); bs = {k: np.empty((B, NS)) for k in pt}
    for i, w in enumerate(ls.cheap_draws(n, B)):
        r = stat(w)
        for k in r: bs[k][i] = r[k]
        if i % 200 == 0: print(f'draw {i} {time.time() - T0:.0f}s', flush=True)
    def sm(a, b=None):
        p = pt[a] - (pt[b] if b else 0); q = (bs[a] - (bs[b] if b else 0)).mean(1)
        return dict(est=float(p.mean()), ci=ls.pct(q), seeds_positive=int((p > 0).sum()), n_seeds=NS)
    gate = dict(fed=float(pt['fed'].mean()), rec_avg=float(pt['rec'].mean()))
    if NS == 10:
        rc = ls.REC['contrasts']['S1_fed_minus_single']; g = sm('fed', 'rec')
        gate['S1'] = [g['est']] + g['ci']; gate['S1_record'] = [rc['est']] + rc['cheap_ci']
        gate['max_abs_diff'] = float(np.abs(np.subtract(gate['S1'], gate['S1_record'])).max()); assert gate['max_abs_diff'] < 1e-12
    print('GATE', gate, flush=True)
    info = [json.loads(str(x['info'])) for x in L]
    lam_a = [r['lam'] for I in info for r in I if r['arm'] == 'a']
    bc = [r for I in info for r in I if r['arm'] == 'bc']
    res = dict(post_hoc=True, item='D10 trucks capture (25%, age 200, K = 10 random fleets)', B=B, n_seeds=NS, gate=gate,
               fed_recreation_max_abs_mu=[float(x['fed_dev']) for x in L], fit_cpu_s=[float(x['sec']) for x in L],
               exact_federation=sm('fed'), record_avg_fleet=sm('rec'), exact_minus_record_avg_fleet=sm('fed', 'rec'),
               a_tuned_local=dict(avg_fleet=sm('a'), exact_minus=sm('fed', 'a'), minus_record_avg=sm('a', 'rec'),
                                  lam_counts={str(g): lam_a.count(g) for g in GRID_A if lam_a.count(g)}),
               b_oneshot=dict(capture=sm('oneshot'), exact_minus=sm('fed', 'oneshot'), minus_record_avg=sm('oneshot', 'rec')),
               c_fedavg=dict(capture=sm('fedavg'), exact_minus=sm('fed', 'fedavg'), minus_record_avg=sm('fedavg', 'rec'),
                             obj_gap_final_mean=float(np.mean([r['fedavg_obj_rounds_1_10_50_100'][-1] - r['exact_obj'] for r in bc])),
                             obj_gap_round1_mean=float(np.mean([r['fedavg_obj_rounds_1_10_50_100'][0] - r['exact_obj'] for r in bc])),
                             steps=sorted({r['fedavg_step'] for r in bc})),
               runtime_s=round(time.time() - T0, 1))
    json.dump(res, open(os.path.join(ls.BASE, 'out', 'd10_list.json'), 'w'), indent=1)
    for k in ('a_tuned_local', 'b_oneshot', 'c_fedavg'): print(k, json.dumps(res[k]))
    print('done')


if __name__ == '__main__':
    NS = int(sys.argv[2]) if len(sys.argv) > 2 else ls.NS
    fit(NS) if sys.argv[1] == 'fit' else boot(NS)
