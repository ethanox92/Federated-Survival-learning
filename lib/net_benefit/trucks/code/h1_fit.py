import os, sys, time, json
import numpy as np
V10 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'capture_and_workload', 'trucks', 'code')
sys.path.insert(0, os.path.abspath(V10))
import lib as L
Hn = L.Hn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'vendor'))
import trunc_lib as TL
TL.setup(Hn)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'out'); os.makedirs(OUT, exist_ok=True)
GRID = L.GRID; AGE = L.AGE


def tuned_fit_h1(Atr, t, e, a, inner, Ate, fleet=None):
    pp = (lambda x, y, fl: Hn.prep_central(x, y)) if fleet is None else Hn.prep_fed
    m = len(t); pin = np.full((len(GRID), m), np.nan)
    for k in range(3):
        tr_, v = inner != k, inner == k
        if tr_.sum() < 5 or v.sum() < 1: continue
        fl = None if fleet is None else fleet[tr_]
        A, V = pp(Atr[tr_], Atr[v], fl); th = None
        for g in range(len(GRID) - 1, -1, -1):
            th = TL._fit(A, t[tr_], e[tr_], None if a is None else a[tr_], GRID[g], fl, th)
            pin[g, v] = L.cond_p(th[0] + V @ th[1:-1], float(np.exp(th[-1])))
    ok = ~np.isnan(pin[0]); S = Hn.Surv(t[ok], e[ok]); w = np.ones(ok.sum())
    icap = np.array([L.cap_list(S, -pin[g, ok], w) for g in range(len(GRID))])
    lam = float(GRID[int(np.argmax(icap))])
    A, B = pp(Atr, Ate, fleet)
    th = TL._fit(A, t, e, a, lam, fleet)
    return th[0] + B @ th[1:-1], float(np.exp(th[-1])), lam, icap.tolist()


def crossfit_h1(D, fold_seed, trunc=True, arms=('fed70', 'single70', 'feds3', 'singles3')):
    n = D['n']; T, E = D['T'], D['E']; fo = Hn.folds(n, fold_seed); inn = Hn.inner_folds(n, fold_seed, L.P['seeds']['inner_base'])
    fr, fs, A70 = D['fr'], D['fs'], D['A70']; Ks = len(D['s3_cats']); K = L.K10
    R = {'fed70': [np.full(n, np.nan), np.full(n, np.nan)], 'feds3': [np.full(n, np.nan), np.full(n, np.nan)],
         'single70': [np.full((n, K), np.nan), np.full((n, K), np.nan)], 'singles3': [np.full((n, Ks), np.nan), np.full((n, Ks), np.nan)]}
    LAM = {}; excl = 0
    for f in range(5):
        tr, te = fo != f, fo == f
        if trunc: excl += int((tr & (T <= AGE)).sum()); tr = tr & (T > AGE)
        ent = (lambda msk: np.full(int(msk.sum()), AGE)) if trunc else (lambda msk: None)

        def put(name, r, col=None):
            mu, sg, lam, _ = r
            if col is None: R[name][0][te] = mu; R[name][1][te] = sg
            else: R[name][0][te, col] = mu; R[name][1][te, col] = sg
            LAM.setdefault(name, []).append(lam)
        if 'fed70' in arms: put('fed70', tuned_fit_h1(A70[tr], T[tr], E[tr], ent(tr), inn[tr], A70[te], fleet=fr[tr]))
        if 'single70' in arms:
            for j in range(K):
                mj = tr & (fr == j); put('single70', tuned_fit_h1(A70[mj], T[mj], E[mj], ent(mj), inn[mj], A70[te]), col=j)
        if 'feds3' in arms: put('feds3', tuned_fit_h1(A70[tr], T[tr], E[tr], ent(tr), inn[tr], A70[te], fleet=fs[tr]))
        if 'singles3' in arms:
            for j in range(Ks):
                mj = tr & (fs == j)
                if mj.sum() < 20: continue
                put('singles3', tuned_fit_h1(A70[mj], T[mj], E[mj], ent(mj), inn[mj], A70[te]), col=j)
    return R, LAM, excl


if __name__ == '__main__':
    mode = sys.argv[1]; T0 = time.time(); D = L.load('eval')
    G2D = os.path.join(os.path.abspath(V10), '..', 'out', 'g2_fits_eval')
    if mode == 'gate':
        s = 0; R, LAM, _ = crossfit_h1(D, L.P['seeds']['fold_seed_start'] + s, trunc=False, arms=('fed70', 'single70'))
        g = np.load(os.path.join(G2D, f'seed{s}.npz'))
        d = dict(fed70_mu=float(np.abs(R['fed70'][0] - g['mu__fed70__g2']).max()), fed70_sg=float(np.abs(R['fed70'][1] - g['sg__fed70__g2']).max()),
                 single70_mu=float(np.nanmax(np.abs(R['single70'][0] - g['mu__single70__g2']))), single70_sg=float(np.nanmax(np.abs(R['single70'][1] - g['sg__single70__g2']))))
        d['passed'] = bool(max(d.values()) < 1e-9); d['sec'] = time.time() - T0
        print('GATE untruncated = G2 fits seed 0', d, flush=True)
        json.dump(d, open(os.path.join(OUT, 'h1_gate.json'), 'w'), indent=1)
        if not d['passed']: raise SystemExit('H1 gate failed')
    else:
        od = os.path.join(OUT, 'h1_fits_eval'); os.makedirs(od, exist_ok=True)
        for s in range(L.NS):
            fp = os.path.join(od, f'seed{s}.npz')
            if os.path.exists(fp): continue
            t1 = time.time(); R, LAM, excl = crossfit_h1(D, L.P['seeds']['fold_seed_start'] + s)
            np.savez(fp + '.tmp.npz', vehicle_id=D['vids'], **{f'mu__{a}': R[a][0] for a in R}, **{f'sg__{a}': R[a][1] for a in R},
                     meta=np.array(json.dumps(dict(seed=s, lam=LAM, excluded_training_T_le_70=excl, sec=time.time() - t1))))
            os.replace(fp + '.tmp.npz', fp)
            print(f'seed {s} {time.time() - t1:.0f}s excluded {excl} lam fed70 {LAM["fed70"]}', flush=True)
        print('done', round(time.time() - T0), flush=True)
