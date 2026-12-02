import sys
from pathlib import Path
if "fleetpaths" not in sys.modules:
    project = next(parent for parent in Path(__file__).resolve().parents if (parent / "scripts" / "fleetpaths.py").is_file())
    sys.path.insert(0, str(project / "scripts"))
import fleetpaths
import os, sys, time, json, types
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib as L
import clf as cm
Hn = L.Hn
T0 = time.time(); mode = sys.argv[1]; B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
V94 = os.path.join(L.PAPER, 'validation', 'trucks_posthoc', 'out')


def cox_check():
    rng = np.random.default_rng(0); Z = rng.normal(size=(300, 4)); T = rng.exponential(100, 300).round(); E = (rng.random(300) < 0.3).astype(float)
    c = cm.CoxCens(Z, T, E, 150.0); b = rng.normal(0, 0.2, 4); f0, g0 = c._f(b); gfd = np.empty(4)
    for i in range(4):
        e = np.zeros(4); e[i] = 1e-6; gfd[i] = (c._f(b + e)[0] - c._f(b - e)[0]) / 2e-6
    c0 = cm.CoxCens(np.zeros((300, 1)), T, E, 150.0)
    tt = np.minimum(T, 150.0); Gk = cm.km_censor_minus(np.minimum(T, 150), ((E == 1) & (T <= 150)).astype(float), np.zeros(300, int), tt)
    Gc = c0.G_minus(np.zeros((300, 1)), tt)
    return dict(grad_rel_err=float(np.abs(g0 - gfd).max() / np.abs(gfd).max()), no_predictor_breslow_vs_km_max_abs=float(np.abs(Gk - Gc).max()))


if mode == 'rank':
    T4 = str(fleetpaths.get("scania_prepared"))
    sys.path.insert(0, os.path.join(L.BASE, 'vendor', 'rank'))
    for k in [k for k in sys.modules if k == 'harness']: del sys.modules[k]
    sys.path.remove(os.path.join(L.BASE, 'vendor', 'list')); sys.path.remove(os.path.join(L.BASE, 'vendor', 'list', 'vendor'))
    import importlib; hz = importlib.import_module('harness'); assert hasattr(hz, 'boot_counts')
    from sklearn.model_selection import KFold
    x2lib = hz.x2lib; C_ = 150; LAM = hz.S1_LAM
    chk = cox_check(); print('cox check', chk, flush=True); assert chk['grad_rel_err'] < 1e-5
    split = pd.read_csv(os.path.join(T4, 'splits', 'split.csv'))
    ids = split.loc[split.role == 'eval', ['vehicle_id', 'fleet_random', 'fleet_spec3']]
    tte = pd.read_parquet(os.path.join(T4, 'data', 'tte.parquet')).merge(ids, on='vehicle_id')
    specs = pd.read_parquet(os.path.join(T4, 'data', 'specs.parquet')).merge(ids[['vehicle_id']], on='vehicle_id')
    d = tte.merge(specs, on='vehicle_id').sort_values('vehicle_id').reset_index(drop=True).rename(columns={'length_of_study_time_step': 'T', 'in_study_repair': 'E'})
    d['fold'] = -1
    for k, (_, te) in enumerate(KFold(hz.N_FOLDS, shuffle=True, random_state=hz.FOLD_SEED).split(d.vehicle_id.values)): d.loc[te, 'fold'] = k
    fold = d.fold.values; fl = d.fleet_random.values; Tc, Ec = x2lib.censor(d, C_)
    Tf, Ef = d['T'].values.astype(float), d['E'].values.astype(int)
    fits, wst = [], []
    for k in range(hz.N_FOLDS):
        tr = np.where(fold != k)[0]; te = np.where(fold == k)[0]
        r = hz._s1_fit(d, tr, te, Tc, Ec); risks = {'S1': r['risk']}
        for g in sorted(np.unique(fl)):
            rk, _ = hz._holder(d, tr[fl[tr] == g], te, Tc, Ec); risks[f'S1_one|{g}'] = rk
        y, w = cm.ipcw_label_weight(Tc[tr].astype(float), Ec[tr].astype(int), float(C_), fl[tr])
        th = cm.fit_logistic(r['Xtr'], y, w, LAM, 'x2', fleet=fl[tr]); risks['IPCW_rec'] = th[0] + r['Xte'] @ th[1:]
        yb, wb, st = cm.ipcw_cox(r['Xtr'], Tc[tr].astype(float), Ec[tr].astype(int), float(C_))
        assert np.array_equal(y, yb)
        th = cm.fit_logistic(r['Xtr'], yb, wb, LAM, 'x2', fleet=fl[tr]); risks['IPCW_b'] = th[0] + r['Xte'] @ th[1:]
        st.update(fold=k, weight_corr_with_km=float(np.corrcoef(w[w > 0], wb[wb > 0])[0, 1]), w_km_max=float(w.max())); wst.append(st)
        fits.append(dict(te=te, risks=risks)); print('fold', k, st, flush=True)
    n_per = [len(f['te']) for f in fits]; W = hz.boot_counts(n_per, B)
    W = [np.hstack([np.ones((m, 1), np.float32), w_]) for m, w_ in zip(n_per, W)]
    per = {}
    for k, f in enumerate(fits):
        te = f['te']
        for a, risk in f['risks'].items():
            vals = np.full(B + 1, hz.FALLBACK_C) if risk is None else hz.weighted_c(*hz.conc_parts(Tf[te], Ef[te], risk), W[k])
            per.setdefault(a, np.zeros((len(fits), B + 1)))[k] = vals
    arms = {a: v.mean(0) for a, v in per.items()}; one = np.mean([arms[a] for a in arms if a.startswith('S1_one|')], 0)
    rec = json.load(open(os.path.join(V94, 'n2_rank.json')))['primary']
    dd = arms['S1'] - arms['IPCW_rec']
    gate = dict(est=float(dd[0]), ci=L.pct(dd[1:]), record_est=rec['est'], record_ci=rec['ci'])
    gate['max_abs_diff'] = float(max(abs(gate['est'] - rec['est']), np.abs(np.subtract(gate['ci'], rec['ci'])).max()))
    print('GATE rank', gate, flush=True); assert gate['max_abs_diff'] < 1e-12
    con = lambda a, b_: dict(est=float((arms[a] - arms[b_])[0]), ci=L.pct((arms[a] - arms[b_])[1:]))
    res = dict(post_hoc=True, part='truck ranking t_dec 150', B=B, gate=gate, cox_check=chk,
               C=dict(S1=float(arms['S1'][0]), IPCW_rec=float(arms['IPCW_rec'][0]), IPCW_b=float(arms['IPCW_b'][0]), avg_random_fleet=float(one[0])),
               contrasts={'record (= (a) only)': con('S1', 'IPCW_rec'), '(b) only (= (a)+(b))': con('S1', 'IPCW_b'),
                          'IPCW_b_minus_IPCW_rec': con('IPCW_b', 'IPCW_rec'),
                          'IPCW_b_minus_avg_random_fleet': dict(est=float(arms['IPCW_b'][0] - one[0]), ci=L.pct(arms['IPCW_b'][1:] - one[1:]))},
               weights=wst, runtime_s=round(time.time() - T0, 1))
    json.dump(res, open(os.path.join(L.OUT, 'g4_rank.json'), 'w'), indent=1); print(json.dumps(res['contrasts'], indent=1), flush=True)

elif mode == 'listfit':
    GRID = L.GRID; FIX = L.P['ridge']['fixed_sensitivity']
    D = L.load('eval'); n, T, E, A70, fr = D['n'], D['T'], D['E'], D['A70'], D['fr']
    z = np.load(os.path.join(L.T6, 'eval', 'final', 'scores.npz')); assert np.array_equal(z['vehicle_id'], D['vids'])

    def tuned_logistic(Atr, y, w, inner, Ate, fleet):
        nll = np.zeros(len(GRID))
        for k in range(3):
            a, v = inner != k, inner == k
            Aa, Av = Hn.prep_fed(Atr[a], Atr[v], fleet[a]); th = None
            for g in range(len(GRID) - 1, -1, -1):
                th = cm.fit_logistic(Aa, y[a], w[a], GRID[g], 'x1', fleet=fleet[a], theta0=th)
                nll[g] += sum(cm.wlogloss(th, Av[fleet[v] == j], y[v][fleet[v] == j], w[v][fleet[v] == j]) for j in np.unique(fleet[v]))
        lam = float(GRID[int(np.argmin(nll))])
        A, Bm = Hn.prep_fed(Atr, Ate, fleet)
        th = cm.fit_logistic(A, y, w, lam, 'x1', fleet=fleet)
        return th[0] + Bm @ th[1:], lam

    rec = np.load(os.path.join(V94, 'n2_list_scores.npz'))
    out = {}; lams = []; wst = []; gate = {}
    for s in range(L.NS):
        fo = Hn.folds(n, s); inn = Hn.inner_folds(n, s, L.P['seeds']['inner_base']); out[f'ipcw_b__seed{s}'] = np.full(n, np.nan)
        if s == 0: out['ipcw_rec_refit__seed0'] = np.full(n, np.nan)
        t1 = time.time()
        for f in range(5):
            tr, te = np.where(fo != f)[0], np.where(fo == f)[0]
            if s == 0:
                y0, w0 = cm.ipcw_label_weight(T[tr], E[tr], L.H, fr[tr])
                lp0, _ = tuned_logistic(A70[tr], y0, w0, inn[tr], A70[te], fr[tr]); out['ipcw_rec_refit__seed0'][te] = lp0
            Z, _ = Hn.prep_fed(A70[tr], A70[te], fr[tr])
            y, w, st = cm.ipcw_cox(Z, T[tr], E[tr], L.H); st.update(seed=s, fold=f); wst.append(st)
            lp, lam = tuned_logistic(A70[tr], y, w, inn[tr], A70[te], fr[tr]); out[f'ipcw_b__seed{s}'][te] = lp; lams.append(lam)
        if s == 0:
            gate['seed0_record_classifier_refit_max_abs_lp'] = float(np.abs(out['ipcw_rec_refit__seed0'] - rec['ipcw__seed0']).max())
            print('GATE listfit', gate, flush=True); assert gate['seed0_record_classifier_refit_max_abs_lp'] < 1e-5
        print(f'seed {s} {time.time() - t1:.0f}s ridge {lams[-5:]}', flush=True)
    np.savez_compressed(os.path.join(L.OUT, 'g4_list_scores.npz'), vehicle_id=D['vids'], **out)
    json.dump(dict(post_hoc=True, gate=gate, ridge_counts={str(g): lams.count(g) for g in GRID if lams.count(g)}, weights=wst,
                   cox_check=cox_check(), runtime_s=round(time.time() - T0, 1)), open(os.path.join(L.OUT, 'g4_list_fit.json'), 'w'), indent=1)

elif mode == 'listboot':
    z = np.load(os.path.join(L.T6, 'eval', 'final', 'scores.npz')); T, E = z['T'].astype(float), z['E'].astype(float); n = len(T)
    rf64 = np.load(os.path.join(V94, 'scores_refit_f64.npz')); rec = np.load(os.path.join(V94, 'n2_list_scores.npz'))
    g2 = np.load(os.path.join(L.OUT, 'g2_scores.npz')); nb = np.load(os.path.join(L.OUT, 'g4_list_scores.npz'))
    for q in (rf64, rec, g2, nb): assert np.array_equal(q['vehicle_id'], z['vehicle_id'])
    o = lambda v: np.argsort(v, kind='stable')
    LISTS = {'loc': [o(rf64[f'fed70__seed{s}']) for s in range(L.NS)], 'g2': [o(-g2[f'p__fed70__seed{s}']) for s in range(L.NS)],
             'clf_rec': [o(-rec[f'ipcw__seed{s}']) for s in range(L.NS)], 'clf_b': [o(-nb[f'ipcw_b__seed{s}']) for s in range(L.NS)]}
    S = Hn.Surv(T, E); Hs = np.array([L.H])
    stat = lambda w: {a: np.array([float(Hn.km_capture(S, Hn.sel_top(oo, w, L.B0), w, Hs)[0]) for oo in v]) for a, v in LISTS.items()}
    CK = os.path.join(L.OUT, f'g4_list_draws_B{B}.npz')
    if os.path.exists(CK): zz = np.load(CK); V = {a: zz[a] for a in LISTS}
    else:
        V = {a: np.empty((B + 1, L.NS)) for a in LISTS}; rng = np.random.default_rng(L.P['bootstrap']['cheap_seed'])
        for i in range(B + 1):
            w = np.ones(n) if i == 0 else rng.multinomial(n, np.ones(n) / n).astype(float)
            r = stat(w)
            for a in LISTS: V[a][i] = r[a]
            if i % 200 == 0: print('draw', i, round(time.time() - T0), flush=True)
        np.savez(CK + '.tmp.npz', **V); os.replace(CK + '.tmp.npz', CK)
    M = {a: v.mean(1) for a, v in V.items()}
    con = lambda a, b_: dict(est=float((M[a] - M[b_])[0]), ci=L.pct((M[a] - M[b_])[1:]), seeds_positive=int((V[a][0] - V[b_][0] > 0).sum()))
    recj = json.load(open(os.path.join(V94, 'boot_list.json')))['N2_list']['primary']
    gate = con('loc', 'clf_rec'); gate.update(record_est=recj['est'], record_ci=recj['ci'])
    gate['max_abs_diff'] = float(max(abs(gate['est'] - recj['est']), np.abs(np.subtract(gate['ci'], recj['ci'])).max()))
    print('GATE listboot', gate, flush=True); assert gate['max_abs_diff'] < 1e-12
    res = dict(post_hoc=True, part='truck capture 25%, age 200', B=B, gate=gate,
               arms={a: dict(est=float(M[a][0]), ci=L.pct(M[a][1:])) for a in M},
               contrasts={'G2 survival - record classifier (= (a) only)': con('g2', 'clf_rec'), 'G2 survival - (b) classifier (= (a)+(b))': con('g2', 'clf_b'),
                          'location survival - (b) classifier (continuity)': con('loc', 'clf_b'), '(b) classifier - record classifier': con('clf_b', 'clf_rec')},
               runtime_s=round(time.time() - T0, 1))
    json.dump(res, open(os.path.join(L.OUT, 'g4_list.json'), 'w'), indent=1); print(json.dumps(res, indent=1), flush=True)
