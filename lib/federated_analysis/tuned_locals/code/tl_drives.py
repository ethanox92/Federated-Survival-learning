import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); TL = os.path.dirname(HERE); OUT = os.path.join(TL, 'out', os.environ.get('TL_OUT_SUB', '')); os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(TL, 'vendor', 'drives'))
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    assert os.environ.get(_v) == '1', f'{_v} must be 1 (source code/env.sh)'
import numpy as np, pandas as pd
import tl_lib as TLL
import lib, use1, use2
import data as _data
ROOT = os.path.dirname(os.path.dirname(TL))
_data.CACHE = os.path.join(ROOT, 'backblaze', 'cache')
P = json.load(open(os.path.join(TL, 'vendor', 'drives', 'settings.json')))
CEN = use1.CENTRES; GRID = use2.GRID; L30 = P['use2']['landmark']; BUD = P['use2']['budget_primary']; RECORD_MAXITER = 1000
F_U2 = os.path.join(ROOT, 'drive_capture', 'frozen', 'record', 'eval', 'point_use2.npz')
F_U1 = os.path.join(ROOT, 'backblaze', 'out', 'eval', 'point_use1_dd90.npz')
META = os.path.join(ROOT, 'backblaze', 'out', 'eval', 'point_meta.json')


def load_drives():
    D = pd.read_parquet(os.path.join(_data.CACHE, 'drives_eval.parquet'))
    return D[D.age0.notna()].reset_index(drop=True)


def fit_audited(parts, lam, th0, log, arm, ctx, ladder=True):
    cold = lib.start_value(parts)

    def solver(start, mi):
        info = {}
        th = lib.fit(parts, lam, theta0=start, maxiter=mi, log=info)
        n = sum(p[4].sum() for p in parts); f, g = lib._obj(th, parts, lam, n)
        return th, info['nit'], info['ok'], info['msg'], f, float(np.max(np.abs(g)))
    return TLL.ladder_fit(solver, RECORD_MAXITER, th0, cold, log, arm, ctx, ladder)


def tuned_strict(A, B, t, e, a, w, inner, holder, central, Tst, H, log, arm, ctx, rule='nll', ladder=True, grid=GRID, adm=None):
    m = len(t); G = len(grid); curve = np.full(G, np.nan); nll = np.zeros(G); pin = np.full((G, m), np.nan); prep = {}
    for k in range(3):
        tr, va = inner != k, inner == k
        if tr.sum() < 5 or va.sum() < 1:
            raise TLL.NumericalFailure(f'structural: inner fold {k} {tr.sum()}/{va.sum()} ({arm} {ctx})')
        hk = None if holder is None else holder[tr]; Ak, Vk = use2._prep(A[tr], A[va], hk, w[tr], central); prep[k] = (tr, va, hk, Ak, Vk)

    def inner_fit(k, g, prev):
        tr, va, hk, Ak, Vk = prep[k]
        return fit_audited(lib.make_parts(Ak, t[tr], e[tr], a[tr], w[tr], hk), grid[g], prev, log, arm, f'{ctx}|inner{k}|g{g}', ladder)

    def inner_score(k, g, th):
        tr, va, hk, Ak, Vk = prep[k]
        if rule == 'nll': nll[g] += lib.nll_grad(th, Vk, t[va], e[va], a[va], w[va])[0]
        else: pin[g, va] = lib.cond_risk(th, Vk, a[va], H)
    As, Bs = use2._prep(A, B, holder, w, central)
    bad, finals = TLL.tune_grid(G, 3, inner_fit, inner_score, lambda g: fit_audited(lib.make_parts(As, t, e, a, w, holder), grid[g], None, log, arm, f'{ctx}|final|g{g}', ladder))
    if rule == 'nll':
        curve = np.where(np.array(bad), np.nan, nll)
    else:
        okc = np.isin(inner, [0, 1, 2]); S = lib.Surv(Tst[okc], e[okc]); wv = np.ones(okc.sum())
        for g in range(G):
            if not bad[g]:
                o = np.argsort(-pin[g, okc], kind='stable'); curve[g] = lib.km_capture(S, lib.sel_top(o, wv, BUD), wv, H)
    try:
        gs = TLL.select_admissible(curve, [not x for x in bad], 'min' if rule == 'nll' else 'max')
    except TLL.UnavailableCell:
        if adm is not None: adm.add(arm, ctx, G, bad, True)
        raise
    if adm is not None: adm.add(arm, ctx, G, bad, False)
    return finals[gs], float(grid[gs]), Bs, curve


def crossfit_sel(S, log, rule='nll', ladder=True, folds=range(5), arms=('fed', 'one'), adm=None):
    n = len(S['t']); X = np.hstack([S['Xc'], S['Xr']]); w = np.ones(n); R, LAM, CUR, UN = {}, {}, {}, []
    for f in folds:
        tr = np.where(S['fold'] != f)[0]; te = np.where(S['fold'] == f)[0]
        def run(name, idx, holder, central):
            try:
                th, lam, Bs, cur = tuned_strict(X[idx], X[te], S['t'][idx], S['e'][idx], S['a'][idx], w[idx], S['inner'][idx], holder, central,
                                                S['T'][idx], S['H'], log, name, f'f{f}', rule, ladder, adm=adm)
            except TLL.UnavailableCell:
                UN.append((name, f)); R.setdefault(name, np.full(n, np.nan)); LAM[(f, name)] = None; return
            R.setdefault(name, np.full(n, np.nan))[te] = lib.cond_risk(th, Bs, S['a'][te], S['H']); LAM[(f, name)] = lam; CUR[(f, name)] = cur.tolist()
        if 'fed' in arms: run('fed', tr, S['hold'][tr], False)
        if 'one' in arms:
            for j, c in enumerate(CEN):
                run(f'one_{c}', tr[S['hold'][tr] == j], None, True)
    R['_unavailable'] = UN
    return R, LAM, CUR


def gate_sel(folds=range(5)):
    t0 = time.time(); D = load_drives(); S = use2.build(D, L30, P['use2']['features']); log = TLL.FitLog()
    rec = np.load(F_U2); meta = json.load(open(META))['use2']['lams']
    R, LAM, CUR = crossfit_sel(S, log, 'nll', ladder=False, folds=folds)
    R.pop('_unavailable'); mx = {}; lam_ok = True
    for f in folds:
        te = np.where(S['fold'] == f)[0]
        for k in R:
            d = float(np.abs(R[k][te] - rec[f'{k}|tuned'][te]).max()); mx[k] = max(mx.get(k, 0.0), d)
            if LAM[(f, k)] != meta[f'{f}|{k}']: lam_ok = False
    res = dict(gate='G-Dsel', folds=list(folds), max_abs_risk_diff=mx, penalties_equal_stored=lam_ok, rung1_fits=log.n_fits(),
               rung1_failures_D017a=log.n_rung1_flagged(), rung1_success_false=log.n_rung1_not_success(), rung1_accepted_abnormal=log.n_rung1_accepted_abnormal(), sec=time.time() - t0)
    if len(list(folds)) == 5:
        Rf = {k: rec[f'{k}|tuned'] for k in R}; cap_new = use2.captures(S, {k: R[k] for k in R}, BUD)
        cap_old = use2.captures(S, Rf, BUD)
        capn = {k: float(v[0]) for k, v in cap_new.items()}; capo = {k: float(v[0]) for k, v in cap_old.items()}
        res['capture_new'] = capn; res['capture_record'] = capo
        res['avg_centre_new'] = float(np.mean([capn[f'one_{c}'] for c in CEN])); res['avg_centre_record'] = float(np.mean([capo[f'one_{c}'] for c in CEN]))
        res['capture_max_abs_diff'] = max(abs(capn[k] - capo[k]) for k in capn)
        res['paper_values_fed_avg'] = [0.5175, 0.4440]
    ok = max(mx.values()) < 1e-9 and lam_ok and (len(list(folds)) < 5 or res['capture_max_abs_diff'] < 1e-9)
    res['PASS'] = bool(ok)
    json.dump(res, open(os.path.join(OUT, 'gate_Dsel.json' if len(list(folds)) == 5 else 'gate_Dsel_partial.json'), 'w'), indent=1)
    log.write(os.path.join(OUT, 'fit_attempts_gate_Dsel.csv')); print(json.dumps(res, indent=1)); sys.exit(0 if ok else 1)


def strat_boot_u8(groups, B, seed):
    rng = np.random.default_rng(seed); n = len(groups); W = np.zeros((B, n), np.uint8)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        for b in range(B): W[b, idx] = np.bincount(rng.integers(0, len(idx), len(idx)), minlength=len(idx))
    return W


def build_S():
    D = load_drives(); return D, use2.build(D, L30, P['use2']['features'])


def sd2_fit():
    D, S = build_S(); log = TLL.FitLog(); adm = TLL.AdmLog(); R, LAM, CUR = crossfit_sel(S, log, 'capture', adm=adm); UN = R.pop('_unavailable')
    np.savez(os.path.join(OUT, 'sd2_preds.npz'), **R); json.dump({f'{f}|{a}': dict(lam=v, curve=CUR.get((f, a))) for (f, a), v in LAM.items()}, open(os.path.join(OUT, 'sd2_penalties.json'), 'w'), indent=1)
    json.dump(dict(admissibility=adm.summary(), unavailable_cells=[list(u) for u in UN]), open(os.path.join(OUT, 'admissibility_sd2.json'), 'w'), indent=1); log.write(os.path.join(OUT, 'fit_attempts_sd2.csv'))


def gridmax_fits():
    D, S = build_S(); n = len(S['t']); X = np.hstack([S['Xc'], S['Xr']]); w = np.ones(n); log = TLL.FitLog(); R = {}; fails = []
    for f in range(5):
        tr = np.where(S['fold'] != f)[0]; te = np.where(S['fold'] == f)[0]
        units = [('fed', tr, S['hold'][tr], False)] + [(f'one_{c}', tr[S['hold'][tr] == j], None, True) for j, c in enumerate(CEN)]
        for name, idx, holder, central in units:
            As, Bs = use2._prep(X[idx], X[te], holder, w[idx], central)
            for gi, lam in enumerate(GRID):
                try:
                    th = fit_audited(lib.make_parts(As, S['t'][idx], S['e'][idx], S['a'][idx], w[idx], holder), lam, None, log, name + '_grid', f'f{f}g{gi}')
                    R.setdefault(name, np.full((n, len(GRID)), np.nan))[te, gi] = lib.cond_risk(th, Bs, S['a'][te], S['H'])
                except TLL.NumericalFailure:
                    fails.append((name, f, gi)); R.setdefault(name, np.full((n, len(GRID)), np.nan))
        print('fold', f, flush=True)
    np.savez(os.path.join(OUT, 'gridmax_drives_preds.npz'), **R); json.dump(dict(failed_grid_fits=[list(x) for x in fails], n_failed=len(fails)), open(os.path.join(OUT, 'gridmax_drives_failures.json'), 'w'), indent=1)
    log.write(os.path.join(OUT, 'fit_attempts_gridmax_drives.csv'))


def boot(B=2000):
    D, S = build_S(); rec = np.load(F_U2); s2 = np.load(os.path.join(OUT, 'sd2_preds.npz')); gm = np.load(os.path.join(OUT, 'gridmax_drives_preds.npz'))
    R = {f'rec:{a}': rec[f'{a}|tuned'] for a in ['fed'] + [f'one_{c}' for c in CEN]}
    R.update({f's2:{a}': s2[a] for a in s2.files}); G = len(GRID)
    for a in gm.files:
        for gi in range(G): R[f'gm:{a}:{gi}'] = gm[a][:, gi]
    W = strat_boot_u8(S['hold'], B, P['boot']['use2_seed']); ones = np.ones((1, len(S['t']))); allkeys = list(R)
    nanarms = [k for k in allkeys if np.isnan(R[k]).any()]; R = {k: v for k, v in R.items() if k not in nanarms}; keys = list(R)
    CAP = {k: np.full(B + 1, np.nan) for k in allkeys}; t0 = time.time(); CH = 100
    p = use2.captures(S, R, BUD, ones)
    for k in keys: CAP[k][0] = p[k][0]
    for s in range(0, B, CH):
        c = use2.captures(S, R, BUD, W[s:s + CH].astype(np.float64))
        for k in keys: CAP[k][1 + s:1 + s + CH] = c[k]
        print(f'draws {s + CH}/{B} {time.time() - t0:.0f}s', flush=True)
    cen = [f'one_{c}' for c in CEN]; res = dict(B=B, arms_with_nan_predictions_not_evaluated=nanarms, label='fixed-model paired bootstrap; conditional on fitted models')
    def summ(x): return dict(est=float(x[0]), pct95=[float(np.percentile(x[1:], 2.5)), float(np.percentile(x[1:], 97.5))])
    for tag in ('rec', 's2'):
        avg = np.mean([CAP[f'{tag}:{c}'] for c in cen], 0); res[f'{tag}:avg_centre'] = dict(fed=float(CAP[f'{tag}:fed'][0]), local=float(avg[0]), contrast=summ(CAP[f'{tag}:fed'] - avg))
        best = max(cen, key=lambda c: CAP[f'{tag}:{c}'][0]); res[f'{tag}:best_centre'] = dict(centre=best, contrast=summ(CAP[f'{tag}:fed'] - CAP[f'{tag}:{best}']))
    fed_g = np.stack([CAP[f'gm:fed:{g}'] for g in range(G)], 0); fed_gm = np.nanmax(fed_g, 0)
    loc_gm = np.mean([np.nanmax(np.stack([CAP[f'gm:{c}:{g}'] for g in range(G)], 0), 0) for c in cen], 0)
    res['gm:fed_tuned_minus_centre_gridmax'] = summ(CAP['rec:fed'] - loc_gm); res['gm:fed_gridmax_minus_centre_gridmax'] = summ(fed_gm - loc_gm)
    res['gm:note'] = 'evaluation-selected grid sensitivity; first-maximum reselected per draw; exploratory; no confirmatory label'
    json.dump(res, open(os.path.join(OUT, 'sel_drives_boot.json'), 'w'), indent=1); print(json.dumps(res, indent=1))


def pilot_sel():
    t0 = time.time(); D, S = build_S(); log = TLL.FitLog(); adm = TLL.AdmLog(); R, LAM, CUR = crossfit_sel(S, log, 'nll', ladder=True, folds=[0], adm=adm); UN = R.pop('_unavailable')
    meta = json.load(open(META))['use2']['lams']; rec = np.load(F_U2); te = np.where(S['fold'] == 0)[0]
    res = dict(pilot=True, fold=0, sec=time.time() - t0, fits=log.n_fits(), rung2_attempts=sum(1 for r in log.rows if r['rung'] == 2), rung3_attempts=sum(1 for r in log.rows if r['rung'] == 3),
               rung1_failures_D017a=log.n_rung1_flagged(), rung1_accepted_abnormal=log.n_rung1_accepted_abnormal(), rung1_success_false=log.n_rung1_not_success(),
               changed_penalties=int(sum(1 for (f, a), v in LAM.items() if v != meta[f'{f}|{a}'])), admissibility=adm.summary(), unavailable_cells=[list(u) for u in UN], max_abs_risk_diff_vs_stored={k: (float(np.nanmax(np.abs(R[k][te] - rec[f'{k}|tuned'][te]))) if not np.isnan(R[k][te]).all() else None) for k in R})
    json.dump(res, open(os.path.join(OUT, 'pilot_sel_drives.json'), 'w'), indent=1); log.write(os.path.join(OUT, 'fit_attempts_pilot_drives.csv')); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'gate_sel':
        gate_sel([int(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else range(5))
    else:
        if not os.path.exists(os.path.join(TL, 'FREEZE_DONE')):
            raise SystemExit('refused: freeze-time mode; create tuned_locals/FREEZE_DONE only after the coordinator says "freeze done"')
        {'pilot_sel': pilot_sel, 's2': sd2_fit, 'gridmax': gridmax_fits, 'boot': lambda: boot(int(sys.argv[2]) if len(sys.argv) > 2 else 2000)}[mode]()
