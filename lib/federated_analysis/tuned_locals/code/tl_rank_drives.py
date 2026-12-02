import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); TL = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import tl_lib as TLL
import tl_drives as TD
lib, use1, OUT, CEN = TD.lib, TD.use1, TD.OUT, TD.CEN
GRID = use1.GRID; MIN_EV = 10; DD = 90


def fit_arm_audited(Dtr, wtr, Dte, dd, lam, holder, log, arm, ctx, ladder=True):
    cats = use1.catalogue(Dtr, wtr, holder); A, B = use1.design(Dtr, cats), use1.design(Dte, cats)
    A, B, _ = lib.prep_fed(A, B, holder, wtr); t, e = use1.labels(Dtr, dd)
    th = TD.fit_audited(lib.make_parts(A, t, e, Dtr.age0.values, wtr, holder), lam, None, log, arm, ctx, ladder)
    return lib.mu_of(th, B), th


def tuned_arm(Dtr, wtr, Dte, dd, holder, log, arm, ctx, ladder=True, adm=None):
    inner = (Dtr.h.values // 15) % 3; G = len(GRID); nll = np.zeros(G); t, e = use1.labels(Dtr, dd); prep = {}
    for k in range(3):
        a, v = inner != k, inner == k
        if a.sum() < 5 or v.sum() < 1: raise TLL.NumericalFailure(f'structural inner fold {k} ({arm} {ctx})')
        hk = None if holder is None else holder[a]; cats = use1.catalogue(Dtr[a], wtr[a], hk)
        A, V, _ = lib.prep_fed(use1.design(Dtr[a], cats), use1.design(Dtr[v], cats), hk, wtr[a])
        parts = [(A, t[a], e[a], Dtr.age0.values[a], wtr[a])] if hk is None else lib.make_parts(A, t[a], e[a], Dtr.age0.values[a], wtr[a], hk); prep[k] = (a, v, V, parts)

    def inner_fit(k, g, prev):
        return TD.fit_audited(prep[k][3], GRID[g], prev, log, arm, f'{ctx}|inner{k}|g{g}', ladder)

    def inner_score(k, g, th):
        a, v, V, parts = prep[k]; nll[g] += lib.nll_grad(th, V, t[v], e[v], Dtr.age0.values[v], wtr[v])[0]
    cats = use1.catalogue(Dtr, wtr, holder); A, B = use1.design(Dtr, cats), use1.design(Dte, cats); A, B, _ = lib.prep_fed(A, B, holder, wtr)
    fparts = lib.make_parts(A, t, e, Dtr.age0.values, wtr, holder)
    bad, finals = TLL.tune_grid(G, 3, inner_fit, inner_score, lambda g: TD.fit_audited(fparts, GRID[g], None, log, arm, f'{ctx}|final|g{g}', ladder))
    curve = np.where(np.array(bad), np.nan, nll)
    try:
        gs = TLL.select_admissible(curve, [not x for x in bad], 'min')
    except TLL.UnavailableCell:
        if adm is not None: adm.add(arm, ctx, G, bad, True)
        raise
    if adm is not None: adm.add(arm, ctx, G, bad, False)
    return lib.mu_of(finals[gs], B), finals[gs], float(GRID[gs]), curve


def inner_events(Dtr, wtr, dd):
    inner = (Dtr.h.values // 15) % 3; t, e = use1.labels(Dtr, dd)
    return [float((wtr[inner == k] * e[inner == k]).sum()) for k in range(3)]


def crossfit_rank(D, dd, mode, log, elig, ladder=True, folds=range(5), lam_fixed=1e-4, w=None, adm=None):
    n = len(D); w = np.ones(n) if w is None else w; hold = pd.Categorical(D.dc0.values, categories=CEN).codes
    R = {}; LAMS = {}
    for f in folds:
        tr = np.where((D.fold.values != f) & (w > 0))[0]; te = np.where(D.fold.values == f)[0]
        Dtr, Dte, wtr = D.iloc[tr], D.iloc[te], w[tr]; _, etr = use1.labels(Dtr, dd)
        def put(name, r): R.setdefault(name, np.full(n, np.nan))[te] = r
        if mode == 'record':
            mu, _ = fit_arm_audited(Dtr, wtr, Dte, dd, lam_fixed, hold[tr], log, 'fed', f'f{f}', ladder); put('fed', -mu)
        else:
            mu, _, lam, _ = tuned_arm(Dtr, wtr, Dte, dd, hold[tr], log, 'fedt', f'f{f}', ladder, adm); LAMS[(f, 'fedt')] = lam; put('fedt', -mu)
        for j, c in enumerate(CEN):
            m = hold[tr] == j; idx = np.where(m)[0]; nev = float((wtr[m] * etr[m]).sum())
            if mode == 'record':
                ok = nev >= MIN_EV; elig.set(f'dd{dd}|one_{c}', f, j, ok, nev, '' if ok else f'<{MIN_EV} events')
                if not ok:
                    put(f'one_{c}', np.zeros(len(te))); continue
                mu, _ = fit_arm_audited(Dtr.iloc[idx], wtr[m], Dte, dd, lam_fixed, None, log, f'one_{c}', f'f{f}', ladder); put(f'one_{c}', -mu)
                mu, _, lt, _ = tuned_arm(Dtr.iloc[idx], wtr[m], Dte, dd, None, log, f'onet_{c}', f'f{f}', ladder, adm); LAMS[(f, c)] = lt; put(f'onet_{c}', -mu)
            else:
                iev = inner_events(Dtr.iloc[idx], wtr[m], dd); ok = nev >= MIN_EV and all(v >= 1 for v in iev)
                why = '' if ok else (f'<{MIN_EV} events' if nev < MIN_EV else 'inner validation fold without event')
                elig.set(f'dd{dd}|onet_{c}', f, j, ok, nev, why)
                if not ok: continue
                try:
                    mu, _, lt, _ = tuned_arm(Dtr.iloc[idx], wtr[m], Dte, dd, None, log, f'onet_{c}', f'f{f}', ladder, adm)
                except TLL.UnavailableCell:
                    elig.set(f'dd{dd}|onet_{c}', f, j, False, nev, 'unavailable: no admissible grid point'); continue
                LAMS[(f, c)] = lt; put(f'onet_{c}', -mu)
    return R, LAMS


def gate():
    t0 = time.time(); D = TD.load_drives(); log = TLL.FitLog(); elig = TLL.EligibilityTable()
    z = np.load(TD.F_U1); meta = json.load(open(TD.META))['use1_dd90']['lam_one']
    R, LAMS = crossfit_rank(D, DD, 'record', log, elig, ladder=False)
    mx = {k: float(np.nanmax(np.abs(R[k] - z[k]))) for k in R if k in z.files}
    lam_ok = all(meta.get(f'{f}|{c}') == v for (f, c), v in LAMS.items() if c != 'fedt')
    stored_keys = set(meta.keys()); mine_keys = {f'{f}|{c}' for (f, c) in LAMS}
    C = use1.score(D, R)
    out = dict(gate='G-Dr', max_abs_risk_diff={k: v for k, v in mx.items()}, tuned_penalties_equal_stored=bool(lam_ok), tuned_cells_equal_stored=(stored_keys == mine_keys),
               C_fed=float(C['fed'][0]), C_avg_one=float(np.mean([C[f'one_{c}'][0] for c in CEN])), C_avg_onet_stored_rule=None,
               chance_cells={c: int(sum(1 for k, v in elig.cells.items() if k[0] == f'dd{DD}|one_{c}' and not v['eligible'])) for c in CEN},
               rung1_fits=log.n_fits(), rung1_failures_D017a=log.n_rung1_flagged(), rung1_success_false=log.n_rung1_not_success(), rung1_accepted_abnormal=log.n_rung1_accepted_abnormal(), sec=time.time() - t0,
               paper_values=dict(C_fed=0.600, C_avg_one=0.544, ams5_chance_folds=4))
    ok = max(mx.values()) < 1e-9 and lam_ok and out['tuned_cells_equal_stored'] and abs(out['C_fed'] - 0.600) < 5e-4 and abs(out['C_avg_one'] - 0.544) < 5e-4 and out['chance_cells']['ams5'] == 4
    out['PASS'] = bool(ok)
    json.dump(out, open(os.path.join(OUT, 'gate_Dr.json'), 'w'), indent=1); elig.write(os.path.join(OUT, 'eligibility_gate_Dr.csv')); log.write(os.path.join(OUT, 'fit_attempts_gate_Dr.csv'))
    print(json.dumps(out, indent=1)); sys.exit(0 if ok else 1)


def fit_all():
    D = TD.load_drives(); log = TLL.FitLog(); elig = TLL.EligibilityTable()
    adm = TLL.AdmLog(); Rt, LAMt = crossfit_rank(D, DD, 'tuned', log, elig, adm=adm); Rr, LAMr = crossfit_rank(D, DD, 'record', log, TLL.EligibilityTable())
    np.savez(os.path.join(OUT, 'rank_drives_preds.npz'), **{k: v for k, v in Rt.items()}, **{f'rec:{k}': v for k, v in Rr.items() if k in ('fed',) or k.startswith('one_')})
    json.dump({f'{f}|{a}': v for (f, a), v in LAMt.items()}, open(os.path.join(OUT, 'rank_drives_penalties.json'), 'w'), indent=1)
    json.dump(adm.summary(), open(os.path.join(OUT, 'admissibility_rank_drives.json'), 'w'), indent=1); elig.write(os.path.join(OUT, 'eligibility_rank_drives.csv')); log.write(os.path.join(OUT, 'fit_attempts_rank_drives.csv'))


def boot_all(B=2000):
    sys.path.insert(0, os.path.join(TL, 'vendor', 'design')); import cboot as cb
    D = TD.load_drives(); n = len(D); st = np.load(os.path.join(OUT, 'rank_drives_preds.npz')); el = pd.read_csv(os.path.join(OUT, 'eligibility_rank_drives.csv'))
    t, e, a = use1.full(D); fold = D.fold.values; hold = pd.Categorical(D.dc0.values, categories=CEN).codes
    models = sorted(D.model0.unique()); mi = pd.Categorical(D.model0.values, categories=models).codes; BL = cb.Blocks(mi, fold)
    idx = np.random.default_rng(20261024).integers(0, len(models), (B, len(models)))
    Wu = TD.strat_boot_u8(hold, B, TD.P['boot']['use1_seed']); Wd = np.stack([BL.one_stage(idx[b]) for b in range(B)]).astype(np.float32)
    arms = {'fedt': st['fedt'], 'fed_1e-4': st['rec:fed']}; arms.update({f'onet_{c}': st[f'onet_{c}'] for c in CEN if f'onet_{c}' in st.files})
    out = {}
    for sname, W in (('unit', Wu), ('design_one_stage', Wd)):
        Cm = {k: np.full((5, B + 1), np.nan) for k in arms}
        for f in range(5):
            te = np.where(fold == f)[0]
            for s0 in range(0, B + 1, 250):
                Wc = np.vstack([np.ones((1, len(te))), W[:, te].astype(np.float64)])[s0:s0 + 250] if True else None
                K = lib.AgeC(t[te], e[te], a[te], Wc)
                for k, r in arms.items():
                    if not np.isnan(r[te]).any(): Cm[k][f, s0:s0 + 250] = K.series(r[te])
        names = [f'onet_{c}' for c in CEN]; eg = np.array([[bool(el[(el.arm == f'dd{DD}|onet_{c}') & (el.fold == f)].eligible.iloc[0]) for c in CEN] for f in range(5)])
        loc = np.stack([Cm.get(nm, np.full((5, B + 1), np.nan)) for nm in names], 1); res = {}
        def put(name, v, extra=None): res[name] = dict(est=float(v[0]), pct95=[float(np.nanpercentile(v[1:], 2.5)), float(np.nanpercentile(v[1:], 97.5))], **(extra or {}))
        put('fedt_minus_avg_eligible_centre', TLL.matched_cell_boot(Cm['fedt'], np.where(eg[:, :, None], loc, np.nan), eg), dict(eligible_cells=int(eg.sum()), total_cells=int(eg.size), all_operator_available=TLL.all_operator_available(eg)))
        put('fed_1e-4_minus_avg_eligible_centre_described', TLL.matched_cell_boot(Cm['fed_1e-4'], np.where(eg[:, :, None], loc, np.nan), eg))
        pm = [np.nanmean(loc[eg[:, i], i, 0]) if eg[:, i].any() else -np.inf for i in range(5)]; bi = int(np.argmax(pm)); e1 = np.zeros_like(eg); e1[:, bi] = eg[:, bi]
        put('fedt_minus_best_eligible_centre', TLL.matched_cell_boot(Cm['fedt'], np.where(e1[:, :, None], loc, np.nan), e1), dict(centre=CEN[bi]))
        sz = np.array([(hold == j).sum() for j in range(5)], float); wts = np.where(eg, sz[None, :], 0.0); wts = wts / np.maximum(wts.sum(1, keepdims=True), 1)
        per = np.stack([(wts[f][:, None] * (Cm['fedt'][f][None, :] - np.nan_to_num(loc[f]))).sum(0) for f in range(5) if eg[f].any()]); put('fedt_minus_size_weighted_eligible_centres', per.mean(0))
        out[sname] = res
    out['label'] = 'fixed-model paired bootstrap; conditional on fitted models and eligible cells'
    json.dump(out, open(os.path.join(OUT, 'rank_drives_boot.json'), 'w'), indent=1); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    if sys.argv[1] == 'gate': gate()
    else:
        if not os.path.exists(os.path.join(TL, 'FREEZE_DONE')):
            raise SystemExit('refused: freeze-time mode; create tuned_locals/FREEZE_DONE only after the coordinator says "freeze done"')
        {'fit': fit_all, 'boot': lambda: boot_all(int(sys.argv[2]) if len(sys.argv) > 2 else 2000)}[sys.argv[1]]()
