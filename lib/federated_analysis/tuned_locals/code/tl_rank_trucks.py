import sys
from pathlib import Path
if "fleetpaths" not in sys.modules:
    project = next(parent for parent in Path(__file__).resolve().parents if (parent / "scripts" / "fleetpaths.py").is_file())
    sys.path.insert(0, str(project / "scripts"))
import fleetpaths
import os, sys, json, time, types, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); TL = os.path.dirname(HERE); OUT = os.path.join(TL, 'out', os.environ.get('TL_OUT_SUB', '')); os.makedirs(OUT, exist_ok=True)
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    assert os.environ.get(_v) == '1', f'{_v} must be 1 (source code/env.sh)'
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import log_ndtr
from sklearn.model_selection import KFold
stub = types.ModuleType('shared'); stub_d = types.ModuleType('shared.data')
stub_d.load = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('not used'))
stub.data = stub_d; sys.modules['shared'] = stub; sys.modules['shared.data'] = stub_d
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(TL, 'vendor', 'rank'))
import tl_lib as TLL
import harness as hz
x2lib = hz.x2lib
ROOT = os.path.dirname(os.path.dirname(TL)); T4 = str(fleetpaths.get("scania_prepared"))
SEALED = os.path.join(T4, 'eval', 'results_eval')
if not os.path.isfile(os.path.join(SEALED, 'oof.parquet')):
    SEALED = str(fleetpaths.get('thesis_records') / '4/single_tuned_261019/vendor/scania/sealed_results')
CS_RUN = [int(x) for x in os.environ.get('TL_CS', '100,150,200').split(',')]
G9 = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
RECORD_MAXITER = 3000; MIN_EV = hz.MIN_EVENTS_ONE; INNER_BASE = 4000
LOG2PI = x2lib.LOG2PI


def load_data():
    split = pd.read_csv(os.path.join(T4, 'splits', 'split.csv'))
    ids = split.loc[split.role == 'eval', ['vehicle_id', 'fleet_random', 'fleet_spec3']]
    tte = pd.read_parquet(os.path.join(T4, 'data', 'tte.parquet')).merge(ids, on='vehicle_id')
    specs = pd.read_parquet(os.path.join(T4, 'data', 'specs.parquet')).merge(ids[['vehicle_id']], on='vehicle_id')
    d = tte.merge(specs, on='vehicle_id').sort_values('vehicle_id').reset_index(drop=True)
    d = d.rename(columns={'length_of_study_time_step': 'T', 'in_study_repair': 'E'}); d['fold'] = -1
    for k, (_, te) in enumerate(KFold(hz.N_FOLDS, shuffle=True, random_state=hz.FOLD_SEED).split(d.vehicle_id.values)):
        d.loc[te, 'fold'] = k
    return d


def inner_ids(n):
    f = np.empty(n, int); f[np.random.default_rng([INNER_BASE, hz.FOLD_SEED]).permutation(n)] = np.arange(n) % 3
    return f


def fit_ln_audited(X, T, E, lam, log, arm, ctx, ladder=True):
    n, p = X.shape; y = np.log(T)

    def f(th):
        b0, b, ls = th[0], th[1:p + 1], th[p + 1]
        s = np.exp(ls); mu = b0 + X @ b; z = (y - mu) / s
        ll_e = -ls - 0.5 * z ** 2 - 0.5 * LOG2PI; ll_c = log_ndtr(-z); ll = np.where(E == 1, ll_e, ll_c)
        h = np.exp(-0.5 * z ** 2 - 0.5 * LOG2PI - ll_c); dz = np.where(E == 1, -z, -h)
        dmu = -dz / s; dls = np.where(E == 1, -1.0, 0.0) + dz * (-z)
        L = -ll.mean() + lam * (b @ b); g_mu = -dmu / n; g_ls = -dls.mean()
        g = np.concatenate([[g_mu.sum()], X.T @ g_mu + 2 * lam * b, [g_ls]])
        return L, g
    cold = np.zeros(p + 2); cold[0] = y.mean() + 1.0; cold[-1] = np.log(max(y.std(), 0.3))

    def solver(start, mi):
        r = minimize(f, start, jac=True, method='L-BFGS-B', options={'maxiter': mi})
        return r.x, r.nit, r.success, r.message, r.fun, float(np.max(np.abs(r.jac)))
    return TLL.ladder_fit(solver, RECORD_MAXITER, None, cold, log, arm, ctx, ladder)


def s1_fit(d, tr, te, Tc, Ec, lam, log, arm, ctx, ladder=True):
    Xtr, cats = x2lib.onehot(d.iloc[tr]); Xte, _ = x2lib.onehot(d.iloc[te], cats)
    th = fit_ln_audited(Xtr, Tc[tr], Ec[tr], lam, log, arm, ctx, ladder)
    return -(th[0] + Xte @ th[1:-1]), th


def conc_counts(T, E, risk):
    ev, comp, conc = hz.conc_parts(T, E, risk)
    return float(conc[:, :].sum()), float(comp.sum())


def inner_val_stats(d, idx, Tc, Ec, inner):
    ev, pr = [], []
    for k in range(3):
        v = idx[inner[idx] == k]; ev.append(int(Ec[v].sum()))
        T, E = Tc[v], Ec[v]; pr.append(int(((T[None, :] > T[E == 1][:, None])).sum()))
    return ev, pr


def tune_lam(d, idx, Tc, Ec, inner, log, arm, ctx, ladder=True, criterion=None, adm=None):
    criterion = criterion or TLL.RANK_CRITERION; conc_mode = (criterion == 'concordance_trucks_likelihood_drives'); G = len(G9); cur = np.zeros(G); prep = {}
    for k in range(3):
        a = idx[inner[idx] != k]; v = idx[inner[idx] == k]; Xa, cats = x2lib.onehot(d.iloc[a]); Xv, _ = x2lib.onehot(d.iloc[v], cats); prep[k] = (a, v, Xa, Xv)
    Xf, catsf = x2lib.onehot(d.iloc[idx])

    def inner_fit(k, g, prev):
        a, v, Xa, Xv = prep[k]; return fit_ln_audited(Xa, Tc[a], Ec[a], G9[g], log, arm, f'{ctx}|inner{k}|g{g}', ladder)

    def inner_score(k, g, th):
        a, v, Xa, Xv = prep[k]; mu = th[0] + Xv @ th[1:-1]
        if conc_mode:
            c_, n_ = conc_counts(Tc[v], Ec[v], -mu)
            if n_ <= 0: raise RuntimeError(f'zero comparable pairs in inner fold {k} ({arm} {ctx})')
            cur[g] += c_ / n_ / 3.0
        else:
            s_ = np.exp(th[-1]); z = (np.log(Tc[v]) - mu) / s_
            ll = np.where(Ec[v] == 1, -th[-1] - 0.5 * z ** 2 - 0.5 * LOG2PI, log_ndtr(-z)); cur[g] += -ll.sum()
    bad, finals = TLL.tune_grid(G, 3, inner_fit, inner_score, lambda g: fit_ln_audited(Xf, Tc[idx], Ec[idx], G9[g], log, arm, f'{ctx}|final|g{g}', ladder))
    curm = np.where(np.array(bad), np.nan, cur)
    try:
        gs = TLL.select_admissible(curm, [not x for x in bad], 'max' if conc_mode else 'min')
    except TLL.UnavailableCell:
        if adm is not None: adm.add(arm, ctx, G, bad, True)
        raise
    if adm is not None: adm.add(arm, ctx, G, bad, False)
    return float(G9[gs]), curm, finals[gs], catsf


def build_units(d, fold, k):
    tr = np.where(fold != k)[0]; fl = d.fleet_random.values; f3 = d.fleet_spec3.values; cats3 = sorted(pd.unique(d.fleet_spec3))
    U = {'S1': tr}
    for j in sorted(np.unique(fl)): U[f'S1_one|{j}'] = tr[fl[tr] == j]
    for g in cats3: U[f'S1_spec3|{g}'] = tr[f3[tr] == g]
    rng = np.random.default_rng(hz.MAKER_SEED + k); U['S1_maker'] = np.sort(rng.choice(tr, hz.MAKER_N, replace=False))
    return U


def fold_fits(d, c, k, mode, log, elig, ladder=True, arms=None, adm=None):
    n = len(d); Tc, Ec = x2lib.censor(d, c); fold = d.fold.values; te = np.where(fold == k)[0]; inner = inner_ids(n)
    U = build_units(d, fold, k); risks, lams = {}, {}
    for j, (arm, idx) in enumerate(U.items()):
        if arms is not None and arm not in arms: continue
        ne = int(Ec[idx].sum())
        if mode == 'record':
            ok, why = (ne >= MIN_EV), f'<{MIN_EV} events at c'
            elig.set(f'{c}|{arm}', k, 0, ok, ne, '' if ok else why)
            if not ok: risks[arm] = None; continue
            r, _ = s1_fit(d, idx, te, Tc, Ec, hz.S1_LAM, log, arm, f'c{c}k{k}', ladder); risks[arm] = r; lams[arm] = hz.S1_LAM
        else:
            ev, pr = inner_val_stats(d, idx, Tc, Ec, inner)
            need_pairs = TLL.RANK_CRITERION == 'concordance_trucks_likelihood_drives'
            ok, why = TLL.rank_eligibility(ne, ev, pr if need_pairs else [1, 1, 1], MIN_EV)
            elig.set(f'{c}|{arm}', k, 0, ok, ne, why)
            if not ok and arm != 'S1': risks[arm] = None; continue
            if not ok: raise TLL.NumericalFailure(f'federated/pooled arm ineligible at c={c} fold {k}: {why}')
            try:
                lam, cur, th, catsf = tune_lam(d, idx, Tc, Ec, inner, log, arm, f'c{c}k{k}', ladder, adm=adm)
            except TLL.UnavailableCell:
                if arm == 'S1': raise
                elig.set(f'{c}|{arm}', k, 0, False, ne, 'unavailable: no admissible grid point'); risks[arm] = None; continue
            Xte, _ = x2lib.onehot(d.iloc[te], catsf); risks[arm] = -(th[0] + Xte @ th[1:-1]); lams[arm] = lam
    return risks, lams, te


def fold_C(d, te, risk, W):
    T, E = d['T'].values[te].astype(float), d['E'].values[te].astype(int)
    ev, comp, conc = hz.conc_parts(T, E, risk); return hz.weighted_c(ev, comp, conc, W)


def gate(design=False):
    t0 = time.time(); d = load_data(); n = len(d); log = TLL.FitLog(); oof = pd.read_parquet(os.path.join(SEALED, 'oof.parquet'))
    sc = pd.read_csv(os.path.join(SEALED, 'contrasts.csv')).set_index('id'); elig = TLL.EligibilityTable()
    maxd = 0.0; nfall = {}; Cm = {}; n_per = [int((d.fold.values == k).sum()) for k in range(hz.N_FOLDS)]; W1 = [np.ones((m, 1)) for m in n_per]
    sealed_missing = 0
    for c in hz.CS:
        per = {}
        for k in range(hz.N_FOLDS):
            risks, _, te = fold_fits(d, c, k, 'record', log, elig, ladder=False)
            so = oof[(oof.c == c) & (oof.fold == k)]; vids = d.vehicle_id.values[te]
            for arm, r in risks.items():
                s = so[so.arm == arm]
                if r is None:
                    nfall[(c, arm)] = nfall.get((c, arm), 0) + 1
                    if len(s) != 0: raise SystemExit(f'GATE G-Tr FAILED: fallback mismatch {c} {k} {arm}')
                    per.setdefault(arm, []).append(0.5); continue
                if len(s) == 0: sealed_missing += 1; continue
                dd = float(np.max(np.abs(s.set_index('vehicle_id').loc[vids].risk.values - r))); maxd = max(maxd, dd)
                per.setdefault(arm, []).append(float(fold_C(d, te, r, W1[k])[0]))
        Cm[c] = {a: float(np.mean(v)) for a, v in per.items() if len(v) == hz.N_FOLDS}
        print(f'c={c} {time.time() - t0:.0f}s max|drisk| {maxd:.2e}', flush=True)
    one = {c: float(np.mean([Cm[c][f'S1_one|{j}'] for j in range(5)])) for c in hz.CS if all(f'S1_one|{j}' in Cm[c] for j in range(5))}
    ref = {'H1_c150': (150, 'A_est', 'B_est'), 'H1_c200': (200, 'A_est', 'B_est'), 'D_one_c100': (100, 'A_est', 'B_est')}
    hd = {}
    for cid, (c, a, b) in ref.items():
        if c in one: hd[cid] = dict(mine=[Cm[c]['S1'], one[c]], sealed=[float(sc.loc[cid, a]), float(sc.loc[cid, b])],
                                  maxdiff=max(abs(Cm[c]['S1'] - float(sc.loc[cid, a])), abs(one[c] - float(sc.loc[cid, b]))))
    paper = {'random': {100: 4, 150: 0, 200: 0}, 'spec3': {100: 9, 150: 1}, 'maker': {100: 5, 150: 5, 200: 1}}
    cnt = {'random': {c: sum(v for (cc, a), v in nfall.items() if cc == c and a.startswith('S1_one')) for c in hz.CS},
           'spec3': {c: sum(v for (cc, a), v in nfall.items() if cc == c and a.startswith('S1_spec3')) for c in hz.CS},
           'maker': {c: nfall.get((c, 'S1_maker'), 0) for c in hz.CS}}
    cnt_ok = all(cnt[g].get(c, 0) == v for g, dct in paper.items() for c, v in dct.items())
    res = dict(gate='G-Tr', max_abs_risk_diff_vs_sealed_oof=maxd, sealed_rows_missing_for_nonfallback_fit=sealed_missing, H1_D_one=hd, fallback_counts=cnt,
               fallback_counts_equal_paper=cnt_ok, rung1_fits=log.n_fits(), rung1_failures_D017a=log.n_rung1_flagged(), rung1_success_false=log.n_rung1_not_success(), rung1_accepted_abnormal=log.n_rung1_accepted_abnormal(), sec=time.time() - t0)
    ok = maxd < 1e-9 and all(v['maxdiff'] < 1e-9 for v in hd.values()) and cnt_ok and sealed_missing == 0
    res['PASS'] = bool(ok)
    json.dump(res, open(os.path.join(OUT, 'gate_Tr.json'), 'w'), indent=1); elig.write(os.path.join(OUT, 'eligibility_gate_Tr.csv')); log.write(os.path.join(OUT, 'fit_attempts_gate_Tr.csv'))
    print(json.dumps(res, indent=1)); sys.exit(0 if ok else 1)


def fit_all():
    d = load_data(); log = TLL.FitLog(); elig = TLL.EligibilityTable(); lamt = {}; store = {}; adm = TLL.AdmLog()
    for c in CS_RUN:
        for k in range(hz.N_FOLDS):
            risks, lams, te = fold_fits(d, c, k, 'tuned', log, elig, adm=adm)
            for arm, r in risks.items():
                if r is not None: store[f'c{c}|k{k}|{arm}'] = r
            lamt.update({f'{c}|{k}|{a}': v for a, v in lams.items()})
            rr, _, _ = fold_fits(d, c, k, 'record', log, TLL.EligibilityTable(), arms=['S1'])
            store[f'c{c}|k{k}|S1_fixed1e-3'] = rr['S1']
    np.savez(os.path.join(OUT, 'rank_trucks_preds.npz'), **store); json.dump(lamt, open(os.path.join(OUT, 'rank_trucks_penalties.json'), 'w'), indent=1)
    json.dump(adm.summary(), open(os.path.join(OUT, 'admissibility_rank_trucks.json'), 'w'), indent=1); elig.write(os.path.join(OUT, 'eligibility_rank_trucks.csv')); log.write(os.path.join(OUT, 'fit_attempts_rank_trucks.csv'))


def boot_all(B=2000):
    sys.path.insert(0, os.path.join(TL, 'vendor', 'design')); import cboot as cb
    d = load_data(); n = len(d); fold = d.fold.values; st = np.load(os.path.join(OUT, 'rank_trucks_preds.npz')); n_per = [int((fold == k).sum()) for k in range(hz.N_FOLDS)]
    elig_rows = pd.read_csv(os.path.join(OUT, 'eligibility_rank_trucks.csv')); Tf, Ef = d['T'].values.astype(float), d['E'].values.astype(int)
    Wu = [np.hstack([np.ones((m, 1), np.float32), w]) for m, w in zip(n_per, hz.boot_counts(n_per, B))]
    SPECS = x2lib.SPECS; cell = d[SPECS].astype(str).agg('|'.join, axis=1).values; ALL = sorted(pd.unique(cell)); g = pd.Categorical(cell, categories=ALL).codes
    BL = cb.Blocks(g, fold); r1 = np.random.default_rng([20261024, 1]); r2 = np.random.default_rng([20261024, 3]); W1 = np.zeros((n, B + 1), np.float32); W2 = np.zeros((n, B + 1), np.float32); W1[:, 0] = W2[:, 0] = 1
    for b in range(B):
        idx = r1.integers(0, len(ALL), len(ALL)); W1[:, b + 1] = BL.one_stage(idx); W2[:, b + 1] = BL.two_stage(r2, idx)
    sets = {'unit': lambda k, te: Wu[k], 'design_one_stage': lambda k, te: W1[te], 'design_two_stage': lambda k, te: W2[te]}
    arms_all = sorted({k.split('|', 2)[2] for k in st.files}); out = {}
    for c in CS_RUN:
        el = elig_rows[elig_rows.arm.str.startswith(f'{c}|')]; res_c = {}
        for sname, Wf in sets.items():
            Cm = {}
            for arm in arms_all:
                M = np.full((hz.N_FOLDS, B + 1), np.nan)
                for k in range(hz.N_FOLDS):
                    key = f'c{c}|k{k}|{arm}'
                    if key in st.files:
                        te = np.where(fold == k)[0]; ev, comp, conc = hz.conc_parts(Tf[te], Ef[te], st[key]); M[k] = hz.weighted_c(ev, comp, conc, Wf(k, te))
                Cm[arm] = M
            def E_(prefix, arm_names):
                return np.array([[bool(el[(el.arm == f'{c}|{a}') & (el.fold == k)].eligible.iloc[0]) for a in arm_names] for k in range(hz.N_FOLDS)])
            groups = {'avg_random_fleet': [f'S1_one|{j}' for j in range(5)], 'avg_config_fleet': sorted({a for a in arms_all if a.startswith('S1_spec3|')}), 'maker': ['S1_maker']}
            fed = Cm['S1']
            for gname, names in groups.items():
                if not names or any(nm not in Cm for nm in names): continue
                eg = E_('', names); loc = np.stack([Cm[nm] for nm in names], 1)
                v = TLL.matched_cell_boot(fed, np.where(eg[:, :, None], loc, np.nan), eg)
                res_c.setdefault(gname, {})[sname] = dict(est=float(v[0]), pct95=[float(np.nanpercentile(v[1:], 2.5)), float(np.nanpercentile(v[1:], 97.5))],
                                                         eligible_cells=int(eg.sum()), total_cells=int(eg.size), all_operator_available=TLL.all_operator_available(eg))
                if gname == 'avg_random_fleet':
                    pm = [np.nanmean(Cm[nm][eg[:, i], 0]) if eg[:, i].any() else -np.inf for i, nm in enumerate(names)]; i = int(np.argmax(pm))
                    e1 = np.zeros_like(eg); e1[:, i] = eg[:, i]
                    vb = TLL.matched_cell_boot(fed, np.where(e1[:, :, None], loc, np.nan), e1)
                    res_c.setdefault('best_random_fleet', {})[sname] = dict(fleet=names[i], est=float(vb[0]), pct95=[float(np.nanpercentile(vb[1:], 2.5)), float(np.nanpercentile(vb[1:], 97.5))], eligible_cells=int(e1.sum()))
                    Cf = np.full((hz.N_FOLDS, B + 1), np.nan)
                    for k in range(hz.N_FOLDS):
                        key = f'c{c}|k{k}|S1_fixed1e-3'; te = np.where(fold == k)[0]
                        ev, comp, conc = hz.conc_parts(Tf[te], Ef[te], st[key]); Cf[k] = hz.weighted_c(ev, comp, conc, Wf(k, te))
                    vf = TLL.matched_cell_boot(Cf, np.where(eg[:, :, None], loc, np.nan), eg)
                    res_c.setdefault('avg_random_fleet_fed_at_record_penalty_described', {})[sname] = dict(est=float(vf[0]), pct95=[float(np.nanpercentile(vf[1:], 2.5)), float(np.nanpercentile(vf[1:], 97.5))])
        out[str(c)] = res_c
    out['label'] = 'fixed-model paired bootstrap; conditional on fitted models and eligible cells; no repeated-procedure claim'
    json.dump(out, open(os.path.join(OUT, 'rank_trucks_boot.json'), 'w'), indent=1); print(json.dumps(out, indent=1)[:3000])


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'gate': gate('--design' in sys.argv)
    else:
        if not os.path.exists(os.path.join(TL, 'FREEZE_DONE')):
            raise SystemExit('refused: freeze-time mode; create tuned_locals/FREEZE_DONE only after the coordinator says "freeze done"')
        {'fit': fit_all, 'boot': lambda: boot_all(int(sys.argv[2]) if len(sys.argv) > 2 else 2000)}[mode]()
