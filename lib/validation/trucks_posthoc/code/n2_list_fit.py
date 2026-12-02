import sys
from pathlib import Path
if "fleetpaths" not in sys.modules:
    project = next(parent for parent in Path(__file__).resolve().parents if (parent / "scripts" / "fleetpaths.py").is_file())
    sys.path.insert(0, str(project / "scripts"))
import fleetpaths
import json, os, sys, time, types
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
T6 = str(fleetpaths.get("scania_prepared"))
stub = types.ModuleType('shared'); stub_d = types.ModuleType('shared.data')
stub_d.load = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('not used'))
stub.data = stub_d; sys.modules['shared'] = stub; sys.modules['shared.data'] = stub_d
sys.path.insert(0, os.path.join(BASE, 'vendor', 'list', 'vendor'))
sys.path.insert(0, os.path.join(BASE, 'vendor', 'list'))
import harness as Hn
sys.path.insert(0, HERE)
import common as cm

T0 = time.time()
P = json.load(open(os.path.join(BASE, 'vendor', 'list', 'PROTOCOL.json')))['settings']
H = float(P['measure']['H']); AGE = P['features']['age']; GRID = P['ridge']['grid']; FIX = P['ridge']['fixed_sensitivity']
NS = P['seeds']['n_fold_seeds']; K = P['fleets']['K']

split = pd.read_csv(os.path.join(T6, 'splits', 'split.csv'))
ids = split.loc[split.role == 'eval', ['vehicle_id', 'fleet_random', 'fleet_spec3']]
tte = pd.read_parquet(os.path.join(T6, 'data', 'tte.parquet')).merge(ids, on='vehicle_id')
specs = pd.read_parquet(os.path.join(T6, 'data', 'specs.parquet')).merge(ids[['vehicle_id']], on='vehicle_id')
ro = pd.read_parquet(os.path.join(T6, 'data', 'readouts.parquet'), filters=[('vehicle_id', 'in', ids.vehicle_id.tolist())])
tte = tte.sort_values('vehicle_id').reset_index(drop=True)
specs = specs.set_index('vehicle_id').loc[tte.vehicle_id].reset_index()
vids = tte.vehicle_id.values
Xs = Hn.spec_X(specs)
F, _ = Hn.X.readout_features(ro, vids, float(AGE)); F = F.drop(columns=Hn.DROP_RO)
A70 = np.hstack([Xs.values.astype(float), F.values.astype(float)])
T = tte.length_of_study_time_step.values.astype(float); E = tte.in_study_repair.values.astype(float); n = len(T)
fleet_r = Hn.random_fleets(n, K, P['seeds']['fleet'])
assert F.shape[1] == P['features']['n_readout_features']

z = np.load(os.path.join(T6, 'eval', 'final', 'scores.npz'))
gate = dict(vehicle_id_equal=bool(np.array_equal(z['vehicle_id'], vids)), T_equal=bool(np.array_equal(z['T'], T)),
            E_equal=bool(np.array_equal(z['E'], E)), fleet_equal=bool(np.array_equal(z['fleet_random'], fleet_r)),
            n=n, repairs=int(E.sum()), n_features=int(A70.shape[1]))
mu0 = np.full(n, np.nan); fo = Hn.folds(n, 0); inn = Hn.inner_folds(n, 0, P['seeds']['inner_base'])
for f in range(5):
    tr, te = fo != f, fo == f
    r = Hn.tuned_fit(A70[tr], T[tr], E[tr], inn[tr], A70[te], GRID, FIX, fleet=fleet_r[tr]); mu0[te] = r['tuned'][0]
gate['fed70_seed0_refit_max_abs_mu_vs_stored'] = float(np.abs(mu0 - z['mu__fed70__seed0'].astype(float)).max())
gate['fed70_seed0_refit_same_order'] = bool(np.array_equal(np.argsort(mu0, kind='stable'), np.argsort(z['mu__fed70__seed0'], kind='stable')))
print('feature gate', gate, f'{time.time() - T0:.0f}s', flush=True)
assert all(gate[k] for k in ('vehicle_id_equal', 'T_equal', 'E_equal', 'fleet_equal'))
assert gate['fed70_seed0_refit_max_abs_mu_vs_stored'] < 1e-4


def tuned_logistic(Atr, y, w, inner, Ate, fleet):
    nll = np.zeros(len(GRID))
    for k in range(3):
        a, v = inner != k, inner == k
        Aa, Av = Hn.prep_fed(Atr[a], Atr[v], fleet[a]); th = None
        for g in range(len(GRID) - 1, -1, -1):
            th = cm.fit_logistic(Aa, y[a], w[a], GRID[g], 'x1', fleet=fleet[a], theta0=th)
            nll[g] += sum(cm.wlogloss(th, Av[fleet[v] == j], y[v][fleet[v] == j], w[v][fleet[v] == j]) for j in np.unique(fleet[v]))
    lam = float(GRID[int(np.argmin(nll))])
    A, B = Hn.prep_fed(Atr, Ate, fleet)
    th = cm.fit_logistic(A, y, w, lam, 'x1', fleet=fleet); thf = cm.fit_logistic(A, y, w, FIX, 'x1', fleet=fleet)
    return th[0] + B @ th[1:], thf[0] + B @ thf[1:], lam, (A, B, th)


out = {f'{a}__seed{s}': np.full(n, np.nan) for a in ('ipcw', 'ipcw_fx', 'naive', 'naive_fx') for s in range(NS)}
lams = {'ipcw': [], 'naive': []}; wst = []; chk = []
for s in range(NS):
    fo = Hn.folds(n, P['seeds']['fold_seed_start'] + s); inn = Hn.inner_folds(n, P['seeds']['fold_seed_start'] + s, P['seeds']['inner_base'])
    t1 = time.time()
    for f in range(5):
        tr, te = np.where(fo != f)[0], np.where(fo == f)[0]
        y, w, st = cm.ipcw_label_weight(T[tr], E[tr], H, fleet_r[tr]); st.update(seed=s, fold=f); wst.append(st)
        lp, lpf, lam, (A, B, th) = tuned_logistic(A70[tr], y, w, inn[tr], A70[te], fleet_r[tr])
        out[f'ipcw__seed{s}'][te] = lp; out[f'ipcw_fx__seed{s}'][te] = lpf; lams['ipcw'].append(lam)
        if s == 0 and f == 0:
            th1 = cm.fit_logistic(A, y, w, lam, 'x1')
            chk.append(dict(fed_minus_pooled_max_abs_lp=float(np.abs((th[0] + B @ th[1:]) - (th1[0] + B @ th1[1:])).max()),
                            G_fed_minus_pooled_max_abs=float(np.abs(cm.km_censor_minus(T[tr], E[tr], fleet_r[tr], np.minimum(T[tr], H))
                                                                     - cm.km_censor_minus_pooled(T[tr], E[tr], np.minimum(T[tr], H))).max())))
        lp, lpf, lam, _ = tuned_logistic(A70[tr], y, np.ones(len(y)), inn[tr], A70[te], fleet_r[tr])
        out[f'naive__seed{s}'][te] = lp; out[f'naive_fx__seed{s}'][te] = lpf; lams['naive'].append(lam)
    print(f'seed {s} done {time.time() - t1:.0f}s; ipcw ridge {lams["ipcw"][-5:]}, naive ridge {lams["naive"][-5:]}', flush=True)

np.savez_compressed(os.path.join(BASE, 'out', 'n2_list_scores.npz'), vehicle_id=vids, **out)
res = dict(post_hoc=True, analysis='N2 trucks list: classifier fits', H=H, grid=GRID, fixed=FIX, feature_gate=gate,
           federation_check=chk, ridge_counts={a: {str(g): v.count(g) for g in GRID if v.count(g)} for a, v in lams.items()},
           ipcw_weights_summary=dict(events_by_H_mean=float(np.mean([x['events_by_H'] for x in wst])),
                                     censored_before_H_mean=float(np.mean([x['censored_before_H'] for x in wst])),
                                     G_at_H_minus_range=[float(min(x['G_at_H_minus'] for x in wst)), float(max(x['G_at_H_minus'] for x in wst))],
                                     floored_total=int(sum(x['floored'] for x in wst)), w_max=float(max(x['w_max'] for x in wst)),
                                     n_train_mean=float(np.mean([x['n'] for x in wst]))),
           runtime_s=round(time.time() - T0, 1))
json.dump(res, open(os.path.join(BASE, 'out', 'n2_list_fit.json'), 'w'), indent=1)
print(json.dumps(res, indent=1)); print('done', res['runtime_s'])
