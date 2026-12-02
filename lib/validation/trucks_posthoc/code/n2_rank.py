import sys
from pathlib import Path
if "fleetpaths" not in sys.modules:
    project = next(parent for parent in Path(__file__).resolve().parents if (parent / "scripts" / "fleetpaths.py").is_file())
    sys.path.insert(0, str(project / "scripts"))
import fleetpaths
import json, os, sys, time, types
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
T4 = str(fleetpaths.get("scania_prepared"))
stub = types.ModuleType('shared'); stub_d = types.ModuleType('shared.data')
stub_d.load = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('not used'))
stub.data = stub_d; sys.modules['shared'] = stub; sys.modules['shared.data'] = stub_d
sys.path.insert(0, os.path.join(BASE, 'vendor', 'rank'))
import harness as hz
x2lib = hz.x2lib
sys.path.insert(0, HERE)
import common as cm

T0 = time.time(); C_ = 150; LAM = hz.S1_LAM; B = 2000
split = pd.read_csv(os.path.join(T4, 'splits', 'split.csv'))
ids = split.loc[split.role == 'eval', ['vehicle_id', 'fleet_random', 'fleet_spec3']]
tte = pd.read_parquet(os.path.join(T4, 'data', 'tte.parquet')).merge(ids, on='vehicle_id')
specs = pd.read_parquet(os.path.join(T4, 'data', 'specs.parquet')).merge(ids[['vehicle_id']], on='vehicle_id')
d = tte.merge(specs, on='vehicle_id').sort_values('vehicle_id').reset_index(drop=True)
d = d.rename(columns={'length_of_study_time_step': 'T', 'in_study_repair': 'E'})
d['fold'] = -1
for k, (_, te) in enumerate(KFold(hz.N_FOLDS, shuffle=True, random_state=hz.FOLD_SEED).split(d.vehicle_id.values)):
    d.loc[te, 'fold'] = k
n = len(d); fold = d.fold.values; fl = d.fleet_random.values
Tc, Ec = x2lib.censor(d, C_)
Tfull, Efull = d['T'].values.astype(float), d['E'].values.astype(int)
print('trucks', n, 'repairs', int(Efull.sum()), 'repairs by 150', int(Ec.sum()), flush=True)

SENS_LAM = [1e-4, 1e-2]
fits, wstats, checks = [], [], []
for k in range(hz.N_FOLDS):
    tr = np.where(fold != k)[0]; te = np.where(fold == k)[0]
    r = hz._s1_fit(d, tr, te, Tc, Ec)
    risks = {'S1': r['risk']}
    for g in sorted(np.unique(fl)):
        rk, _ = hz._holder(d, tr[fl[tr] == g], te, Tc, Ec); risks[f'S1_one|{g}'] = rk
    risks['S0_naive'] = LogisticRegression(C=hz.S0_C, max_iter=2000).fit(r['Xtr'], Ec[tr]).predict_proba(r['Xte'])[:, 1]
    y, w, st = cm.ipcw_label_weight(Tc[tr].astype(float), Ec[tr].astype(int), float(C_), fl[tr])
    Gp = cm.km_censor_minus_pooled(Tc[tr].astype(float), Ec[tr].astype(int), np.minimum(Tc[tr], C_))
    Gf = cm.km_censor_minus(Tc[tr].astype(float), Ec[tr].astype(int), fl[tr], np.minimum(Tc[tr], C_))
    th = cm.fit_logistic(r['Xtr'], y, w, LAM, 'x2', fleet=fl[tr])
    thp = cm.fit_logistic(r['Xtr'], y, w, LAM, 'x2')
    risks['IPCW_fed'] = th[0] + r['Xte'] @ th[1:]
    for lam in SENS_LAM:
        ts = cm.fit_logistic(r['Xtr'], y, w, lam, 'x2', fleet=fl[tr]); risks[f'IPCW_fed_lam{lam:g}'] = ts[0] + r['Xte'] @ ts[1:]
    tcc = cm.fit_logistic(r['Xtr'], y, (w > 0).astype(float), LAM, 'x2', fleet=fl[tr]); risks['CC_fed'] = tcc[0] + r['Xte'] @ tcc[1:]
    st.update(fold=k); wstats.append(st)
    checks.append(dict(fold=k, G_fed_minus_pooled_max_abs=float(np.abs(Gf - Gp).max()),
                       fit_fed_minus_pooled_max_abs_lp=float(np.abs((th[0] + r['Xte'] @ th[1:]) - (thp[0] + r['Xte'] @ thp[1:])).max())))
    fits.append(dict(te=te, risks=risks))
    print(f'fold {k}:', st, checks[-1], flush=True)

n_per = [len(f['te']) for f in fits]
W = hz.boot_counts(n_per, B)
W = [np.hstack([np.ones((m, 1), np.float32), w_]) for m, w_ in zip(n_per, W)]
per = {}
for k, f in enumerate(fits):
    te = f['te']
    for arm, risk in f['risks'].items():
        if risk is None:
            vals = np.full(B + 1, hz.FALLBACK_C)
        else:
            ev, comp, conc = hz.conc_parts(Tfull[te], Efull[te], risk)
            vals = hz.weighted_c(ev, comp, conc, W[k])
        per.setdefault(arm, np.zeros((len(fits), B + 1)))[k] = vals
arms = {a: v.mean(0) for a, v in per.items()}
one = np.mean([arms[a] for a in arms if a.startswith('S1_one|')], 0)
pct = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

rec = pd.read_csv(os.path.join(T4, 'eval', 'results_eval', 'contrasts.csv')).drop_duplicates('id').set_index('id').loc['H1_c150']
dl = arms['S1'] - one
repro = dict(S1=float(arms['S1'][0]), S1_record=float(rec.A_est), S1_one=float(one[0]), S1_one_record=float(rec.B_est),
             H1=float(dl[0]), H1_ci=pct(dl[1:]), H1_ci_record=[float(rec.lo), float(rec.hi)])
repro['max_abs_diff'] = float(max(abs(repro['S1'] - repro['S1_record']), abs(repro['S1_one'] - repro['S1_one_record']),
                                  abs(repro['H1_ci'][0] - rec.lo), abs(repro['H1_ci'][1] - rec.hi)))
print('GATE', repro, flush=True)
assert repro['max_abs_diff'] < 1e-12, 'reproduction gate failed'


def rule(lo, hi, tol):
    if -tol <= lo and hi <= tol: return 'Same'
    if lo > 0: return 'survival better'
    if hi < 0: return 'classifier better'
    return 'undecided'


def contrast(a, b, tol=0.01):
    v = arms[a] - arms[b]; lo, hi = pct(v[1:])
    return dict(definition=f'{a} minus {b}', est=float(v[0]), ci=[lo, hi], boot_sd=float(np.std(v[1:], ddof=1)),
                verdict=rule(lo, hi, tol))


res = dict(post_hoc=True, analysis='N2 trucks ranking', t_dec=C_, B=B,
           boot='hz.boot_counts seed 20261005, 2,000 paired draws stratified by test fold, fixed predictions (same draws as the record)',
           gate=repro, arms_C={a: dict(C=float(v[0]), ci=pct(v[1:])) for a, v in arms.items() if not a.startswith('S1_one|')},
           avg_random_fleet_C=dict(C=float(one[0]), ci=pct(one[1:])),
           primary=contrast('S1', 'IPCW_fed'),
           described={'S1_minus_S0_naive': contrast('S1', 'S0_naive'), 'S1_minus_CC_fed': contrast('S1', 'CC_fed'),
                      **{f'S1_minus_IPCW_fed_lam{l:g}': contrast('S1', f'IPCW_fed_lam{l:g}') for l in SENS_LAM},
                      'IPCW_fed_minus_avg_random_fleet': dict(est=float(arms['IPCW_fed'][0] - one[0]), ci=pct(arms['IPCW_fed'][1:] - one[1:]))},
           rule='Same if the 95% interval lies within +/-0.01; survival better if lower end > 0; classifier better if upper end < 0; else undecided',
           ipcw_weights=wstats, federation_checks=checks, runtime_s=round(time.time() - T0, 1))
json.dump(res, open(os.path.join(BASE, 'out', 'n2_rank.json'), 'w'), indent=1)
print(json.dumps({k: res[k] for k in ('arms_C', 'avg_random_fleet_C', 'primary', 'described')}, indent=1))
print('done', res['runtime_s'])
