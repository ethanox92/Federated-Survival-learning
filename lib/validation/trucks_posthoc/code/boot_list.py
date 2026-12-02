import sys
from pathlib import Path
if "fleetpaths" not in sys.modules:
    project = next(parent for parent in Path(__file__).resolve().parents if (parent / "scripts" / "fleetpaths.py").is_file())
    sys.path.insert(0, str(project / "scripts"))
import fleetpaths
import json, os, sys, time, types
import numpy as np, pandas as pd
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
T6 = str(fleetpaths.get("scania_prepared"))
stub = types.ModuleType('shared'); stub_d = types.ModuleType('shared.data')
stub_d.load = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('not used'))
stub.data = stub_d; sys.modules['shared'] = stub; sys.modules['shared.data'] = stub_d
sys.path.insert(0, os.path.join(BASE, 'vendor', 'list', 'vendor')); sys.path.insert(0, os.path.join(BASE, 'vendor', 'list'))
import harness as Hn

T0 = time.time()
P = json.load(open(os.path.join(BASE, 'vendor', 'list', 'PROTOCOL.json')))['settings']
REC = json.load(open(os.path.join(T6, 'eval', 'final', 'results.json')))
H = float(P['measure']['H']); b0 = P['measure']['budget']; NS = P['seeds']['n_fold_seeds']; K = P['fleets']['K']
B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
Q = np.array([0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]); iq25 = int(np.where(Q == 0.25)[0][0])
RG = np.logspace(-3, 0, 61)

z = np.load(os.path.join(T6, 'eval', 'final', 'scores.npz')); c = np.load(os.path.join(BASE, 'out', 'n2_list_scores.npz'))
T, E = z['T'].astype(float), z['E'].astype(float); n = len(T)
assert np.array_equal(c['vehicle_id'], z['vehicle_id'])
order = lambda v: np.argsort(v, kind='stable')
rf64 = np.load(os.path.join(BASE, 'out', 'scores_refit_f64.npz')); assert np.array_equal(rf64['vehicle_id'], z['vehicle_id'])
O_fed = [order(rf64[f'fed70__seed{s}']) for s in range(NS)]
O_loc = [[order(rf64[f'single70__seed{s}'][:, j]) for j in range(K)] for s in range(NS)]
CLF = ['ipcw', 'ipcw_fx', 'naive', 'naive_fx']
O_clf = {a: [order(-c[f'{a}__seed{s}']) for s in range(NS)] for a in CLF}

S = Hn.Surv(T, E); w1 = np.ones(n); Hs = np.array([H])
capv = lambda o, w, b: float(Hn.km_capture(S, Hn.sel_top(o, w, b), w, Hs)[0])
fed_pt = np.mean([capv(o, w1, b0) for o in O_fed]); loc_pt = np.mean([np.mean([capv(o, w1, b0) for o in O_loc[s]]) for s in range(NS)])
gate = dict(fed70=fed_pt, fed70_record=REC['arms']['fed70']['est'], single70_avg=loc_pt, single70_avg_record=REC['arms']['single70/*']['est'])
gate['max_abs_diff_point'] = max(abs(fed_pt - gate['fed70_record']), abs(loc_pt - gate['single70_avg_record']))
print('GATE point', gate, flush=True)
assert gate['max_abs_diff_point'] < 1e-12, 'reproduction gate failed (point)'

uT, inv = np.unique(T, return_inverse=True); tH = int(np.searchsorted(uT, H, side='right'))
row = np.minimum(inv, tH)
Am = sparse.csr_matrix((np.ones(n), (row, np.arange(n))), shape=(tH + 1, n))


def km_cols(Wm):
    cnt = Am @ Wm; d = Am @ (Wm * E[:, None])
    Y = np.cumsum(cnt[::-1], 0)[::-1][:tH]; d = d[:tH]
    return 1 - np.prod(np.where(Y > 0, 1 - d / np.where(Y > 0, Y, 1), 1.0), 0)


def caps(o, w, qs):
    pos = np.empty(n, int); pos[o] = np.arange(n); cwi = np.cumsum(w[o])[pos]; W = w.sum()
    mem = (cwi[:, None] <= qs[None, :] * W + 1e-9).astype(float)
    Wl = w[:, None] * mem; Wr = w[:, None] * (1 - mem)
    a = Wl.sum(0) / W; F1 = km_cols(Wl); F0 = km_cols(Wr); den = a * F1 + (1 - a) * F0
    return np.where(den > 0, a * F1 / np.where(den > 0, den, 1), np.nan)


rng_chk = np.random.default_rng(999); wchk = rng_chk.multinomial(n, np.ones(n) / n).astype(float)
vec_check = max(abs(caps(O_fed[0], w, Q)[i] - capv(O_fed[0], w, Q[i])) for w in (w1, wchk) for i in range(len(Q)))
vec_check = max(vec_check, max(abs(caps(O_loc[3][7], wchk, Q)[i] - capv(O_loc[3][7], wchk, Q[i])) for i in range(len(Q))))
print('vectorised vs vendored max |diff|', vec_check, flush=True)
assert vec_check < 1e-12

capF = np.empty((B + 1, NS, len(Q))); capL = np.empty((B + 1, NS, K, len(Q))); capC = {a: np.empty((B + 1, NS)) for a in CLF}
Fall = np.empty(B + 1); q25 = np.array([b0])
rng = np.random.default_rng(P['bootstrap']['cheap_seed']); t1 = time.time()
for i in range(B + 1):
    w = w1 if i == 0 else rng.multinomial(n, np.ones(n) / n).astype(float)
    Fall[i] = S.km_event(w, H)[0]
    for s in range(NS):
        capF[i, s] = caps(O_fed[s], w, Q)
        for j in range(K): capL[i, s, j] = caps(O_loc[s][j], w, Q)
        for a in CLF: capC[a][i, s] = caps(O_clf[a][s], w, q25)[0]
    if i % 100 == 0: print(f'draw {i}/{B} {time.time() - t1:.0f}s', flush=True)

pct = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
fed = capF.mean(1); loc_j = capL.mean(1); loc = loc_j.mean(1)
s1 = fed[:, iq25] - loc[:, iq25]
gate['S1_cheap_ci_first1000'] = pct(s1[1:1001]); gate['S1_cheap_ci_record'] = REC['contrasts']['S1_fed_minus_single']['cheap_ci']
gate['fed70_cheap_ci_first1000'] = pct(fed[1:1001, iq25]); gate['fed70_cheap_ci_record'] = REC['arms']['fed70']['cheap_ci']
gate['max_abs_diff_cheap_ci'] = float(max(np.abs(np.subtract(gate['S1_cheap_ci_first1000'], gate['S1_cheap_ci_record'])).max(),
                                         np.abs(np.subtract(gate['fed70_cheap_ci_first1000'], gate['fed70_cheap_ci_record'])).max()))
print('GATE cheap interval', {k: gate[k] for k in gate if 'cheap' in k}, flush=True)
assert gate['max_abs_diff_cheap_ci'] < 1e-12, 'reproduction gate failed (cheap interval)'


def rule(lo, hi, tol):
    flags = dict(same=bool(-tol <= lo and hi <= tol), survival_better=bool(lo > 0), classifier_better=bool(hi < 0))
    v = 'Same' if flags['same'] else 'survival better' if flags['survival_better'] else 'classifier better' if flags['classifier_better'] else 'undecided'
    return v, flags


clf = {a: capC[a].mean(1) for a in CLF}
n2 = dict(arms={'fed70': dict(est=float(fed[0, iq25]), ci=pct(fed[1:, iq25])), 'single70_avg': dict(est=float(loc[0, iq25]), ci=pct(loc[1:, iq25]))})
for a in CLF: n2['arms'][a] = dict(est=float(clf[a][0]), ci=pct(clf[a][1:]), seed_min=float(capC[a][0].min()), seed_max=float(capC[a][0].max()))
n2['contrasts'] = {}
for a in CLF:
    dd = fed[:, iq25] - clf[a]; lo, hi = pct(dd[1:]); v, fl = rule(lo, hi, 0.02)
    n2['contrasts'][f'fed70_minus_{a}'] = dict(est=float(dd[0]), ci=[lo, hi], verdict=v, flags=fl, seeds_positive=int((capF[0, :, iq25] - capC[a][0] > 0).sum()))
n2['contrasts']['fed70_fx_note'] = 'survival arm of record is the tuned fed70; ipcw_fx / naive_fx are the classifier at the fixed ridge 0.01 (described)'
dd = clf['ipcw'] - loc[:, iq25]; n2['contrasts']['ipcw_minus_single70_avg'] = dict(est=float(dd[0]), ci=pct(dd[1:]))
n2['primary'] = n2['contrasts']['fed70_minus_ipcw']
n2['rule'] = 'Same if the 95% interval lies within +/-0.02 (capture); survival better if lower end > 0; classifier better if upper end < 0; else undecided'
print('N2 list', json.dumps(n2['primary']), flush=True)

rf = b0 / (Fall * fed[:, iq25]); rl = b0 / (Fall * loc[:, iq25]); rd = rf - rl
n3a = dict(form='b / (F_all(H) x capture), as the record cost view (inspections per repair found)', F_all_H=float(Fall[0]),
           federated=dict(est=float(rf[0]), ci=pct(rf[1:])), avg_random_fleet=dict(est=float(rl[0]), ci=pct(rl[1:])),
           difference_fed_minus_avg=dict(est=float(rd[0]), ci=pct(rd[1:])),
           ratio_fed_over_avg=dict(est=float(rf[0] / rl[0]), ci=pct(rf[1:] / rl[1:])),
           record=dict(fed70=REC['described']['cost_view_per_1000_trucks']['fed70']['inspections_per_repair_found'],
                       single70=REC['described']['cost_view_per_1000_trucks']['single70/*']['inspections_per_repair_found']))
print('N3a', json.dumps(n3a), flush=True)

ev_f = Fall[:, None] * fed
ev_j = Fall[:, None, None] * loc_j
NBf = ev_f[:, None, :] - RG[None, :, None] * Q[None, None, :]
NBj = ev_j[:, None, :, :] - RG[None, :, None, None] * Q[None, None, None, :]
mf = NBf.max(2); ml = NBj.max(3).mean(2)
ml_alt = NBj.mean(2).max(2)
df = mf - ml; df_alt = mf - ml_alt
rows = []
for k, r in enumerate(RG):
    lo, hi = pct(df[1:, k]); lo2, hi2 = pct(df_alt[1:, k])
    rows.append(dict(r=r, q_best_fed=float(Q[NBf[0, k].argmax()]), NBmax_fed=float(mf[0, k]), NBmax_fed_lo=pct(mf[1:, k])[0], NBmax_fed_hi=pct(mf[1:, k])[1],
                     q_best_local_mean=float(Q[NBj[0, k].argmax(1)].mean()), NBmax_local=float(ml[0, k]),
                     NBmax_local_lo=pct(ml[1:, k])[0], NBmax_local_hi=pct(ml[1:, k])[1],
                     diff=float(df[0, k]), diff_lo=lo, diff_hi=hi, diff_alt=float(df_alt[0, k]), diff_alt_lo=lo2, diff_alt_hi=hi2))
nb = pd.DataFrame(rows)
pos = nb.r[nb.diff_lo > 0].values


def runs(mask, xs):
    out, cur = [], None
    for m_, x in zip(mask, xs):
        if m_ and cur is None: cur = [x, x]
        elif m_: cur[1] = x
        elif cur is not None: out.append(cur); cur = None
    if cur is not None: out.append(cur)
    return [[float(a), float(b)] for a, b in out]


rf_ = np.logspace(-3, 0, 30001)
mf_f = (ev_f[0][None, :] - rf_[:, None] * Q[None, :]).max(1)
ml_f = (ev_j[0][None, :, :] - rf_[:, None, None] * Q[None, None, :]).max(2).mean(1)
def first_nonpos(v): i = np.where(v <= 0)[0]; return float(rf_[i[0]]) if len(i) else None
n3b = dict(Q=Q.tolist(), r_grid='logspace(-3, 0, 61)', F_all_H=float(Fall[0]),
           r_range_diff_lower_above_0=runs(nb.diff_lo.values > 0, nb.r.values),
           r_range_diff_lower_above_0_alt=runs(nb.diff_alt_lo.values > 0, nb.r.values),
           r_no_list_worth_running=dict(federated=first_nonpos(mf_f), avg_random_fleet=first_nonpos(ml_f),
                                        both=first_nonpos(np.maximum(mf_f, ml_f)),
                                        federated_exact_max_precision=float((ev_f[0] / Q).max()),
                                        grid61_first_both_nonpos=float(nb.r[(nb.NBmax_fed <= 0) & (nb.NBmax_local <= 0)].min()) if ((nb.NBmax_fed <= 0) & (nb.NBmax_local <= 0)).any() else None),
           diff_max=dict(est=float(nb['diff'].max()), at_r=float(nb.r[nb['diff'].idxmax()])),
           intervention_effectiveness=1.0,
           note='captured repairs counted with the KM capture of Eq. 3 (event concentration, not prevented repairs)')
print('N3b', json.dumps({k: v for k, v in n3b.items() if k != 'Q'}), flush=True)

cap_rows = []
for i, q in enumerate(Q):
    d_ = fed[:, i] - loc[:, i]; rf_q = q / (Fall * fed[:, i]); rl_q = q / (Fall * loc[:, i])
    cap_rows.append(dict(capacity=q, capture_fed=fed[0, i], capture_fed_lo=pct(fed[1:, i])[0], capture_fed_hi=pct(fed[1:, i])[1],
                         capture_avg_fleet=loc[0, i], capture_avg_fleet_lo=pct(loc[1:, i])[0], capture_avg_fleet_hi=pct(loc[1:, i])[1],
                         capture_diff=d_[0], capture_diff_lo=pct(d_[1:])[0], capture_diff_hi=pct(d_[1:])[1],
                         insp_per_repair_fed=rf_q[0], insp_per_repair_avg_fleet=rl_q[0], insp_diff=rf_q[0] - rl_q[0],
                         insp_diff_lo=pct(rf_q[1:] - rl_q[1:])[0], insp_diff_hi=pct(rf_q[1:] - rl_q[1:])[1]))
pd.DataFrame(cap_rows).round(6).to_csv(os.path.join(BASE, 'out', 'n3_capacity.csv'), index=False)
nb.round(6).to_csv(os.path.join(BASE, 'out', 'n3_netbenefit.csv'), index=False)
res = dict(post_hoc=True, analysis='trucks list: gate, N2 list, N3', H=H, budget=b0, B=B, vectorised_check=vec_check,
           boot='record cheap paired bootstrap (default_rng(3), multinomial over all 15,701 trucks), 2,000 draws, models fixed, lists and KM recomputed',
           gate=gate, N2_list=n2, N3a=n3a, N3b=n3b, runtime_s=round(time.time() - T0, 1))
json.dump(res, open(os.path.join(BASE, 'out', 'boot_list.json'), 'w'), indent=1, default=float)
print('done', res['runtime_s'])
