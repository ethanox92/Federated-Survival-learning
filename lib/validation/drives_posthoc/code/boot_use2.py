import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from pcommon import *

T0 = time.time()
D = load_drives()
C = use2.at_risk(D, P['use2']['landmark']); del D
S = dict(D=C, T=(C.exit_day.values - P['use2']['landmark']).astype(float), e=C.event.values.astype(float),
         H=float(use2.END - P['use2']['landmark']), fold=C.fold.values)
T, E, H = S['T'], S['e'], S['H']; N = len(T)
R = load_npz(F_U2); Fz = load_npz(os.path.join(OUT, 'fits.npz'))
FC = FastCap(T, E, S['fold'], H, S['D'])
Q = [0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
RGRID = np.logspace(-3, 0, 61)
LOC = ONE
SURV = ['fed|tuned'] + LOC
CLF = {'ipcw_clf': Fz['use2_ipcw_clf'], 'ipcw_clf_age': Fz['use2_ipcw_clf_age']}
ORD = {k: FC.orders(R[k]) for k in SURV}
ORD.update({k: FC.orders(v) for k, v in CLF.items()})
early = (E == 0) & (T < H)
cause = np.where(E == 1, 1, np.where(early, 2, 0))
uT, inv = np.unique(T, return_inverse=True); iH = np.searchsorted(uT, H, side='right') - 1
strata = S['D'].dc0.values + '|' + S['D'].model0.values
sid_cm = np.unique(strata, return_inverse=True)[1]; n_cm = int(sid_cm.max() + 1)
rem_score = Fz['use2_removal']


def F_aj(w):
    d1 = np.bincount(inv, w * (cause == 1), len(uT)); d2 = np.bincount(inv, w * (cause == 2), len(uT))
    c = np.bincount(inv, w, len(uT)); Y = np.cumsum(c[::-1])[::-1]; Ys = np.where(Y > 0, Y, 1)
    s = np.cumprod(np.where(Y > 0, 1 - (d1 + d2) / Ys, 1.0)); s_before = np.concatenate([[1.0], s[:-1]])
    return float(np.cumsum(s_before * np.where(Y > 0, d1 / Ys, 0.0))[iH])


def F_rf(w):
    return float(FC.F(w, (cause > 0).astype(float)))


def cap_with(Fn, sel, w):
    b = (w * sel).sum() / w.sum(); F1 = Fn(w * sel); F0 = Fn(w * ~sel); den = b * F1 + (1 - b) * F0
    return float(b * F1 / den) if den > 0 else np.nan


def one_draw(w):
    o = {}
    Fall = float(FC.F(w)); o['F_all'] = Fall
    sels = {}
    for k in SURV:
        sm = FC.sel_multi(ORD[k], w, Q); sels[k] = sm[BUD]
        caps = []; bs = []
        for q in Q:
            c, F1, b = FC.cap(sm[q], w); caps.append(c); bs.append(b)
            if q == BUD:
                o[f'F1|{k}'] = F1
        o[f'cap|{k}'] = np.array(caps); o[f'b|{k}'] = np.array(bs)
    for k in CLF:
        sel = FC.sel(ORD[k], w, BUD); o[f'cap2|{k}'] = FC.cap(sel, w)[0]
    for k in SURV:
        sel = sels[k]
        o[f'ipcw_cm|{k}'] = ipcw_cap_fast(T, E, sel, w, H, sid_cm, n_cm, inv, len(uT))
        stl = sid_cm * 2 + sel.astype(int)
        o[f'ipcw_cml|{k}'] = ipcw_cap_fast(T, E, sel, w, H, stl, 2 * n_cm, inv, len(uT))
        o[f'aj|{k}'] = cap_with(F_aj, sel, w)
        o[f'rf|{k}'] = cap_with(F_rf, sel, w)
    sf = sels['fed|tuned']
    o['rem_on'] = float((w * early * sf).sum() / (w * sf).sum()); o['rem_off'] = float((w * early * ~sf).sum() / (w * ~sf).sum())
    o['auc_removal'] = wauc(rem_score, early.astype(float), w)
    return o


def summarise(o):
    s = {}
    i2 = Q.index(BUD)
    capf = o['cap|fed|tuned']; capl = np.mean([o[f'cap|{k}'] for k in LOC], axis=0)
    s['cap2_fed'] = capf[i2]; s['cap2_avg'] = capl[i2]; s['cap2_diff'] = capf[i2] - capl[i2]
    for kind in ('ipcw_cm', 'ipcw_cml', 'aj', 'rf'):
        f = o[f'{kind}|fed|tuned']; l = np.mean([o[f'{kind}|{k}'] for k in LOC])
        s[f'{kind}_fed'] = f; s[f'{kind}_avg'] = l; s[f'{kind}_diff'] = f - l
    for k in CLF:
        s[f'{k}_cap2'] = o[f'cap2|{k}']; s[f'fed_minus_{k}'] = capf[i2] - o[f'cap2|{k}']
    bf = o['b|fed|tuned'][i2]; bl = np.mean([o[f'b|{k}'][i2] for k in LOC])
    s['ratio_fed'] = bf / (capf[i2] * o['F_all']); s['ratio_avg'] = bl / (capl[i2] * o['F_all'])
    s['ratio_diff'] = s['ratio_fed'] - s['ratio_avg']
    s['ratio_avg_of_centre_ratios'] = float(np.mean([o[f'b|{k}'][i2] / (o[f'cap|{k}'][i2] * o['F_all']) for k in LOC]))
    s['ratio_fed_1overF1'] = 1 / o['F1|fed|tuned']
    s['ratio_avg_1overF1'] = float(np.mean([1 / o[f'F1|{k}'] for k in LOC]))
    s['per1000_failures'] = 1000 * o['F_all']; s['per1000_caught_fed'] = 1000 * capf[i2] * o['F_all']
    s['per1000_caught_avg'] = 1000 * capl[i2] * o['F_all']
    def nbmax(k):
        nb = o[f'cap|{k}'][None, :] * o['F_all'] - RGRID[:, None] * o[f'b|{k}'][None, :]
        return nb.max(1), np.array(Q)[nb.argmax(1)]
    mf, qf = nbmax('fed|tuned'); ml = [nbmax(k) for k in LOC]
    s['nb_fed'] = mf; s['nb_avg'] = np.mean([m for m, _ in ml], axis=0); s['nb_diff'] = mf - s['nb_avg']
    s['q_fed'] = qf; s['q_loc'] = np.array([q for _, q in ml])
    s['nb_loc'] = np.array([m for m, _ in ml])
    s['cap_curve_fed'] = capf; s['cap_curve_avg'] = capl
    for k in ('rem_on', 'rem_off', 'auc_removal'):
        s[k] = o[k]
    s['rem_ratio'] = o['rem_on'] / o['rem_off']
    return s


w1 = np.ones(N)
pt_raw = one_draw(w1); pt = summarise(pt_raw)
chk = dict(cap2_fed=pt['cap2_fed'], cap2_avg=pt['cap2_avg'], ipcw_cm_diff=pt['ipcw_cm_diff'], ipcw_cml_diff=pt['ipcw_cml_diff'],
           aj=(pt['aj_fed'], pt['aj_avg']), rf=(pt['rf_fed'], pt['rf_avg']), ratio=(pt['ratio_fed'], pt['ratio_avg']),
           per1000=(pt['per1000_failures'], pt['per1000_caught_fed'], pt['per1000_caught_avg']),
           rem=(pt['rem_on'], pt['rem_off']), cap_1pct_5pct_10pct_fed=[float(pt['cap_curve_fed'][Q.index(q)]) for q in (0.01, 0.05, 0.10)],
           cap_1pct_5pct_10pct_avg=[float(pt['cap_curve_avg'][Q.index(q)]) for q in (0.01, 0.05, 0.10)])
print('point checks', chk, flush=True)

import pickle
PARTS = os.path.join(OUT, 'boot_parts'); os.makedirs(PARTS, exist_ok=True)
W = strat_boot_u8(S['D'].dc0.values, B_DRAWS, SEED_U2)
print('weights', round(time.time() - T0), 's', flush=True)
BS = []
for c0 in range(0, B_DRAWS, 100):
    fn = os.path.join(PARTS, f'draws{c0:04d}.pkl')
    if not os.path.exists(fn):
        part = [summarise(one_draw(W[i].astype(float))) for i in range(c0, min(c0 + 100, B_DRAWS))]
        pickle.dump(part, open(fn + '.tmp', 'wb')); os.replace(fn + '.tmp', fn)
    BS += pickle.load(open(fn, 'rb'))
    print('draws', c0 + 100, round(time.time() - T0), 's', flush=True)
del W


def col(k):
    return np.array([b[k] for b in BS])


scal = [k for k, v in pt.items() if np.ndim(v) == 0]
out = dict(settings=dict(B=B_DRAWS, seed=SEED_U2, budget=BUD, H=H, N=N, capacities=Q, r_grid=RGRID.tolist(),
                         interval='fixed-prediction bootstrap, whole drives within centre, lists re-formed per draw, 95% percentile'),
           point_checks=chk,
           scalars={k: dict(point=float(pt[k]), ci=ci(col(k))) for k in scal})
nbd = col('nb_diff'); nbf = col('nb_fed'); nba = col('nb_avg')
lo = np.percentile(nbd, 2.5, axis=0); hi = np.percentile(nbd, 97.5, axis=0)
rows = []
for j, r in enumerate(RGRID):
    rows.append(dict(r=float(r), nb_fed=float(pt['nb_fed'][j]), nb_fed_lo=float(np.percentile(nbf[:, j], 2.5)), nb_fed_hi=float(np.percentile(nbf[:, j], 97.5)),
                     nb_avg_local=float(pt['nb_avg'][j]), nb_avg_lo=float(np.percentile(nba[:, j], 2.5)), nb_avg_hi=float(np.percentile(nba[:, j], 97.5)),
                     nb_diff=float(pt['nb_diff'][j]), nb_diff_lo=float(lo[j]), nb_diff_hi=float(hi[j]),
                     best_q_fed=float(pt['q_fed'][j]), **{f'best_q_{c}': float(pt['q_loc'][i, j]) for i, c in enumerate(CEN)},
                     **{f'nb_{c}': float(pt['nb_loc'][i, j]) for i, c in enumerate(CEN)}))
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'n3_netbenefit_curves.csv'), index=False)
pos = [r['r'] for r in rows if r['nb_diff_lo'] > 0]
none_worth = [r['r'] for r in rows if r['nb_fed'] <= 0 and r['nb_avg_local'] <= 0 and all(r[f'nb_{c}'] <= 0 for c in CEN)]
none_worth_avg = [r['r'] for r in rows if r['nb_fed'] <= 0 and r['nb_avg_local'] <= 0]
out['n3b'] = dict(r_where_lower_end_above_0=dict(min=min(pos) if pos else None, max=max(pos) if pos else None, n_points=len(pos),
                                                  contiguous=bool(pos and len(pos) == (RGRID <= max(pos)).sum() - (RGRID < min(pos)).sum())),
                  r_no_list_worth_running_both=min(none_worth_avg) if none_worth_avg else None,
                  r_no_list_worth_running_all_arms=min(none_worth) if none_worth else None,
                  max_nb_diff=dict(point=float(pt['nb_diff'].max()), at_r=float(RGRID[int(pt['nb_diff'].argmax())])),
                  curves_csv='out/n3_netbenefit_curves.csv')
cf = col('cap_curve_fed'); ca = col('cap_curve_avg')
out['capture_curve'] = [dict(q=q, fed=float(pt['cap_curve_fed'][i]), fed_ci=ci(cf[:, i]), avg_local=float(pt['cap_curve_avg'][i]),
                             avg_ci=ci(ca[:, i]), diff=float(pt['cap_curve_fed'][i] - pt['cap_curve_avg'][i]), diff_ci=ci(cf[:, i] - ca[:, i]))
                        for i, q in enumerate(Q)]
pd.DataFrame(out['capture_curve']).drop(columns=['fed_ci', 'avg_ci', 'diff_ci']).assign(
    fed_lo=cf.min(0) * 0 + np.percentile(cf, 2.5, 0), fed_hi=np.percentile(cf, 97.5, 0),
    avg_lo=np.percentile(ca, 2.5, 0), avg_hi=np.percentile(ca, 97.5, 0),
    diff_lo=np.percentile(cf - ca, 2.5, 0), diff_hi=np.percentile(cf - ca, 97.5, 0)).to_csv(os.path.join(OUT, 'n3_capture_curve.csv'), index=False)
out['per_centre_point'] = {k: dict(cap2=float(pt_raw[f'cap|{k}'][Q.index(BUD)]), ipcw_cm=pt_raw[f'ipcw_cm|{k}'], ipcw_cml=pt_raw[f'ipcw_cml|{k}'],
                                   aj=pt_raw[f'aj|{k}'], rf=pt_raw[f'rf|{k}']) for k in SURV}
out['counts'] = dict(candidates=int(N), failures_by_H=int(((E == 1) & (T <= H)).sum()), early_leavers=int(early.sum()),
                     fed_list=int(FC.sel(ORD['fed|tuned'], w1, BUD).sum()),
                     early_on_fed_list=int((early & FC.sel(ORD['fed|tuned'], w1, BUD)).sum()))
out['runtime_s'] = round(time.time() - T0, 1)
json.dump(out, open(os.path.join(OUT, 'use2_boot.json'), 'w'), indent=1, default=float)
print(json.dumps(out['scalars'], indent=0)); print(json.dumps(out['n3b'], indent=1)); print('done', out['runtime_s'])
