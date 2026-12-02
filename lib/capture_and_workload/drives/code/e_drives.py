import os, sys, json, time, pickle, resource, hashlib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'vendor'))
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    assert os.environ.get(_v) == '1', f'{_v} must be 1'
import numpy as np, pandas as pd
from pcommon import *

T0 = time.time()
F_DEV_U2 = os.path.join(BASE, 'backblaze', 'out', 'dev', 'point_use2.npz')
V94 = os.path.join(BASE, 'validation', 'drives_posthoc', 'out')
V96 = os.path.join(BASE, 'model_comparisons', 'drives', 'out')
V95csv = os.path.join(BASE, 'censoring_and_fallback', 'drives', 'out', 'c4_netbenefit_devchoice.csv')
L30 = P['use2']['landmark']
Q = [0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]; QQ = np.array([0.0] + Q)
RG = np.logspace(-3, 0, 61); ES = [1.0, 0.5, 0.25]
ARMS = ['fed|tuned'] + ONE; i2 = Q.index(BUD)
pct = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
cpu = lambda: round(sum(getattr(resource.getrusage(x), a) for x in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN) for a in ('ru_utime', 'ru_stime')), 1)


def setup(D, fpred):
    C = use2.at_risk(D, L30)
    T = (C.exit_day.values - L30).astype(float); E = C.event.values.astype(float)
    FC = FastCap(T, E, C.fold.values, float(use2.END - L30), C)
    R = load_npz(fpred); O = {k: FC.orders(R[k]) for k in ARMS}
    return C, FC, O


def curves(FC, O, w):
    cap = np.zeros((len(ARMS), len(Q))); bb = np.zeros_like(cap); f1 = np.zeros_like(cap); f0 = np.zeros_like(cap)
    for j, k in enumerate(ARMS):
        sm = FC.sel_multi(O[k], w, Q)
        for i, q in enumerate(Q):
            c, F1_, b = FC.cap(sm[q], w); cap[j, i] = c; bb[j, i] = b; f1[j, i] = F1_
            f0[j, i] = FC.F(w * ~sm[q])
    return cap, bb, f1, f0, float(FC.F(w))


def runs(mask, xs):
    out, cur = [], None
    for m_, x in zip(mask, xs):
        if m_ and cur is None: cur = [x, x]
        elif m_: cur[1] = x
        elif cur is not None: out.append(cur); cur = None
    if cur is not None: out.append(cur)
    return [[float(a), float(b)] for a, b in out]


Ddev = pd.read_parquet(os.path.join(BASE, 'backblaze', 'cache', 'drives_dev.parquet'))
Ddev = Ddev[Ddev.age0.notna()].reset_index(drop=True); assert (Ddev.h.values % 3 == 0).all()
Cd, FCd, Od = setup(Ddev, F_DEV_U2)
capd, bd, f1d, f0d, Fd = curves(FCd, Od, np.ones(len(Cd)))
ND = len(Cd); del Ddev, Cd, FCd, Od


def nb_F(cap, bb, F, e):
    nb = e * cap[:, None, :] * F - RG[None, :, None] * bb[:, None, :]
    return np.concatenate([np.zeros((len(ARMS), len(RG), 1)), nb], 2)


def nb_E(bb, f1, e):
    nb = e * (bb * f1)[:, None, :] - RG[None, :, None] * bb[:, None, :]
    return np.concatenate([np.zeros((len(ARMS), len(RG), 1)), nb], 2)


QSTAR = {e: nb_F(capd, bd, Fd, e).argmax(2) for e in ES}
QSTAR_E = nb_E(bd, f1d, 1.0).argmax(2)

D = load_drives(); C, FC, O = setup(D, F_U2); del D
N = len(C)
cap1, b1, f11, f01, F1 = curves(FC, O, np.ones(N))
assert abs(cap1[0, i2] - 0.5174703990365139) < 1e-12 and abs(cap1[1:, i2].mean() - 0.44403661482251533) < 1e-12
PARTS = os.path.join(OUT, 'e1_boot_parts'); os.makedirs(PARTS, exist_ok=True)
CH = 200; W = None
for c0 in range(0, B_DRAWS, CH):
    fn = os.path.join(PARTS, f'e1_{c0:04d}.npz')
    if not os.path.exists(fn):
        if W is None:
            W = strat_boot_u8(C.dc0.values, B_DRAWS, SEED_U2)
        cs, bs, f1s, f0s, fs = zip(*[curves(FC, O, W[i].astype(float)) for i in range(c0, c0 + CH)])
        np.savez(fn + '.tmp.npz', cap=np.array(cs), b=np.array(bs), F1=np.array(f1s), F0=np.array(f0s), F=np.array(fs))
        os.replace(fn + '.tmp.npz', fn)
    print('draws', c0 + CH, round(time.time() - T0), 's', flush=True)
del W
Z = [np.load(os.path.join(PARTS, f'e1_{c0:04d}.npz')) for c0 in range(0, B_DRAWS, CH)]
BC = np.concatenate([z['cap'] for z in Z]); BB = np.concatenate([z['b'] for z in Z]); BF = np.concatenate([z['F'] for z in Z])
BF1 = np.concatenate([z['F1'] for z in Z]); BF0 = np.concatenate([z['F0'] for z in Z])

Z6 = [np.load(os.path.join(V96, 'd4_boot_parts', f'd4_{c0:04d}.npz')) for c0 in range(0, B_DRAWS, CH)]
SC = np.concatenate([z['cap'] for z in Z6]); SB = np.concatenate([z['b'] for z in Z6]); SF = np.concatenate([z['F'] for z in Z6])
g1 = dict(cap=float(np.nanmax(np.abs(BC - SC))), b=float(np.abs(BB - SB).max()), F=float(np.abs(BF - SF).max()),
          nan_pattern_equal=bool(np.array_equal(np.isnan(BC), np.isnan(SC))))
g1['passed'] = bool(max(g1['cap'], g1['b'], g1['F']) == 0.0 and g1['nan_pattern_equal'])
print('GATE G1 draws vs v96 D4 parts', g1, flush=True); assert g1['passed']


def ratios(cap, bb, f1, F):
    o = dict(rec_fed=bb[0, i2] / (cap[0, i2] * F), rec_avg=bb[1:, i2].mean() / (cap[1:, i2].mean() * F))
    o['rec_diff'] = o['rec_fed'] - o['rec_avg']
    o['new_fed'] = 1 / f1[0, i2]; o['new_avg'] = 1 / f1[1:, i2].mean(); o['new_diff'] = o['new_fed'] - o['new_avg']
    o['new_avg_mean_of_ratios'] = float(np.mean(1 / f1[1:, i2]))
    o['F_all'] = F; o['Flist_fed'] = f1[0, i2]; o['Flist_avg'] = f1[1:, i2].mean()
    return o


def ratios_full(cap, bb, f1, f0, F):
    o = ratios(cap, bb, f1, F)
    Earm = bb[:, i2] * f1[:, i2] + (1 - bb[:, i2]) * f0[:, i2]
    o['E_fed'] = Earm[0]; o['E_avg'] = Earm[1:].mean(); o['E_minus_F_fed'] = o['E_fed'] - F; o['E_minus_F_avg'] = o['E_avg'] - F
    o['b_fed'] = bb[0, i2]; o['b_avg'] = bb[1:, i2].mean()
    o['chg_fed'] = o['new_fed'] - o['rec_fed']; o['chg_avg'] = o['new_avg'] - o['rec_avg']; o['chg_diff'] = o['new_diff'] - o['rec_diff']
    return o


pt = ratios_full(cap1, b1, f11, f01, F1)
bs = [ratios_full(BC[i], BB[i], BF1[i], BF0[i], BF[i]) for i in range(B_DRAWS)]
col = lambda k: np.array([s[k] for s in bs])
rec = json.load(open(os.path.join(V94, 'use2_boot.json')))['scalars']
g2 = {}
for mine, theirs in (('rec_fed', 'ratio_fed'), ('rec_avg', 'ratio_avg'), ('rec_diff', 'ratio_diff'), ('new_fed', 'ratio_fed_1overF1'),
                     ('new_avg_mean_of_ratios', 'ratio_avg_1overF1')):
    g2[mine] = dict(mine=[float(pt[mine])] + ci(col(mine)), record=[rec[theirs]['point']] + rec[theirs]['ci'])
    g2[mine]['max_abs_diff'] = float(np.abs(np.subtract(g2[mine]['mine'], g2[mine]['record'])).max())
v94d = []
for c0 in range(0, B_DRAWS, 100):
    v94d += pickle.load(open(os.path.join(V94, 'boot_parts', f'draws{c0:04d}.pkl'), 'rb'))
g2['per_draw_max_abs_diff'] = float(max(np.abs(col(m) - np.array([d[t] for d in v94d])).max()
                                        for m, t in (('rec_fed', 'ratio_fed'), ('rec_avg', 'ratio_avg'), ('new_fed', 'ratio_fed_1overF1'))))
g2['rounded_record'] = '10.3 (9.3-11.4) vs 12.0 (10.8-13.3), 1.7 (1.4-2.1) fewer'
g2['passed'] = bool(max(v['max_abs_diff'] for k, v in g2.items() if isinstance(v, dict)) < 1e-10 and g2['per_draw_max_abs_diff'] < 1e-10)
print('GATE G2 record ratio', json.dumps(g2), flush=True); assert g2['passed']


def at(nb, qs):
    return np.take_along_axis(nb, qs[:, :, None], 2)[:, :, 0]


def dcurve(cap, bb, F, e, qs):
    ch = at(nb_F(cap, bb, F, e), qs); return ch[0] - ch[1:].mean(0)


v96 = pd.read_csv(os.path.join(V96, 'd4_netbenefit_e.csv')); v95 = pd.read_csv(V95csv)
CURV = {}; g3 = {}
for e in ES:
    d0 = dcurve(cap1, b1, F1, e, QSTAR[e]); Db = np.array([dcurve(SC[i], SB[i], SF[i], e, QSTAR[e]) for i in range(B_DRAWS)])
    lo, hi = np.percentile(Db, [2.5, 97.5], axis=0)
    CURV[e] = dict(d0=d0, Db=Db, lo=lo, hi=hi, qs=QSTAR[e])
    r6 = v96[v96.e == e].reset_index(drop=True)
    g3[str(e)] = dict(q_equal=bool((r6.q_dev_fed.values == QQ[QSTAR[e][0]]).all() and all((r6[f'q_dev_{c}'].values == QQ[QSTAR[e][j + 1]]).all() for j, c in enumerate(CEN))),
                      point=float(np.abs(r6.nb_diff.values - d0).max()), lo=float(np.abs(r6.nb_diff_lo.values - lo).max()), hi=float(np.abs(r6.nb_diff_hi.values - hi).max()))
g3['v95_C4_e1'] = dict(point=float(np.abs(v95.nb_diff.values - CURV[1.0]['d0']).max()), lo=float(np.abs(v95.nb_diff_lo.values - CURV[1.0]['lo']).max()),
                       hi=float(np.abs(v95.nb_diff_hi.values - CURV[1.0]['hi']).max()),
                       q_equal=bool((v95.q_dev_fed.values == QQ[QSTAR[1.0][0]]).all()))
g3['passed'] = bool(all(v['q_equal'] for v in g3.values()) and max(max(v['point'], v['lo'], v['hi']) for v in g3.values()) <= 1e-12)
print('GATE G3 D4 curves', json.dumps(g3), flush=True); assert g3['passed']
print('ALL GATES PASSED', round(time.time() - T0), 's', flush=True)

est = lambda k: dict(est=float(pt[k]), ci=ci(col(k)))
e1 = dict(capacity=BUD, H_day=181, B=B_DRAWS, seed=SEED_U2,
          record_form=dict(formula='b / (F_all x capture), realised b, average centre b_avg / (cap_avg F_all) (v94 N3a)',
                           federated=est('rec_fed'), avg_centre=est('rec_avg'), reduction_fed_minus_avg=est('rec_diff')),
          eq3_form=dict(formula='b / (b F_list) = 1 / F_list; average centre 1 / mean of the five F_list',
                        federated=est('new_fed'), avg_centre=est('new_avg'), reduction_fed_minus_avg=est('new_diff'),
                        avg_centre_mean_of_centre_ratios=est('new_avg_mean_of_ratios')),
          change_eq3_minus_record=dict(federated=est('chg_fed'), avg_centre=est('chg_avg'), reduction=est('chg_diff')),
          F_vs_E=dict(F_H_overall=est('F_all'), E_federated=est('E_fed'), E_avg_centre=est('E_avg'), E_minus_F_federated=est('E_minus_F_fed'),
                      E_minus_F_avg_centre=est('E_minus_F_avg'), F_list_federated=est('Flist_fed'), F_list_avg_centre=est('Flist_avg'),
                      realised_share_federated=est('b_fed'), realised_share_avg_centre=est('b_avg'),
                      note='E = b F_list + (1 - b) F_off, Eq. 3 denominator'))
print('E1 ratios', json.dumps({k: e1[k] for k in ('record_form', 'eq3_form', 'F_vs_E')}), flush=True)


def summ_curve(d0, Db, qs):
    lo, hi = np.percentile(Db, [2.5, 97.5], axis=0); im = int(d0.argmax())
    pos = RG[lo > 0]
    return dict(r_range_pointwise_lower_above_0=runs(lo > 0, RG), n_points=int(len(pos)),
                max_gain_per1000=dict(est=1000 * float(d0[im]), ci_pointwise=[1000 * float(lo[im]), 1000 * float(hi[im])], at_r=float(RG[im]),
                                      q_fed=float(QQ[qs[0, im]]), q_local=[float(QQ[qs[j + 1, im]]) for j in range(len(CEN))]),
                r_fed_stops_list=float(RG[qs[0] == 0].min()) if (qs[0] == 0).any() else None,
                r_no_arm_runs_a_list=float(RG[(qs == 0).all(0)].min()) if (qs == 0).all(0).any() else None), lo, hi


def dcurveE(bb, f1, qs):
    ch = at(nb_E(bb, f1, 1.0), qs); return ch[0] - ch[1:].mean(0)


d0E = dcurveE(b1, f11, QSTAR_E); DbE = np.array([dcurveE(BB[i], BF1[i], QSTAR_E) for i in range(B_DRAWS)])
d0S = dcurveE(b1, f11, QSTAR[1.0]); DbS = np.array([dcurveE(BB[i], BF1[i], QSTAR[1.0]) for i in range(B_DRAWS)])
smF, _, _ = summ_curve(CURV[1.0]['d0'], CURV[1.0]['Db'], QSTAR[1.0])
smE, loE, hiE = summ_curve(d0E, DbE, QSTAR_E); smS, loS, hiS = summ_curve(d0S, DbS, QSTAR[1.0])
e1['netbenefit_e1'] = dict(record_F_form=smF, E_form_primary=smE, E_form_record_dev_choice=smS,
                           dev_choice_changed_at_n_r=dict(federated=int((QSTAR_E[0] != QSTAR[1.0][0]).sum()),
                                                          centres=int((QSTAR_E[1:] != QSTAR[1.0][1:]).any(0).sum())),
                           units='missed-failure costs per 1,000 evaluation drives; pointwise 95% intervals as the record C4')
pd.DataFrame(dict(r=RG, diff_F_per1000=1000 * CURV[1.0]['d0'], lo_F=1000 * CURV[1.0]['lo'], hi_F=1000 * CURV[1.0]['hi'],
                  q_dev_fed_E=QQ[QSTAR_E[0]], **{f'q_dev_{c}_E': QQ[QSTAR_E[j + 1]] for j, c in enumerate(CEN)},
                  diff_E_per1000=1000 * d0E, lo_E=1000 * loE, hi_E=1000 * hiE,
                  diff_E_recdev_per1000=1000 * d0S, lo_E_recdev=1000 * loS, hi_E_recdev=1000 * hiS)).to_csv(os.path.join(OUT, 'e1_netbenefit_E.csv'), index=False)
print('E1 NB', json.dumps(e1['netbenefit_e1']), flush=True)


def simband(d0, Db, qs):
    run = (qs > 0).any(0)
    sd = Db.std(0, ddof=1); use = run & (sd > 0)
    M = np.abs((Db[:, use] - d0[use]) / sd[use]).max(1); cstar = float(np.percentile(M, 95))
    lo = np.where(use, d0 - cstar * sd, np.nan); hi = np.where(use, d0 + cstar * sd, np.nan)
    im = int(np.argmax(np.where(use, d0, -np.inf)))
    return dict(c_star=cstar, n_r_points_used=int(use.sum()), n_r_points_sd0_while_running=int((run & (sd == 0)).sum()),
                r_used=[float(RG[use].min()), float(RG[use].max())],
                r_range_simultaneous_lower_above_0=runs(np.nan_to_num(lo, nan=-1) > 0, RG),
                max_gain_per1000=dict(est=1000 * float(d0[im]), simultaneous_band=[1000 * float(lo[im]), 1000 * float(hi[im])], at_r=float(RG[im]),
                                      sd_per1000=1000 * float(sd[im]))), lo, hi, sd


e2 = dict(method='max-|t| bootstrap: t_{b,r} = (D_b(r) - D_0(r)) / SD(r), SD = bootstrap SD (ddof 1) over the 2,000 stored v96 D4 draws; '
                 'c* = 95th percentile of max over r (any arm runs a list) of |t|; band = D_0 +/- c* SD', B=B_DRAWS, by_e={})
rows = []
for e in ES:
    c = CURV[e]; sb, lo, hi, sd = simband(c['d0'], c['Db'], c['qs'])
    sm, _, _ = summ_curve(c['d0'], c['Db'], c['qs']); sb['pointwise'] = sm
    e2['by_e'][str(e)] = sb
    for k, r in enumerate(RG):
        rows.append(dict(curve='record_F', e=e, r=r, q_dev_fed=QQ[c['qs'][0, k]], diff_per1000=1000 * c['d0'][k], pw_lo=1000 * c['lo'][k], pw_hi=1000 * c['hi'][k],
                         sd_per1000=1000 * sd[k], sim_lo=1000 * lo[k], sim_hi=1000 * hi[k]))
sbE, loBE, hiBE, sdE = simband(d0E, DbE, QSTAR_E); sbE['pointwise'] = smE
e2['extra_E_form_e1_described'] = sbE
for k, r in enumerate(RG):
    rows.append(dict(curve='E_form', e=1.0, r=r, q_dev_fed=QQ[QSTAR_E[0, k]], diff_per1000=1000 * d0E[k], pw_lo=1000 * loE[k], pw_hi=1000 * hiE[k],
                     sd_per1000=1000 * sdE[k], sim_lo=1000 * loBE[k], sim_hi=1000 * hiBE[k]))
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'e2_bands.csv'), index=False)
print('E2', json.dumps(e2), flush=True)

sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
inputs = {os.path.relpath(p, BASE): sha(p) for p in [F_U2, F_DEV_U2, os.path.join(BASE, 'backblaze', 'cache', 'drives_eval.parquet'),
                                                     os.path.join(BASE, 'backblaze', 'cache', 'drives_dev.parquet'),
                                                     os.path.join(V94, 'use2_boot.json'), os.path.join(V96, 'd4_netbenefit_e.csv'), V95csv]}
common = dict(post_hoc=True, protocol='v97_checks_261103/protocol.md', gates=dict(G1_draws=g1, G2_record_ratio=g2, G3_D4_curves=g3),
              settings=dict(B=B_DRAWS, seed=SEED_U2, capacity=BUD, Q=Q, r_grid='61 log-spaced 0.001..1', e=ES, n_eval=N, n_dev=ND,
                            F_all_dev=Fd, F_all_eval=F1), inputs_sha256=inputs, runtime_s=round(time.time() - T0, 1), cpu_s=cpu())
json.dump(dict(common, E1=e1), open(os.path.join(OUT, 'e1_drives.json'), 'w'), indent=1, default=float)
json.dump(dict(common, E2=e2), open(os.path.join(OUT, 'e2_drives.json'), 'w'), indent=1, default=float)
print('done', round(time.time() - T0, 1))
