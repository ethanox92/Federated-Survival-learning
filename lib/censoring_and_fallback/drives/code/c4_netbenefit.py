import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'vendor'))
import numpy as np, pandas as pd
from pcommon import *

T0 = time.time()
Q = [0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]; QQ = np.array([0.0] + Q)
RG = np.logspace(-3, 0, 61)
ARMS = ['fed|tuned'] + ONE; L = P['use2']['landmark']


def setup(D, fpred):
    C = use2.at_risk(D, L)
    T = (C.exit_day.values - L).astype(float); E = C.event.values.astype(float)
    FC = FastCap(T, E, C.fold.values, float(use2.END - L), C)
    R = load_npz(fpred); O = {k: FC.orders(R[k]) for k in ARMS}
    return C, FC, O


def curves(FC, O, w):
    cap = np.zeros((len(ARMS), len(Q))); bb = np.zeros_like(cap)
    for j, k in enumerate(ARMS):
        sm = FC.sel_multi(O[k], w, Q)
        for i, q in enumerate(Q):
            c, _, b = FC.cap(sm[q], w); cap[j, i] = c; bb[j, i] = b
    return cap, bb, float(FC.F(w))


def nb_table(cap, bb, F):
    nb = cap[:, None, :] * F - RG[None, :, None] * bb[:, None, :]
    return np.concatenate([np.zeros((len(ARMS), len(RG), 1)), nb], 2)


Ddev = pd.read_parquet(os.path.join(BASE, 'backblaze', 'cache', 'drives_dev.parquet'))
Ddev = Ddev[Ddev.age0.notna()].reset_index(drop=True)
assert (Ddev.h.values % 3 == 0).all()
Cd, FCd, Od = setup(Ddev, os.path.join(BASE, 'backblaze', 'out', 'dev', 'point_use2.npz'))
capd, bd, Fd = curves(FCd, Od, np.ones(len(Cd)))
NBd = nb_table(capd, bd, Fd)
QSTAR = NBd.argmax(2)
ND = int(len(Cd))
print('dev candidates', len(Cd), 'F_all dev', round(Fd, 5), flush=True)
print('dev 2% captures', dict(zip(ARMS, np.round(capd[:, Q.index(0.02)], 4))), flush=True)
del Ddev, Cd, FCd, Od

D = load_drives(); C, FC, O = setup(D, F_U2); del D
cap1, b1, F1 = curves(FC, O, np.ones(len(C)))
assert abs(cap1[0, Q.index(0.02)] - 0.5174703990365139) < 1e-12 and abs(cap1[1:, Q.index(0.02)].mean() - 0.44403661482251533) < 1e-12
PARTS = os.path.join(OUT, 'c4_boot_parts'); os.makedirs(PARTS, exist_ok=True)
W = strat_boot_u8(C.dc0.values, B_DRAWS, SEED_U2)
CH = 200
for c0 in range(0, B_DRAWS, CH):
    fn = os.path.join(PARTS, f'c4_{c0:04d}.npz')
    if not os.path.exists(fn):
        cs, bs, fs = zip(*[curves(FC, O, W[i].astype(float)) for i in range(c0, c0 + CH)])
        np.savez(fn + '.tmp.npz', cap=np.array(cs), b=np.array(bs), F=np.array(fs)); os.replace(fn + '.tmp.npz', fn)
    print('draws', c0 + CH, round(time.time() - T0), 's', flush=True)
del W
Z = [np.load(os.path.join(PARTS, f'c4_{c0:04d}.npz')) for c0 in range(0, B_DRAWS, CH)]
BC = np.concatenate([z['cap'] for z in Z]); BB = np.concatenate([z['b'] for z in Z]); BF = np.concatenate([z['F'] for z in Z])


def at_choice(nb):
    return np.take_along_axis(nb, QSTAR[:, :, None], 2)[:, :, 0]


def summ(cap, bb, F):
    nb = nb_table(cap, bb, F); ch = at_choice(nb); orc = nb.max(2)
    return dict(fed=ch[0], avg=ch[1:].mean(0), diff=ch[0] - ch[1:].mean(0), loc=ch[1:],
                orc_fed=orc[0], orc_avg=orc[1:].mean(0), orc_diff=orc[0] - orc[1:].mean(0))


pt = summ(cap1, b1, F1)
bsum = [summ(BC[i], BB[i], BF[i]) for i in range(B_DRAWS)]
col = lambda k: np.array([s[k] for s in bsum])
dlo, dhi = np.percentile(col('diff'), [2.5, 97.5], axis=0)
flo, fhi = np.percentile(col('fed'), [2.5, 97.5], axis=0); alo, ahi = np.percentile(col('avg'), [2.5, 97.5], axis=0)
olo, ohi = np.percentile(col('orc_diff'), [2.5, 97.5], axis=0)
v94 = pd.read_csv(os.path.join(BASE, 'validation', 'drives_posthoc', 'out', 'n3_netbenefit_curves_nolist.csv'))
rep_pt = float(np.abs(v94.nb_diff.values - pt['orc_diff']).max()); rep_lo = float(np.abs(v94.nb_diff_lo.values - olo).max())
print('v94 oracle reproduced: point max|diff|', rep_pt, 'lower end max|diff|', rep_lo, flush=True)
qq = lambda j, i: float(QQ[QSTAR[j, i]])
rows = []
for i, r in enumerate(RG):
    rows.append(dict(r=float(r), q_dev_fed=qq(0, i), **{f'q_dev_{c}': qq(j + 1, i) for j, c in enumerate(CEN)},
                     nb_fed=float(pt['fed'][i]), nb_fed_lo=float(flo[i]), nb_fed_hi=float(fhi[i]),
                     nb_avg_local=float(pt['avg'][i]), nb_avg_lo=float(alo[i]), nb_avg_hi=float(ahi[i]),
                     nb_diff=float(pt['diff'][i]), nb_diff_lo=float(dlo[i]), nb_diff_hi=float(dhi[i]),
                     per1000_diff=1000 * float(pt['diff'][i]), per1000_lo=1000 * float(dlo[i]), per1000_hi=1000 * float(dhi[i]),
                     **{f'nb_{c}': float(pt['loc'][j, i]) for j, c in enumerate(CEN)},
                     oracle_nb_diff=float(pt['orc_diff'][i]), oracle_lo=float(olo[i]), oracle_hi=float(ohi[i])))
df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, 'c4_netbenefit_devchoice.csv'), index=False)
pos = RG[dlo > 0]
contig = bool(len(pos) and len(pos) == ((RG >= pos.min()) & (RG <= pos.max())).sum())
fed_stop = RG[QSTAR[0] == 0]; loc_stop = RG[(QSTAR[1:] == 0).all(0)]; any_loc_stop = RG[(QSTAR[1:] == 0).any(0)]
neither = RG[(QSTAR == 0).all(0)]
opos = RG[olo > 0]
res = dict(post_hoc=True, protocol='censoring_and_fallback/protocol.md C4 (drive part)',
           deviation_none_refit='development predictions existed (backblaze/out/dev/point_use2.npz, the development dry run of record); nothing refitted',
           settings=dict(B=B_DRAWS, seed=SEED_U2, capacities=Q, no_list=True, r_grid='61 log-spaced 0.001..1',
                         nb='capture(q) x F_all - r x b(q), per candidate drive, units of one missed failure',
                         interval='fixed-prediction bootstrap on evaluation drives, q*(r) fixed from development, 95% percentile'),
           dev=dict(n_candidates=ND, F_all=Fd,
                    cap_2pct=dict(zip(ARMS, capd[:, Q.index(0.02)].tolist()))),
           eval=dict(F_all=F1),
           r_where_lower_end_above_0=dict(min=float(pos.min()) if len(pos) else None, max=float(pos.max()) if len(pos) else None,
                                          n_points=int(len(pos)), contiguous=contig),
           r_fed_stops_list_dev=float(fed_stop.min()) if len(fed_stop) else None,
           r_all_locals_stop_dev=float(loc_stop.min()) if len(loc_stop) else None,
           r_first_local_stops_dev=float(any_loc_stop.min()) if len(any_loc_stop) else None,
           r_neither_runs_a_list_dev=float(neither.min()) if len(neither) else None,
           max_diff=dict(point=float(pt['diff'].max()), at_r=float(RG[int(pt['diff'].argmax())]),
                         ci=[float(dlo[int(pt['diff'].argmax())]), float(dhi[int(pt['diff'].argmax())])]),
           oracle_envelope_v94=dict(reproduced_point_max_absdiff=rep_pt, reproduced_lower_max_absdiff=rep_lo,
                                    r_where_lower_end_above_0=dict(min=float(opos.min()) if len(opos) else None, max=float(opos.max()) if len(opos) else None,
                                                                   n_points=int(len(opos)))),
           at_r={f'{RG[i]:.4g}': dict(q_dev_fed=qq(0, i), q_dev_local=[qq(j + 1, i) for j in range(len(CEN))],
                                      diff=float(pt['diff'][i]), ci=[float(dlo[i]), float(dhi[i])],
                                      nb_fed=float(pt['fed'][i]), nb_avg=float(pt['avg'][i]),
                                      oracle_diff=float(pt['orc_diff'][i]), oracle_ci=[float(olo[i]), float(ohi[i])])
                 for i in range(0, len(RG), 5)},
           files=dict(curves='out/c4_netbenefit_devchoice.csv'))
res['runtime_s'] = round(time.time() - T0, 1)
json.dump(res, open(os.path.join(OUT, 'c4_netbenefit.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'at_r'}, indent=1))
print(df[['r', 'q_dev_fed'] + [f'q_dev_{c}' for c in CEN] + ['per1000_diff', 'per1000_lo', 'per1000_hi', 'oracle_nb_diff']].iloc[::3].to_string())
print('done', res['runtime_s'])
