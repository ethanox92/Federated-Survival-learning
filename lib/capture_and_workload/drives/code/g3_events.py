from common import *
T0 = time.time()
Q = [0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]; QQ = np.array([0.0] + Q)
RG = np.logspace(-3, 0, 61); ES = [1.0, 0.5, 0.25]
ARMS = ['fed|tuned'] + ONE; i2 = Q.index(BUD)


def setup(D, fpred):
    C = use2.at_risk(D, L30)
    T = (C.exit_day.values - L30).astype(float); E = C.event.values.astype(float)
    FC = FastCap(T, E, C.fold.values, float(use2.END - L30), C)
    R = load_npz(fpred); O = {k: FC.orders(R[k]) for k in ARMS}
    return C, FC, O, R


def curves(FC, O, w):
    bb = np.zeros((len(ARMS), len(Q))); f1 = np.zeros_like(bb); sels = {}
    for j, k in enumerate(ARMS):
        sm = FC.sel_multi(O[k], w, Q); sels[k] = sm
        for i, q in enumerate(Q):
            c, F1_, b = FC.cap(sm[q], w); bb[j, i] = b; f1[j, i] = F1_
    return bb, f1, sels


def nb_E(bb, f1, e):
    nb = e * (bb * f1)[:, None, :] - RG[None, :, None] * bb[:, None, :]
    return np.concatenate([np.zeros((len(ARMS), len(RG), 1)), nb], 2)


def at(nb, qs):
    return np.take_along_axis(nb, qs[:, :, None], 2)[:, :, 0]


def runs(mask, xs):
    out, cur = [], None
    for m_, x in zip(mask, xs):
        if m_ and cur is None: cur = [x, x]
        elif m_: cur[1] = x
        elif cur is not None: out.append(cur); cur = None
    if cur is not None: out.append(cur)
    return [[float(a), float(b)] for a, b in out]


Ddev = pd.read_parquet(os.path.join(BASE, 'backblaze', 'cache', 'drives_dev.parquet'))
Ddev = Ddev[Ddev.age0.notna()].reset_index(drop=True)
_, FCd, Od, _ = setup(Ddev, F_DEV_U2)
bd, f1d, _ = curves(FCd, Od, np.ones(len(FCd.T)))
QS = {e: nb_E(bd, f1d, e).argmax(2) for e in ES}
del Ddev, FCd, Od

D = load_drives(); C, FC, O, R = setup(D, F_U2); del D
N = len(C)
b1, f11, sel1 = curves(FC, O, np.ones(N))
Z = [np.load(os.path.join(OUT, 'e1_boot_parts', f'e1_{c0:04d}.npz')) for c0 in range(0, B_DRAWS, 200)]
BB = np.concatenate([z['b'] for z in Z]); BF1 = np.concatenate([z['F1'] for z in Z])
assert np.abs(b1 - BB.mean(0)).max() < 0.01
e1 = json.load(open(os.path.join(OUT, 'e1_drives.json')))
g = dict(Flist_fed=abs(f11[0, i2] - e1['E1']['F_vs_E']['F_list_federated']['est']),
         Flist_avg=abs(f11[1:, i2].mean() - e1['E1']['F_vs_E']['F_list_avg_centre']['est']))
assert max(g.values()) < 1e-12, g


def dcurve(bb, f1, e, qs):
    ch = at(nb_E(bb, f1, e), qs); return ch[0] - ch[1:].mean(0), ch[0], ch[1:].mean(0)


res = dict(post_hoc=True, protocol='capture_and_workload/protocol.md G3 (drives)', B=B_DRAWS, seed=SEED_U2,
           estimator='represented events = e * b(q) * F_list(q)(181) (KM within the list); NB = e b F_list - r b; no-list NB = 0; '
                     'development choice with the same NB; average centre = mean of 5 centres maximised NB',
           units='missed-failure costs per 1,000 evaluation drives', by_e={})
rows = []
for e in ES:
    qs = QS[e]
    d0, fed0, avg0 = dcurve(b1, f11, e, qs)
    Db = np.array([dcurve(BB[i], BF1[i], e, qs)[0] for i in range(B_DRAWS)])
    lo, hi = np.percentile(Db, [2.5, 97.5], axis=0)
    run = (qs > 0).any(0); sd = Db.std(0, ddof=1); use = run & (sd > 0)
    M = np.abs((Db[:, use] - d0[use]) / sd[use]).max(1); cst = float(np.percentile(M, 95))
    slo = np.where(use, d0 - cst * sd, np.nan); shi = np.where(use, d0 + cst * sd, np.nan)
    im = int(np.argmax(np.where(use, d0, -np.inf)))
    res['by_e'][str(e)] = dict(
        c_star=cst, n_r_points_used=int(use.sum()), n_sd0_while_running=int((run & (sd == 0)).sum()),
        r_range_simultaneous_lower_above_0=runs(np.nan_to_num(slo, nan=-1) > 0, RG),
        r_range_pointwise_lower_above_0=runs(lo > 0, RG), n_points_pointwise=int((lo > 0).sum()),
        n_points_simultaneous=int((np.nan_to_num(slo, nan=-1) > 0).sum()),
        max_gain_per1000=dict(est=1000 * float(d0[im]), simultaneous_band=[1000 * float(slo[im]), 1000 * float(shi[im])],
                              pointwise=[1000 * float(lo[im]), 1000 * float(hi[im])], at_r=float(RG[im]),
                              fed_nb=1000 * float(fed0[im]), avg_centre_nb=1000 * float(avg0[im]),
                              q_fed=float(QQ[qs[0, im]]), q_centres=[float(QQ[qs[j + 1, im]]) for j in range(len(CEN))]),
        r_fed_stops_list=float(RG[qs[0] == 0].min()) if (qs[0] == 0).any() else None,
        r_no_arm_runs_a_list=float(RG[(qs == 0).all(0)].min()) if (qs == 0).all(0).any() else None)
    for k, r in enumerate(RG):
        rows.append(dict(e=e, r=r, q_dev_fed=QQ[qs[0, k]], **{f'q_dev_{c}': QQ[qs[j + 1, k]] for j, c in enumerate(CEN)},
                         nb_fed_per1000=1000 * fed0[k], nb_avg_per1000=1000 * avg0[k], diff_per1000=1000 * d0[k],
                         pw_lo=1000 * lo[k], pw_hi=1000 * hi[k], sd_per1000=1000 * sd[k], sim_lo=1000 * slo[k], sim_hi=1000 * shi[k]))
    print('e', e, json.dumps(res['by_e'][str(e)]), flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'g3_curves.csv'), index=False)

res['inspections_per_represented_event_2pct'] = dict(federated=e1['E1']['eq3_form']['federated'], avg_centre=e1['E1']['eq3_form']['avg_centre'],
                                                     fed_minus_avg=e1['E1']['eq3_form']['reduction_fed_minus_avg'],
                                                     F_list_federated=e1['E1']['F_vs_E']['F_list_federated'],
                                                     F_list_avg_centre=e1['E1']['F_vs_E']['F_list_avg_centre'])
T = FC.T; E = FC.E; H = FC.H; early = (E == 0) & (T < H)
cn = {}
for k in ARMS:
    s = sel1[k][BUD]
    cn[k.split('|')[0]] = dict(list_n=int(s.sum()), list_early=int(early[s].sum()), list_share=float(early[s].mean()),
                               off_n=int((~s).sum()), off_early=int(early[~s].sum()), off_share=float(early[~s].mean()))
cn['avg_centre'] = dict(list_share=float(np.mean([cn[k.split('|')[0]]['list_share'] for k in ONE])),
                        off_share=float(np.mean([cn[k.split('|')[0]]['off_share'] for k in ONE])))
cn['all_candidates'] = dict(n=int(N), early=int(early.sum()), share=float(early.mean()))
res['censoring_before_h_2pct'] = cn
res['runtime_s'] = round(time.time() - T0, 1); res['cpu_s'] = cpu()
dump('g3_drives.json', res)
print(json.dumps({k: v for k, v in res.items() if k != 'by_e'}, indent=1))
