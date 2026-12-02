from common import *
T0 = time.time()
Q = [0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]; QQ = np.array([0.0] + Q)
RG = np.logspace(-3, 0, 61); ES = [0.25, 0.5, 1.0]
ARMS = ['fed|tuned'] + ONE


def setup(D, fpred):
    C = use2.at_risk(D, L30)
    T = (C.exit_day.values - L30).astype(float); E = C.event.values.astype(float)
    FC = FastCap(T, E, C.fold.values, float(use2.END - L30), C)
    R = load_npz(fpred); O = {k: FC.orders(R[k]) for k in ARMS}
    return C, FC, O


def curves(FC, O, w):
    cap = np.zeros((len(ARMS), len(Q))); bb = np.zeros_like(cap)
    for j, k in enumerate(ARMS):
        sm = FC.sel_multi(O[k], w, Q)
        for i, q in enumerate(Q):
            c, _, b = FC.cap(sm[q], w); cap[j, i] = c; bb[j, i] = b
    return cap, bb, float(FC.F(w))


def nb_table(cap, bb, F, e):
    nb = e * cap[:, None, :] * F - RG[None, :, None] * bb[:, None, :]
    return np.concatenate([np.zeros((len(ARMS), len(RG), 1)), nb], 2)


Ddev = pd.read_parquet(os.path.join(BASE, 'backblaze', 'cache', 'drives_dev.parquet'))
Ddev = Ddev[Ddev.age0.notna()].reset_index(drop=True); assert (Ddev.h.values % 3 == 0).all()
Cd, FCd, Od = setup(Ddev, F_DEV_U2)
capd, bd, Fd = curves(FCd, Od, np.ones(len(Cd)))
QSTAR = {e: nb_table(capd, bd, Fd, e).argmax(2) for e in ES}
del Ddev, Cd, FCd, Od
D = load_drives(); C, FC, O = setup(D, F_U2); del D
cap1, b1, F1 = curves(FC, O, np.ones(len(C)))
PARTS = os.path.join(OUT, 'd4_boot_parts'); os.makedirs(PARTS, exist_ok=True)
CH = 200; W = None
for c0 in range(0, B_DRAWS, CH):
    fn = os.path.join(PARTS, f'd4_{c0:04d}.npz')
    if not os.path.exists(fn):
        if W is None:
            W = strat_boot_u8(C.dc0.values, B_DRAWS, SEED_U2)
        cs, bs, fs = zip(*[curves(FC, O, W[i].astype(float)) for i in range(c0, c0 + CH)])
        np.savez(fn + '.tmp.npz', cap=np.array(cs), b=np.array(bs), F=np.array(fs)); os.replace(fn + '.tmp.npz', fn)
    print('draws', c0 + CH, round(time.time() - T0), 's', flush=True)
del W
Z = [np.load(os.path.join(PARTS, f'd4_{c0:04d}.npz')) for c0 in range(0, B_DRAWS, CH)]
BC = np.concatenate([z['cap'] for z in Z]); BB = np.concatenate([z['b'] for z in Z]); BF = np.concatenate([z['F'] for z in Z])


def summ(cap, bb, F, e):
    ch = np.take_along_axis(nb_table(cap, bb, F, e), QSTAR[e][:, :, None], 2)[:, :, 0]
    return ch[0], ch[1:].mean(0), ch[1:]


res = dict(post_hoc=True, protocol='model_comparisons/protocol.md D4 (drive part)',
           settings=dict(B=B_DRAWS, seed=SEED_U2, e=ES, capacities=Q, no_list=True, r_grid='61 log-spaced 0.001..1',
                         nb='e x capture(q) x F_all - r x b(q), per candidate drive, units of one missed failure',
                         interval='fixed-prediction bootstrap, q*(r, e) fixed from development, 95% percentile'),
           F_all_dev=Fd, F_all_eval=F1, by_e={})
v95 = pd.read_csv(os.path.join(BASE, 'censoring_and_fallback', 'drives', 'out', 'c4_netbenefit_devchoice.csv'))
qq = lambda e, j, i: float(QQ[QSTAR[e][j, i]])
allrows = []
for e in ES:
    fed, avg, loc = summ(cap1, b1, F1, e); dpt = fed - avg
    bd_ = np.array([(lambda x: x[0] - x[1])(summ(BC[i], BB[i], BF[i], e)) for i in range(B_DRAWS)])
    lo, hi = np.percentile(bd_, [2.5, 97.5], axis=0)
    rows = []
    for i, r in enumerate(RG):
        rows.append(dict(e=e, r=float(r), q_dev_fed=qq(e, 0, i), **{f'q_dev_{c}': qq(e, j + 1, i) for j, c in enumerate(CEN)},
                         nb_fed=float(fed[i]), nb_avg_local=float(avg[i]), nb_diff=float(dpt[i]), nb_diff_lo=float(lo[i]), nb_diff_hi=float(hi[i]),
                         per1000_diff=1000 * float(dpt[i]), per1000_lo=1000 * float(lo[i]), per1000_hi=1000 * float(hi[i])))
    df = pd.DataFrame(rows); allrows.append(df)
    if e == 1.0:
        gate = dict(q_dev_fed_equal=bool((df.q_dev_fed.values == v95.q_dev_fed.values).all()),
                    q_dev_locals_equal=bool(all((df[f'q_dev_{c}'].values == v95[f'q_dev_{c}'].values).all() for c in CEN)),
                    point_max_absdiff=float(np.abs(df.nb_diff.values - v95.nb_diff.values).max()),
                    lo_max_absdiff=float(np.abs(df.nb_diff_lo.values - v95.nb_diff_lo.values).max()),
                    hi_max_absdiff=float(np.abs(df.nb_diff_hi.values - v95.nb_diff_hi.values).max()))
        gate['passed'] = bool(gate['q_dev_fed_equal'] and gate['q_dev_locals_equal'] and max(gate['point_max_absdiff'], gate['lo_max_absdiff'], gate['hi_max_absdiff']) <= 1e-12)
        res['gate_e1_vs_v95_C4'] = gate; print('gate e=1 vs v95 C4', gate, flush=True)
    pos = RG[lo > 0]
    contig = bool(len(pos) and len(pos) == ((RG >= pos.min()) & (RG <= pos.max())).sum())
    im = int(dpt.argmax())
    fed_stop = RG[QSTAR[e][0] == 0]; neither = RG[(QSTAR[e] == 0).all(0)]; loc_stop = RG[(QSTAR[e][1:] == 0).all(0)]
    res['by_e'][str(e)] = dict(
        r_where_lower_end_above_0=dict(min=float(pos.min()) if len(pos) else None, max=float(pos.max()) if len(pos) else None,
                                       n_points=int(len(pos)), contiguous=contig),
        largest_gain=dict(per1000=1000 * float(dpt[im]), ci_per1000=[1000 * float(lo[im]), 1000 * float(hi[im])], at_r=float(RG[im]),
                          q_dev_fed=qq(e, 0, im), q_dev_local=[qq(e, j + 1, im) for j in range(len(CEN))]),
        r_fed_stops_list=float(fed_stop.min()) if len(fed_stop) else None,
        r_all_locals_stop=float(loc_stop.min()) if len(loc_stop) else None,
        r_no_arm_runs_a_list=float(neither.min()) if len(neither) else None)
pd.concat(allrows).to_csv(os.path.join(OUT, 'd4_netbenefit_e.csv'), index=False)
res['runtime_s'] = round(time.time() - T0, 1); res['cpu_s'] = cpu()
dump('d4_netbenefit_e.json', res)
print(json.dumps(res, indent=1))
