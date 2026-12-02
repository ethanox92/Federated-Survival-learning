from common import *
T0 = time.time()
NB = 1000
G = np.round(np.arange(0, 5.0001, 0.05), 2); NG = len(G); i1 = int(np.where(G == 1.0)[0][0])
D = load_drives(); S = outcome_S(D); C = S['D']; del D
T, E, H = S['T'], S['e'], S['H']; N = len(T)
FC = FastCap(T, E, S['fold'], H, C)
R2 = load_npz(F_U2); ARMS = ['fed|tuned'] + ONE
ORD = {k: FC.orders(R2[k]) for k in ARMS}; del R2
uT, inv = np.unique(T, return_inverse=True); iH = np.searchsorted(uT, H, side='right') - 1
cens = (E == 0) & (T < H); evH = (E == 1) & (T <= H)
ci_ = np.where(cens)[0]
mod = C.model0.values; MODS = sorted(np.unique(mod))
nf_mod = {m: int((evH & (mod == m)).sum()) for m in MODS}
own_ok = {m: nf_mod[m] >= 5 for m in MODS}
print('candidates', N, 'early leavers', len(ci_), 'failures by H', int(evH.sum()), flush=True)
print('failures by H per model', nf_mod, flush=True)


def km_s(wm):
    d = np.bincount(inv, wm * E, len(uT)); c = np.bincount(inv, wm, len(uT)); Y = np.cumsum(c[::-1])[::-1]
    return np.cumprod(np.where(Y > 0, 1 - d / np.where(Y > 0, Y, 1), 1.0))


def qvec(w):
    def qq(s, idx):
        FH = 1 - s[iH]; Fc = 1 - s[inv[idx]]; return (FH - Fc) / np.maximum(1 - Fc, 1e-12)
    s_all = km_s(w); q_all = qq(s_all, ci_)
    q_mod = q_all.copy()
    for m in MODS:
        if own_ok[m]:
            j = mod[ci_] == m
            if j.any():
                q_mod[j] = qq(km_s(w * (mod == m)), ci_[j])
    return q_mod, q_all


def sat(wv, q):
    if len(q) == 0:
        return np.zeros(NG)
    return (wv[None, :] * np.minimum(1.0, G[:, None] * q[None, :])).sum(1)


def caps(w, q):
    lists = {k: FC.sel(ORD[k], w, BUD) for k in ARMS}
    on = lists['fed|tuned'][ci_]; wc = w[ci_]
    off_all = sat(wc[~on], q[~on]); on_all = sat(wc[on], q[on])
    den = float((w * evH).sum()) + on_all[:, None] + off_all[None, :]
    out = np.zeros((len(ARMS), NG, NG))
    for j, k in enumerate(ARMS):
        L_ = lists[k]; inl = L_[ci_]
        num = float((w * evH * L_).sum()) + sat(wc[on & inl], q[on & inl])[:, None] + sat(wc[~on & inl], q[~on & inl])[None, :]
        out[j] = num / den
    return out, lists


def extreme(w, lists, mode):
    on = lists['fed|tuned']
    if mode == 'off_b0':
        x = cens & ~on
    else:
        x = cens
    den = float((w * evH).sum() + (w * x).sum())
    return np.array([float((w * evH * lists[k]).sum() + (w * x * lists[k]).sum()) / den for k in ARMS])


def extreme_b1(w, lists, q):
    on = lists['fed|tuned']; onc = on[ci_]; wc = w[ci_]
    den = float((w * evH).sum() + (w * (cens & ~on)).sum() + (wc[onc] * np.minimum(1, q[onc])).sum())
    out = []
    for k in ARMS:
        L_ = lists[k]; inl = L_[ci_]
        out.append(float((w * evH * L_).sum() + (w * (cens & ~on) * L_).sum() + (wc[onc & inl] * np.minimum(1, q[onc & inl])).sum()) / den)
    return np.array(out)


w1 = np.ones(N); qm1, qa1 = qvec(w1)
CPm, lists1 = caps(w1, qm1); CPa, _ = caps(w1, qa1)
km = np.array([FC.cap(lists1[k], w1)[0] for k in ARMS])
BEST = int(np.argmax(CPm[1:, i1, i1])); BESTa = int(np.argmax(CPa[1:, i1, i1]))
print('best centre at (1,1): primary', CEN[BEST], 'sensitivity', CEN[BESTa], flush=True)
dg = np.arange(NG)


def contrasts(cp, best):
    loc_d = cp[1:, dg, dg]
    return dict(avg=cp[0] - cp[1:].mean(0), best_fixed=cp[0, dg, dg] - loc_d[best], best_each=cp[0, dg, dg] - loc_d.max(0),
                best_each_id=loc_d.argmax(0))


PT = {'primary': contrasts(CPm, BEST), 'sensitivity': contrasts(CPa, BESTa)}
mono = {v: dict(decreasing_in_a=bool((np.diff(PT[v]['avg'], axis=1) <= 1e-12).all()),
                increasing_in_b=bool((np.diff(PT[v]['avg'], axis=0) >= -1e-12).all())) for v in PT}
EXM = {'off_b0': extreme(w1, lists1, 'off_b0'), 'off_b1': extreme_b1(w1, lists1, qm1), 'all': extreme(w1, lists1, 'all')}
print('point (1,1) primary', PT['primary']['avg'][i1, i1], 'sens', PT['sensitivity']['avg'][i1, i1], 'KM', km[0] - km[1:].mean(), flush=True)

PARTS = os.path.join(OUT, 'd1_boot_parts'); os.makedirs(PARTS, exist_ok=True)
W = strat_boot_u8(C.dc0.values, NB, SEED_U2)
CH = 100
for c0 in range(0, NB, CH):
    fn = os.path.join(PARTS, f'd1_{c0:04d}.npz')
    if not os.path.exists(fn):
        acc = {f'{v}_{x}': [] for v in ('primary', 'sensitivity') for x in ('avg', 'best_fixed', 'best_each')}
        acc['k11_primary'] = []; acc['ext'] = []
        for i in range(c0, c0 + CH):
            w = W[i].astype(float); qm, qa = qvec(w)
            for v, q, best in (('primary', qm, BEST), ('sensitivity', qa, BESTa)):
                cp, lists = caps(w, q); ct = contrasts(cp, best)
                acc[f'{v}_avg'].append(ct['avg'].astype(np.float32)); acc[f'{v}_best_fixed'].append(ct['best_fixed'])
                acc[f'{v}_best_each'].append(cp[0, dg, dg] - cp[1:, dg, dg][PT[v]['best_each_id'], dg])
                if v == 'primary':
                    acc['k11_primary'].append(cp[:, i1, i1])
                    acc['ext'].append(np.stack([extreme(w, lists, 'off_b0'), extreme_b1(w, lists, qm), extreme(w, lists, 'all')]))
        np.savez(fn + '.tmp.npz', **{k: np.array(v) for k, v in acc.items()}); os.replace(fn + '.tmp.npz', fn)
    print('draws', c0 + CH, round(time.time() - T0), 's', flush=True)
del W
Z = [np.load(os.path.join(PARTS, f'd1_{c0:04d}.npz')) for c0 in range(0, NB, CH)]
BS = {k: np.concatenate([z[k] for z in Z]).astype(float) for k in Z[0].files}


def cross(v):
    idx = np.where(v <= 0)[0]
    if len(idx) == 0:
        return None
    i = idx[0]
    if i == 0:
        return 0.0
    return float(G[i - 1] + (G[i] - G[i - 1]) * v[i - 1] / (v[i - 1] - v[i]))


res = dict(post_hoc=True, protocol='model_comparisons/protocol.md D1',
           settings=dict(grid='a, b in 0..5 step 0.05', B=NB, seed=SEED_U2, budget=BUD, H=H,
                         q_primary='KM of the drive\'s own model (all evaluation candidates of that model, list status ignored); models with < 5 failures by H use the all-drive KM (rule fixed on the point data)',
                         q_sensitivity='all-drive KM', factor='min(1, m_i q_i), m_i = a off the federated 2% list, b on it, same in every arm',
                         capture='(observed list failures + sum_list min(1, m q)) / (observed failures + sum_all min(1, m q)); counts weighted by bootstrap counts',
                         interval='fixed-prediction bootstrap percentile 2.5 / 97.5, lists, KMs and q re-estimated per draw'),
           counts=dict(candidates=int(N), early_leavers=int(cens.sum()), early_leavers_on_fed_list=int((cens & lists1['fed|tuned']).sum()),
                       failures_by_H=int(evH.sum()), failures_by_H_per_model=nf_mod,
                       models_with_own_KM=[m for m in MODS if own_ok[m]], models_using_all_drive_KM=[m for m in MODS if not own_ok[m]]),
           checks=dict(monotonicity=mono,
                       record_km_capture=dict(zip(ARMS, km.tolist())),
                       d1_expected_capture_11_primary=dict(zip(ARMS, CPm[:, i1, i1].tolist())),
                       d1_expected_capture_11_sensitivity=dict(zip(ARMS, CPa[:, i1, i1].tolist())),
                       km_contrast=float(km[0] - km[1:].mean())),
           variants={})
for v in ('primary', 'sensitivity'):
    pt = PT[v]; BA = BS[f'{v}_avg']; LO = np.percentile(BA, 2.5, axis=0); HI = np.percentile(BA, 97.5, axis=0)
    BF = BS[f'{v}_best_fixed']; BE = BS[f'{v}_best_each']
    LOF, HIF = np.percentile(BF, [2.5, 97.5], axis=0); LOE, HIE = np.percentile(BE, [2.5, 97.5], axis=0)
    rows = [dict(b_on_list=float(b), a_point_zero=cross(pt['avg'][ib]), a_lower_zero=cross(LO[ib]),
                 contrast_at_a1=float(pt['avg'][ib, i1]), lower_at_a1=float(LO[ib, i1])) for ib, b in enumerate(G)]
    tab = pd.DataFrame(rows); tab.to_csv(os.path.join(OUT, f'd1_boundary_avg_{v}.csv'), index=False)
    diag = pd.DataFrame(dict(a_eq_b=G, fed_minus_avg=np.diag(pt['avg']), lo=np.diag(LO), hi=np.diag(HI),
                             fed_minus_best_fixed=pt['best_fixed'], best_fixed_lo=LOF, best_fixed_hi=HIF,
                             fed_minus_best_each=pt['best_each'], best_each_lo=LOE, best_each_hi=HIE,
                             best_each_centre=[CEN[i] for i in pt['best_each_id']]))
    diag.to_csv(os.path.join(OUT, f'd1_diagonal_{v}.csv'), index=False)
    np.savez_compressed(os.path.join(OUT, f'd1_grids_{v}.npz'), G=G, point_avg=pt['avg'], lo_avg=LO, hi_avg=HI)
    best = BEST if v == 'primary' else BESTa
    res['variants'][v] = dict(
        fed_minus_avg=dict(at_11=dict(point=float(pt['avg'][i1, i1]), ci=[float(LO[i1, i1]), float(HI[i1, i1])]),
                           grid_min=dict(point=float(pt['avg'].min()), at_b_a=[float(G[x]) for x in np.unravel_index(pt['avg'].argmin(), pt['avg'].shape)]),
                           grid_max=float(pt['avg'].max()), lower_min=dict(value=float(LO.min()), at_b_a=[float(G[x]) for x in np.unravel_index(LO.argmin(), LO.shape)]),
                           corner_a5_b0=dict(point=float(pt['avg'][0, -1]), ci=[float(LO[0, -1]), float(HI[0, -1])]),
                           corner_a0_b5=dict(point=float(pt['avg'][-1, 0]), ci=[float(LO[-1, 0]), float(HI[-1, 0])]),
                           point_zero_exists=bool((pt['avg'] <= 0).any()), lower_zero_exists=bool((LO <= 0).any()),
                           min_a_point_zero_over_b=(float(np.nanmin([x for x in tab.a_point_zero if x is not None])) if (pt['avg'] <= 0).any() else None),
                           min_a_lower_zero_over_b=(float(np.nanmin([x for x in tab.a_lower_zero if x is not None])) if (LO <= 0).any() else None),
                           diagonal_point_zero=cross(np.diag(pt['avg'])), diagonal_lower_zero=cross(np.diag(LO))),
        fed_minus_best_diagonal=dict(best_centre=CEN[best], at_11=dict(point=float(pt['best_fixed'][i1]), ci=[float(LOF[i1]), float(HIF[i1])]),
                                     range_point=[float(pt['best_fixed'].min()), float(pt['best_fixed'].max())],
                                     point_zero_a=cross(pt['best_fixed']), lower_zero_a=cross(LOF),
                                     at_a0=dict(point=float(pt['best_fixed'][0]), ci=[float(LOF[0]), float(HIF[0])]),
                                     at_a5=dict(point=float(pt['best_fixed'][-1]), ci=[float(LOF[-1]), float(HIF[-1])]),
                                     each_a_best_centres=sorted(set(CEN[i] for i in pt['best_each_id'])),
                                     each_a_point_zero=cross(pt['best_each']), each_a_lower_zero=cross(LOE)))
EX = BS['ext']
ext = {}
for j, nm in enumerate(['off_list_all_fail_b0', 'off_list_all_fail_b1', 'all_early_leavers_fail']):
    p = EXM[['off_b0', 'off_b1', 'all'][j]]
    d_avg = EX[:, j, 0] - EX[:, j, 1:].mean(1); d_best = EX[:, j, 0] - EX[:, j, 1 + BEST]
    ext[nm] = dict(fed=float(p[0]), avg=float(p[1:].mean()), fed_minus_avg=dict(point=float(p[0] - p[1:].mean()), ci=ci(d_avg)),
                   fed_minus_best=dict(centre=CEN[BEST], point=float(p[0] - p[1 + BEST]), ci=ci(d_best)))
res['extreme_primary'] = ext
res['runtime_s'] = round(time.time() - T0, 1); res['cpu_s'] = cpu()
dump('d1_tipping.json', res)
print(json.dumps({k: res[k] for k in ('counts', 'checks', 'variants', 'extreme_primary')}, indent=1, default=str))
print('done', res['runtime_s'])
