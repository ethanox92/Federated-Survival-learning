from common import *
from scipy.special import log_ndtr
T0 = time.time()
D = load_drives(); n = len(D)
mod = D.model0.values; MODS = sorted(np.unique(mod)); M = len(MODS); mi = np.searchsorted(MODS, mod)
age = D.age0.values; t, e, a = use1.full(D)
BW = 30.0; bins = np.floor(age / BW).astype(int); nb = bins.max() + 1
Hst = np.zeros((M, nb))
np.add.at(Hst, (mi, bins), 1.0); Pst = Hst / Hst.sum(1, keepdims=True)
OVL = np.array([[np.minimum(Pst[i], Pst[j]).sum() for j in range(M)] for i in range(M)])
SUP = (OVL >= 0.2) & ~np.eye(M, dtype=bool)
ALLOW = SUP | np.eye(M, dtype=bool)
CP = np.zeros((M, M))
for f in range(5):
    te = np.where(D.fold.values == f)[0]; K = lib.AgeC(t[te], e[te], a[te])
    oh = np.zeros((len(te), M)); oh[np.arange(len(te)), mi[te]] = 1
    np.add.at(CP, mi[te][K.ev], K.comp @ oh)
CPu = CP + CP.T; np.fill_diagonal(CPu, np.diag(CP)); TOT = CP.sum()
print('comparable pairs total', TOT, 'supported model pairs', int(SUP.sum() // 2), 'of', M * (M - 1) // 2, flush=True)

R1 = load_npz(F_U1); KEYS = ['fed'] + [f'one_{c}' for c in CEN]
meta = json.load(open(META))
fb = {(L['fold'], L['arm'][4:]) for L in meta['use1_dd90']['log'] if L.get('chance')}
keep = np.array([[(f, c) not in fb for c in CEN] for f in range(5)], float)


def pm(te, ev):
    return ALLOW[mi[te][ev]][:, mi[te]].astype(np.float64)


def summ(Cf):
    fed = Cf[:, :, 0].mean(1); loc = Cf[:, :, 1:]
    avg = loc.mean(2).mean(1); avg_nf = ((loc * keep).sum(2) / keep.sum(1)).mean(1)
    return dict(fed=fed, avg=avg, avg_nofallback=avg_nf, diff=fed - avg, diff_nofallback=fed - avg_nf)


ptR = summ(fold_C(D, R1, KEYS, pairmask=pm)); ptA = summ(fold_C(D, R1, KEYS))
assert abs(ptA['fed'][0] - 0.5995119331016406) < 1e-9 and abs(ptA['avg'][0] - 0.5437190415126052) < 1e-12
PARTS = os.path.join(OUT, 'd5_boot_parts'); os.makedirs(PARTS, exist_ok=True)
W = None
for c0 in range(0, B_DRAWS, 200):
    fn = os.path.join(PARTS, f'd5_{c0:04d}.npy')
    if not os.path.exists(fn):
        if W is None:
            W = strat_boot_u8(D.dc0.values, B_DRAWS, SEED_U1)
        np.save(fn + '.tmp.npy', np.stack([fold_C(D, R1, KEYS, W=W[c0:c0 + 200].astype(np.float32), pairmask=pm),
                                           fold_C(D, R1, KEYS, W=W[c0:c0 + 200].astype(np.float32))]))
        os.replace(fn + '.tmp.npy', fn)
    print('draws', c0 + 200, round(time.time() - T0), 's', flush=True)
del W
Z = np.concatenate([np.load(os.path.join(PARTS, f'd5_{c0:04d}.npy')) for c0 in range(0, B_DRAWS, 200)], axis=1)
bR = summ(Z[0]); bA = summ(Z[1])
rec = json.load(open(F_BOOT1))['use1_dd90_harrell']
rep = float(np.abs(bA['fed'] - np.array(rec['pooled']['boot'])).max())
print('record Use 1 bootstrap (pooled = fed) reproduced, max |diff|', rep, flush=True)

rep_rows = D.groupby('model0').head(1).set_index('model0').loc[MODS].reset_index()
hold = pd.Categorical(D.dc0.values, categories=CEN).codes


def probs(mu, s, astar):
    la = log_ndtr(-(np.log(astar) - mu) / s); lb = log_ndtr(-(np.log(astar + 181.0) - mu) / s)
    return -np.expm1(lb - la)


MU = {}
for f in range(5):
    tr = np.where(D.fold.values != f)[0]
    mu, th, _ = use1.fit_arm(D.iloc[tr], np.ones(len(tr)), rep_rows, 90, P['use1']['lam'], holder=hold[tr])
    assert np.abs(th - np.array(meta['use1_dd90']['theta_fed'][str(f)])).max() == 0
    MU[('fed', f)] = (mu, np.exp(th[-1]))
    _, etr = use1.labels(D.iloc[tr], 90)
    for j, c in enumerate(CEN):
        m = hold[tr] == j
        if etr[m].sum() < 10:
            MU[(c, f)] = None; continue
        mu, th, _ = use1.fit_arm(D.iloc[tr[m]], np.ones(m.sum()), rep_rows, 90, P['use1']['lam'])
        MU[(c, f)] = (mu, np.exp(th[-1]))
pairs = [(i, j) for i in range(M) for j in range(i + 1, M) if SUP[i, j]]
rows = []; CORR = np.zeros((len(pairs), 1 + len(CEN))); CORR_NF = np.full((len(pairs), 1 + len(CEN)), np.nan)
for p, (i, j) in enumerate(pairs):
    both = (Hst[i] > 0) & (Hst[j] > 0)
    sel = ((mi == i) | (mi == j)) & both[bins]
    astar = float(np.median(age[sel]))
    obs = []
    for k in (i, j):
        w_ = (mi == k) & (np.abs(age - astar) <= 90)
        Sv = lib.Surv(D.exit_day.values[w_].astype(float), D.event.values[w_].astype(float))
        obs.append((int(w_.sum()), int(D.event.values[w_].sum()), float(Sv.km_event(np.ones(w_.sum()), 181.0)[0])))
    so = np.sign(obs[0][2] - obs[1][2])
    row = dict(model_a=MODS[i], model_b=MODS[j], ovl=float(OVL[i, j]), a_star_days=astar, a_star_years=astar / 365.25,
               n_window_a=obs[0][0], fail_window_a=obs[0][1], km181_a=obs[0][2], n_window_b=obs[1][0], fail_window_b=obs[1][1], km181_b=obs[1][2])
    for col, arm in enumerate(['fed'] + CEN):
        cs = []; cs_nf = []; pa_l = []; pb_l = []
        for f in range(5):
            v = MU[(arm, f)]
            if v is None:
                cs.append(0.5); continue
            pa, pb = probs(v[0][i], v[1], astar), probs(v[0][j], v[1], astar); pa_l.append(pa); pb_l.append(pb)
            sp = np.sign(pa - pb); c_ = 0.5 if (sp == 0 or so == 0) else float(sp == so)
            cs.append(c_); cs_nf.append(c_)
        CORR[p, col] = np.mean(cs); CORR_NF[p, col] = np.mean(cs_nf) if cs_nf else np.nan
        row[f'p181_a_{arm}'] = float(np.mean(pa_l)) if pa_l else None; row[f'p181_b_{arm}'] = float(np.mean(pb_l)) if pb_l else None
        row[f'correct_{arm}'] = float(CORR[p, col])
    rows.append(row)
PT = pd.DataFrame(rows); PT.to_csv(os.path.join(OUT, 'd5_horizon_pairs.csv'), index=False)


def shares(idx_pairs_w):
    if not idx_pairs_w:
        return np.nan, np.nan, np.nan
    ii = np.array([x[0] for x in idx_pairs_w]); ww = np.array([x[1] for x in idx_pairs_w], float)
    fed = (CORR[ii, 0] * ww).sum() / ww.sum()
    loc = (CORR[ii, 1:] * ww[:, None]).sum(0) / ww.sum()
    nf = np.array([np.nansum(CORR_NF[ii, 1 + c] * ww) / ww[~np.isnan(CORR_NF[ii, 1 + c])].sum() for c in range(len(CEN))])
    return fed, loc.mean(), nf.mean()


pidx = {pr: k for k, pr in enumerate(pairs)}
pt2 = shares([(k, 1) for k in range(len(pairs))])
rng = np.random.default_rng(20261103); bs2 = []
for b in range(B_DRAWS):
    dr = rng.integers(0, M, M); cnt = np.bincount(dr, minlength=M)
    lst = [(pidx[(i, j)], cnt[i] * cnt[j]) for (i, j) in pairs if cnt[i] and cnt[j]]
    bs2.append(shares(lst))
bs2 = np.array(bs2); okb = ~np.isnan(bs2[:, 0])
allp = []
for i in range(M):
    for j in range(i, M):
        allp.append(dict(model_a=MODS[i], model_b=MODS[j], n_a=int((mi == i).sum()), n_b=int((mi == j).sum()),
                         median_entry_age_a_days=float(np.median(age[mi == i])), median_entry_age_b_days=float(np.median(age[mi == j])),
                         ovl=float(OVL[i, j]) if i != j else 1.0, comparable_pairs=float(CPu[i, j]), share_of_comparable=float(CPu[i, j] / TOT),
                         supported=bool(SUP[i, j]) if i != j else True))
PTab = pd.DataFrame(allp); PTab.to_csv(os.path.join(OUT, 'd5_pair_table.csv'), index=False)
cross_sup = PTab[(PTab.model_a != PTab.model_b) & PTab.supported].comparable_pairs.sum() / TOT
cross_uns = PTab[(PTab.model_a != PTab.model_b) & ~PTab.supported].comparable_pairs.sum() / TOT
same = PTab[PTab.model_a == PTab.model_b].comparable_pairs.sum() / TOT
res = dict(post_hoc=True, protocol='model_comparisons/protocol.md D5',
           settings=dict(bin_days=BW, support_rule='OVL >= 0.2', B=B_DRAWS, seed_drives=SEED_U1, seed_models=20261103, window_days=90, horizon_days=181),
           counts=dict(models=M, model_pairs=M * (M - 1) // 2, supported_model_pairs=len(pairs), comparable_pairs_total=float(TOT),
                       share_comparable_same_model=float(same), share_comparable_supported_cross=float(cross_sup), share_comparable_unsupported_cross=float(cross_uns),
                       record_boot_reproduction_max_absdiff=rep),
           restricted_C=dict(fed=dict(point=float(ptR['fed'][0]), ci=ci(bR['fed'])), avg_centre=dict(point=float(ptR['avg'][0]), ci=ci(bR['avg'])),
                             fed_minus_avg=dict(point=float(ptR['diff'][0]), ci=ci(bR['diff'])),
                             avg_centre_nofallback=dict(point=float(ptR['avg_nofallback'][0]), ci=ci(bR['avg_nofallback'])),
                             fed_minus_avg_nofallback=dict(point=float(ptR['diff_nofallback'][0]), ci=ci(bR['diff_nofallback']))),
           all_pairs_C_record=dict(fed_minus_avg=dict(point=float(ptA['diff'][0]), ci=ci(bA['diff'])),
                                   fed_minus_avg_nofallback=dict(point=float(ptA['diff_nofallback'][0]), ci=ci(bA['diff_nofallback']))),
           horizon_check=dict(n_supported_pairs=len(pairs),
                              fed_share=dict(point=float(pt2[0]), ci=ci(bs2[okb, 0])), avg_centre_share=dict(point=float(pt2[1]), ci=ci(bs2[okb, 1])),
                              fed_minus_avg=dict(point=float(pt2[0] - pt2[1]), ci=ci(bs2[okb, 0] - bs2[okb, 1])),
                              avg_centre_share_nofallback=dict(point=float(pt2[2]), ci=ci(bs2[okb, 2])),
                              fed_minus_avg_nofallback=dict(point=float(pt2[0] - pt2[2]), ci=ci(bs2[okb, 0] - bs2[okb, 2])),
                              per_centre_share={c: float(CORR[:, 1 + k].mean()) for k, c in enumerate(CEN)},
                              draws_with_no_supported_pair=int((~okb).sum())),
           files=dict(pair_table='out/d5_pair_table.csv', horizon_pairs='out/d5_horizon_pairs.csv'))
res['runtime_s'] = round(time.time() - T0, 1); res['cpu_s'] = cpu()
dump('d5_entry_age.json', res)
print(json.dumps(res, indent=1)); print(PT[['model_a', 'model_b', 'ovl', 'a_star_years', 'km181_a', 'km181_b', 'correct_fed'] + [f'correct_{c}' for c in CEN]].to_string())
