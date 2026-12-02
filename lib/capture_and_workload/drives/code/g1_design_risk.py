from common import *
from scipy.special import log_ndtr
T0 = time.time()
H = 181.0; MINRISK = 200
D = load_drives(); n = len(D)
mod = D.model0.values; MODS = sorted(np.unique(mod)); M = len(MODS); mi = np.searchsorted(MODS, mod)
age = D.age0.values; t, e, a = use1.full(D); fold = D.fold.values
BW = 30.0; bins = np.floor(age / BW).astype(int); nb = bins.max() + 1
Hst = np.zeros((M, nb)); np.add.at(Hst, (mi, bins), 1.0); Pst = Hst / Hst.sum(1, keepdims=True)
OVL = np.array([[np.minimum(Pst[i], Pst[j]).sum() for j in range(M)] for i in range(M)])
SUP = (OVL >= 0.2) & ~np.eye(M, dtype=bool)
meta = json.load(open(META)); hold = pd.Categorical(D.dc0.values, categories=CEN).codes
rep_rows = D.groupby('model0').head(1).set_index('model0').loc[MODS].reset_index()
ARMS = ['fed'] + CEN

MU = {}
for f in range(5):
    tr = np.where(fold != f)[0]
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
fb = sorted([(c, f) for (c, f), v in MU.items() if v is None])
print('fallback fits', fb, flush=True)
NMF = np.array([[((mi == k) & (fold == f)).sum() for f in range(5)] for k in range(M)], float)


def p_cond(mu, s, a0):
    la = log_ndtr(-(np.log(a0) - mu) / s); lb = log_ndtr(-(np.log(a0 + H) - mu) / s)
    return -np.expm1(lb - la)


def scores(a0):
    out = {}
    for arm in ARMS:
        pf = np.full((5, M), np.nan)
        for f in range(5):
            v = MU[(arm, f)]
            if v is not None:
                pf[f] = p_cond(v[0], v[1], a0)
        ok = ~np.isnan(pf.T)
        w = NMF * ok
        avg = np.where(w.sum(1) > 0, np.nansum(np.nan_to_num(pf.T) * w, 1) / np.maximum(w.sum(1), 1e-300), np.nan)
        out[arm] = (avg, pf)
    return out


def km_cond(k, a0):
    m = mi == k; tt, ee, aa = t[m], e[m], a[m]
    at_risk = int(((aa <= a0) & (tt > a0)).sum())
    ev = np.sort(tt[(ee == 1) & (tt > a0) & (tt <= a0 + H)])
    if len(ev) == 0:
        return 0.0, at_risk, 0
    ut, nd = np.unique(ev, return_counts=True)
    sa, st = np.sort(aa), np.sort(tt)
    nrisk = np.searchsorted(sa, ut, side='left') - np.searchsorted(st, ut, side='left')
    S = np.prod(1 - nd / np.maximum(nrisk, 1))
    return float(1 - S), at_risk, int(len(ev))


def corr(sa, sb, oa, ob):
    if np.isnan(sa) or np.isnan(sb):
        return 0.5
    sp = np.sign(sa - sb); so = np.sign(oa - ob)
    return 0.5 if (sp == 0 or so == 0) else float(sp == so)


def term(i, j, a0):
    oi = km_cond(i, a0); oj = km_cond(j, a0)
    elig = (oi[2] >= 1) and (oj[2] >= 1) and (oi[1] >= MINRISK) and (oj[1] >= MINRISK)
    sc = scores(a0)
    row = dict(model_a=MODS[i], model_b=MODS[j], a0_days=float(a0), a0_years=float(a0) / 365.25, supported=bool(SUP[i, j]),
               ovl=float(OVL[i, j]), km_a=oi[0], risk_a=oi[1], ev_a=oi[2], km_b=oj[0], risk_b=oj[1], ev_b=oj[2], eligible=bool(elig))
    c = []; cf = []
    for arm in ARMS:
        avg, pf = sc[arm]
        c.append(corr(avg[i], avg[j], oi[0], oj[0]))
        cf.append(np.mean([corr(pf[f, i], pf[f, j], oi[0], oj[0]) for f in range(5)]))
        row[f'score_a_{arm}'] = float(avg[i]); row[f'score_b_{arm}'] = float(avg[j]); row[f'correct_{arm}'] = c[-1]
    return row, np.array(c), np.array(cf)


def astar_d5(i, j):
    both = (Hst[i] > 0) & (Hst[j] > 0)
    return float(np.median(age[((mi == i) | (mi == j)) & both[bins]]))


pairs = [(i, j) for i in range(M) for j in range(i + 1, M)]
GRID = sorted({astar_d5(i, j) for (i, j) in pairs if SUP[i, j]})
assert len(GRID) <= 13
rows, TERMS = [], {}
for (i, j) in pairs:
    a0 = astar_d5(i, j) if SUP[i, j] else float(np.median(age[(mi == i) | (mi == j)]))
    row, c, cf = term(i, j, a0); row['set'] = 'primary'; rows.append(row)
    TERMS.setdefault('primary', []).append((i, j, c, cf, row['eligible']))
    if SUP[i, j]:
        TERMS.setdefault('d5_supported', []).append((i, j, c, cf, True))
        TERMS.setdefault('d5_supported_eligible_only', []).append((i, j, c, cf, row['eligible']))
for a0 in GRID:
    for (i, j) in pairs:
        row, c, cf = term(i, j, a0); row['set'] = 'grid'; rows.append(row)
        TERMS.setdefault('grid_all_pairs_all_ages', []).append((i, j, c, cf, row['eligible']))
PT = pd.DataFrame(rows); PT.to_csv(os.path.join(OUT, 'g1_pairs.csv'), index=False)
print('terms built', round(time.time() - T0), 's', flush=True)


def shares(terms, cnt=None, perfold=False):
    tt = [x for x in terms if x[4] and x[0] != x[1]]
    if cnt is not None:
        ww = np.array([cnt[x[0]] * cnt[x[1]] for x in tt], float)
    else:
        ww = np.ones(len(tt))
    if len(tt) == 0 or ww.sum() == 0:
        return None
    C = np.array([x[3] if perfold else x[2] for x in tt])
    s = (C * ww[:, None]).sum(0) / ww.sum()
    return s[0], s[1:].mean(), s[1:]


rng = np.random.default_rng(20261103); DRAW = [np.bincount(rng.integers(0, M, M), minlength=M) for _ in range(B_DRAWS)]
res = dict(post_hoc=True, protocol='capture_and_workload/protocol.md G1 (drives)', horizon_days=H, min_at_risk=MINRISK,
           B=B_DRAWS, seed_models=20261103, models=M, model_pairs=len(pairs), d5_grid_ages_days=GRID,
           fallback_fits=[f'{c}|fold{f}' for c, f in fb], sets={})
for name, terms in TERMS.items():
    for pf in (False, True):
        pt = shares(terms, perfold=pf)
        key = name + ('|per_fold_D5_style' if pf else '')
        if pt is None:
            res['sets'][key] = dict(n_terms_used=0); continue
        bs = [shares(terms, cnt=c, perfold=pf) for c in DRAW]
        ok = [b for b in bs if b is not None]
        fed = np.array([b[0] for b in ok]); avg = np.array([b[1] for b in ok])
        res['sets'][key] = dict(n_terms_total=len(terms), n_terms_used=int(sum(1 for x in terms if x[4])),
                                federated=dict(point=float(pt[0]), ci=ci(fed)), avg_centre=dict(point=float(pt[1]), ci=ci(avg)),
                                fed_minus_avg=dict(point=float(pt[0] - pt[1]), ci=ci(fed - avg)),
                                per_centre={c: float(v) for c, v in zip(CEN, pt[2])},
                                draws_skipped_no_eligible_pair=int(B_DRAWS - len(ok)))
        print(key, json.dumps(res['sets'][key]), flush=True)
res['runtime_s'] = round(time.time() - T0, 1); res['cpu_s'] = cpu()
dump('g1_drives.json', res)
