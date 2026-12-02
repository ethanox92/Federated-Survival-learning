from common import *
T0 = time.time()
D = load_drives(); n = len(D); dcD = D.dc0.values
hold = pd.Categorical(dcD, categories=CEN).codes
FITS = os.path.join(OUT, 'd8_fits'); os.makedirs(FITS, exist_ok=True)
meta = json.load(open(META))
fb = {(L['fold'], L['arm'][4:]) for L in meta['use1_dd90']['log'] if L.get('chance')}
f1 = os.path.join(FITS, 'use1_loco.npy')
if not os.path.exists(f1):
    r = np.full(n, np.nan); log = []
    for j, c in enumerate(CEN):
        for f in range(5):
            tr = np.where((D.fold.values != f) & (hold != j))[0]; te = np.where((D.fold.values == f) & (hold == j))[0]
            info = {}
            mu, th, info = use1.fit_arm(D.iloc[tr], np.ones(len(tr)), D.iloc[te], 90, P['use1']['lam'], holder=hold[tr])
            r[te] = -mu; log.append(dict(centre=c, fold=f, **info))
    np.save(f1, r); json.dump(log, open(os.path.join(FITS, 'use1_loco_log.json'), 'w'), indent=0)
    print('use1 LOCO fits', round(time.time() - T0), 's', flush=True)
R1L = np.load(f1)
S = None
f2 = os.path.join(FITS, 'use2_loco.npz')
if not os.path.exists(f2):
    S = use2.build(D, L30, P['use2']['features']); X = np.hstack([S['Xc'], S['Xr']]); nC = len(S['t'])
    out = {}; lams = {}
    for j, c in enumerate(CEN):
        fn = os.path.join(FITS, f'use2_loco_{c}.npz')
        if not os.path.exists(fn):
            r = np.full(nC, np.nan); rf = np.full(nC, np.nan); lj = {}
            for f in range(5):
                tr = np.where((S['fold'] != f) & (S['hold'] != j))[0]; te = np.where((S['fold'] == f) & (S['hold'] == j))[0]
                o, lam, Bs = use2.tuned(X[tr], X[te], S['t'][tr], S['e'][tr], S['a'][tr], np.ones(len(tr)), S['inner'][tr],
                                        S['hold'][tr], False, P['use2']['fixed_ridge'])
                r[te] = lib.cond_risk(o['tuned'], Bs, S['a'][te], S['H']); rf[te] = lib.cond_risk(o['fixed'], Bs, S['a'][te], S['H'])
                lj[f] = lam
            np.savez(fn, tuned=r, fixed=rf, lams=np.array([lj[f] for f in range(5)]))
            print('use2 LOCO', c, lj, round(time.time() - T0), 's', flush=True)
        z = np.load(fn); out[f'{c}|tuned'] = z['tuned']; out[f'{c}|fixed'] = z['fixed']; out[f'{c}|lams'] = z['lams']
    np.savez(f2, **out)
Z2 = load_npz(f2)
C_ = use2.at_risk(D, L30); dcC = C_.dc0.values
if S is not None:
    assert (S['D'].serial_number.values == C_.serial_number.values).all()
T, E, H = (C_.exit_day.values - L30).astype(float), C_.event.values.astype(float), float(use2.END - L30)
R2L = np.full(len(T), -1.0)
for c in CEN:
    m = dcC == c; assert not np.isnan(Z2[f'{c}|tuned'][m]).any(); R2L[m] = Z2[f'{c}|tuned'][m]
FC = FastCap(T, E, C_.fold.values, H, C_)
R2 = load_npz(F_U2)
ORD = {k: FC.orders(R2[k]) for k in ['fed|tuned'] + ONE}; ORD['loco'] = FC.orders(R2L)


def cap_all(w):
    out = np.zeros((len(CEN), 4))
    for j, c in enumerate(CEN):
        wm = w * (dcC == c)
        cp = lambda k: FC.cap(FC.sel(ORD[k], wm, BUD), wm)[0]
        out[j] = [cp('loco'), np.mean([cp(f'one_{o}|tuned') for o in CEN if o != c]), cp(f'one_{c}|tuned'), cp('fed|tuned')]
    return out


cp1 = cap_all(np.ones(len(T)))
print('capture point (loco, avg other, own, fed)\n', np.round(cp1, 4), flush=True)
PARTS = os.path.join(OUT, 'd8_boot_parts'); os.makedirs(PARTS, exist_ok=True)
fn = os.path.join(PARTS, 'cap.npy')
if not os.path.exists(fn):
    W = strat_boot_u8(dcC, B_DRAWS, SEED_U2)
    np.save(fn + '.tmp.npy', np.array([cap_all(W[i].astype(float)) for i in range(B_DRAWS)])); os.replace(fn + '.tmp.npy', fn); del W
BC = np.load(fn)
print('capture boot done', round(time.time() - T0), 's', flush=True)
R1 = load_npz(F_U1); RR = {'loco': R1L, 'fed': R1['fed'], **{f'one_{c}': R1[f'one_{c}'] for c in CEN}}
KEYS = ['loco', 'fed'] + [f'one_{c}' for c in CEN]


def rank_all(W):
    B = 1 if W is None else W.shape[0]; out = np.full((B, len(CEN), 5, len(KEYS)), np.nan)
    for j, c in enumerate(CEN):
        out[:, j] = fold_C(D, RR, KEYS, W=W, mask=(dcD == c))
    return out


with np.errstate(invalid='ignore', divide='ignore'):
    rk1 = rank_all(None)
    fnr = os.path.join(PARTS, 'rank.npy')
    if not os.path.exists(fnr):
        W = strat_boot_u8(dcD, B_DRAWS, SEED_U1); parts = []
        for c0 in range(0, B_DRAWS, 200):
            parts.append(rank_all(W[c0:c0 + 200].astype(np.float32)).astype(np.float32)); print('rank draws', c0 + 200, round(time.time() - T0), 's', flush=True)
        np.save(fnr + '.tmp.npy', np.concatenate(parts)); os.replace(fnr + '.tmp.npy', fnr); del W
    BR = np.load(fnr).astype(float)
keepf = np.array([[(f, c) not in fb for c in CEN] for f in range(5)])


def rank_summ(x, nofb):
    m = lambda v: np.nanmean(v, axis=-1)
    out = np.zeros(x.shape[:2] + (4,))
    for j, c in enumerate(CEN):
        xs = x[:, j]
        loco = m(xs[:, :, 0]); fed = m(xs[:, :, 1])
        oth = []
        for o in CEN:
            if o == c:
                continue
            v = xs[:, :, 2 + CEN.index(o)]
            if nofb:
                v = np.where(keepf[:, CEN.index(o)][None, :], v, np.nan)
            oth.append(v)
        oth = np.stack(oth, 2)
        avg_o = np.nanmean(np.nanmean(oth, 2), 1)
        own = xs[:, :, 2 + j]
        if nofb:
            own = np.where(keepf[:, j][None, :], own, np.nan)
        out[:, j] = np.stack([loco, avg_o, m(own), fed], 1)
    return out


t, e, a = use1.full(D)
shareD = np.array([(dcD == c).mean() for c in CEN]); shareC = np.array([(dcC == c).mean() for c in CEN])
evH = (E == 1) & (T <= H)


def contrasts(pt, bs, share):
    res = {}
    defs = {'loco_minus_avg_other': (0, 1), 'loco_minus_own': (0, 2), 'fullfed_minus_loco': (3, 0)}
    for nm, (x, y) in defs.items():
        dp = pt[:, x] - pt[:, y]; db = bs[:, :, x] - bs[:, :, y]
        ok = ~np.isnan(dp)
        r = {c: dict(point=float(dp[j]), ci=ci(db[:, j])) for j, c in enumerate(CEN)}
        for wn, wv in (('unweighted_mean', np.ones(len(CEN))), ('size_weighted_mean', share.copy())):
            wv = wv * ok; wv = wv / wv.sum()
            r[wn] = dict(point=float(np.nansum(dp * wv)), ci=ci(np.nansum(db * wv, 1)))
        res[nm] = r
    return res


with np.errstate(invalid='ignore'):
    rpt = rank_summ(rk1, False)[0]; rbs = rank_summ(BR, False)
    rpt_nf = rank_summ(rk1, True)[0]; rbs_nf = rank_summ(BR, True)
loco_log = json.load(open(os.path.join(FITS, 'use1_loco_log.json')))
res = dict(post_hoc=True, protocol='model_comparisons/protocol.md D8',
           settings=dict(B=B_DRAWS, seed_ranking=SEED_U1, seed_capture=SEED_U2, budget=BUD, lam_use1=P['use1']['lam'],
                         use2_ridge='record federated inner 3-fold CV over the record grid, on the four centres\' training drives',
                         use2_loco_lams={c: Z2[f'{c}|lams'].tolist() for c in CEN},
                         use1_loco_fit_ok=all(L.get('ok', False) for L in loco_log)),
           ranking=dict(values={c: dict(zip(['loco', 'avg_other_centres', 'own', 'full_fed'], rpt[j].tolist()),
                                        drives=int((dcD == c).sum()), failures=int(e[dcD == c].sum())) for j, c in enumerate(CEN)},
                        contrasts=contrasts(rpt, rbs, shareD),
                        contrasts_no_fallback=contrasts(rpt_nf, rbs_nf, shareD)),
           capture=dict(values={c: dict(zip(['loco', 'avg_other_centres', 'own', 'full_fed'], cp1[j].tolist()),
                                        candidates=int((dcC == c).sum()), failures_by_day181=int((evH & (dcC == c)).sum())) for j, c in enumerate(CEN)},
                        contrasts=contrasts(cp1, BC, shareC)))
lo = res['ranking']['contrasts']['loco_minus_avg_other']['unweighted_mean']['ci'][0]
res['reading_rule'] = dict(rule='mean LOCO - (i) ranking contrast lower end > 0 (unweighted mean over centres)', lower_end=lo,
                           verdict='federation of other operators transfers to a new operator' if lo > 0 else 'transfer not shown',
                           size_weighted_lower_end=res['ranking']['contrasts']['loco_minus_avg_other']['size_weighted_mean']['ci'][0])
res['checks'] = dict(own_capture_equals_record_within={c: float(abs(cp1[j, 2] - json.load(open(RECORD_BOOT2))[f'use2_within_{c}'][f'one_{c}|tuned']['point'])) for j, c in enumerate(CEN)})
res['runtime_s'] = round(time.time() - T0, 1); res['cpu_s'] = cpu()
dump('d8_loco.json', res)
print(json.dumps(res, indent=1))
