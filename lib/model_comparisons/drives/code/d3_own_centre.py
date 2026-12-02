from common import *
T0 = time.time(); NB = B_DRAWS
D = load_drives(); S = outcome_S(D); C = S['D']
FC = FastCap(S['T'], S['e'], S['fold'], S['H'], C)
R2 = load_npz(F_U2)
ORD = {k: FC.orders(R2[k]) for k in ['fed|tuned'] + ONE}
evH = (S['e'] == 1) & (S['T'] <= S['H'])
dcC = C.dc0.values; dcD = D.dc0.values
shareC = np.array([(dcC == c).mean() for c in CEN]); shareD = np.array([(dcD == c).mean() for c in CEN])


def cap_all(w):
    out = np.zeros((len(CEN), 2))
    for j, c in enumerate(CEN):
        wm = w * (dcC == c)
        out[j, 0] = FC.cap(FC.sel(ORD['fed|tuned'], wm, BUD), wm)[0]
        out[j, 1] = FC.cap(FC.sel(ORD[f'one_{c}|tuned'], wm, BUD), wm)[0]
    return out


cp1 = cap_all(np.ones(len(C)))
rb = json.load(open(RECORD_BOOT2))
for j, c in enumerate(CEN):
    assert abs(cp1[j, 0] - rb[f'use2_within_{c}']['fed|tuned']['point']) < 1e-12 and abs(cp1[j, 1] - rb[f'use2_within_{c}'][f'one_{c}|tuned']['point']) < 1e-12
PARTS = os.path.join(OUT, 'd3_boot_parts'); os.makedirs(PARTS, exist_ok=True)
fn = os.path.join(PARTS, 'cap.npy')
if not os.path.exists(fn):
    W = strat_boot_u8(dcC, NB, SEED_U2)
    np.save(fn + '.tmp.npy', np.array([cap_all(W[i].astype(float)) for i in range(NB)])); os.replace(fn + '.tmp.npy', fn); del W
BC = np.load(fn)
print('capture done', round(time.time() - T0), 's', flush=True)

R1 = load_npz(F_U1); KEYS = ['fed'] + [f'one_{c}' for c in CEN]
meta = json.load(open(META))
fb = {(L['fold'], L['arm'][4:]) for L in meta['use1_dd90']['log'] if L.get('chance')}


def rank_all(W):
    B = 1 if W is None else W.shape[0]; out = np.full((B, len(CEN), 5, 2), np.nan)
    for j, c in enumerate(CEN):
        Cf = fold_C(D, R1, ['fed', f'one_{c}'], W=W, mask=(dcD == c))
        out[:, j] = Cf
    return out


with np.errstate(invalid='ignore', divide='ignore'):
    rk1 = rank_all(None)[0]
    fnr = os.path.join(PARTS, 'rank.npy')
    if not os.path.exists(fnr):
        W = strat_boot_u8(dcD, NB, SEED_U1); parts = []
        for c0 in range(0, NB, 200):
            parts.append(rank_all(W[c0:c0 + 200].astype(np.float32)).astype(np.float32)); print('rank draws', c0 + 200, round(time.time() - T0), 's', flush=True)
        np.save(fnr + '.tmp.npy', np.concatenate(parts)); os.replace(fnr + '.tmp.npy', fnr); del W
    BR = np.load(fnr).astype(float)
keep = np.array([[(f, c) not in fb for f in range(5)] for c in CEN])


def rank_summ(x, nofb=False):
    k = keep if nofb else np.ones_like(keep)
    xx = np.where(k[..., None], x, np.nan)
    return np.nanmean(xx, axis=-2)


t, e, a = use1.full(D)
res = dict(post_hoc=True, protocol='model_comparisons/protocol.md D3', settings=dict(B=NB, seed_capture=SEED_U2, seed_ranking=SEED_U1, budget=BUD,
           capture='within-centre 2% lists per lot (record use2_within rule), KM capture to day 181', ranking='day-90 Harrell C on the centre\'s drives, mean over test folds',
           weights_capture=dict(zip(CEN, shareC.tolist())), weights_ranking=dict(zip(CEN, shareD.tolist())),
           nan_draw_folds=int(np.isnan(BR).sum())), capture={}, ranking={}, ranking_no_fallback={})
dc = BC[:, :, 0] - BC[:, :, 1]; dp = cp1[:, 0] - cp1[:, 1]
for j, c in enumerate(CEN):
    m = dcC == c
    res['capture'][c] = dict(fed=float(cp1[j, 0]), own=float(cp1[j, 1]), diff=float(dp[j]), ci=ci(dc[:, j]),
                             candidates=int(m.sum()), failures_by_day181=int((evH & m).sum()),
                             list_size_fed=int((FC.sel(ORD['fed|tuned'], m.astype(float), BUD) & m).sum()))
for nm, wv in (('unweighted_mean', np.ones(len(CEN)) / len(CEN)), ('size_weighted_mean', shareC)):
    res['capture'][nm] = dict(diff=float(dp @ wv), ci=ci(dc @ wv))
for key, nofb in (('ranking', False), ('ranking_no_fallback', True)):
    pt = rank_summ(rk1, nofb); bs = rank_summ(BR, nofb)
    d = bs[:, :, 0] - bs[:, :, 1]; dpt = pt[:, 0] - pt[:, 1]
    for j, c in enumerate(CEN):
        m = dcD == c
        res[key][c] = dict(fed=float(pt[j, 0]), own=float(pt[j, 1]), diff=float(dpt[j]), ci=ci(d[:, j]), drives=int(m.sum()),
                           failures=int(e[m].sum()), folds_used=int(keep[j].sum()) if nofb else 5)
    ok = ~np.isnan(dpt)
    for nm, wv in (('unweighted_mean', np.ones(len(CEN))), ('size_weighted_mean', shareD.copy())):
        wv = wv * ok; wv = wv / wv.sum()
        res[key][nm] = dict(diff=float(np.nansum(dpt * wv)), ci=ci(np.nansum(d * wv, 1)))
res['runtime_s'] = round(time.time() - T0, 1); res['cpu_s'] = cpu()
dump('d3_own_centre.json', res)
print(json.dumps(res, indent=1)[:6000])
