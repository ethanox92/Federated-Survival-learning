from common import *
import argparse
import sslib
T0 = time.time()
LAMD = 0.01; HZ = 181.0
parser = argparse.ArgumentParser(description='Compare common and model-specific scales for drive ranking and capture.')
parser.add_argument('--ridge-scale', choices=('mean', 'sum'), default=os.environ.get('D9_RIDGE', 'mean'))
MODE = parser.parse_args().ridge_scale
SUF = '' if MODE == 'mean' else '_weakridge'
lamd_of = lambda nfit: LAMD if MODE == 'mean' else LAMD / nfit
D = load_drives(); n = len(D); hold = pd.Categorical(D.dc0.values, categories=CEN).codes
meta = json.load(open(META)); lam1 = P['use1']['lam']
FITS = os.path.join(OUT, 'd9_fits' + SUF); os.makedirs(FITS, exist_ok=True)
rng = np.random.default_rng(0); Xt = rng.normal(size=(200, 3)); Zt = np.eye(3)[rng.integers(0, 3, 200)]
tt = rng.uniform(50, 2000, 200); at = tt * rng.uniform(0.1, 0.9, 200); et = (rng.uniform(size=200) < 0.3).astype(float); wt = np.ones(200)
th = rng.normal(size=5) * 0.1; th[0] = 6
v0, g0 = lib.nll_grad(th, Xt, tt, et, at, wt); v1, g1 = sslib.nll_grad_ss(th, Xt, np.zeros((200, 0)), tt, et, at, wt)
assert abs(v0 - v1) < 1e-9 and np.abs(g0 - g1).max() < 1e-9
th2 = np.r_[th, 0.1, -0.2, 0.05]; _, g2 = sslib.nll_grad_ss(th2, Xt, Zt, tt, et, at, wt)
num = np.array([(sslib.nll_grad_ss(th2 + 1e-6 * np.eye(8)[i], Xt, Zt, tt, et, at, wt)[0] - sslib.nll_grad_ss(th2 - 1e-6 * np.eye(8)[i], Xt, Zt, tt, et, at, wt)[0]) / 2e-6 for i in range(8)])
assert np.abs(num - g2).max() < 1e-4, np.abs(num - g2).max()


def zmat(models, keep):
    return np.stack([(models == m) for m in keep], 1).astype(float) if keep else np.zeros((len(models), 0))


INFO = {'use1': [], 'use2': []}
f1 = os.path.join(FITS, 'use1.npz')
if not os.path.exists(f1):
    R1 = load_npz(F_U1); t_, e_, a_ = use1.full(D); mod = D.model0.values
    OUT1 = {}; LL = {}
    def put(k, te, v):
        OUT1.setdefault(k, np.full(n, np.nan))[te] = v
    for f in range(5):
        tr = np.where(D.fold.values != f)[0]; te = np.where(D.fold.values == f)[0]
        _, etr_all = use1.labels(D.iloc[tr], 90)
        for arm in ['fed'] + CEN:
            if arm == 'fed':
                rows = tr; hd = hold[tr]
            else:
                j = CEN.index(arm); rows = tr[hold[tr] == j]; hd = None
                if etr_all[hold[tr] == j].sum() < 10:
                    for v in ('rec', 'pc', 'ps'):
                        put(f'{v}|{arm}', te, np.zeros(len(te)))
                    INFO['use1'].append(dict(fold=f, arm=arm, chance=True)); continue
            Dtr = D.iloc[rows]; w = np.ones(len(rows))
            cats = use1.catalogue(Dtr, w, hd)
            A, B, _ = lib.prep_fed(use1.design(Dtr, cats), use1.design(D.iloc[te], cats), hd, w)
            t, e = use1.labels(Dtr, 90); a = Dtr.age0.values; k = A.shape[1]
            thc = lib.fit(lib.make_parts(A, t, e, a, w, hd), lam1)
            mu_te = lib.mu_of(thc, B)
            ref = R1['fed' if arm == 'fed' else f'one_{arm}'][te]
            assert np.abs(-mu_te - ref).max() == 0, (f, arm)
            keepm = sorted(m for m in np.unique(mod[rows]) if e[mod[rows] == m].sum() >= 5)
            Ztr = zmat(mod[rows], keepm); Zte = zmat(mod[te], keepm)
            parts = [(A[hd == h], Ztr[hd == h], t[hd == h], e[hd == h], a[hd == h], w[hd == h]) for h in np.unique(hd)] if hd is not None else [(A, Ztr, t, e, a, w)]
            ths, inf = sslib.fit_ss(parts, lam1, lamd_of(len(rows)), np.r_[thc, np.zeros(len(keepm))], k)
            mus = lib.mu_of(ths[:k + 2], B) if False else ths[0] + B @ ths[1:1 + k]
            lss = ths[1 + k] + (Zte @ ths[2 + k:] if keepm else 0.0)
            put(f'rec|{arm}', te, -mu_te)
            put(f'pc|{arm}', te, sslib.cond_p(mu_te, np.full(len(te), thc[-1]), a_[te], HZ))
            put(f'ps|{arm}', te, sslib.cond_p(mus, lss, a_[te], HZ))
            llc = -sslib.nll_grad_ss(thc, B, np.zeros((len(te), 0)), t_[te], e_[te], a_[te], np.ones(len(te)))[0]
            lls = -sslib.nll_grad_ss(ths, B, Zte, t_[te], e_[te], a_[te], np.ones(len(te)))[0]
            LL.setdefault(arm, []).append((llc, lls, len(te)))
            INFO['use1'].append(dict(fold=f, arm=arm, models_with_own_scale=len(keepm), sigma_common=float(np.exp(thc[-1])),
                                     sigma_by_model={m: float(np.exp(ths[1 + k] + ths[2 + k + i])) for i, m in enumerate(keepm)},
                                     sigma_base=float(np.exp(ths[1 + k])), **inf))
        print('use1 fold', f, round(time.time() - T0), 's', flush=True)
    np.savez(f1, **OUT1); json.dump(dict(info=INFO['use1'], ll=LL), open(os.path.join(FITS, 'use1_info.json'), 'w'))
Z1 = load_npz(f1); I1 = json.load(open(os.path.join(FITS, 'use1_info.json')))
f2 = os.path.join(FITS, 'use2.npz')
if not os.path.exists(f2):
    S = use2.build(D, L30, P['use2']['features']); X = np.hstack([S['Xc'], S['Xr']]); nC = len(S['t'])
    R2 = load_npz(F_U2); mod = S['D'].model0.values
    lams = {(int(k.split('|')[0]), k.split('|')[1]): v for k, v in meta['use2']['lams'].items()}
    OUT2 = {}; LL = {}; INF2 = []
    def put(k, te, v):
        OUT2.setdefault(k, np.full(nC, np.nan))[te] = v
    for f in range(5):
        tr = np.where(S['fold'] != f)[0]; te = np.where(S['fold'] == f)[0]
        for arm in ['fed'] + CEN:
            if arm == 'fed':
                rows = tr; hd = S['hold'][tr]; lam = lams[(f, 'fed')]
                A, B = lib.prep_fed(X[rows], X[te], hd, np.ones(len(rows)))[:2]
            else:
                j = CEN.index(arm); rows = tr[S['hold'][tr] == j]; hd = None; lam = lams[(f, f'one_{arm}')]
                A, B = lib.prep_central(X[rows], X[te], np.ones(len(rows)))[:2]
            t, e, a, w = S['t'][rows], S['e'][rows], S['a'][rows], np.ones(len(rows)); k = A.shape[1]
            thc = lib.fit(lib.make_parts(A, t, e, a, w, hd), lam)
            r_rec = lib.cond_risk(thc, B, S['a'][te], S['H'])
            key = 'fed|tuned' if arm == 'fed' else f'one_{arm}|tuned'
            assert np.abs(r_rec - R2[key][te]).max() == 0, (f, arm)
            keepm = sorted(m for m in np.unique(mod[rows]) if e[mod[rows] == m].sum() >= 5)
            Ztr = zmat(mod[rows], keepm); Zte = zmat(mod[te], keepm)
            parts = [(A[hd == h], Ztr[hd == h], t[hd == h], e[hd == h], a[hd == h], w[hd == h]) for h in np.unique(hd)] if hd is not None else [(A, Ztr, t, e, a, w)]
            ths, inf = sslib.fit_ss(parts, lam, lamd_of(len(rows)), np.r_[thc, np.zeros(len(keepm))], k)
            mu_c = lib.mu_of(thc, B); mu_s = ths[0] + B @ ths[1:1 + k]
            ls_c = np.full(len(te), thc[-1]); ls_s = ths[1 + k] + (Zte @ ths[2 + k:] if keepm else 0.0)
            put(f'rec151|{arm}', te, r_rec)
            put(f'c181|{arm}', te, sslib.cond_p(mu_c, ls_c, S['a'][te], HZ)); put(f's181|{arm}', te, sslib.cond_p(mu_s, ls_s, S['a'][te], HZ))
            put(f's151|{arm}', te, sslib.cond_p(mu_s, ls_s, S['a'][te], S['H']))
            llc = -sslib.nll_grad_ss(thc, B, np.zeros((len(te), 0)), S['t'][te], S['e'][te], S['a'][te], np.ones(len(te)))[0]
            lls = -sslib.nll_grad_ss(ths, B, Zte, S['t'][te], S['e'][te], S['a'][te], np.ones(len(te)))[0]
            LL.setdefault(arm, []).append((llc, lls, len(te)))
            INF2.append(dict(fold=f, arm=arm, lam=lam, models_with_own_scale=len(keepm), sigma_common=float(np.exp(thc[-1])),
                             sigma_by_model={m: float(np.exp(ths[1 + k] + ths[2 + k + i])) for i, m in enumerate(keepm)},
                             sigma_base=float(np.exp(ths[1 + k])), **inf))
        print('use2 fold', f, round(time.time() - T0), 's', flush=True)
    np.savez(f2, **OUT2); json.dump(dict(info=INF2, ll=LL), open(os.path.join(FITS, 'use2_info.json'), 'w'))
    del S
Z2 = load_npz(f2); I2 = json.load(open(os.path.join(FITS, 'use2_info.json')))
print('fits done', round(time.time() - T0), 's', flush=True)

V1 = ['rec', 'pc', 'ps']; ARM = ['fed'] + CEN
K1 = [f'{v}|{a}' for v in V1 for a in ARM]
pt1 = fold_C(D, Z1, K1)[0].mean(0)
assert abs(pt1[K1.index('rec|fed')] - 0.5995119331016406) < 1e-9
PARTS = os.path.join(OUT, 'd9_boot_parts' + SUF); os.makedirs(PARTS, exist_ok=True)
fn = os.path.join(PARTS, 'rank.npy')
if not os.path.exists(fn):
    W = strat_boot_u8(D.dc0.values, B_DRAWS, SEED_U1); parts = []
    for c0 in range(0, B_DRAWS, 200):
        parts.append(fold_C(D, Z1, K1, W=W[c0:c0 + 200].astype(np.float32)).mean(1)); print('rank draws', c0 + 200, round(time.time() - T0), 's', flush=True)
    np.save(fn + '.tmp.npy', np.concatenate(parts)); os.replace(fn + '.tmp.npy', fn); del W
BR = np.load(fn)
C_ = use2.at_risk(D, L30); T = (C_.exit_day.values - L30).astype(float); E = C_.event.values.astype(float)
FC = FastCap(T, E, C_.fold.values, float(use2.END - L30), C_)
V2 = ['rec151', 'c181', 's181', 's151']; K2 = [f'{v}|{a}' for v in V2 for a in ARM]
ORD = {k: FC.orders(Z2[k]) for k in K2}
capf = lambda w: np.array([FC.cap(FC.sel(ORD[k], w, BUD), w)[0] for k in K2])
pt2 = capf(np.ones(len(T)))
assert abs(pt2[K2.index('rec151|fed')] - 0.5174703990365139) < 1e-12
fn = os.path.join(PARTS, 'cap.npy')
if not os.path.exists(fn):
    W = strat_boot_u8(C_.dc0.values, B_DRAWS, SEED_U2)
    np.save(fn + '.tmp.npy', np.array([capf(W[i].astype(float)) for i in range(B_DRAWS)])); os.replace(fn + '.tmp.npy', fn); del W
BC = np.load(fn)


def block(pt, bs, keys, variants, labels):
    out = {}
    for v in variants:
        ix = [keys.index(f'{v}|{a}') for a in ARM]
        p = pt[ix]; b = bs[:, ix]
        out[labels[v]] = dict(fed=float(p[0]), centres=dict(zip(CEN, p[1:].tolist())), avg_centre=float(p[1:].mean()),
                              fed_minus_avg=dict(point=float(p[0] - p[1:].mean()), ci=ci(b[:, 0] - b[:, 1:].mean(1))))
    return out


def lls(I):
    o = {}
    for arm, v in I['ll'].items():
        v = np.array(v); o[arm] = dict(common=float(v[:, 0].sum() / v[:, 2].sum()), separate=float(v[:, 1].sum() / v[:, 2].sum()),
                                       separate_minus_common=float((v[:, 1].sum() - v[:, 0].sum()) / v[:, 2].sum()), folds=int(len(v)))
    cen = [c for c in CEN if c in o]
    o['avg_centre_over_fitted'] = dict(common=float(np.mean([o[c]['common'] for c in cen])), separate=float(np.mean([o[c]['separate'] for c in cen])),
                                       note='mean of per-centre values over the centre fits that exist (chance fallbacks have none)')
    return o


def sig_range(I):
    s = {}
    for r in I['info']:
        if r.get('chance'):
            continue
        for m, v in r['sigma_by_model'].items():
            s.setdefault((r['arm'], m), []).append(v)
    fed = {m: [float(min(v)), float(max(v))] for (a, m), v in s.items() if a == 'fed'}
    return dict(fed_sigma_range_over_folds_by_model=fed,
                fed_sigma_common_by_fold=[r['sigma_common'] for r in I['info'] if r['arm'] == 'fed'],
                all_fits_converged=all(r.get('ok', True) for r in I['info']))


res = dict(post_hoc=True, protocol='model_comparisons/protocol.md D9',
           settings=dict(B=B_DRAWS, seed_ranking=SEED_U1, seed_capture=SEED_U2, ridge_delta=LAMD, ridge_delta_scale=('mean nll (record scaling)' if MODE == 'mean' else 'summed nll: lam_d = 0.01 / n_fit (ADDENDUM)'), min_failures_for_own_scale=5,
                         horizon_days=HZ, use2_record_horizon_days=float(use2.END - L30), budget=BUD),
           ranking_use1_day90=block(pt1, BR, K1, V1, {'rec': 'record_common_scale_score_minus_mu', 'pc': 'common_scale_p181',
                                                      'ps': 'separate_scale_p181'}),
           capture_use2=block(pt2, BC, K2, V2, {'rec151': 'record_common_scale_p_to_day181', 'c181': 'common_scale_p181',
                                                's181': 'separate_scale_p181', 's151': 'separate_scale_p_to_day181'}),
           heldout_loglik_per_drive=dict(use1=lls(I1), use2=lls(I2)),
           scales=dict(use1=sig_range(I1), use2=sig_range(I2)))
for blk, a_, b_ in (('ranking_use1_day90', 'record_common_scale_score_minus_mu', 'common_scale_p181'),
                    ('ranking_use1_day90', 'common_scale_p181', 'separate_scale_p181'),
                    ('capture_use2', 'common_scale_p181', 'separate_scale_p181'),
                    ('capture_use2', 'record_common_scale_p_to_day181', 'separate_scale_p_to_day181')):
    res[blk].setdefault('effects', {})[f'{b_} - {a_} (fed - avg contrast)'] = res[blk][b_]['fed_minus_avg']['point'] - res[blk][a_]['fed_minus_avg']['point']
res['runtime_s'] = round(time.time() - T0, 1); res['cpu_s'] = cpu()
dump(f'd9_scale{SUF}.json', res)
print(json.dumps(res, indent=1))
