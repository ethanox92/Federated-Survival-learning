from common import *
T0 = time.time()
EXT = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
D = load_drives(); n = len(D); hold = pd.Categorical(D.dc0.values, categories=CEN).codes
meta = json.load(open(META)); lam1 = P['use1']['lam']
FITS = os.path.join(OUT, 'd10_fits'); os.makedirs(FITS, exist_ok=True)
LOG = []


def fedavg(parts, lam, rounds=100, local=5):
    th0 = lib.start_value(parts); ns = np.array([p[4].sum() for p in parts])
    def lobj(th, p):
        v, g = lib.nll_grad(th, *p); m = p[4].sum(); beta = th[1:-1]
        g = g / m; g[1:-1] += lam * beta
        return v / m + 0.5 * lam * beta @ beta, g
    etas = []
    for p in parts:
        f0, g0 = lobj(th0, p); eta = 1.0
        for _ in range(60):
            if lobj(th0 - eta * g0, p)[0] <= f0 - 1e-4 * eta * g0 @ g0:
                break
            eta /= 2
        etas.append(eta)
    th = th0.copy()
    for r in range(rounds):
        new = []
        for p, eta in zip(parts, etas):
            x = th.copy()
            for s in range(local):
                x = x - eta * lobj(x, p)[1]
            new.append(x)
        th = (ns[:, None] * np.array(new)).sum(0) / ns.sum()
    return th, etas


def global_obj(th, parts, lam):
    return lib._obj(th, parts, lam, sum(p[4].sum() for p in parts))[0]


def oneshot(parts, raw_present, lam_each, events):
    ths = np.array([lib.fit([p], l) for p, l in zip(parts, lam_each)])
    ev = np.asarray(events, float); k = ths.shape[1] - 2
    wcol = np.ones((len(parts), ths.shape[1])) * ev[:, None]
    wcol[:, 1:1 + k] = ev[:, None] * raw_present
    return (wcol * ths).sum(0) / np.maximum(wcol.sum(0), 1e-12), ths


f1 = os.path.join(FITS, 'use1.npz')
if not os.path.exists(f1):
    R = {}
    def put(k, te, v):
        R.setdefault(k, np.full(n, np.nan))[te] = v
    for f in range(5):
        tr = np.where(D.fold.values != f)[0]; te = np.where(D.fold.values == f)[0]
        Dtr = D.iloc[tr]; w = np.ones(len(tr)); t, e = use1.labels(Dtr, 90); a = Dtr.age0.values; hd = hold[tr]
        for j, c in enumerate(CEN):
            m = hd == j
            if e[m].sum() < 10:
                put(f'onet5_{c}', te, np.zeros(len(te))); LOG.append(dict(use=1, fold=f, arm=f'onet5_{c}', chance=True)); continue
            Dc = Dtr.iloc[np.where(m)[0]]; tc, ec = t[m], e[m]; inner = (Dc.h.values // 15) % 5; nll = np.zeros(len(EXT))
            for k in range(5):
                A_, V_ = inner != k, inner == k
                cats = use1.catalogue(Dc[A_], np.ones(A_.sum()), None)
                A, V, _ = lib.prep_fed(use1.design(Dc[A_], cats), use1.design(Dc[V_], cats), None)
                th = None
                for gi in range(len(EXT) - 1, -1, -1):
                    th = lib.fit([(A, tc[A_], ec[A_], Dc.age0.values[A_], np.ones(A_.sum()))], EXT[gi], theta0=th)
                    nll[gi] += lib.nll_grad(th, V, tc[V_], ec[V_], Dc.age0.values[V_], np.ones(V_.sum()))[0]
            lt = EXT[int(np.argmin(nll))]
            mu, _, _ = use1.fit_arm(Dc, np.ones(len(Dc)), D.iloc[te], 90, lt); put(f'onet5_{c}', te, -mu)
            LOG.append(dict(use=1, fold=f, arm=f'onet5_{c}', lam=lt))
        cats = use1.catalogue(Dtr, w, hd)
        Araw, Braw = use1.design(Dtr, cats), use1.design(D.iloc[te], cats)
        A, B, keep = lib.prep_fed(Araw, Braw, hd, w)
        parts = lib.make_parts(A, t, e, a, w, hd)
        present = np.array([(Araw[hd == j] != 0).any(0)[keep] for j in range(len(CEN))])
        present[:, -1] = True
        ev = [e[hd == j].sum() for j in range(len(CEN))]
        th_b, _ = oneshot(parts, present, [lam1] * len(CEN), ev); put('oneshot', te, -lib.mu_of(th_b, B))
        th_c, etas = fedavg(parts, lam1); put('fedavg', te, -lib.mu_of(th_c, B))
        th_x = np.array(meta['use1_dd90']['theta_fed'][str(f)])
        LOG.append(dict(use=1, fold=f, fedavg_etas=etas, obj_exact=global_obj(th_x, parts, lam1), obj_fedavg=global_obj(th_c, parts, lam1),
                        obj_oneshot=global_obj(th_b, parts, lam1), events=ev))
        print('use1 fold', f, round(time.time() - T0), 's', flush=True)
    np.savez(f1, **R); json.dump(LOG, open(os.path.join(FITS, 'use1_log.json'), 'w'), indent=0, default=float); LOG = []
Z1 = load_npz(f1); L1 = json.load(open(os.path.join(FITS, 'use1_log.json')))

f2 = os.path.join(FITS, 'use2.npz')
if not os.path.exists(f2):
    S = use2.build(D, L30, P['use2']['features']); X = np.hstack([S['Xc'], S['Xr']]); nC = len(S['t']); ncfg = S['Xc'].shape[1]
    lams = {(int(k.split('|')[0]), k.split('|')[1]): v for k, v in meta['use2']['lams'].items()}
    R = {}
    def put(k, te, v):
        R.setdefault(k, np.full(nC, np.nan))[te] = v
    for f in range(5):
        fnp = os.path.join(FITS, f'use2_f{f}.npz')
        if os.path.exists(fnp):
            z = np.load(fnp); te = np.where(S['fold'] == f)[0]
            for k in z.files:
                put(k, te, z[k])
            continue
        tr = np.where(S['fold'] != f)[0]; te = np.where(S['fold'] == f)[0]; hd = S['hold'][tr]
        t, e, a = S['t'][tr], S['e'][tr], S['a'][tr]; w = np.ones(len(tr)); loc = {}
        for j, c in enumerate(CEN):
            m = hd == j; rows = tr[m]; inner = (S['D'].h.values[rows] // 15) % 5; nll = np.zeros(len(EXT))
            for k in range(5):
                A_, V_ = inner != k, inner == k
                Ak, Vk = lib.prep_central(X[rows][A_], X[rows][V_])[:2]
                th = None
                for gi in range(len(EXT) - 1, -1, -1):
                    th = lib.fit([(Ak, t[m][A_], e[m][A_], a[m][A_], np.ones(A_.sum()))], EXT[gi], theta0=th)
                    nll[gi] += lib.nll_grad(th, Vk, t[m][V_], e[m][V_], a[m][V_], np.ones(V_.sum()))[0]
            lt = EXT[int(np.argmin(nll))]
            As, Bs = lib.prep_central(X[rows], X[te])[:2]
            th = lib.fit([(As, t[m], e[m], a[m], np.ones(m.sum()))], lt)
            loc[f'onet5_{c}'] = lib.cond_risk(th, Bs, S['a'][te], S['H']); LOG.append(dict(use=2, fold=f, arm=f'onet5_{c}', lam=lt, record_lam=lams[(f, f'one_{c}')]))
            print(' use2 fold', f, c, 'lam', lt, round(time.time() - T0), 's', flush=True)
        A, B, keep = lib.prep_fed(X[tr], X[te], hd, w)
        parts = lib.make_parts(A, t, e, a, w, hd)
        present = np.ones((len(CEN), keep.sum()), bool)
        raw = np.where(keep[:ncfg - 1])[0]
        kidx = np.cumsum(keep)[raw] - 1
        for j in range(len(CEN)):
            present[j, kidx] = (X[tr][hd == j][:, raw] != 0).any(0)
        ev = [e[hd == j].sum() for j in range(len(CEN))]
        th_b, _ = oneshot(parts, present, [lams[(f, f'one_{c}')] for c in CEN], ev)
        loc['oneshot'] = lib.cond_risk(th_b, B, S['a'][te], S['H'])
        lf = lams[(f, 'fed')]
        th_c, etas = fedavg(parts, lf); loc['fedavg'] = lib.cond_risk(th_c, B, S['a'][te], S['H'])
        th_x = lib.fit(parts, lf)
        assert np.abs(lib.cond_risk(th_x, B, S['a'][te], S['H']) - load_npz(F_U2)['fed|tuned'][te]).max() == 0
        LOG.append(dict(use=2, fold=f, fedavg_etas=etas, lam_fed=lf, obj_exact=global_obj(th_x, parts, lf), obj_fedavg=global_obj(th_c, parts, lf),
                        obj_oneshot=global_obj(th_b, parts, lf), events=ev))
        np.savez(fnp, **loc)
        for k, v in loc.items():
            put(k, te, v)
        json.dump(LOG, open(os.path.join(FITS, f'use2_log_f{f}.json'), 'w'), indent=0, default=float); LOG = []
        print('use2 fold', f, round(time.time() - T0), 's', flush=True)
    np.savez(f2, **R); del S
Z2 = load_npz(f2); L2 = sum([json.load(open(os.path.join(FITS, f'use2_log_f{f}.json'))) for f in range(5)], [])
print('fits done', round(time.time() - T0), 's', flush=True)

R1 = load_npz(F_U1); RR1 = {'fed': R1['fed'], **{k: Z1[k] for k in Z1}}
K1 = ['fed', 'oneshot', 'fedavg'] + [f'onet5_{c}' for c in CEN]
fbt = {(L['fold'], L['arm'][6:]) for L in L1 if L.get('chance')}
keep5 = np.array([[(f, c) not in fbt for c in CEN] for f in range(5)], float)
def s1(Cf):
    loc = Cf[:, :, 3:]
    return dict(fed=Cf[:, :, 0].mean(1), oneshot=Cf[:, :, 1].mean(1), fedavg=Cf[:, :, 2].mean(1), local_tuned_avg=loc.mean(2).mean(1),
                local_tuned_avg_nofallback=((loc * keep5).sum(2) / keep5.sum(1)).mean(1),
                **{f'local_tuned_{c}': loc[:, :, j].mean(1) for j, c in enumerate(CEN)})
pt1 = s1(fold_C(D, RR1, K1))
PARTS = os.path.join(OUT, 'd10_boot_parts'); os.makedirs(PARTS, exist_ok=True)
fn = os.path.join(PARTS, 'rank.npy')
if not os.path.exists(fn):
    W = strat_boot_u8(D.dc0.values, B_DRAWS, SEED_U1); parts = []
    for c0 in range(0, B_DRAWS, 200):
        parts.append(fold_C(D, RR1, K1, W=W[c0:c0 + 200].astype(np.float32))); print('rank draws', c0 + 200, round(time.time() - T0), 's', flush=True)
    np.save(fn + '.tmp.npy', np.concatenate(parts)); os.replace(fn + '.tmp.npy', fn); del W
b1 = s1(np.load(fn))
C_ = use2.at_risk(D, L30); T = (C_.exit_day.values - L30).astype(float); E = C_.event.values.astype(float)
FC = FastCap(T, E, C_.fold.values, float(use2.END - L30), C_)
R2 = load_npz(F_U2); K2 = ['fed', 'oneshot', 'fedavg'] + [f'onet5_{c}' for c in CEN]
RR2 = {'fed': R2['fed|tuned'], **{k: Z2[k] for k in Z2}}
ORD = {k: FC.orders(RR2[k]) for k in K2}
capf = lambda w: np.array([FC.cap(FC.sel(ORD[k], w, BUD), w)[0] for k in K2])
def s2(x):
    x = np.atleast_2d(x)
    return dict(fed=x[:, 0], oneshot=x[:, 1], fedavg=x[:, 2], local_tuned_avg=x[:, 3:].mean(1), **{f'local_tuned_{c}': x[:, 3 + j] for j, c in enumerate(CEN)})
pt2 = s2(capf(np.ones(len(T))))
assert abs(pt2['fed'][0] - 0.5174703990365139) < 1e-12
fn = os.path.join(PARTS, 'cap.npy')
if not os.path.exists(fn):
    W = strat_boot_u8(C_.dc0.values, B_DRAWS, SEED_U2)
    np.save(fn + '.tmp.npy', np.array([capf(W[i].astype(float)) for i in range(B_DRAWS)])); os.replace(fn + '.tmp.npy', fn); del W
b2 = s2(np.load(fn))


def table(pt, bs, names):
    o = {}
    for k in names:
        o[k] = dict(value=dict(point=float(pt[k][0]), ci=ci(bs[k])),
                    exact_fed_minus_baseline=dict(point=float(pt['fed'][0] - pt[k][0]), ci=ci(bs['fed'] - bs[k])))
    return o


res = dict(post_hoc=True, protocol='model_comparisons/protocol.md D10 (drive part)',
           settings=dict(B=B_DRAWS, seed_ranking=SEED_U1, seed_capture=SEED_U2, grid_a=EXT, inner_a='(h // 15) % 5, 5 folds', budget=BUD,
                         fedavg=dict(rounds=100, local_steps=5, step='Armijo backtracking per centre in round 1, fixed', weights='training drive counts'),
                         oneshot='event-count weights; absent one-hot categories weight 0'),
           ranking_use1_day90=dict(fed=dict(point=float(pt1['fed'][0]), ci=ci(b1['fed'])),
                                   **table(pt1, b1, ['local_tuned_avg', 'local_tuned_avg_nofallback', 'oneshot', 'fedavg'] + [f'local_tuned_{c}' for c in CEN])),
           capture_use2=dict(fed=dict(point=float(pt2['fed'][0]), ci=ci(b2['fed'])),
                             **table(pt2, b2, ['local_tuned_avg', 'oneshot', 'fedavg'] + [f'local_tuned_{c}' for c in CEN])),
           fit_logs=dict(use1=L1, use2=L2))
res['runtime_s'] = round(time.time() - T0, 1); res['cpu_s'] = cpu()
dump('d10_baselines.json', res)
print(json.dumps({k: v for k, v in res.items() if k != 'fit_logs'}, indent=1))
