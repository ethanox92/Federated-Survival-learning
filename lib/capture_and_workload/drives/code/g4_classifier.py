from common import *
from sklearn.linear_model import LogisticRegression
from scipy.optimize import minimize
T0 = time.time()
GRID = P['use2']['grid']; CLAM = 1e-3
F94 = os.path.join(BASE, 'validation', 'drives_posthoc', 'out')


def logit_fit(A, y, v, lam):
    m = v > 0
    c = LogisticRegression(C=1.0 / (lam * v[m].sum()), max_iter=20000, tol=1e-8)
    c.fit(A[m], y[m], sample_weight=v[m])
    return c


def wlogloss(c, V, y, v):
    p = np.clip(c.predict_proba(V)[:, 1], 1e-15, 1 - 1e-15)
    return float(-(v * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum())


class CoxCens:
    def __init__(self, X, T, d, lam=CLAM):
        self.uT, inv = np.unique(T, return_inverse=True); m = len(self.uT)
        o = np.argsort(-T, kind='mergesort'); self.o = o
        Ts = T[o]; last = np.r_[np.where(Ts[1:] != Ts[:-1])[0], len(Ts) - 1]
        self.last = last; self.tdesc = Ts[last]
        self.X, self.d, self.inv = X, d, inv
        self.Dk = np.bincount(inv, d, m); self.nev = d.sum()
        self.sx = (X * d[:, None]).sum(0)
        p = X.shape[1]
        if self.nev == 0:
            self.beta = np.zeros(p); self._base(); return
        r = minimize(self._f, np.zeros(p), jac=True, method='L-BFGS-B', options={'maxiter': 2000, 'gtol': 1e-9, 'ftol': 1e-14})
        self.beta = r.x; self.ok = bool(r.success); self._base()

    def _risk_sums(self, beta):
        eta = self.X @ beta; mx = eta.max(); r = np.exp(eta - mx)
        cs0 = np.cumsum(r[self.o])[self.last]; cs1 = np.cumsum(r[self.o, None] * self.X[self.o], 0)[self.last]
        idx = np.searchsorted(self.uT, self.tdesc)
        S0 = np.empty(len(self.uT)); S1 = np.empty((len(self.uT), self.X.shape[1]))
        S0[idx] = cs0; S1[idx] = cs1
        return eta, mx, S0, S1

    def _f(self, beta):
        eta, mx, S0, S1 = self._risk_sums(beta)
        ll = (self.d * eta).sum() - (self.Dk * (np.log(S0) + mx)).sum()
        g = self.sx - (self.Dk[:, None] * S1 / S0[:, None]).sum(0)
        lam = CLAM
        return -ll / self.nev + 0.5 * lam * beta @ beta, -g / self.nev + lam * beta

    def _base(self):
        eta, mx, S0, _ = self._risk_sums(self.beta)
        self.L0 = np.cumsum(self.Dk / (S0 * np.exp(mx)))

    def G_minus(self, Xn, at):
        i = np.searchsorted(self.uT, at, side='left') - 1
        L = np.where(i >= 0, self.L0[np.maximum(i, 0)], 0.0)
        return np.exp(-L * np.exp(Xn @ self.beta))


def w_cox(Xtr, Ttr, Etr, H, Xs_list):
    cm = CoxCens(Xtr, Ttr, ((Etr == 0) & (Ttr < H)).astype(float))
    out = []
    for X_, T_, E_ in Xs_list:
        y = ((E_ == 1) & (T_ <= H)).astype(float); early = (E_ == 0) & (T_ < H)
        G = cm.G_minus(X_, np.minimum(T_, H))
        out += [y, np.where(early, 0.0, 1.0 / np.maximum(G, GFLOOR))]
    return out, cm


LOG = {}
D = load_drives(); n = len(D)
DD = P['use1']['primary_day']; LAM1 = P['use1']['lam']
hold1 = pd.Categorical(D.dc0.values, categories=CEN).codes
V1 = ['rec', 'a', 'b', 'ab', 'a_own', 'ab_own']
R1 = {k: np.full(n, np.nan) for k in V1}
for f in range(5):
    tr = np.where(D.fold.values != f)[0]; te = np.where(D.fold.values == f)[0]
    Dtr, Dte = D.iloc[tr], D.iloc[te]; w1 = np.ones(len(tr))
    cats = use1.catalogue(Dtr, w1, None)
    Xa, Xb = use1.design(Dtr, cats), use1.design(Dte, cats)
    A, B, _ = lib.prep_fed(Xa, Xb, None, w1)
    Aa, Ba, keep = lib.prep_fed(np.hstack([Xa, np.log(Dtr.age0.values)[:, None]]), np.hstack([Xb, np.log(Dte.age0.values)[:, None]]), None, w1)
    assert keep[-1]
    T = Dtr.exit_day.values.astype(float); E = Dtr.event.values.astype(float)
    Tc = np.minimum(T, DD); Ec = ((E == 1) & (T <= DD)).astype(float)
    G = lambda at: censor_G_fed(Tc, Ec, np.ones(len(Tc)), at, hold1[tr])
    y, v = ipcw_weights(Tc, Ec, DD, G)
    c = logit_fit(A, y, v, LAM1); R1['rec'][te] = c.decision_function(B)
    ca = logit_fit(Aa, y, v, LAM1)
    R1['a_own'][te] = ca.decision_function(Ba); R1['a'][te] = ca.decision_function(Ba) - ca.coef_[0, -1] * Ba[:, -1]
    (yb, vb), cmb = w_cox(A, Tc, Ec, DD, [(A, Tc, Ec)])
    cb = logit_fit(A, yb, vb, LAM1); R1['b'][te] = cb.decision_function(B)
    (yab, vab), cmab = w_cox(Aa, Tc, Ec, DD, [(Aa, Tc, Ec)])
    cab = logit_fit(Aa, yab, vab, LAM1)
    R1['ab_own'][te] = cab.decision_function(Ba); R1['ab'][te] = cab.decision_function(Ba) - cab.coef_[0, -1] * Ba[:, -1]
    LOG[f'use1_fold{f}'] = dict(cens_events=int(((Ec == 0) & (Tc < DD)).sum()), w_rec_max=float(v.max()), w_b_max=float(vb.max()),
                                w_ab_max=float(vab.max()), w_b_min_nonzero=float(vb[vb > 0].min()), cox_b_ok=getattr(cmb, 'ok', None),
                                cox_ab_ok=getattr(cmab, 'ok', None), age_coef_a=float(ca.coef_[0, -1]), age_coef_ab=float(cab.coef_[0, -1]),
                                n_floor_b=int((vb >= 1 / GFLOOR - 1e-9).sum()), n_floor_ab=int((vab >= 1 / GFLOOR - 1e-9).sum()))
    print('use1 fold', f, LOG[f'use1_fold{f}'], round(time.time() - T0), 's', flush=True)
F94z = load_npz(os.path.join(F94, 'fits.npz'))
gate_u1 = float(np.abs(R1['rec'] - F94z['use1_ipcw_clf']).max())
print('GATE use1 refit vs stored fits.npz max|diff|', gate_u1, flush=True)

S = use2.build(D, L30, P['use2']['features'])
H = S['H']; T2 = S['T']; E2 = S['e']; m2 = len(T2)
X = np.hstack([S['Xc'], S['Xr']]); Xage = np.hstack([X, np.log(S['a'])[:, None]])
V2 = ['rec', 'a', 'b', 'ab']; R2 = {k: np.full(m2, np.nan) for k in V2}; LAMS = {}


def wf_rec(itr, iva, Ak, Vk):
    G = lambda at: censor_G_fed(T2[itr], E2[itr], np.ones(len(itr)), at, S['hold'][itr])
    y1, v1 = ipcw_weights(T2[itr], E2[itr], H, G); y2, v2 = ipcw_weights(T2[iva], E2[iva], H, G)
    return y1, v1, y2, v2


def wf_cox(itr, iva, Ak, Vk):
    (y1, v1, y2, v2), _ = w_cox(Ak, T2[itr], E2[itr], H, [(Ak, T2[itr], E2[itr]), (Vk, T2[iva], E2[iva])])
    return y1, v1, y2, v2


def tune_and_fit(A_all, tr, te, wfun, name, f):
    inner = S['inner'][tr]; loss = np.zeros(len(GRID))
    for k in range(3):
        itr, iva = tr[inner != k], tr[inner == k]
        Ak, Vk, _ = lib.prep_fed(A_all[itr], A_all[iva], S['hold'][itr])
        y_tr, v_tr, y_va, v_va = wfun(itr, iva, Ak, Vk)
        for gi, lam in enumerate(GRID):
            c = logit_fit(Ak, y_tr, v_tr, lam)
            loss[gi] += wlogloss(c, Vk, y_va, v_va)
    lam = float(GRID[int(np.argmin(loss))]); LAMS[f'{f}|{name}'] = lam
    As, Bs, _ = lib.prep_fed(A_all[tr], A_all[te], S['hold'][tr])
    y_tr, v_tr, _, _ = wfun(tr, te[:0], As, Bs[:0])
    c = logit_fit(As, y_tr, v_tr, lam)
    return c.predict_proba(Bs)[:, 1], dict(w_max=float(v_tr.max()), n_floor=int((v_tr >= 1 / GFLOOR - 1e-9).sum()))


for f in range(5):
    tr = np.where(S['fold'] != f)[0]; te = np.where(S['fold'] == f)[0]
    for name, A_all, wf in (('rec', X, wf_rec), ('a', Xage, wf_rec), ('b', X, wf_cox), ('ab', Xage, wf_cox)):
        p, info = tune_and_fit(A_all, tr, te, wf, name, f)
        R2[name][te] = p; LOG[f'use2_fold{f}_{name}'] = dict(lam=LAMS[f'{f}|{name}'], **info)
        print('use2 fold', f, name, LOG[f'use2_fold{f}_{name}'], round(time.time() - T0), 's', flush=True)
gate_u2 = float(np.abs(R2['rec'] - F94z['use2_ipcw_clf']).max())
print('GATE use2 refit vs stored fits.npz max|diff|', gate_u2, flush=True)
np.savez(os.path.join(OUT, 'g4_fits.npz'), **{f'use1_{k}': v for k, v in R1.items()}, **{f'use2_{k}': v for k, v in R2.items()})

rec1 = json.load(open(os.path.join(F94, 'n2_use1.json'))); rec2 = json.load(open(os.path.join(F94, 'use2_boot.json')))['scalars']
R1rec = load_npz(F_U1)
arms1 = {'surv': R1rec['pooled'], **{f'clf_{k}': v for k, v in R1.items()}}
pt1 = {k: float(v[0]) for k, v in use1.score(D, arms1).items()}
W = strat_boot_u8(D.dc0.values, B_DRAWS, SEED_U1); bs1 = {k: [] for k in arms1}
for c0 in range(0, B_DRAWS, 250):
    s = use1.score(D, arms1, W[c0:c0 + 250].astype(np.float32))
    for k in arms1:
        bs1[k].append(s[k])
del W
bs1 = {k: np.concatenate(v) for k, v in bs1.items()}
print('use1 boot done', round(time.time() - T0), 's', flush=True)

C2 = S['D']; FC = FastCap(T2, E2, S['fold'], H, C2)
R2rec = load_npz(F_U2)
arms2 = {'surv': R2rec['fed|tuned'], **{f'clf_{k}': v for k, v in R2.items()}}
ORD = {k: FC.orders(v) for k, v in arms2.items()}
pt2 = {k: FC.cap(FC.sel(o, np.ones(m2), BUD), np.ones(m2))[0] for k, o in ORD.items()}
W = strat_boot_u8(C2.dc0.values, B_DRAWS, SEED_U2); bs2 = {k: np.zeros(B_DRAWS) for k in arms2}
for i in range(B_DRAWS):
    w = W[i].astype(float)
    for k, o in ORD.items():
        bs2[k][i] = FC.cap(FC.sel(o, w, BUD), w)[0]
    if (i + 1) % 500 == 0:
        print('use2 draws', i + 1, round(time.time() - T0), 's', flush=True)
del W

g1d = pt1['surv'] - pt1['clf_rec']; g1c = ci(bs1['surv'] - bs1['clf_rec'])
g2d = pt2['surv'] - pt2['clf_rec']; g2c = ci(bs2['surv'] - bs2['clf_rec'])
r1 = rec1['contrasts']['pooled - ipcw_clf']; r2 = rec2['fed_minus_ipcw_clf']
gate = dict(use1_refit_maxdiff=gate_u1, use2_refit_maxdiff=gate_u2,
            use1_contrast=dict(mine=[g1d] + g1c, record=[r1['point']] + r1['ci']),
            use2_contrast=dict(mine=[g2d] + g2c, record=[r2['point']] + r2['ci']))
gate['use1_contrast']['max_abs_diff'] = float(np.abs(np.subtract(gate['use1_contrast']['mine'], gate['use1_contrast']['record'])).max())
gate['use2_contrast']['max_abs_diff'] = float(np.abs(np.subtract(gate['use2_contrast']['mine'], gate['use2_contrast']['record'])).max())
gate['passed'] = bool(gate_u1 < 1e-8 and gate_u2 < 1e-8 and gate['use1_contrast']['max_abs_diff'] < 1e-10 and gate['use2_contrast']['max_abs_diff'] < 1e-10)
print('GATE', json.dumps(gate), flush=True)
res = dict(post_hoc=True, protocol='capture_and_workload/protocol.md G4 (drives)', gate=gate, cox_ridge=CLAM, weight_floor=GFLOOR,
           use1_ranking_day90=dict(survival=dict(point=pt1['surv'], ci=ci(bs1['surv'])), variants={}),
           use2_capture_2pct=dict(survival=dict(point=pt2['surv'], ci=ci(bs2['surv'])), variants={}), fit_log=LOG, lams_use2=LAMS)
if gate['passed']:
    for k in V1:
        res['use1_ranking_day90']['variants'][k] = dict(classifier=dict(point=pt1[f'clf_{k}'], ci=ci(bs1[f'clf_{k}'])),
                                                        survival_minus_classifier=dict(point=pt1['surv'] - pt1[f'clf_{k}'], ci=ci(bs1['surv'] - bs1[f'clf_{k}'])))
    for k in V2:
        d = bs2['surv'] - bs2[f'clf_{k}']; lo, hi = ci(d)
        res['use2_capture_2pct']['variants'][k] = dict(classifier=dict(point=pt2[f'clf_{k}'], ci=ci(bs2[f'clf_{k}'])),
                                                       survival_minus_classifier=dict(point=pt2['surv'] - pt2[f'clf_{k}'], ci=[lo, hi]))
    ab = res['use2_capture_2pct']['variants']['ab']['survival_minus_classifier']['ci']
    res['reading_rule_capture'] = ('survival formulation (interval of (a)+(b) excludes zero)' if (ab[0] > 0 or ab[1] < 0)
                                   else 'matched classifier performs similarly (interval of (a)+(b) includes zero)')
res['runtime_s'] = round(time.time() - T0, 1); res['cpu_s'] = cpu()
dump('g4_drives.json', res)
print(json.dumps({k: v for k, v in res.items() if k not in ('fit_log',)}, indent=1))
