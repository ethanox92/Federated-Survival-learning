import os, sys, time, hashlib, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import LogisticRegression, Ridge
from scipy.stats import spearmanr, norm

HERE = os.path.dirname(os.path.abspath(__file__))
from pathlib import Path
project = next(p for p in Path(__file__).resolve().parents if (p / 'scripts/fleetpaths.py').is_file())
sys.path.insert(0, str(project / 'scripts'))
import fleetpaths
ROOT = str(fleetpaths.get('scania_prepared'))
sys.path.insert(0, str(Path(HERE).parent / 'list'))
sys.path.insert(0, str(Path(HERE).parent / 'rank'))
sys.path.insert(0, HERE)
from shared.data import load
from vendor import x1lib, x2lib, x3common

CS = [100, 150, 200]
FOLD_SEED = 11
N_FOLDS = 5
S1_LAM = 1e-3
S0_C = 1.0
S3_LAM, S3_ALPHA = 1e-2, 0.1
X2_TLAM = 1e-2
X2_TFEAT = 'lm70'
MIN_EVENTS_ONE = 10
FALLBACK_C = 0.5
MAKER_N, MAKER_SEED = 300, 13
TEACHER = {100: ('cox_strat', 0.1), 150: ('aft_weibull', 0.1), 200: ('aft_weibull', 0.1)}
H = 300.0
BOOT_SEED = 20261005
HYP_ARMS = ['S1', 'S0', 'S3', 'T', 'S1_maker']


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 22), b''):
            h.update(blk)
    return h.hexdigest()


def get_role_data(role, addendum=None):
    if role == 'eval':
        tte, specs, ro = load('eval', addendum=addendum)
    elif role == 'dev':
        tte, specs, ro = load('dev')
    else:
        raise ValueError(role)
    split = pd.read_csv(os.path.join(ROOT, 'splits', 'split.csv'))
    allowed = set(split.loc[split.role == role, 'vehicle_id'])
    for name, df in (('tte', tte), ('specs', specs), ('readouts', ro)):
        bad = set(df.vehicle_id.unique()) - allowed
        assert not bad, f'GUARD: {name} contains {len(bad)} trucks outside role {role}'
    d = tte.merge(specs, on='vehicle_id').sort_values('vehicle_id').reset_index(drop=True)
    d = d.rename(columns={'length_of_study_time_step': 'T', 'in_study_repair': 'E'})
    v = d.vehicle_id.values
    d['fold'] = -1
    for k, (_, te) in enumerate(KFold(N_FOLDS, shuffle=True, random_state=FOLD_SEED).split(v)):
        d.loc[te, 'fold'] = k
    return d, ro


def build_features(d, ro):
    vids = d.vehicle_id.values
    specs = d[['vehicle_id'] + [f'Spec_{i}' for i in range(8)]].reset_index(drop=True)
    R2, X1T = {}, {}
    for c in CS:
        R2[c] = x2lib.readout_feats(ro, vids, c, X2_TFEAT)
        X1T[c] = x1lib.feature_sets(specs, ro, vids, c)['specs+lm70'].reset_index(drop=True)
    return R2, X1T


G = {}


def init_worker(payload):
    G.update(payload)
    warnings.filterwarnings('ignore')


def _finite(a):
    return a is not None and np.all(np.isfinite(a))


def _s1_fit(d, tr, te, Tc, Ec, cats=None):
    Xtr, cats = x2lib.onehot(d.iloc[tr], cats)
    Xte, _ = x2lib.onehot(d.iloc[te], cats)
    m = x2lib.fit_lognormal(Xtr, Tc[tr], Ec[tr], lam=S1_LAM)
    mu = x2lib.ln_mu(m, Xte)
    return dict(risk=-mu, p300=norm.cdf((np.log(H) - mu) / m['sigma']), ok=bool(m['ok']),
                theta=np.r_[m['b0'], m['b'], np.log(m['sigma'])], cats=cats, Xtr=Xtr, Xte=Xte)


def _holder(d, idx, te, Tc, Ec):
    ne = int(Ec[idx].sum())
    info = dict(n=int(len(idx)), events_c=ne, fallback=False, reason='', ok=None)
    if ne < MIN_EVENTS_ONE:
        info.update(fallback=True, reason=f'<{MIN_EVENTS_ONE} events at c')
        return None, info
    try:
        r = _s1_fit(d, idx, te, Tc, Ec)
    except Exception as ex:
        info.update(fallback=True, reason=f'exception {type(ex).__name__}')
        return None, info
    info['ok'] = r['ok']
    if not _finite(r['risk']):
        info.update(fallback=True, reason='non-finite predictions')
        return None, info
    return r['risk'], info


def fit_fold(c, k):
    t0 = time.time()
    d, R2, X1T = G['d'], G['R2'][c], G['X1T'][c]
    Tc, Ec = x2lib.censor(d, c)
    fold = d.fold.values
    tr = np.where(fold != k)[0]; te = np.where(fold == k)[0]
    risks, p300, info, tim = {}, {}, {}, {}

    s = time.time(); r = _s1_fit(d, tr, te, Tc, Ec); cats = r['cats']
    risks['S1'] = r['risk']; p300['S1'] = r['p300']; info['S1_ok'] = r['ok']; tim['S1'] = time.time() - s

    s = time.time()
    lr = LogisticRegression(C=S0_C, max_iter=2000).fit(r['Xtr'], Ec[tr])
    risks['S0'] = lr.predict_proba(r['Xte'])[:, 1]; tim['S0'] = time.time() - s
    ev = tr[Ec[tr] == 1]
    Xev, _ = x2lib.onehot(d.iloc[ev], cats)
    risks['S0a'] = -Ridge(alpha=1.0).fit(Xev, np.log(Tc[ev])).predict(r['Xte'])

    s = time.time()
    for fk, tag in (('fleet_random', 'S1_one'), ('fleet_spec3', 'S1_spec3')):
        fl = d[fk].values
        for g in sorted(np.unique(fl)):
            idx = tr[fl[tr] == g]
            rk, inf = _holder(d, idx, te, Tc, Ec)
            risks[f'{tag}|{g}'] = rk; info[f'{tag}|{g}'] = inf
    rng = np.random.default_rng(MAKER_SEED + k)
    midx = np.sort(rng.choice(tr, MAKER_N, replace=False))
    rk, inf = _holder(d, midx, te, Tc, Ec)
    inf['first_ids'] = d.vehicle_id.values[midx[:5]].tolist()
    risks['S1_maker'] = rk; info['S1_maker'] = inf; tim['holders'] = time.time() - s

    s = time.time()

    def teacher_fit_predict(tr_, te_, cats_):
        Xs_tr, _ = x2lib.onehot(d.iloc[tr_], cats_); Xs_te, _ = x2lib.onehot(d.iloc[te_], cats_)
        Ftr = np.hstack([Xs_tr, R2[tr_]]); Fte = np.hstack([Xs_te, R2[te_]])
        st = x2lib.Std().fit(Ftr)
        m = x2lib.fit_lognormal(st(Ftr), Tc[tr_], Ec[tr_], lam=X2_TLAM)
        return x2lib.ln_mu(m, st(Fte)), m['sigma']

    Xtr = r['Xtr']; Xte = r['Xte']
    nmu = np.zeros(len(tr))
    for g in np.unique(fold[tr]):
        gi = fold[tr] == g
        if Ec[tr[~gi]].sum() < 3:
            nmu[gi] = np.nan; continue
        nmu[gi], _ = teacher_fit_predict(tr[~gi], tr[gi], cats)
    ok = ~np.isnan(nmu)
    info['S3'] = dict(n_teacher_ok=int(ok.sum()))
    if ok.sum() >= 50:
        tmu = np.clip(nmu[ok], np.log(c) - 2, np.log(c) + 8)
        m = x2lib.fit_lognormal(Xtr[ok], Tc[tr[ok]], Ec[tr[ok]], lam=S3_LAM, alpha=S3_ALPHA, target=tmu)
        mu = x2lib.ln_mu(m, Xte)
        risks['S3'] = -mu; p300['S3'] = norm.cdf((np.log(H) - mu) / m['sigma']); info['S3']['ok'] = bool(m['ok'])
        info['S3']['teacher_mu_clip_frac'] = float(np.mean((nmu[ok] < np.log(c) - 2) | (nmu[ok] > np.log(c) + 8)))
    else:
        risks['S3'] = None
    tim['S3'] = time.time() - s

    s = time.time()
    model, hyp = TEACHER[c]
    a, b = x1lib.prep(X1T.iloc[tr], X1T.iloc[te])
    if model == 'cox_strat':
        from lifelines import CoxPHFitter
        dd = pd.DataFrame(a, columns=[f'x{i}' for i in range(a.shape[1])]); dd['T'] = Tc[tr]; dd['E'] = Ec[tr]
        dd['fleet'] = d.fleet_random.values[tr]
        m = CoxPHFitter(penalizer=hyp).fit(dd, 'T', 'E', strata=['fleet'])
        lp = -(b @ m.params_.values)
    else:
        th = x1lib.fit_aft(a, Tc[tr], Ec[tr], lam=hyp, dist='weibull')
        lp = x1lib.aft_predict(th, b, 'weibull')['lp']
    risks['T'] = -lp; tim['T'] = time.time() - s

    counts = dict(n_train=int(len(tr)), n_test=int(len(te)), events_c_train=int(Ec[tr].sum()),
                  events_full_test=int(d.E.values[te].sum()), test_in_study_after_c=int((d['T'].values[te] > c).sum()),
                  fleet_random_train={str(g): [int((d.fleet_random.values[tr] == g).sum()),
                                               int(Ec[tr][d.fleet_random.values[tr] == g].sum())]
                                      for g in sorted(np.unique(d.fleet_random))})
    return dict(c=c, k=k, te=te, risks=risks, p300=p300, info=info, counts=counts, S1_theta=r['theta'],
                timing=dict(tim, total=time.time() - t0),
                _nmu=nmu, _cats=cats, _Xtr=Xtr, _Xte=Xte)


def conc_parts(T, E, risk):
    ev = np.where(E == 1)[0]
    comp = (T[None, :] > T[ev][:, None])
    if risk is None:
        return ev, comp, None
    ri = risk[ev][:, None]
    conc = ((ri > risk[None, :]) + 0.5 * (ri == risk[None, :])) * comp
    return ev, comp, conc


def boot_counts(n_per_fold, B, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    W = [np.zeros((n, B), np.float32) for n in n_per_fold]
    for b in range(B):
        for k, n in enumerate(n_per_fold):
            W[k][:, b] = np.bincount(rng.integers(0, n, n), minlength=n)
    return W


def weighted_c(ev, comp, conc, W, chunk=250):
    out = np.empty(W.shape[1])
    cf = comp.astype(np.float64); kf = conc.astype(np.float64)
    for s in range(0, W.shape[1], chunk):
        w = W[:, s:s + chunk].astype(np.float64); we = w[ev]
        out[s:s + chunk] = (we * (kf @ w)).sum(0) / (we * (cf @ w)).sum(0)
    return out


def km_risk_w(t, e, w, h):
    m = w > 0
    t, e, w = t[m], e[m], w[m]
    o = np.argsort(t, kind='mergesort'); t, e, w = t[o], e[o], w[o]
    ut, idx = np.unique(t, return_index=True)
    dw = np.add.reduceat(e * w, idx)
    atrisk = w.sum() - np.r_[0, np.cumsum(w)[:-1]][idx]
    keep = ut <= h
    return 1 - np.prod(1 - dw[keep] / atrisk[keep])


def cat_measures(dte, levels, p_by_arm, w):
    T, E = dte['T'].values.astype(float), dte['E'].values.astype(float)
    truth, pred = {}, {a: {} for a in p_by_arm}
    for f, cats in levels.items():
        col = dte[f].values
        masks = [col == kk for kk in cats]
        truth[f] = np.array([km_risk_w(T[m], E[m], w[m], H) for m in masks])
        for a, p in p_by_arm.items():
            pred[a][f] = np.array([np.sum(p[m] * w[m]) / np.sum(w[m]) for m in masks])
    return {a: x3common.measures(pred[a], truth) for a in p_by_arm}
