import numpy as np, pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
import lib

CENTRES = ['ams5', 'iad1', 'phx1', 'sac0', 'sac2']
MINCAT = 5


def labels(D, dd):
    ex = np.minimum(D.exit_day.values, dd)
    e = ((D.event.values == 1) & (D.exit_day.values <= dd)).astype(float)
    return D.age0.values + ex + 1.0, e


def full(D):
    return D.age0.values + D.exit_day.values + 1.0, D.event.values.astype(float), D.age0.values


def catalogue(D, w, holder):
    cats = {}
    for col in ('model0', 'mfr'):
        cnt = {}
        hs = np.zeros(len(D), int) if holder is None else holder
        for j in np.unique(hs):
            m = hs == j
            for k, v in pd.Series(w[m]).groupby(D[col].values[m]).sum().items():
                cnt[k] = cnt.get(k, 0) + v
        cats[col] = sorted(k for k, v in cnt.items() if v >= MINCAT)
    return cats


def design(D, cats):
    blocks = [np.stack([(D[c].values == k) for k in cats[c]], 1).astype(float) for c in ('model0', 'mfr')]
    return np.hstack(blocks + [np.log(D.cap0.values / 1e12)[:, None]])


def fit_arm(Dtr, wtr, Dte, dd, lam, holder=None):
    cats = catalogue(Dtr, wtr, holder)
    A, B = design(Dtr, cats), design(Dte, cats)
    A, B, _ = lib.prep_fed(A, B, holder, wtr)
    t, e = labels(Dtr, dd)
    info = {}
    th = lib.fit(lib.make_parts(A, t, e, Dtr.age0.values, wtr, holder), lam, log=info)
    info['n_events'] = float((wtr * e).sum())
    return lib.mu_of(th, B), th, info


def crossfit(D, dd, lam, w=None, arms=('pooled', 'fed', 'one', 'sm', 'fin', 'clf'), seed=20261023, lam_one=None):
    n = len(D); w = np.ones(n) if w is None else w
    R = {}; LOG = []; LAMS = {}
    hold = pd.Categorical(D.dc0.values, categories=CENTRES).codes
    for f in range(5):
        tr = np.where((D.fold.values != f) & (w > 0))[0]; te = np.where(D.fold.values == f)[0]
        Dtr, Dte, wtr = D.iloc[tr], D.iloc[te], w[tr]
        def put(name, r):
            R.setdefault(name, np.full(n, np.nan))[te] = r
        if 'pooled' in arms:
            mu, th, info = fit_arm(Dtr, wtr, Dte, dd, lam); put('pooled', -mu); LOG.append(dict(fold=f, arm='pooled', **info))
            R.setdefault('_theta_pooled', {})[f] = th
        if 'fed' in arms:
            mu, th, info = fit_arm(Dtr, wtr, Dte, dd, lam, holder=hold[tr]); put('fed', -mu); LOG.append(dict(fold=f, arm='fed', **info))
            R.setdefault('_theta_fed', {})[f] = th
        _, etr = labels(Dtr, dd)
        if 'one' in arms:
            for j, c in enumerate(CENTRES):
                m = hold[tr] == j
                nev = float((wtr[m] * etr[m]).sum())
                if nev < 10:
                    put(f'one_{c}', np.zeros(len(te))); LOG.append(dict(fold=f, arm=f'one_{c}', n_events=nev, chance=True))
                    if 'onetuned' in arms:
                        put(f'onet_{c}', np.zeros(len(te)))
                    continue
                mu, th, info = fit_arm(Dtr.iloc[np.where(m)[0]], wtr[m], Dte, dd, lam); put(f'one_{c}', -mu)
                LOG.append(dict(fold=f, arm=f'one_{c}', **info))
                if 'onetuned' in arms:
                    key = (f, c)
                    if lam_one is not None and key in lam_one:
                        lt = lam_one[key]
                    else:
                        lt = tune_lam(Dtr.iloc[np.where(m)[0]], wtr[m], dd)
                    LAMS[key] = lt
                    mu, th, info = fit_arm(Dtr.iloc[np.where(m)[0]], wtr[m], Dte, dd, lt); put(f'onet_{c}', -mu)
        if 'sm' in arms:
            for j, c in enumerate(CENTRES):
                nj = int((hold[tr] == j).sum())
                rng = np.random.default_rng([seed, dd, f, j])
                pick = np.sort(rng.choice(len(tr), nj, replace=False))
                nev = float((wtr[pick] * etr[pick]).sum())
                if nev < 10:
                    put(f'sm_{c}', np.zeros(len(te))); continue
                mu, th, info = fit_arm(Dtr.iloc[pick], wtr[pick], Dte, dd, lam); put(f'sm_{c}', -mu)
                LOG.append(dict(fold=f, arm=f'sm_{c}', **info))
        if 'fin' in arms or 'clf' in arms:
            cats = catalogue(Dtr, wtr, None)
            A, B, _ = lib.prep_fed(design(Dtr, cats), design(Dte, cats), None, wtr)
            t, e = labels(Dtr, dd)
            if 'fin' in arms:
                m = e == 1
                r = Ridge(alpha=lam * wtr[m].sum()).fit(A[m], np.log(t[m]), sample_weight=wtr[m])
                put('fin', -r.predict(B))
            if 'clf' in arms:
                c = LogisticRegression(C=1.0 / (lam * wtr.sum()), max_iter=2000).fit(A, e, sample_weight=wtr)
                put('clf', c.decision_function(B))
    R['_lam_one'] = LAMS
    return R, LOG


GRID = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def tune_lam(Dtr, wtr, dd):
    inner = (Dtr.h.values // 15) % 3
    nll = np.zeros(len(GRID))
    t, e = labels(Dtr, dd)
    for k in range(3):
        a, v = inner != k, inner == k
        cats = catalogue(Dtr[a], wtr[a], None)
        A, V, _ = lib.prep_fed(design(Dtr[a], cats), design(Dtr[v], cats), None, wtr[a])
        th = None
        for gi in range(len(GRID) - 1, -1, -1):
            th = lib.fit([(A, t[a], e[a], Dtr.age0.values[a], wtr[a])], GRID[gi], theta0=th)
            nll[gi] += lib.nll_grad(th, V, t[v], e[v], Dtr.age0.values[v], wtr[v])[0]
    return float(GRID[int(np.argmin(nll))])


def score(D, R, W=None, uno=False):
    t, e, a = full(D)
    out = {}
    for f in range(5):
        te = np.where(D.fold.values == f)[0]
        K = lib.AgeC(t[te], e[te], a[te], None if W is None else W[:, te], uno=uno)
        for k, r in R.items():
            if k.startswith('_'):
                continue
            out.setdefault(k, []).append(K.series(r[te]))
    return {k: np.mean(v, axis=0) for k, v in out.items()}
