import json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
V = os.path.join(HERE, 'vendor', 'drives')
sys.path.insert(0, V)
import lib, use1

P = json.load(open(os.path.join(V, 'settings.json')))
DD = P['use1']['primary_day']
LAM = P['use1']['lam']
CEN = use1.CENTRES
REC_RESULTS = os.path.join(BASE, 'backblaze', 'out', 'eval', 'results.json')
REC_NPZ = os.path.join(BASE, 'backblaze', 'out', 'eval', 'point_use1_dd90.npz')
REC_BOOT = os.path.join(BASE, 'backblaze', 'out', 'eval', 'boot.json')


def load():
    D = pd.read_parquet(os.path.join(BASE, 'backblaze', 'cache', 'drives_eval.parquet'))
    return D[D.age0.notna()].reset_index(drop=True)


def models(D):
    return sorted(D.model0.unique())


def per_model_fold_mean(D, r):
    M = models(D); out = np.zeros(len(M))
    for i, m in enumerate(M):
        out[i] = np.mean([r[(D.model0.values == m) & (D.fold.values == f)].mean() for f in range(5)])
    return out


def fold_fit(D, f, dd=DD, lam=LAM, extra=None, extra_te=None):
    tr = np.where(D.fold.values != f)[0]; te = np.where(D.fold.values == f)[0]
    Dtr, Dte = D.iloc[tr], D.iloc[te]; w = np.ones(len(tr))
    cats = use1.catalogue(Dtr, w, None)
    A, B = use1.design(Dtr, cats), use1.design(Dte, cats)
    if extra is not None:
        A = np.hstack([A, extra(Dtr)]); B = np.hstack([B, extra(Dte) if extra_te is None else extra_te(Dte)])
    A, B, keep = lib.prep_fed(A, B, None, w)
    t, e = use1.labels(Dtr, dd)
    return dict(tr=tr, te=te, A=A, B=B, t=t, e=e, a=Dtr.age0.values, cats=cats, keep=keep)


def aic_parts(nll_no_jac, e, t, k):
    nll = nll_no_jac + float((e * np.log(t)).sum())
    return -nll, 2 * nll + 2 * k


def spearman(x, y):
    from scipy.stats import spearmanr
    return float(spearmanr(x, y).correlation)
