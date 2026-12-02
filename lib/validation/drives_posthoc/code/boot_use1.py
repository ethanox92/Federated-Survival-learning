import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pcommon import *

T0 = time.time()
D = load_drives()
R = load_npz(F_U1); F = load_npz(os.path.join(OUT, 'fits.npz'))
arms = {'pooled': R['pooled'], 'clf': R['clf'], 'ipcw_clf': F['use1_ipcw_clf'], 'ipcw_clf_age': F['use1_ipcw_clf_age']}
W = strat_boot_u8(D.dc0.values, B_DRAWS, SEED_U1)
pt = {k: float(v[0]) for k, v in use1.score(D, arms).items()}
bs = {k: [] for k in arms}
for c0 in range(0, B_DRAWS, 250):
    s = use1.score(D, arms, W[c0:c0 + 250].astype(np.float32))
    for k in arms:
        bs[k].append(s[k])
    print('draws', c0 + 250, round(time.time() - T0), 's', flush=True)
bs = {k: np.concatenate(v) for k, v in bs.items()}
rec = json.load(open(F_BOOT1))['use1_dd90_harrell']
repro = dict(pooled_boot_maxdiff=float(np.abs(bs['pooled'] - np.array(rec['pooled']['boot'])).max()),
             clf_boot_maxdiff=float(np.abs(bs['clf'] - np.array(rec['clf']['boot'])).max()))
print('record bootstrap reproduced:', repro, flush=True)


def rule(lo, hi, tol):
    if lo >= -tol and hi <= tol:
        return 'same'
    if lo > 0:
        return 'survival better'
    if hi < 0:
        return 'classifier better'
    return 'undecided'


res = dict(points=pt, ci={k: ci(v) for k, v in bs.items()}, record_bootstrap_reproduction=repro, contrasts={})
for other in ('clf', 'ipcw_clf', 'ipcw_clf_age'):
    d = bs['pooled'] - bs[other]; lo, hi = ci(d)
    res['contrasts'][f'pooled - {other}'] = dict(point=pt['pooled'] - pt[other], ci=[lo, hi], verdict=rule(lo, hi, 0.01))
d = bs['ipcw_clf'] - bs['clf']
res['contrasts']['ipcw_clf - clf'] = dict(point=pt['ipcw_clf'] - pt['clf'], ci=ci(d))
mods = sorted(D.model0.unique())
mean_by = lambda r: np.array([r[D.model0.values == m].mean() for m in mods])
from scipy.stats import spearmanr
res['model_rank_spearman'] = {k: float(spearmanr(mean_by(arms['pooled']), mean_by(arms[k])).correlation) for k in ('clf', 'ipcw_clf')}
res['settings'] = dict(B=B_DRAWS, seed=SEED_U1, dd=90, measure='Harrell-type C on age scale, delayed entry, mean over 5 test folds (use1.score)')
res['runtime_s'] = round(time.time() - T0, 1)
json.dump(res, open(os.path.join(OUT, 'n2_use1.json'), 'w'), indent=1)
print(json.dumps(res['contrasts'], indent=1)); print('done', res['runtime_s'])
