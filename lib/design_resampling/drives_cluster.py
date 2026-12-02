from pathlib import Path
import json, os, sys, time
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'scripts'))
import fleetpaths
OUT_DIR = HERE / "out"
OUT_DIR.mkdir(exist_ok=True)

V = HERE.parent / 'ranking_sensitivity/vendor/drives'
REC = HERE.parent / 'drive_capture/fixed/out/eval'
sys.path.insert(0, V); sys.path.insert(0, HERE)
import lib, use1
import cboot as cb

T0 = time.time()
B = 2000; SEED = 20261024
D = pd.read_parquet(fleetpaths.require('backblaze_cache') / 'drives_eval.parquet')
D = D[D.age0.notna()].reset_index(drop=True)
CEN = use1.CENTRES
z = np.load(os.path.join(REC, 'point_use1_dd90.npz'))
ARMS = ['pooled'] + [f'one_{c}' for c in CEN]
R = {k: z[k] for k in ARMS}
fold = D.fold.values
models = sorted(D.model0.unique()); G = len(models)
mi = pd.Categorical(D.model0.values, categories=models).codes
Tst = D.exit_day.values + 1.0; E = D.event.values.astype(float); HB = 182.0
BL = cb.Blocks(mi, fold)

rec_boot = json.load(open(os.path.join(REC, 'boot.json')))['use1_dd90_harrell']
masks = {(k, j): (fold == k) & (mi == j) for k in range(5) for j in range(G)}
SV = {kj: lib.Surv(Tst[m], E[m]) for kj, m in masks.items() if m.any()}
score_f = {a: np.array([[R[a][masks[k, j]].mean() if masks[k, j].any() else np.nan for j in range(G)] for k in range(5)]) for a in ARMS}
inc0 = np.array([[SV[k, j].km_event(np.ones(masks[k, j].sum()), HB)[0] if (k, j) in SV else np.nan for j in range(G)] for k in range(5)])


def design_corr(idx, inc):
    out = {}
    for a in ARMS:
        s = [cb.corr(score_f[a][k][idx], inc[k]) for k in range(5)]
        out[a] = (np.mean([x[0] for x in s]), np.mean([x[1] for x in s]))
    return out


p = design_corr(np.arange(G), inc0)
C0 = use1.score(D, R)
dC0 = float(C0['pooled'][0] - np.mean([C0[f'one_{c}'][0] for c in CEN]))
chk_C = max(abs(C0[a][0] - rec_boot[a]['point']) for a in ARMS)
rec_unit = np.array(rec_boot['pooled']['boot']) - np.mean([rec_boot[f'one_{c}']['boot'] for c in CEN], 0)
print('checks', chk_C, dC0, flush=True)

rng = np.random.default_rng(SEED)
rng2 = np.random.default_rng([SEED, 2])
IDX = rng.integers(0, G, (B, G))
res = {st: {a: np.zeros((B, 2)) for a in ARMS} for st in ('one', 'two')}
CH = 250
W1 = np.zeros((CH, len(D)), np.float32); W2 = np.zeros((CH, len(D)), np.float32)
H1v = {'one': [], 'two': []}
for b in range(B):
    idx = IDX[b]
    inc1 = inc0[:, idx]
    # Columns follow draw positions so repeated models keep separate outcomes aligned with idx.
    inc2 = np.full((5, G), np.nan)
    for c, j in enumerate(idx):
        w = BL.copy_weights(rng2, j)
        for k in range(5):
            if (k, j) in SV:
                m = masks[k, j]; inc2[k, c] = SV[k, j].km_event(w[m], HB)[0]
    for st, inc in (('one', inc1), ('two', inc2)):
        r = design_corr(idx, inc)
        for a in ARMS:
            res[st][a][b] = r[a]
    W1[b % CH] = BL.one_stage(idx); W2[b % CH] = BL.two_stage(rng2, idx)
    if (b + 1) % CH == 0:
        for st, W in (('one', W1), ('two', W2)):
            Cb = use1.score(D, R, W)
            H1v[st].append(Cb['pooled'] - np.mean([Cb[f'one_{c}'] for c in CEN], 0))
    if b % 500 == 0:
        print('design draw', b, round(time.time() - T0, 1), flush=True)

out = dict(post_hoc=True, B=B, seed=SEED, n_designs=G, models=models,
           checks=dict(C_point_vs_record=chk_C),
           degenerate_constant_truth_lists=dict(cb.DEGEN), design={}, H1={})
for st in ('one', 'two'):
    o = {}
    for j, name in enumerate(('spearman', 'kendall')):
        pp = p['pooled'][j]; po = np.mean([p[f'one_{c}'][j] for c in CEN])
        dp = res[st]['pooled'][:, j]; do = np.mean([res[st][f'one_{c}'][:, j] for c in CEN], 0)
        o[name] = dict(pooled=cb.summ(pp, dp), avg_single=cb.summ(po, do), diff=cb.summ(pp - po, dp - do))
    out['design'][st + '_stage'] = o
print('design done', round(time.time() - T0, 1), flush=True)

for st in ('one', 'two'):
    out['H1'][st + '_stage'] = cb.summ(dC0, np.concatenate(H1v[st]))
out['H1']['record_unit_bootstrap'] = dict(est=dC0, ci95=lib.ci(rec_unit))
out['runtime_s'] = round(time.time() - T0, 1)
json.dump(out, open(os.path.join(OUT_DIR, 'drives_cluster.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'models'}, indent=1))
