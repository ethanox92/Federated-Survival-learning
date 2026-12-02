from pathlib import Path
import json, os, sys, time, types
import numpy as np, pandas as pd
from sklearn.model_selection import KFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'scripts'))
import fleetpaths
OUT_DIR = HERE / "out"
OUT_DIR.mkdir(exist_ok=True)

VT = fleetpaths.require('scania_prepared')
stub = types.ModuleType('shared'); stub_d = types.ModuleType('shared.data')
stub_d.load = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('not used'))
stub.data = stub_d; sys.modules['shared'] = stub; sys.modules['shared.data'] = stub_d
sys.path.insert(0, str(HERE.parent / 'ranking_sensitivity/vendor/trucks')); sys.path.insert(0, HERE)
import harness as hz
import cboot as cb
x2lib = hz.x2lib
T0 = time.time()
CS = [150, 200]; B = 2000; HB = 200.0; SEED = 20261024

DV = os.path.join(VT, 'data')
split = pd.read_csv(VT / 'splits/split.csv')
ids = split.loc[split.role == 'eval', ['vehicle_id', 'fleet_random', 'fleet_spec3']]
tte = pd.read_parquet(os.path.join(DV, 'tte.parquet')).merge(ids, on='vehicle_id')
specs = pd.read_parquet(os.path.join(DV, 'specs.parquet')).merge(ids[['vehicle_id']], on='vehicle_id')
d = tte.merge(specs, on='vehicle_id').sort_values('vehicle_id').reset_index(drop=True)
d = d.rename(columns={'length_of_study_time_step': 'T', 'in_study_repair': 'E'})
d['fold'] = -1
for k, (_, te) in enumerate(KFold(hz.N_FOLDS, shuffle=True, random_state=hz.FOLD_SEED).split(d.vehicle_id.values)):
    d.loc[te, 'fold'] = k
fold = d.fold.values; fl = d.fleet_random.values; FLEETS = sorted(np.unique(fl))
Tall = d['T'].values.astype(float); Eall = d['E'].values.astype(int)
SPECS = [f'Spec_{i}' for i in range(8)]
cell = d[SPECS].astype(str).agg('|'.join, axis=1).values
vc = pd.Series(cell).value_counts(); CELLS = sorted(vc[vc >= 100].index)
ALLC = sorted(vc.index); gall = pd.Categorical(cell, categories=ALLC).codes

risks = {c: {} for c in CS}; fb = {c: 0 for c in CS}
for c in CS:
    Tc, Ec = x2lib.censor(d, c)
    for arm in ['S1'] + [f'S1_one|{g}' for g in FLEETS]:
        risks[c][arm] = np.full(len(d), np.nan)
    for k in range(hz.N_FOLDS):
        tr = np.where(fold != k)[0]; te = np.where(fold == k)[0]
        r = hz._s1_fit(d, tr, te, Tc, Ec); risks[c]['S1'][te] = r['risk']
        for g in FLEETS:
            rk, inf = hz._holder(d, tr[fl[tr] == g], te, Tc, Ec)
            if rk is None:
                fb[c] += 1; rk = np.zeros(len(te))
            risks[c][f'S1_one|{g}'][te] = rk
print('fits done', round(time.time() - T0, 1), 'fallbacks', fb, flush=True)
assert all(v == 0 for v in fb.values())
np.savez_compressed(os.path.join(OUT_DIR, 'trucks_risks.npz'), **{f'{c}|{a}': v for c in CS for a, v in risks[c].items()})

rec = pd.read_csv(VT / 'eval/results_eval/contrasts.csv').set_index('id')
cmask = [cell == cc for cc in CELLS]
gc = np.full(len(d), -1)
for j, m in enumerate(cmask):
    gc[m] = j
ARMS = ['S1'] + [f'S1_one|{g}' for g in FLEETS]

FP = []
for k in range(hz.N_FOLDS):
    te = np.where(fold == k)[0]
    ev, comp, _ = hz.conc_parts(Tall[te], Eall[te], None)
    conc = {}
    for c in CS:
        for a in ARMS:
            _, _, conc[c, a] = hz.conc_parts(Tall[te], Eall[te], risks[c][a][te])
    FP.append((te, ev, comp.astype(np.float64), {ka: v.astype(np.float64) for ka, v in conc.items()}))


def h1(W):
    # Matrix products evaluate within-fold concordance for all weight columns together.
    Cs = {(c, a): [] for c in CS for a in ARMS}
    for te, ev, comp, conc in FP:
        w = W[te]
        den = (w[ev] * (comp @ w)).sum(0)
        for ka, M in conc.items():
            Cs[ka].append((w[ev] * (M @ w)).sum(0) / den)
    return {c: np.mean(Cs[c, 'S1'], 0) - np.mean([np.mean(Cs[c, f'S1_one|{g}'], 0) for g in FLEETS], 0) for c in CS}


p0 = h1(np.ones((len(d), 1)))
checks = {c: float(abs(p0[c][0] - rec.loc[f'H1_c{c}', 'est'])) for c in CS}
print('H1 point checks', checks, flush=True)

inside = gc >= 0
BL15 = cb.Blocks(gc[inside], fold[inside]); ix_in = np.where(inside)[0]
Tin, Ein = Tall[ix_in], Eall[ix_in].astype(float)
gin = gc[inside]
inc_pt = np.array([hz.km_risk_w(Tin[gin == j], Ein[gin == j], np.ones((gin == j).sum()), HB) for j in range(len(CELLS))])
sc_pt = {c: {a: np.array([risks[c][a][ix_in][gin == j].mean() for j in range(len(CELLS))]) for a in ARMS} for c in CS}
within_cell_ptp = max(float(np.ptp(risks[c][a][ix_in][gin == j])) for c in CS for a in ARMS for j in range(len(CELLS)))


def dcorr(c, idx, inc, sc=None):
    return {a: cb.corr((sc_pt[c][a][idx] if sc is None else sc[a]), inc) for a in ARMS}


pp = {c: dcorr(c, np.arange(len(CELLS)), inc_pt) for c in CS}
rng = np.random.default_rng(SEED); rng2 = np.random.default_rng([SEED, 2])
G15 = len(CELLS); IDX = rng.integers(0, G15, (B, G15))
dres = {st: {c: {a: np.zeros((B, 2)) for a in ARMS} for c in CS} for st in ('one', 'two')}
for b in range(B):
    idx = IDX[b]
    inc2 = np.zeros(G15); sc2 = {c: {a: np.zeros(G15) for a in ARMS} for c in CS}
    for q, j in enumerate(idx):
        w = BL15.copy_weights(rng2, j); m = gin == j
        inc2[q] = hz.km_risk_w(Tin[m], Ein[m], w[m], HB)
        for c in CS:
            for a in ARMS:
                sc2[c][a][q] = np.sum(w[m] * risks[c][a][ix_in][m]) / w[m].sum()
    for c in CS:
        r1 = dcorr(c, idx, inc_pt[idx]); r2 = dcorr(c, idx, inc2, sc2[c])
        for a in ARMS:
            dres['one'][c][a][b] = r1[a]; dres['two'][c][a][b] = r2[a]
print('design boot done', round(time.time() - T0, 1), flush=True)

OUT = dict(post_hoc=True, B=B, seed=SEED, n_cells15=G15, n_cells_all=len(ALLC), trucks=len(d),
           cell_size_all=dict(min=int(vc.min()), median=float(vc.median()), max=int(vc.max()), singletons=int((vc == 1).sum())),
           within_cell_score_range_max=within_cell_ptp, checks=dict(H1_point_vs_record=checks),
           design={}, H1={})
for st in ('one', 'two'):
    OUT['design'][st + '_stage'] = {}
    for c in CS:
        o = {}
        for j, name in enumerate(('spearman', 'kendall')):
            a0 = pp[c]['S1'][j]; o0 = np.mean([pp[c][f'S1_one|{g}'][j] for g in FLEETS])
            da = dres[st][c]['S1'][:, j]; do = np.mean([dres[st][c][f'S1_one|{g}'][:, j] for g in FLEETS], 0)
            o[name] = dict(pooled=cb.summ(a0, da), avg_single=cb.summ(o0, do), diff=cb.summ(a0 - o0, da - do))
        OUT['design'][st + '_stage'][str(c)] = o

BLA = cb.Blocks(gall, fold); GA = len(ALLC)
rngH = np.random.default_rng([SEED, 1]); rngH2 = np.random.default_rng([SEED, 3])
H = {st: {c: [] for c in CS} for st in ('one', 'two')}
CH = 250
for s in range(0, B, CH):
    W1 = np.zeros((len(d), CH)); W2 = np.zeros((len(d), CH))
    for q in range(CH):
        idx = rngH.integers(0, GA, GA)
        W1[:, q] = BLA.one_stage(idx); W2[:, q] = BLA.two_stage(rngH2, idx)
    for st, W in (('one', W1), ('two', W2)):
        r = h1(W)
        for c in CS:
            H[st][c].append(r[c])
    print('H1 chunk', s, round(time.time() - T0, 1), flush=True)
for st in ('one', 'two'):
    OUT['H1'][st + '_stage'] = {str(c): cb.summ(p0[c][0], np.concatenate(H[st][c])) for c in CS}
OUT['H1']['record_unit_bootstrap'] = {str(c): dict(est=float(rec.loc[f'H1_c{c}', 'est']), ci95=[float(rec.loc[f'H1_c{c}', 'lo']), float(rec.loc[f'H1_c{c}', 'hi'])]) for c in CS}
OUT['degenerate_constant_truth_lists'] = dict(cb.DEGEN)
OUT['runtime_s'] = round(time.time() - T0, 1)
json.dump(OUT, open(os.path.join(OUT_DIR, 'trucks_cluster.json'), 'w'), indent=1)
print(json.dumps(OUT, indent=1))
