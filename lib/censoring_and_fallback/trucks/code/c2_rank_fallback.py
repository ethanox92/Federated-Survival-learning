import sys
from pathlib import Path
if "fleetpaths" not in sys.modules:
    project = next(parent for parent in Path(__file__).resolve().parents if (parent / "scripts" / "fleetpaths.py").is_file())
    sys.path.insert(0, str(project / "scripts"))
import fleetpaths
import json, os, sys, time, types
import numpy as np, pandas as pd
from sklearn.model_selection import KFold

HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
T4 = str(fleetpaths.get("scania_prepared"))
stub = types.ModuleType('shared'); stub_d = types.ModuleType('shared.data')
stub_d.load = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('not used'))
stub.data = stub_d; sys.modules['shared'] = stub; sys.modules['shared.data'] = stub_d
sys.path.insert(0, os.path.join(BASE, 'vendor', 'rank'))
import harness as hz

T0 = time.time(); B = 2000
split = pd.read_csv(os.path.join(T4, 'splits', 'split.csv'))
ids = split.loc[split.role == 'eval', ['vehicle_id', 'fleet_random', 'fleet_spec3']]
tte = pd.read_parquet(os.path.join(T4, 'data', 'tte.parquet')).merge(ids, on='vehicle_id')
specs = pd.read_parquet(os.path.join(T4, 'data', 'specs.parquet')).merge(ids[['vehicle_id']], on='vehicle_id')
d = tte.merge(specs, on='vehicle_id').sort_values('vehicle_id').reset_index(drop=True)
d = d.rename(columns={'length_of_study_time_step': 'T', 'in_study_repair': 'E'})
d['fold'] = -1
for k, (_, te) in enumerate(KFold(hz.N_FOLDS, shuffle=True, random_state=hz.FOLD_SEED).split(d.vehicle_id.values)):
    d.loc[te, 'fold'] = k
n = len(d); fold = d.fold.values; vid = d.vehicle_id.values
REC = json.load(open(os.path.join(T4, 'eval', 'results_eval', 'results.json')))
CON = pd.read_csv(os.path.join(T4, 'eval', 'results_eval', 'contrasts.csv')).set_index('id')
oof = pd.read_parquet(os.path.join(T4, 'eval', 'results_eval', 'oof.parquet'))
fb = {int(c): {(h['fold'], h['holder']) for h in L if h['fallback']} for c, L in REC['holders'].items()}
TE = [np.where(fold == k)[0] for k in range(hz.N_FOLDS)]
n_per = [len(t) for t in TE]
W = hz.boot_counts(n_per, B)
W = [np.hstack([np.ones((m, 1), np.float32), w]) for m, w in zip(n_per, W)]
share = {'S1_one': {str(g): float((d.fleet_random.values == g).mean()) for g in np.unique(d.fleet_random)},
         'S1_spec3': {str(g): float((d.fleet_spec3.values == g).mean()) for g in np.unique(d.fleet_spec3)}}
pct = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def fold_c(c, arm):
    out = np.empty((hz.N_FOLDS, B + 1)); fbk = np.zeros(hz.N_FOLDS, bool)
    for k, te in enumerate(TE):
        o = oof[(oof.c == c) & (oof.fold == k) & (oof.arm == arm)]
        if len(o) == 0:
            assert (k, arm) in fb[c], (c, k, arm); out[k] = hz.FALLBACK_C; fbk[k] = True; continue
        assert (k, arm) not in fb[c] and np.array_equal(o.vehicle_id.values, vid[te])
        T = d['T'].values[te].astype(float); E = d['E'].values[te].astype(int)
        ev, comp, conc = hz.conc_parts(T, E, o.risk.values)
        out[k] = hz.weighted_c(ev, comp, conc, W[k])
    return out, fbk


res = dict(post_hoc=True, check='C2 trucks (ranking, Ch4 cc_v08_scania harness of record)', B=B, boot_seed=hz.BOOT_SEED,
           holder_share_of_eval_trucks=share, by_tdec={})
for c in hz.CS:
    s1, _ = fold_c(c, 'S1'); s1a = s1.mean(0); R = dict(S1=dict(est=float(s1a[0]), ci=pct(s1a[1:])))
    for tag, col in (('S1_one', 'fleet_random'), ('S1_spec3', 'fleet_spec3')):
        gs = [str(g) for g in sorted(np.unique(d[col]))]
        M = {}; F = {}
        for g in gs: M[g], F[g] = fold_c(c, f'{tag}|{g}')
        Ms = np.stack([M[g] for g in gs]); Fs = np.stack([F[g] for g in gs])
        wts = np.array([share[tag][g] for g in gs])
        rec = Ms.mean(1).mean(0)
        keep = ~Fs
        a_fold = np.array([Ms[keep[:, k], k].mean(0) if keep[:, k].any() else np.full(B + 1, np.nan) for k in range(hz.N_FOLDS)])
        a = np.nanmean(a_fold, 0)
        b = (wts[:, None] * Ms.mean(1)).sum(0) / wts.sum()
        ab_fold = np.array([(wts[keep[:, k], None] * Ms[keep[:, k], k]).sum(0) / wts[keep[:, k]].sum() for k in range(hz.N_FOLDS)])
        ab = ab_fold.mean(0)
        e = dict(holders=gs, n_fallback_fits=int(Fs.sum()), of=int(Fs.size),
                 fallback_fits=[f'{tag}|{gs[i]} fold {k}' for i, k in zip(*np.where(Fs))],
                 per_holder_C=dict(zip(gs, [float(x) for x in Ms.mean(1)[:, 0]])))
        for nm, v in (('record_mean', rec), ('a_excl_fallback', a), ('b_size_weighted', b), ('ab_size_weighted_excl_fallback', ab)):
            dl = s1a - v
            e[nm] = dict(arm=dict(est=float(v[0]), ci=pct(v[1:])), S1_minus=dict(est=float(dl[0]), ci=pct(dl[1:]), sd=float(dl[1:].std(ddof=1))))
        R[tag] = e
    Mm, Fm = fold_c(c, 'S1_maker'); keep = ~Fm
    e = dict(n_fallback_fits=int(Fm.sum()), of=5, record_mean=None, a_excl_fallback=None)
    rec = Mm.mean(0); e['record_mean'] = dict(arm=dict(est=float(rec[0]), ci=pct(rec[1:])), S1_minus=dict(est=float((s1a - rec)[0]), ci=pct((s1a - rec)[1:])))
    if keep.any():
        a = Mm[keep].mean(0); e['a_excl_fallback'] = dict(arm=dict(est=float(a[0]), ci=pct(a[1:])), S1_minus=dict(est=float((s1a - a)[0]), ci=pct((s1a - a)[1:])),
                                                         folds_used=[int(k) for k in np.where(keep)[0]])
    else:
        e['a_excl_fallback'] = 'not defined: every fold fell back'
    R['S1_maker'] = e
    res['by_tdec'][str(c)] = R
    print(c, 'done', f'{time.time() - T0:.0f}s', flush=True)

g = {}
for cid, c, tag in (('H1_c150', 150, 'S1_one'), ('H1_c200', 200, 'S1_one'), ('D_one_c100', 100, 'S1_one'), ('Sf_c150', 150, 'S1_spec3'),
                    ('Sf_c200', 200, 'S1_spec3'), ('D_spec3_c100', 100, 'S1_spec3'), ('Se_c200', 200, 'S1_maker')):
    m = res['by_tdec'][str(c)][tag]['record_mean']['S1_minus']
    g[cid] = dict(est=m['est'], ci=m['ci'], rec=[CON.loc[cid, 'est'], CON.loc[cid, 'lo'], CON.loc[cid, 'hi']],
                  max_abs_diff=float(max(abs(m['est'] - CON.loc[cid, 'est']), abs(m['ci'][0] - CON.loc[cid, 'lo']), abs(m['ci'][1] - CON.loc[cid, 'hi']))))
r150 = res['by_tdec']['150']
g['S1_c150'] = r150['S1']['est']; g['S1_one_c150'] = r150['S1_one']['record_mean']['arm']['est']
g['max_abs_diff'] = max(v['max_abs_diff'] for v in g.values() if isinstance(v, dict))
res['gate'] = g; print('GATE', json.dumps({k: (v if not isinstance(v, dict) else v['max_abs_diff']) for k, v in g.items()}), flush=True)
assert g['max_abs_diff'] < 1e-9, 'reproduction gate failed'
res['runtime_s'] = round(time.time() - T0, 1)
json.dump(res, open(os.path.join(BASE, 'out', 'c2_rank_fallback.json'), 'w'), indent=1)
print('done', res['runtime_s'])
