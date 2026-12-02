import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'vendor'))
import numpy as np
from pcommon import *

T0 = time.time()
D = load_drives(); n = len(D)
R = load_npz(F_U1)
ARMS = ['pooled'] + [f'one_{c}' for c in CEN]
R = {k: R[k] for k in ARMS}
meta = json.load(open(os.path.join(BASE, 'backblaze', 'out', 'eval', 'point_meta.json')))
fb = {(L['fold'], L['arm'][4:]) for L in meta['use1_dd90']['log'] if L.get('chance')}
for f in range(5):
    te = D.fold.values == f
    for c in CEN:
        const = bool(np.ptp(R[f'one_{c}'][te]) == 0)
        assert const == ((f, c) in fb), (f, c, const)
print('fallback fold-centre fits:', sorted(fb), flush=True)
share = np.array([(D.dc0.values == c).mean() for c in CEN])
t, e, a = use1.full(D)


def fold_C(W):
    out = np.zeros((1 if W is None else W.shape[0], 5, len(ARMS)))
    for f in range(5):
        te = np.where(D.fold.values == f)[0]
        K = lib.AgeC(t[te], e[te], a[te], None if W is None else W[:, te])
        for j, k in enumerate(ARMS):
            out[:, f, j] = K.series(R[k][te])
    return out


keep = np.array([[(f, c) not in fb for c in CEN] for f in range(5)], float)


def summ(Cf):
    pooled = Cf[:, :, 0].mean(1); loc = Cf[:, :, 1:]
    rec_avg = loc.mean(2).mean(1)
    a_avg = ((loc * keep).sum(2) / keep.sum(1)).mean(1)
    b_avg = (loc.mean(1) * share).sum(1)
    wk = keep * share; ab_avg = ((loc * wk).sum(2) / wk.sum(1)).mean(1)
    return dict(pooled=pooled, avg_record=rec_avg, avg_a_no_fallback=a_avg, avg_b_size_weighted=b_avg, avg_ab=ab_avg,
                diff_record=pooled - rec_avg, diff_a=pooled - a_avg, diff_b=pooled - b_avg, diff_ab=pooled - ab_avg,
                **{f'C_{c}': loc[:, :, i].mean(1) for i, c in enumerate(CEN)},
                **{f'C_{c}_nonfallback_folds': np.where(keep[:, i].sum() > 0, (loc[:, :, i] * keep[:, i]).sum(1) / max(keep[:, i].sum(), 1), np.nan)
                   for i, c in enumerate(CEN)})


pt = {k: float(v[0]) for k, v in summ(fold_C(None)).items()}
assert abs(pt['pooled'] - 0.5995119331016406) < 1e-12 and abs(pt['avg_record'] - 0.5437190415126052) < 1e-12, pt
print('point', json.dumps(pt, indent=0), flush=True)

PARTS = os.path.join(OUT, 'c2_boot_parts'); os.makedirs(PARTS, exist_ok=True)
W = strat_boot_u8(D.dc0.values, B_DRAWS, SEED_U1)
CH = 200
for c0 in range(0, B_DRAWS, CH):
    fn = os.path.join(PARTS, f'c2_{c0:04d}.npy')
    if not os.path.exists(fn):
        np.save(fn + '.tmp.npy', fold_C(W[c0:c0 + CH].astype(np.float32))); os.replace(fn + '.tmp.npy', fn)
    print('draws', c0 + CH, round(time.time() - T0), 's', flush=True)
del W
Cf = np.concatenate([np.load(os.path.join(PARTS, f'c2_{c0:04d}.npy')) for c0 in range(0, B_DRAWS, CH)])
bs = summ(Cf)
rec = json.load(open(F_BOOT1))['use1_dd90_harrell']
repro = float(np.abs(bs['pooled'] - np.array(rec['pooled']['boot'])).max())
repro_avg = float(np.abs(bs['avg_record'] - np.mean([rec[f'one_{c}']['boot'] for c in CEN], axis=0)).max())
print('record bootstrap reproduction max |diff|: pooled', repro, 'avg one', repro_avg, flush=True)
res = dict(post_hoc=True, protocol='censoring_and_fallback/protocol.md C2 (drive part)',
           settings=dict(B=B_DRAWS, seed=SEED_U1, dd=90, measure='Harrell-type C, age scale, delayed entry; mean over 5 test folds',
                         interval='fixed-prediction bootstrap, whole drives within centre, 95% percentile'),
           fallback_fits=[dict(fold=f, centre=c) for f, c in sorted(fb)],
           centre_eval_share=dict(zip(CEN, share.tolist())),
           record_bootstrap_reproduction=dict(pooled_max_absdiff=repro, avg_one_max_absdiff=repro_avg),
           results={k: dict(point=pt[k], ci=ci(bs[k])) for k in pt})
res['runtime_s'] = round(time.time() - T0, 1)
json.dump(res, open(os.path.join(OUT, 'c2_drives.json'), 'w'), indent=1)
for k in ('diff_record', 'diff_a', 'diff_b', 'diff_ab', 'avg_record', 'avg_a_no_fallback', 'avg_b_size_weighted'):
    print(f'{k:22s} {pt[k]:+.4f} [{res["results"][k]["ci"][0]:+.4f}, {res["results"][k]["ci"][1]:+.4f}]')
print('done', res['runtime_s'])
