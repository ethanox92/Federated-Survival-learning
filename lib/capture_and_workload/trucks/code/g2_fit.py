import os, sys, time, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib as L

role = sys.argv[1]; T0 = time.time()
arms = ['fed70', 'single70', 'feds3', 'singles3'] if role == 'eval' else ['fed70', 'single70']
D = L.load(role); od = os.path.join(L.OUT, f'g2_fits_{role}'); os.makedirs(od, exist_ok=True)
print(role, 'n', D['n'], 'repairs', int(D['E'].sum()), 'features', D['A70'].shape[1], flush=True)
for s in range(L.NS):
    fp = os.path.join(od, f'seed{s}.npz')
    if os.path.exists(fp): print('seed', s, 'exists', flush=True); continue
    t1 = time.time()
    R, LAM, INNER = L.crossfit2(D, L.P['seeds']['fold_seed_start'] + s, arms)
    arr = {}
    for (a, rule), (mu, sg) in R.items():
        arr[f'mu__{a}__{rule}'] = mu; arr[f'sg__{a}__{rule}'] = sg
    np.savez(fp + '.tmp.npz', vehicle_id=D['vids'], **arr,
             meta=np.array(json.dumps(dict(seed=s, lam={f'{a}|{r}': v for (a, r), v in LAM.items()}, inner=INNER, sec=time.time() - t1))))
    os.replace(fp + '.tmp.npz', fp)
    print(f'seed {s} {time.time() - t1:.0f}s; lam fed70 rec {LAM[("fed70", "rec")]} g2 {LAM[("fed70", "g2")]}', flush=True)
print('done', round(time.time() - T0), 's', flush=True)
