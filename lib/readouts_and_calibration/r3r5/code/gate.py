import sys, time
from common import *

ns = int(sys.argv[1]) if len(sys.argv) > 1 else NS; T0 = time.time()
D = L.load('eval'); n = D['n']; S = Hn.Surv(D['T'], D['E'])
G2 = json.load(open(os.path.join(V10OUT, 'g2_trucks.json')))['g2']
res = dict(seeds=ns, mu_sigma_max_abs_diff={}, per_seed_sec=[]); capf, caps = [], []
mx = {}
for s in range(ns):
    t1 = time.time(); R, LAM, INNER = L.crossfit2(D, L.P['seeds']['fold_seed_start'] + s, ['fed70', 'single70'])
    z, meta = load_stored_fits(s)
    for (a, rule), (mu, sg) in R.items():
        for nm, v in (('mu', mu), ('sg', sg)):
            ref = z[f'{nm}__{a}__{rule}']; d = float(np.nanmax(np.abs(v - ref))); k = f'{nm}|{a}|{rule}'
            mx[k] = max(mx.get(k, 0.0), d)
        assert LAM[(a, rule)] == meta['lam'][f'{a}|{rule}'], (a, rule, s)
    mu, sg = R[('fed70', 'g2')]; capf.append(cap_of(S, key_cond(mu, sg)))
    mu, sg = R[('single70', 'g2')]; caps.append(np.mean([cap_of(S, key_cond(mu[:, j], sg[:, j])) for j in range(K10)]))
    res['per_seed_sec'].append(time.time() - t1)
    print(f'seed {s} {time.time() - t1:.0f}s max |dmu,dsg| so far {max(mx.values()):.2e}', flush=True)
res['mu_sigma_max_abs_diff'] = mx; res['capture_fed70'] = float(np.mean(capf)); res['capture_single70'] = float(np.mean(caps))
res['stored'] = dict(fed70=G2['arms']['fed70']['est'], single70=G2['arms']['single70/*']['est'])
if ns == NS:
    res['capture_diff'] = [abs(res['capture_fed70'] - res['stored']['fed70']), abs(res['capture_single70'] - res['stored']['single70'])]
    res['rounded'] = [round(res['capture_fed70'], 3), round(res['capture_single70'], 3)]
res['gate_pass'] = bool(max(mx.values()) < 1e-9 and (ns < NS or (max(res['capture_diff']) < 1e-9 and res['rounded'] == [0.573, 0.511])))
res['sec'] = time.time() - T0
json.dump(res, open(os.path.join(OUT, 'gate.json' if ns == NS else f'gate_{ns}seeds.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'mu_sigma_max_abs_diff'}), 'max diff', max(mx.values()), flush=True)
sys.exit(0 if res['gate_pass'] else 1)
