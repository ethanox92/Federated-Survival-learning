import sys, time
import pandas as pd
from scipy.special import ndtr
from common import *
OD = os.path.join(OUT, 'r5'); os.makedirs(OD, exist_ok=True)
B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000; T0 = time.time(); MIN_DESIGN = 100
D = L.load('eval'); n = D['n']; T, E = D['T'], D['E']; S = Hn.Surv(T, E); w1 = np.ones(n)
assert not ((E == 1) & (T <= L.AGE)).any() and T.min() > L.AGE, 'a truck with an event or end of study at or before the landmark'
F = [load_stored_fits(s)[0] for s in range(NS)]
assert all(np.array_equal(f['vehicle_id'], D['vids']) for f in F)
P = np.array([L.cond_p(f['mu__fed70__g2'], f['sg__fed70__g2']) for f in F])
Pu = np.array([ndtr((np.log(H) - f['mu__fed70__g2']) / f['sg__fed70__g2']) for f in F])
Prec = np.array([ndtr((np.log(H) - f['mu__fed70__rec']) / f['sg__fed70__rec']) for f in F])
obs = float(S.km_event(w1, H)[0])
rec = json.load(open(os.path.join(L.T6, 'eval', 'final', 'results.json')))['calibration']
oe_rec = float(np.mean([obs / p.mean() for p in Prec])); gate = dict(oe=oe_rec, record=rec['observed_over_expected'], abs_diff=abs(oe_rec - rec['observed_over_expected']))
gate['pass'] = bool(gate['abs_diff'] < 1e-5); print('GATE G-e', gate, flush=True); json.dump(gate, open(os.path.join(OUT, 'gate_r5.json'), 'w'))
assert gate['pass']
specs = pd.read_parquet(os.path.join(L.T6, 'data', 'specs.parquet')).set_index('vehicle_id').loc[D['vids']]
cfg = specs[[f'Spec_{i}' for i in range(8)]].astype(str).agg('|'.join, axis=1).values; vc = pd.Series(cfg).value_counts(); big = vc[vc >= MIN_DESIGN].index.tolist()
G = {'all': np.ones(n, bool)}
for g in range(len(D['s3_cats'])): G[f'config_fleet:{D["s3_cats"][g]}'] = D['fs'] == g
for k, c in enumerate(big): G[f'design:D{k + 1:02d}'] = cfg == c
G['designs_lt100'] = ~np.isin(cfg, big)
LIST = [Hn.sel_top(order(-p), w1, B0) for p in P]
TEN = []
for p in P:
    o = order(-p); g = np.empty(n, int); g[o[::-1]] = np.arange(n) * 10 // n; TEN.append(g)
ev200 = (E == 1) & (T <= H)


def stats(w):
    out = {}; W = w.sum()
    out['oe_all'] = float(np.mean([S.km_event(w, H)[0] / ((w @ p) / W) for p in P]))
    ob = S.km_event(w, H)[0]
    for nm, m in G.items():
        if nm == 'all': continue
        ww = w * m; out[nm] = float(S.km_event(ww, H)[0] / np.mean([(ww @ p) / ww.sum() for p in P])) if ww.sum() > 0 else np.nan
    lo, lp = [], []
    for s in range(NS):
        m = LIST[s].astype(float) * w; lo.append(S.km_event(m, H)[0]); lp.append((m @ P[s]) / m.sum())
    out['list_observed'] = float(np.mean(lo)); out['list_predicted'] = float(np.mean(lp)); out['list_oe'] = float(np.mean(np.array(lo) / np.array(lp)))
    out['tenth_pred'] = [float(np.mean([((w * (TEN[s] == q)) @ P[s]) / (w * (TEN[s] == q)).sum() for s in range(NS)])) for q in range(10)]
    out['tenth_obs'] = [float(np.mean([S.km_event(w * (TEN[s] == q), H)[0] for s in range(NS)])) for q in range(10)]
    return out


pt = stats(w1)
rng = np.random.default_rng(L.P['bootstrap']['cheap_seed']); BS = []; t1 = time.time()
for b in range(B):
    BS.append(stats(rng.multinomial(n, np.ones(n) / n).astype(float)))
    if b % 200 == 0: print(f'draw {b} {time.time() - t1:.0f}s', flush=True)
rng_ci = lambda key: L.pct([r[key] for r in BS])
res = dict(post_hoc=True, spec='final truck specification: fed70 rule g2, expected = mean P(T<=200 | T>70)', B=B, n_trucks=n, repairs_by_200=int(ev200.sum()), landmark=L.AGE, gate=gate,
           observed_km_by_200=obs, mean_expected=float(P.mean()), mean_expected_by_seed=P.mean(1).tolist(),
           oe_overall=dict(est=pt['oe_all'], ci=rng_ci('oe_all'), per_seed=[float(obs / p.mean()) for p in P], expected_events=float(P.mean() * n), observed_events_km=float(obs * n)),
           oe_unconditional_same_models=dict(est=float(np.mean([obs / p.mean() for p in Pu])), mean_expected=float(Pu.mean())),
           list=dict(observed=pt['list_observed'], predicted=pt['list_predicted'], oe=pt['list_oe'], ci=rng_ci('list_oe'),
                     raw_repairs_by_200_mean_uncensored_count=float(np.mean([ev200[LIST[s]].sum() for s in range(NS)])), expected_repairs_mean=float(np.mean([P[s][LIST[s]].sum() for s in range(NS)]))),
           tenths=[dict(tenth=q + 1, predicted=pt['tenth_pred'][q], observed_km=pt['tenth_obs'][q], observed_ci=L.pct([r['tenth_obs'][q] for r in BS]),
                        repairs_by_200_mean=float(np.mean([ev200[TEN[s] == q].sum() for s in range(NS)]))) for q in range(10)], groups=[])
for nm, m in G.items():
    if nm == 'all': continue
    res['groups'].append(dict(group=nm, trucks=int(m.sum()), repairs_by_200=int((ev200 & m).sum()), predicted=float(np.mean([p[m].mean() for p in P])), observed_km=float(S.km_event(m.astype(float), H)[0]),
                              oe=pt[nm], oe_ci=rng_ci(nm), expected_repairs=float(np.mean([p[m].sum() for p in P]))))
gr = [g for g in res['groups'] if g['group'].startswith('design:')]; cf = [g for g in res['groups'] if g['group'].startswith('config_fleet:')]
res['summary'] = dict(config_fleet_oe_range=[min(g['oe'] for g in cf), max(g['oe'] for g in cf)], n_designs=len(gr),
                      design_oe_range=[min(g['oe'] for g in gr), max(g['oe'] for g in gr)], designs_ci_excludes_1=[g['group'] for g in gr if g['oe_ci'][0] > 1 or g['oe_ci'][1] < 1],
                      config_fleets_ci_excludes_1=[g['group'] for g in cf if g['oe_ci'][0] > 1 or g['oe_ci'][1] < 1],
                      designs_zero_repairs=[g['group'] for g in gr if g['repairs_by_200'] == 0])
res['runtime_s'] = round(time.time() - T0, 1)
json.dump(res, open(os.path.join(OD, 'results.json' if B == 1000 else f'results_B{B}_pilot.json'), 'w'), indent=1)
print(json.dumps({k: res[k] for k in ('oe_overall', 'list', 'summary')}, default=float)[:1500]); print('done', res['runtime_s'], 'boot s', round(time.time() - t1))
