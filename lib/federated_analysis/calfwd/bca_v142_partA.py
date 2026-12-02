import os, sys, json, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, 'code'))
import numpy as np
import assemble as AS
import forward_intervals as BC
CD = os.path.join(HERE, 'out', 'pilot_d017d', 'A90fwd'); dest = os.path.join(CD, 'results_bca.json')
assert json.load(open(os.path.join(CD, 'decision.json')))['extend'] is False
pt = json.load(open(os.path.join(CD, 'point.json'))); mem = json.load(open(os.path.join(CD, 'ca2_members.json')))['members']; cand = pt['extra']['per_centre_candidates']
est = AS.contrasts(pt, mem, cand); old = json.load(open(os.path.join(CD, 'results.json')))
draws = []; keys = set()
for i in range(200):
    d = json.load(open(os.path.join(CD, 'draws', f'draw{i:03d}.json'))); keys.add(d['key']); draws.append((i, d))
assert len(keys) == 1 and old['key'] in keys
C = {i: AS.contrasts(d, mem, cand) for i, d in draws}
res = dict(rule='BC (acceleration 0), see INTERVALS_V142.md', B=200, rows={})
for name, e in est.items():
    v = [C[i][name] for i, _ in draws if C[i].get(name) is not None]
    if e is None or len(v) < 3: res['rows'][name] = dict(estimate=e, available=False, n_draws=len(v)); continue
    r = BC.row(e, np.array(v)); r['paper_verdict_stored'] = old['rows'][name].get('verdict'); res['rows'][name] = r
with open(dest + '.tmp', 'w') as stream:
    json.dump(res, stream, indent=1, default=float)
os.replace(dest + '.tmp', dest)
p = lambda a: '[%.1f, %.1f]' % (100 * a[0], 100 * a[1])
for k, v in res['rows'].items():
    if 'bc' not in v: print(k, v); continue
    print(k, 'n=%d est=%.2f mean=%.2f N=%s P=%s Bas=%s BC=%s z0=%.2f clamp=%s res=%s flag=%s | %s' % (v['n_draws'], 100 * v['est'], 100 * v['draw_mean'], p(v['normal']), p(v['percentile']), p(v['basic']), p(v['bc']), v['z0'], v['bc_clamped'], v['resolved_new_rule'], v['flag']['flagged'], v['paper_verdict_stored']))
