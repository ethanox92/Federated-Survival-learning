import glob
from common import *

Z = 1.959964


def _mean(v):
    v = [x for x in v]
    return None if any(x is None for x in v) or len(v) == 0 else float(np.mean(v))


def contrasts(d, members, cand):
    cap = d['use2']['capture']['0.02']; w = d['use2']['within']
    g = lambda k: cap.get(k)
    fed = g('fed|tuned'); one = {c: g(f'one_{c}|tuned') for c in CEN}
    sub = lambda a, b: None if a is None or b is None else a - b
    out = {}
    out['P1'] = sub(fed, _mean(list(one.values())))
    out['CA2'] = sub(fed, _mean([one[c] for c in members])) if members else None
    out['CB_phx1'] = sub(fed, one['phx1']); out['CD_sac2'] = sub(fed, one['sac2'])
    cc = {}
    for c in CEN:
        x = w.get(c, {})
        cc[c] = sub(x.get('fed|tuned'), x.get(f'one_{c}|tuned'))
        out[f'CC_{c}'] = cc[c]
    out['CC_weighted'] = None if any(v is None for v in cc.values()) else float(sum(cand[c] * cc[c] for c in CEN) / sum(cand[c] for c in CEN))
    ks = d['use2']['c2']['keys']; F = np.array(d['use2']['c2']['folds'], float)
    c2 = {k: float(np.nanmean(F[:, j])) if np.all(np.isfinite(F[:, j])) else None for j, k in enumerate(ks)}
    out['C2_avg'] = sub(c2.get('fed|tuned'), _mean([c2.get(f'one_{c}|tuned') for c in CEN]))
    out['C2_phx1'] = sub(c2.get('fed|tuned'), c2.get('one_phx1|tuned'))
    u = d.get('use1')
    if u:
        K = u['keys']; Fm = np.array(u['folds'], float)
        col = {k: Fm[:, j] for j, k in enumerate(K)}
        ch = {(x['fold'], x['arm']) for x in u['chance']}
        pooled = col['pooled']
        out['U1_pooled_minus_avg_recordrule'] = float(np.mean([pooled[f] - np.mean([col[f'one_{c}'][f] for c in CEN]) for f in range(5)]))
        fold_means = []
        for f in range(5):
            el = [c for c in CEN if (f, f'one_{c}') not in ch]
            if el:
                fold_means.append(np.mean([pooled[f] - col[f'one_{c}'][f] for c in el]))
        out['U1_pooled_minus_avg_eligible'] = float(np.mean(fold_means)) if fold_means else None
        out['U1_pooled_minus_phx1'] = float(np.mean(pooled - col['one_phx1'])); out['U1_pooled_minus_sac0'] = float(np.mean(pooled - col['one_sac0']))
        own = u.get('own', {})
        if len(own) == 5:
            dif = {c: float(np.mean(np.array(own[c], float)[:, 0] - np.array(own[c], float)[:, 1])) for c in CEN}
            out['U1_own_weighted'] = float(sum(cand[c] * dif[c] for c in CEN) / sum(cand[c] for c in CEN)) if all(np.isfinite(v) for v in dif.values()) else None
    return {k: (v if (v is None or np.isfinite(v)) else None) for k, v in out.items()}


def interval_pair(v, est):
    v = np.asarray(v, float); sd = float(np.std(v, ddof=1))
    return dict(normal=[est - Z * sd, est + Z * sd], percentile=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))], sd=sd)


def stability(v, est, ids):
    v = np.asarray(v, float); B = len(v); rng = np.random.default_rng(5); out = {}
    ip = interval_pair(v, est)
    for typ in ('normal', 'percentile'):
        lo, hi = ip[typ]
        k = 0 if abs(lo) <= abs(hi) else 1; ep = (lo, hi)[k]
        if typ == 'percentile':
            q = 2.5 if k == 0 else 97.5
            bs = [np.percentile(v[rng.integers(0, B, B)], q) for _ in range(1000)]
            se = float(np.std(bs, ddof=1))
            halves = [float(np.percentile(v[(ids % 2) == r], q)) for r in (0, 1)]
        else:
            se = Z * float(np.std(v, ddof=1)) / np.sqrt(2.0 * (B - 1))
            halves = [est + (-1, 1)[k] * Z * float(np.std(v[(ids % 2) == r], ddof=1)) for r in (0, 1)]
        opposite = (halves[0] > 0) != (halves[1] > 0)
        out[typ] = dict(endpoint=float(ep), mc_se=se, halves=halves, unstable=bool(abs(ep) < 2 * se or opposite))
    return out


def verdict(ci, stab, n, n_expected):
    ln, un = ci['normal']; lp, up = ci['percentile']
    if n < n_expected:
        return 'descriptive (success-conditioned: %d of %d draws)' % (n, n_expected)
    if stab['normal']['unstable'] or stab['percentile']['unstable']:
        return 'sensitive to simulation error (no resolved claim)'
    if ln > 0 and lp > 0:
        return 'supported positive'
    if un < 0 and up < 0:
        return 'supported negative'
    return 'direction unresolved'


def main(cell, CD, KEY):
    dec_p = os.path.join(CD, 'decision.json')
    if not os.path.exists(dec_p):
        raise SystemExit('refused: decision.json (extend yes/no) must exist before any contrast from the draws is read')
    dec = json.load(open(dec_p))
    B = CALENDAR_PLAN['initial_draws'] * (2 if dec['extend'] else 1)
    pt = json.load(open(os.path.join(CD, 'point.json'))); mem = json.load(open(os.path.join(CD, 'ca2_members.json')))['members']
    if pt['key'] != KEY:
        raise ValueError('Calendar-forward point fit has a different manifest key')
    cand = pt['extra']['per_centre_candidates']
    est = contrasts(pt, mem, cand)
    files = [os.path.join(CD, 'draws', f'draw{i:03d}.json') for i in range(B)]
    draws = []; missing = []
    for i, f in enumerate(files):
        if not os.path.exists(f):
            missing.append(i); continue
        d = json.load(open(f)); assert d['key'] == KEY, f'{f}: manifest key differs'
        draws.append((i, d))
    if missing:
        raise ValueError(f'Missing {len(missing)} of {B} calendar-forward draws, starting with {missing[:5]}')
    res = dict(cell=cell.name, B_expected=B, n_files=len(draws), missing_draw_ids=missing, key=KEY, ca2_members=mem, rows={})
    C = {i: contrasts(d, mem, cand) for i, d in draws}
    for name, e in est.items():
        vals = [(i, C[i].get(name)) for i, _ in draws if C[i].get(name) is not None]
        if e is None or len(vals) < 3:
            res['rows'][name] = dict(estimate=e, available=False, n_draws=len(vals)); continue
        ids = np.array([i for i, _ in vals]); v = np.array([x for _, x in vals])
        ci = interval_pair(v, e); st = stability(v, e, ids)
        res['rows'][name] = dict(estimate=e, n_draws=len(vals), normal=ci['normal'], percentile=ci['percentile'], sd=ci['sd'], draw_mean_shift=float(v.mean() - e),
                                 stability=st, verdict=verdict(ci, st, len(vals), B))
    bp = os.path.join(CD, 'boot.json')
    if os.path.exists(bp):
        bo = json.load(open(bp))['out']; cap = {k: np.array(v) for k, v in bo['cap_0.02'].items()}
        dsc = {}
        have = lambda ks: all(f'{k}|tuned' in cap for k in ks)
        if have(['fed'] + [f'one_{c}' for c in CEN]):
            dsc['P1'] = cap['fed|tuned'] - np.mean([cap[f'one_{c}|tuned'] for c in CEN], 0)
        if mem and have(['fed'] + [f'one_{c}' for c in mem]):
            dsc['CA2'] = cap['fed|tuned'] - np.mean([cap[f'one_{c}|tuned'] for c in mem], 0)
        if have(['fed', 'one_phx1']):
            dsc['CB_phx1'] = cap['fed|tuned'] - cap['one_phx1|tuned']
        if have(['fed', 'one_sac2']):
            dsc['CD_sac2'] = cap['fed|tuned'] - cap['one_sac2|tuned']
        res['fixed_prediction_descriptive'] = {k: dict(percentile=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))], label='conditional on the fitted models; not a procedure-level interval') for k, v in dsc.items()}
    res['failed_fits'] = sum(len(d['fail']) for _, d in draws); res['attempts_failed_total'] = sum(d['attempts_failed'] for _, d in draws)
    dump(os.path.join(CD, 'results.json'), res)
    lines = [f'{n:28s} est {r["estimate"] if r["estimate"] is None else round(r["estimate"], 4)}  ' + (f'N {np.round(r["normal"], 4).tolist()} P {np.round(r["percentile"], 4).tolist()} n={r["n_draws"]} -> {r["verdict"]}' if r.get('available', True) else 'unavailable')
             for n, r in res['rows'].items()]
    open(os.path.join(CD, 'results.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
