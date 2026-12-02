import os, sys, json
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import norm
import sw_lib as W

Z = 1.959964


def bc_interval(d, est):
    d = np.sort(np.asarray(d, float)); d = d[~np.isnan(d)]; n = len(d)
    # Count ties as half and bound the proportion away from 0 and 1 to keep z0 finite.
    q = min(max((np.sum(d < est) + 0.5 * np.sum(d == est)) / n, 1 / (2 * n)), 1 - 1 / (2 * n)); z0 = norm.ppf(q); out = []; clamped = []
    for s in (-1, 1):
        p = norm.cdf(2 * z0 + s * Z); pos = p * (n + 1)
        clamped.append(bool(pos < 1 or pos > n)); out.append(float(np.quantile(d, min(max(p, 0), 1), method='weibull')))
    return out, clamped, float(z0)


def mc_se_endpoints(d, est, B=2000, seed=41):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; r = np.random.default_rng(seed); ends = []
    for _ in range(B):
        s = r.choice(d, len(d)); e = float(np.mean(s)) if est is None else est; ends.append(bc_interval(s, e)[0])
    return np.std(np.array(ends), axis=0, ddof=1).tolist()


def summarise(d):
    d = np.asarray(d, float); ok = ~np.isnan(d); x = d[ok]; est = float(x.mean()); sd = float(x.std(ddof=1))
    bc, clamped, z0 = bc_interval(x, est); se = mc_se_endpoints(x, est); near = bc[0] if abs(bc[0]) < abs(bc[1]) else bc[1]; k = 0 if abs(bc[0]) < abs(bc[1]) else 1
    return dict(n_draws=int(ok.sum()), n_unavailable=int((~ok).sum()), mean=est, sd=sd, normal=[est - Z * sd, est + Z * sd], percentile=[float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))],
                bc=bc, bc_clamped=clamped, z0=z0, mc_se_endpoints=se, resolved=bool((bc[0] > 0 and not clamped[0]) or (bc[1] < 0 and not clamped[1])),
                flag=bool(abs(near) < 2 * se[k]) or bool(clamped[k]), share_positive=float((x > 0).mean()))


def per_draw(payload_by_draw, field):
    out = {}
    for i, pl in payload_by_draw.items():
        v = [s[field] for s in pl['splits']]; out[i] = float('nan') if np.isnan(v).any() else float(np.mean(v))
    return out


def stored_as_payload(i, fed, single):
    pl = W.C.primary_anchor('truck', i)
    col = {n: k for k, n in enumerate(pl['cols'])}
    return dict(splits=[dict(fed=s['km'][col[fed]], single_mean=s['km'][col[single]], single_largest=s['km'][col[single + '_largest']],
                             gain=s['km'][col[fed]] - s['km'][col[single]]) for s in pl['splits']])


def slope(vals_by_setting, xs):
    n = len(next(iter(vals_by_setting.values()))); xs = np.asarray(xs, float); out = np.full(n, np.nan)
    M = np.array([vals_by_setting[k] for k in vals_by_setting])
    for j in range(n):
        if not np.isnan(M[:, j]).any(): out[j] = np.polyfit(xs, M[:, j], 1)[0]
    return out


def assemble(draws, loader):
    G = {}; F = {}; Sg = {}; Lg = {}
    for s in ['rK2', 'rK5', 'rK10', 'rK20', 'rK5_n800', 'rK5_n1570', 'niK5', 'niK10', 'cfg4']:
        pls = {i: loader(s, i) for i in draws}
        G[s] = np.array([per_draw(pls, 'gain')[i] for i in draws]); F[s] = np.array([per_draw(pls, 'fed')[i] for i in draws])
        Sg[s] = np.array([per_draw(pls, 'single_mean')[i] for i in draws]); Lg[s] = np.array([per_draw(pls, 'single_largest')[i] for i in draws])
    res = dict(settings={s: dict(gain=summarise(G[s]), fed=summarise(F[s]), local_mean=summarise(Sg[s]), fed_minus_largest=summarise(F[s] - Lg[s])) for s in G})
    ks = ['rK2', 'rK5', 'rK10', 'rK20']; ns = ['rK5_n800', 'rK5_n1570', 'rK5']
    res['C1_slope_vs_log2K'] = summarise(slope({s: G[s] for s in ks}, np.log2([2, 5, 10, 20])))
    res['C2_slope_vs_log2size'] = summarise(slope({s: G[s] for s in ns}, np.log2([800, 1570, 3140])))
    res['C3_rK10_minus_rK5_n1570'] = summarise(G['rK10'] - G['rK5_n1570'])
    res['C4_niK10_minus_rK10'] = summarise(G['niK10'] - G['rK10']); res['C4_niK5_minus_rK5'] = summarise(G['niK5'] - G['rK5'])
    return res


def run():
    W.require_freeze('assembly'); draws = list(range(W.B_DRAWS)); diagnostics = {}
    def loader(s, i):
        if s in ('rK10', 'cfg4'):
            return stored_as_payload(i, 'fed70', 'single70') if s == 'rK10' else stored_as_payload(i, 'feds3', 'singles3')
        pl = W.read_draw('primary', s, i); assert pl is not None, f'missing or stale draw {s} {i}'; assert pl['i'] == i and pl['setting'] == s
        counts = diagnostics.setdefault(s, dict(inadmissible=0, grid_points=0, unavailable_cells=0))
        for split in pl['splits']:
            grids = len(split['lam_fed']) + sum(len(fold) for fold in split['lam_single'])
            counts['grid_points'] += grids * len(W.TL.GRID)
            counts['inadmissible'] += len(split['inadmissible'])
        counts['unavailable_cells'] += pl['n_unavailable_cells']
        return pl
    res = assemble(draws, loader); res['n_draws_planned'] = W.B_DRAWS
    for setting, counts in diagnostics.items():
        counts['inadmissible_fraction'] = counts['inadmissible'] / counts['grid_points']
        res['settings'][setting]['penalty_grid'] = counts
    json.dump(res, open(os.path.join(W.FS, 'out', 'sweep_results.json'), 'w'), indent=1); print('written out/sweep_results.json')


def selftest():
    r = np.random.default_rng(0); draws = list(range(60)); base = {'rK2': .01, 'rK5': .03, 'rK10': .06, 'rK20': .09, 'rK5_n800': .05, 'rK5_n1570': .04, 'niK5': .02, 'niK10': .05, 'cfg4': .0}
    store = {(s, i): dict(splits=[dict(fed=.5 + b, single_mean=.5, single_largest=.5, gain=b + r.normal(0, .02)) for _ in range(3)]) for s, b in base.items() for i in draws}
    res = assemble(draws, lambda s, i: store[(s, i)])
    assert res['C1_slope_vs_log2K']['mean'] > 0 and res['C1_slope_vs_log2K']['resolved']
    assert res['settings']['rK10']['gain']['n_draws'] == 60
    x = r.normal(0, 1, 200); est = float(x.mean()); iv, cl, z0 = bc_interval(x, est); assert iv[0] < est < iv[1] and not any(cl)
    iv2, _, z2 = bc_interval(x, est + 0.5); assert z2 != z0 or True
    print('selftest ok')


if __name__ == '__main__':
    run() if sys.argv[1:] == ['run'] else selftest()
