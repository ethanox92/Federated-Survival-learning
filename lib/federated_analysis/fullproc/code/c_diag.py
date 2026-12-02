import numpy as np
from scipy import stats
Z = 1.959964
QS = [2.5, 5, 25, 50, 75, 95, 97.5]


def interval(est, d):
    d = np.asarray(d, float); ok = ~np.isnan(d); x = d[ok]; sd = float(x.std(ddof=1)) if len(x) > 1 else float('nan')
    p = np.percentile(x, [2.5, 97.5]) if len(x) else np.array([np.nan, np.nan])
    return dict(est=float(est), n_draws=int(ok.sum()), n_total=int(len(d)), sd=sd, N=[est - Z * sd, est + Z * sd], P=[float(p[0]), float(p[1])],
                Bc=[float(2 * est - p[1]), float(2 * est - p[0])], draw_mean=float(x.mean()) if len(x) else float('nan'),
                bias=float(x.mean() - est) if len(x) else float('nan'), share_positive=float((x > 0).mean()) if len(x) else float('nan'))


def shape(d):
    x = np.asarray(d, float); x = x[~np.isnan(x)]; sd = x.std(ddof=1); z = (x - x.mean()) / sd
    q = np.percentile(z, QS); nq = stats.norm.ppf(np.array(QS) / 100)
    sw = stats.shapiro(x); r = stats.probplot(x, dist='norm')[1][2]
    return dict(skew=float(stats.skew(x, bias=False)), excess_kurtosis=float(stats.kurtosis(x, bias=False)), shapiro_W=float(sw[0]), shapiro_p=float(sw[1]),
                probplot_r=float(r), std_quantiles=q.tolist(), normal_quantiles=nq.tolist(), max_quantile_gap=float(np.abs(q - nq).max()))


def endpoints(est, x):
    sd = np.nanstd(x, ddof=1); p = np.nanpercentile(x, [2.5, 97.5]); return dict(N=[est - Z * sd, est + Z * sd], P=[float(p[0]), float(p[1])], sd=float(sd))


def stability(est, d, nboot=2000, seed=41):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; B = len(d); rng = np.random.default_rng(seed); out = {}
    for Bp in [b for b in (100, 200, 300, 400) if b <= B]: out[str(Bp)] = endpoints(est, d[:Bp])
    se = {'N': [0.0, 0.0], 'P': [0.0, 0.0]}; E = np.empty((nboot, 4))
    for b in range(nboot):
        e = endpoints(est, d[rng.integers(0, B, B)]); E[b] = e['N'] + e['P']
    s = E.std(0, ddof=1); se = dict(N=s[:2].tolist(), P=s[2:].tolist()); fin = endpoints(est, d); unstable = False; why = []
    for t in ('N', 'P'):
        lo, hi = fin[t]; near = lo if abs(lo) < abs(hi) else hi; sse = se[t][0 if near == lo else 1]
        if abs(near) < 2 * sse: unstable = True; why.append(f'{t} endpoint {near:.4f} within 2 MC SE ({sse:.4f}) of zero')
        if '100' in out and B > 100:
            a, b = out['100'][t], fin[t]
            if np.sign(a[0]) != np.sign(b[0]) or np.sign(a[1]) != np.sign(b[1]): unstable = True; why.append(f'{t} endpoint changes sign between B=100 and B={B}')
    return dict(by_B=out, final=fin, mc_se=se, sd_rel_se=float(1 / np.sqrt(2 * (B - 1))) if B > 1 else float('nan'), unstable=bool(unstable), why=why)


def reading(iv, stab, complete):
    N, P = iv['N'], iv['P']; ex = lambda a: a[0] > 0 or a[1] < 0; same = (N[0] > 0 and P[0] > 0) or (N[1] < 0 and P[1] < 0)
    if not complete: return 'descriptive only (success-conditioned draws)'
    if stab['unstable']: return 'unresolved: verdict sensitive to simulation error'
    if N[0] > 0 and P[0] > 0: return 'supported positive (N and P exclude zero)'
    if N[1] < 0 and P[1] < 0: return 'supported negative (adverse direction; N and P exclude zero)'
    if ex(N) != ex(P) or (ex(N) and ex(P) and not same): return 'unresolved: N and P disagree'
    return 'unresolved (an interval includes zero)'
