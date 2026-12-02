import numpy as np
from scipy import stats
Z = 1.959964


def bc_interval(est, d, level_z=Z):
    x = np.asarray(d, float); x = x[~np.isnan(x)]; n = len(x)
    q = (np.sum(x < est) + 0.5 * np.sum(x == est)) / n; q = min(max(q, 1 / (2 * n)), 1 - 1 / (2 * n)); z0 = float(stats.norm.ppf(q))
    a = [float(stats.norm.cdf(2 * z0 - level_z)), float(stats.norm.cdf(2 * z0 + level_z))]
    pos = [p * (n + 1) for p in a]; clamped = [bool(p < 1 or p > n) for p in pos]
    xs = np.sort(x); ep = [float(np.percentile(xs, 100 * min(max(p, 1 / (n + 1)), n / (n + 1)), method='weibull')) for p in a]
    ep = [float(xs[0]) if pos[0] < 1 else (float(xs[-1]) if pos[0] > n else ep[0]), float(xs[0]) if pos[1] < 1 else (float(xs[-1]) if pos[1] > n else ep[1])]
    return dict(z0=z0, q=float(q), alpha=a, pos=pos, clamped=clamped, interval=ep, n=int(n))


def bc_flag(est, d, nboot=2000, seed=41):
    x = np.asarray(d, float); x = x[~np.isnan(x)]; n = len(x); rng = np.random.default_rng(seed)
    r = bc_interval(est, x); lo, hi = r['interval']; k = 0 if abs(lo) < abs(hi) else 1; near = r['interval'][k]
    E = np.empty(nboot)
    for b in range(nboot): E[b] = bc_interval(est, x[rng.integers(0, n, n)])['interval'][k]
    se = float(E.std(ddof=1)); excl = bool(lo > 0 or hi < 0)
    return dict(sign_endpoint_index=k, sign_endpoint=float(near), mc_se=se, within_2se=bool(abs(near) < 2 * se), clamped_sign_endpoint=bool(r['clamped'][k]),
                flagged=bool(abs(near) < 2 * se or r['clamped'][k]), excludes_zero=excl)


def row(est, d):
    x = np.asarray(d, float); ok = ~np.isnan(x); xx = x[ok]; n = int(ok.sum()); sd = float(xx.std(ddof=1)); P = np.percentile(xx, [2.5, 97.5])
    bc = bc_interval(est, xx); fl = bc_flag(est, xx)
    resolved = bool(fl['excludes_zero'] and not fl['clamped_sign_endpoint'])
    return dict(est=float(est), n_draws=n, draw_mean=float(xx.mean()), shift=float(xx.mean() - est), normal=[est - Z * sd, est + Z * sd], percentile=[float(P[0]), float(P[1])],
                basic=[float(2 * est - P[1]), float(2 * est - P[0])], bc=bc['interval'], z0=bc['z0'], q_below_est=bc['q'], bc_pos=bc['pos'], bc_clamped=bc['clamped'], flag=fl,
                bc_excludes_zero=fl['excludes_zero'], resolved_new_rule=resolved)
