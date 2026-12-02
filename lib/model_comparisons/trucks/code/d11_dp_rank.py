import json, os, sys, time
import numpy as np, pandas as pd
from scipy.optimize import brentq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rk, x2obj
hz, x2lib, pct = rk.hz, rk.x2lib, rk.pct

T0 = time.time(); C_ = 150; B = 2000; TR = 100; EPS = [1.0, 3.0, 10.0, 30.0]; SEEDS = [0, 1, 2]; LAM = hz.S1_LAM; K = 5
d, split = rk.load_eval(); d = rk.set_folds(d); fold = d.fold.values
Tc, Ec = x2lib.censor(d, C_); fl = d.fleet_random.values
TE, W = rk.boot_W(d, B)
oof = pd.read_parquet(os.path.join(rk.T4, 'eval', 'results_eval', 'oof.parquet')); o150 = oof[oof.c == C_]
getr = lambda arm, k: o150[(o150.fold == k) & (o150.arm == arm)].risk.values
S1 = rk.fold_c(d, TE, W, [getr('S1', k) for k in range(5)], B).mean(0)
AVG = np.mean([rk.fold_c(d, TE, W, [getr(f'S1_one|{g}', k) for k in range(5)], B).mean(0) for g in range(K)], 0)
CON = pd.read_csv(os.path.join(rk.T4, 'eval', 'results_eval', 'contrasts.csv')).set_index('id'); rr = CON.loc['H1_c150']
dl = S1 - AVG; gate = dict(H1=[float(dl[0])] + pct(dl[1:]), record=[float(rr.est), float(rr.lo), float(rr.hi)])
gate['max_abs_diff'] = float(np.abs(np.subtract(gate['H1'], gate['record'])).max()); print('GATE', gate, flush=True)
assert gate['max_abs_diff'] < 1e-12


def eps_of(sig, delta):
    rho = TR / (2 * sig ** 2); return rho + 2 * np.sqrt(rho * np.log(1 / delta))


def run(Xtr, T_, E_, flt, th0, C, eta, sig, rng_key):
    th = th0.copy(); p = Xtr.shape[1]; N = len(T_)
    for r in range(TR):
        _, G = x2obj.unit_terms(th, Xtr, T_, E_)
        nr = np.linalg.norm(G, axis=1); G = G * np.minimum(1.0, C / np.maximum(nr, 1e-300))[:, None]
        tot = np.zeros(p + 2)
        for g in range(K):
            sg = G[flt == g].sum(0)
            if sig > 0: sg = sg + np.random.default_rng(rng_key + [r, g]).normal(0, sig * C, p + 2)
            tot += sg
        grad = tot / N; grad[1:p + 1] += 2 * LAM * th[1:p + 1]
        th = th - eta * grad
    return th


RISK = {}; finfo = []
for k in range(5):
    tr = np.where(fold != k)[0]; Xtr, cats = x2lib.onehot(d.iloc[tr]); Xte, _ = x2lib.onehot(d.iloc[TE[k]], cats)
    T_, E_, flt = Tc[tr], Ec[tr], fl[tr]; N = len(tr); p = Xtr.shape[1]; delta = 1.0 / N
    th0 = x2obj.theta0(Xtr, T_)
    _, G0 = x2obj.unit_terms(th0, Xtr, T_, E_); C = float(np.median(np.linalg.norm(G0, axis=1)))
    def clipped_obj_grad(th):
        f, G = x2obj.unit_terms(th, Xtr, T_, E_); nr = np.linalg.norm(G, axis=1)
        g = (G * np.minimum(1.0, C / np.maximum(nr, 1e-300))[:, None]).mean(0); g[1:p + 1] += 2 * LAM * th[1:p + 1]
        return f.mean() + LAM * th[1:p + 1] @ th[1:p + 1], g
    f0, g0 = x2obj.obj(th0, Xtr, T_, E_, LAM); eta = 1.0
    while x2obj.obj(th0 - eta * g0, Xtr, T_, E_, LAM)[0] > f0 - 0.5 * eta * g0 @ g0 and eta > 1e-8: eta /= 2
    sig = {e: brentq(lambda s: eps_of(s, delta) - e, 1e-3, 1e4) for e in EPS}
    th_nf = run(Xtr, T_, E_, flt, th0, C, eta, 0.0, [0])
    RISK.setdefault('noise_free', {})[k] = -(th_nf[0] + Xte @ th_nf[1:p + 1])
    m = x2lib.fit_lognormal(Xtr, T_, E_, lam=LAM); th_ex = np.r_[m['b0'], m['b'], np.log(m['sigma'])]
    fi = dict(fold=k, N=N, C_clip=C, step=eta, sigma=sig, obj_start=float(x2obj.obj(th0, Xtr, T_, E_, LAM)[0]),
              obj_noise_free=float(x2obj.obj(th_nf, Xtr, T_, E_, LAM)[0]), obj_exact=float(x2obj.obj(th_ex, Xtr, T_, E_, LAM)[0]), obj_eps={})
    for ei, e in enumerate(EPS):
        for s in SEEDS:
            th = run(Xtr, T_, E_, flt, th0, C, eta, sig[e], [20261103, 11, k, ei, s])
            RISK.setdefault(f'eps{e:g}_seed{s}', {})[k] = -(th[0] + Xte @ th[1:p + 1])
            fi['obj_eps'][f'{e:g}_{s}'] = float(x2obj.obj(th, Xtr, T_, E_, LAM)[0])
    finfo.append(fi); print(f'fold {k} C={C:.3f} step={eta:g} sigma={ {e: round(v, 3) for e, v in sig.items()} } {time.time() - T0:.0f}s', flush=True)

SER = {key: rk.fold_c(d, TE, W, [v[k] for k in range(5)], B).mean(0) for key, v in RISK.items()}
res = dict(post_hoc=True, item='D11 trucks ranking DP (t_dec 150, K = 5 random fleets)', B=B, T=TR, eps=EPS, noise_seeds=SEEDS, gate=gate,
           exact_C=float(S1[0]), record_avg_fleet_C=float(AVG[0]), exact_minus_avg=dict(est=float(dl[0]), ci=pct(dl[1:])),
           noise_free=dict(C=float(SER['noise_free'][0]), minus_avg=dict(est=float((SER['noise_free'] - AVG)[0]), ci=pct((SER['noise_free'] - AVG)[1:]))),
           by_eps={}, folds=finfo)
for e in EPS:
    Cs = [float(SER[f'eps{e:g}_seed{s}'][0]) for s in SEEDS]; d0 = SER[f'eps{e:g}_seed0'] - AVG
    res['by_eps'][f'{e:g}'] = dict(C_mean_over_seeds=float(np.mean(Cs)), C_per_seed=Cs, minus_avg_mean_over_seeds=float(np.mean(Cs) - AVG[0]),
                                   minus_avg_seed0=dict(est=float(d0[0]), ci=pct(d0[1:])))
lo_ok = [res['by_eps'][f'{e:g}']['minus_avg_seed0']['ci'][0] > 0 for e in EPS]
pos = [e for i, e in enumerate(EPS) if all(lo_ok[i:])]
res['smallest_eps_lower_above_0'] = min(pos) if pos else None
res['runtime_s'] = round(time.time() - T0, 1)
json.dump(res, open(os.path.join(rk.BASE, 'out', 'd11_dp_rank.json'), 'w'), indent=1)
print(json.dumps({k: res[k] for k in ('exact_C', 'record_avg_fleet_C', 'noise_free', 'by_eps', 'smallest_eps_lower_above_0')}, indent=0))
