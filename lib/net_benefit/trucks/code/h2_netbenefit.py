import os, sys, time, json
import numpy as np, pandas as pd
from scipy import sparse
HERE = os.path.dirname(os.path.abspath(__file__))
V10 = os.path.abspath(os.path.join(HERE, '..', '..', '..', 'capture_and_workload', 'trucks'))
sys.path.insert(0, os.path.join(V10, 'code'))
import lib as L
Hn = L.Hn; OUT = os.path.join(HERE, '..', 'out')
T0 = time.time(); H = L.H; b0 = L.B0; NS = L.NS; K = L.K10
Q = np.array([0.0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]); Qp = Q[1:]
RG = np.logspace(-3, 0, 61); ES = [1.0, 0.5, 0.25]
order = lambda v: np.argsort(v, kind='stable'); pct = L.pct
G3 = json.load(open(os.path.join(V10, 'out', 'g3_trucks.json')))


class Role:
    def __init__(self, T, E):
        self.T, self.E, self.n = T, E, len(T)
        uT, inv = np.unique(T, return_inverse=True); self.tH = int(np.searchsorted(uT, H, side='right'))
        self.Am = sparse.csr_matrix((np.ones(self.n), (np.minimum(inv, self.tH), np.arange(self.n))), shape=(self.tH + 1, self.n))

    def km_cols(self, Wm):
        cnt = self.Am @ Wm; d = self.Am @ (Wm * self.E[:, None])
        Y = np.cumsum(cnt[::-1], 0)[::-1][:self.tH]; d = d[:self.tH]
        return 1 - np.prod(np.where(Y > 0, 1 - d / np.where(Y > 0, Y, 1), 1.0), 0)

    def parts(self, o, w, qs):
        n = self.n; pos = np.empty(n, int); pos[o] = np.arange(n); cwi = np.cumsum(w[o])[pos]; W = w.sum()
        mem = (cwi[:, None] <= qs[None, :] * W + 1e-9).astype(float)
        Wl = w[:, None] * mem; Wr = w[:, None] * (1 - mem)
        a = Wl.sum(0) / W; F1 = self.km_cols(Wl); F0 = self.km_cols(Wr); den = a * F1 + (1 - a) * F0
        cap = np.where(den > 0, a * F1 / np.where(den > 0, den, 1), np.nan)
        return np.stack([cap, a, F1, F0])


def runs(mask, xs):
    out, cur = [], None
    for m_, x in zip(mask, xs):
        if m_ and cur is None: cur = [x, x]
        elif m_: cur[1] = x
        elif cur is not None: out.append(cur); cur = None
    if cur is not None: out.append(cur)
    return [[float(a), float(b)] for a, b in out]


zd = np.load(os.path.join(L.T6, 'eval', 'dryrun', 'K10_timing', 'scores.npz'))
Dv = Role(zd['T'].astype(float), zd['E'].astype(float)); w1d = np.ones(Dv.n)
FDV = [np.load(os.path.join(V10, 'out', 'g2_fits_dev', f'seed{s}.npz')) for s in range(NS)]
pf = np.array([Dv.parts(order(-L.cond_p(FDV[s]['mu__fed70__g2'], FDV[s]['sg__fed70__g2'])), w1d, Qp) for s in range(NS)])
pl = np.array([[Dv.parts(order(-L.cond_p(FDV[s]['mu__single70__g2'][:, j], FDV[s]['sg__single70__g2'][:, j])), w1d, Qp) for j in range(K)] for s in range(NS)])
evd_f = (pf[:, 1] * pf[:, 2]).mean(0); evd_j = (pl[:, :, 1] * pl[:, :, 2]).mean(0)
bd_f = pf[:, 1].mean(0); bd_j = pl[:, :, 1].mean(0)
R = np.load(os.path.join(V10, 'out', 'g3_draws_g2_B2000.npz')); PF, PL = R['PF'], R['PL']; B = PF.shape[0] - 1
EVf = np.concatenate([np.zeros((B + 1, 1)), (PF[:, :, 1] * PF[:, :, 2]).mean(1)], 1)
EVj = np.concatenate([np.zeros((B + 1, K, 1)), (PL[:, :, :, 1] * PL[:, :, :, 2]).mean(1)], 2)
BF = np.concatenate([np.zeros((B + 1, 1)), PF[:, :, 1].mean(1)], 1)
BJ = np.concatenate([np.zeros((B + 1, K, 1)), PL[:, :, :, 1].mean(1)], 2)


def run(conv):
    cdf = Q[None, :] if conv == 'nominal' else np.r_[0.0, bd_f][None, :]
    cdj = Q[None, None, :] if conv == 'nominal' else np.concatenate([np.zeros((K, 1)), bd_j], 1)[None]
    out = {}; rows = []
    for e in ES:
        NBd_f = e * np.r_[0.0, evd_f][None, :] - RG[:, None] * cdf
        NBd_j = e * np.concatenate([np.zeros((K, 1)), evd_j], 1)[None] - RG[:, None, None] * cdj
        qf, ql = NBd_f.argmax(1), NBd_j.mean(1).argmax(1)
        if conv == 'nominal':
            NBf = e * EVf[:, qf] - (RG * Q[qf])[None, :]; NBl = e * EVj[:, :, ql].mean(1) - (RG * Q[ql])[None, :]
        else:
            NBf = e * EVf[:, qf] - RG[None, :] * BF[:, qf]; NBl = (e * EVj[:, :, ql] - RG[None, None, :] * BJ[:, :, ql]).mean(1)
        D_ = NBf - NBl
        lo = np.array([pct(D_[1:, k])[0] for k in range(len(RG))]); im = int(np.argmax(D_[0]))
        run_ = (qf > 0) | (ql > 0); sd = D_[1:].std(0, ddof=1); use = run_ & (sd > 0)
        t = (D_[1:][:, use] - D_[0][use]) / sd[use]; cstar = float(np.percentile(np.abs(t).max(1), 95))
        slo = np.where(use, D_[0] - cstar * sd, np.nan); shi = np.where(use, D_[0] + cstar * sd, np.nan)
        ims = int(np.argmax(np.where(use, D_[0], -np.inf))); both = (qf == 0) & (ql == 0)
        out[str(e)] = dict(pointwise=dict(r_range_pointwise_lower_above_0=runs(lo > 0, RG), max_gain_x1000=1000 * float(D_[0, im]), at_r=float(RG[im])),
                           simultaneous=dict(c_star=cstar, n_r_points_used=int(use.sum()), r_range_simultaneous_lower_above_0=runs(np.nan_to_num(slo, nan=-1) > 0, RG),
                                             max_gain_x1000=dict(est=1000 * float(D_[0, ims]), simultaneous_band=[1000 * float(slo[ims]), 1000 * float(shi[ims])], at_r=float(RG[ims]),
                                                                 q_fed=float(Q[qf[ims]]), q_local=float(Q[ql[ims]]))),
                           r_no_list_both=float(RG[np.where(both)[0][0]]) if both.any() else None,
                           negative_points=[dict(r=float(RG[k]), diff_x1000=1000 * float(D_[0, k]), band=[1000 * float(slo[k]), 1000 * float(shi[k])]) for k in range(len(RG)) if use[k] and D_[0, k] < 0],
                           dev_choices_changed_vs_nominal=None)
        out[str(e)]['_qf'] = qf.tolist(); out[str(e)]['_ql'] = ql.tolist()
        for k, r in enumerate(RG):
            rows.append(dict(convention=conv, e=e, r=r, q_dev_fed=Q[qf[k]], q_dev_local=Q[ql[k]], diff_x1000=1000 * D_[0, k], sd_x1000=1000 * sd[k],
                             sim_lo_x1000=1000 * slo[k], sim_hi_x1000=1000 * shi[k]))
    return out, rows


nom, rows_n = run('nominal'); rea, rows_r = run('realized')
gv = G3['by_score']['g2']['by_e']; gate = {}
for e in ('1.0', '0.5', '0.25'):
    a, b = nom[e]['simultaneous'], gv[e]['simultaneous']
    gate[e] = dict(range_equal=a['r_range_simultaneous_lower_above_0'] == b['r_range_simultaneous_lower_above_0'],
                   max_diff=abs(a['max_gain_x1000']['est'] - b['max_gain_x1000']['est']), cstar_diff=abs(a['c_star'] - b['c_star']),
                   band_diff=float(np.abs(np.subtract(a['max_gain_x1000']['simultaneous_band'], b['max_gain_x1000']['simultaneous_band'])).max()))
gate['passed'] = all(v['range_equal'] and v['max_diff'] < 1e-9 and v['cstar_diff'] < 1e-9 and v['band_diff'] < 1e-9 for k, v in gate.items() if k != 'passed')
print('GATE nominal = v10 G3', json.dumps(gate), flush=True)
if not gate['passed']: raise SystemExit('H2 gate failed')
for e in rea:
    rea[e]['dev_choices_changed_vs_nominal'] = dict(federated=int(np.sum(np.array(rea[e]['_qf']) != np.array(nom[e]['_qf']))),
                                                    local=int(np.sum(np.array(rea[e]['_ql']) != np.array(nom[e]['_ql']))))
for d in (nom, rea):
    for e in d: d[e].pop('_qf'); d[e].pop('_ql')
dev_gap = dict(max_nominal_minus_realized_dev_fed=float(np.max(Qp - bd_f)), max_nominal_minus_realized_eval_fed=float(np.max(Qp - PF[0, :, 1].mean(0))),
               trucks_per_list_eval_max=float(np.max((Qp - PF[0, :, 1].mean(0)) * 15701)))
res = dict(post_hoc=True, check='H2 realized-fraction cost in truck net benefit', B=B, capacity_grid=Q.tolist(), cost_grid=dict(n=61, lo=0.001, hi=1.0, spacing='log'),
           gate_nominal_vs_v10=gate, realized=rea, nominal_v10=nom, quota_gap=dev_gap, runtime_s=round(time.time() - T0, 1))
json.dump(res, open(os.path.join(OUT, 'h2_trucks.json'), 'w'), indent=1)
pd.DataFrame(rows_r + rows_n).to_csv(os.path.join(OUT, 'h2_curves.csv'), index=False)
for e in rea:
    s = rea[e]['simultaneous']; print(e, s['r_range_simultaneous_lower_above_0'], s['max_gain_x1000'], round(s['c_star'], 3), rea[e]['r_no_list_both'], rea[e]['dev_choices_changed_vs_nominal'], flush=True)
    print('   neg', [(round(p['r'], 3), round(p['diff_x1000'], 2), np.round(p['band'], 2).tolist()) for p in rea[e]['negative_points']], flush=True)
print('gap', dev_gap, 'done', res['runtime_s'], flush=True)
