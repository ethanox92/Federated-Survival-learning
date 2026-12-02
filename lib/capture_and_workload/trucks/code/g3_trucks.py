import os, sys, time, json
import numpy as np, pandas as pd
from scipy import sparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib as L
import clf as cm
Hn = L.Hn
T0 = time.time(); B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
H = L.H; b0 = L.B0; NS = L.NS; K = L.K10
Q = np.array([0.0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]); Qp = Q[1:]
RG = np.logspace(-3, 0, 61); ES = [1.0, 0.5, 0.25]; i25 = int(np.where(Qp == b0)[0][0])
order = lambda v: np.argsort(v, kind='stable'); pct = L.pct
RDEV = json.load(open(os.path.join(L.T6, 'eval', 'dryrun', 'K10_timing', 'results.json')))



class Role:
    def __init__(self, T, E):
        self.T, self.E, self.n = T, E, len(T); self.S = Hn.Surv(T, E)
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
        return np.stack([cap, a, F1, F0]), mem[:, i25] > 0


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
FDV = [np.load(os.path.join(L.OUT, 'g2_fits_dev', f'seed{s}.npz')) for s in range(NS)]
assert all(np.array_equal(f['vehicle_id'], zd['vehicle_id']) for f in FDV)
dev_mu_diff = max(max(float(np.abs(FDV[s]['mu__fed70__rec'] - zd[f'mu__fed70__seed{s}']).max()),
                      float(np.nanmax(np.abs(FDV[s]['mu__single70__rec'] - zd[f'mu__single70__seed{s}'])))) for s in range(NS))


def dev_parts(keyf, keyl):
    pf = np.array([Dv.parts(order(keyf(s)), w1d, Qp)[0] for s in range(NS)])
    pl = np.array([[Dv.parts(order(keyl(s, j)), w1d, Qp)[0] for j in range(K)] for s in range(NS)])
    return pf, pl


DEV = {}
DEV['loc'] = dev_parts(lambda s: zd[f'mu__fed70__seed{s}'].astype(np.float64), lambda s, j: zd[f'mu__single70__seed{s}'][:, j].astype(np.float64))
DEV['rec64'] = dev_parts(lambda s: FDV[s]['mu__fed70__rec'], lambda s, j: FDV[s]['mu__single70__rec'][:, j])
DEV['g2'] = dev_parts(lambda s: -L.cond_p(FDV[s]['mu__fed70__g2'], FDV[s]['sg__fed70__g2']),
                      lambda s, j: -L.cond_p(FDV[s]['mu__single70__g2'][:, j], FDV[s]['sg__single70__g2'][:, j]))
gate_dev = dict(fed70_rec64=float(DEV['rec64'][0][:, 0, i25].mean()), single70_rec64=float(DEV['rec64'][1][:, :, 0, i25].mean()),
                fed70_record=RDEV['arms']['fed70']['est'], single70_record=RDEV['arms']['single70/*']['est'], max_abs_mu_vs_stored_float32=dev_mu_diff)
gate_dev['max_abs_diff'] = max(abs(gate_dev['fed70_rec64'] - gate_dev['fed70_record']), abs(gate_dev['single70_rec64'] - gate_dev['single70_record']))
print('GATE dev', gate_dev, flush=True); assert gate_dev['max_abs_diff'] < 1e-4 and dev_mu_diff < 1e-4
evd = {sc: ((p[0][:, 1] * p[0][:, 2]).mean(0), (p[1][:, :, 1] * p[1][:, :, 2]).mean(0)) for sc, p in DEV.items()}

z = np.load(os.path.join(L.T6, 'eval', 'final', 'scores.npz')); g2s = np.load(os.path.join(L.OUT, 'g2_scores.npz'))
rf64 = np.load(os.path.join(L.PAPER, 'validation', 'trucks_posthoc', 'out', 'scores_refit_f64.npz'))
for q in (g2s, rf64): assert np.array_equal(q['vehicle_id'], z['vehicle_id'])
Ev = Role(z['T'].astype(float), z['E'].astype(float)); n = Ev.n; w1 = np.ones(n); T, E = Ev.T, Ev.E
ORD = {'loc': ([order(rf64[f'fed70__seed{s}']) for s in range(NS)], [[order(rf64[f'single70__seed{s}'][:, j]) for j in range(K)] for s in range(NS)]),
       'g2': ([order(-g2s[f'p__fed70__seed{s}']) for s in range(NS)], [[order(-g2s[f'p__single70__seed{s}'][:, j]) for j in range(K)] for s in range(NS)])}
D = L.load('eval'); assert np.array_equal(D['vids'], z['vehicle_id'])
Zc, _ = Hn.prep_central(D['A70'], D['A70'][:1]); cox = cm.CoxCens(Zc, T, E, H)
Gi = cox.G_minus(Zc, np.minimum(T, H)); yH = ((E == 1) & (T <= H)).astype(float); ipw = yH / np.maximum(Gi, cm.FLOOR)
cens_before = ((E == 0) & (T < H)).astype(float)
cox_info = dict(censor_events=cox.n_events, converged=cox.ok, G_min_at_repair=float(Gi[yH == 1].min()), floored=int(((Gi < cm.FLOOR) & (yH == 1)).sum()))
print('cox', cox_info, flush=True)

R = {}
for sc in ('loc', 'g2'):
    CK = os.path.join(L.OUT, f'g3_draws_{sc}_B{B}.npz')
    if os.path.exists(CK): zz = np.load(CK); R[sc] = {k: zz[k] for k in zz.files}; print('loaded', CK, flush=True); continue
    Of, Ol = ORD[sc]
    PF = np.empty((B + 1, NS, 4, len(Qp))); PL = np.empty((B + 1, NS, K, 4, len(Qp))); Fall = np.empty(B + 1)
    IP = np.empty((B + 1, 2, 2))
    CB = np.empty((2, 2))
    rng = np.random.default_rng(L.P['bootstrap']['cheap_seed']); t1 = time.time()
    for i in range(B + 1):
        w = w1 if i == 0 else rng.multinomial(n, np.ones(n) / n).astype(float)
        Fall[i] = Ev.S.km_event(w, H)[0]; ipf = []; ipl = []; cbf = []; cbl = []
        for s in range(NS):
            PF[i, s], m = Ev.parts(Of[s], w, Qp)
            ipf.append([(w * ipw)[m].sum() / w[m].sum(), (w * ipw)[~m].sum() / w[~m].sum()])
            if i == 0: cbf.append([cens_before[m].mean(), cens_before[~m].mean()])
            for j in range(K):
                PL[i, s, j], m = Ev.parts(Ol[s][j], w, Qp)
                ipl.append([(w * ipw)[m].sum() / w[m].sum(), (w * ipw)[~m].sum() / w[~m].sum()])
                if i == 0: cbl.append([cens_before[m].mean(), cens_before[~m].mean()])
        IP[i, 0] = np.mean(ipf, 0); IP[i, 1] = np.mean(ipl, 0)
        if i == 0: CB[0] = np.mean(cbf, 0); CB[1] = np.mean(cbl, 0)
        if i % 200 == 0: print(f'{sc} draw {i}/{B} {time.time() - t1:.0f}s', flush=True)
    R[sc] = dict(PF=PF, PL=PL, Fall=Fall, IP=IP, CB=CB)
    np.savez(CK + '.tmp.npz', **R[sc]); os.replace(CK + '.tmp.npz', CK)


def choose(evd_f, evd_j, e):
    NBd_f = e * np.r_[0.0, evd_f][None, :] - RG[:, None] * Q[None, :]
    NBd_j = e * np.concatenate([np.zeros((K, 1)), evd_j], 1)[None] - RG[:, None, None] * Q[None, None, :]
    return NBd_f.argmax(1), NBd_j.mean(1).argmax(1)


def curve(EVf_, EVj_, qf, ql, e):
    NBf = e * EVf_[:, qf] - (RG * Q[qf])[None, :]; NBl = e * EVj_[:, :, ql].mean(1) - (RG * Q[ql])[None, :]
    return NBf, NBl, NBf - NBl


def summary(D_, qf, ql):
    lo = np.array([pct(D_[1:, k])[0] for k in range(len(RG))]); hi = np.array([pct(D_[1:, k])[1] for k in range(len(RG))])
    im = int(np.argmax(D_[0])); both = (qf == 0) & (ql == 0)
    return dict(r_range_pointwise_lower_above_0=runs(lo > 0, RG),
                max_gain_x1000=dict(est=1000 * float(D_[0, im]), ci_pointwise=[1000 * float(lo[im]), 1000 * float(hi[im])], at_r=float(RG[im]),
                                    q_fed=float(Q[qf[im]]), q_local=float(Q[ql[im]])),
                r_no_list_grid61=dict(federated=float(RG[np.where(qf == 0)[0][0]]) if (qf == 0).any() else None,
                                      local=float(RG[np.where(ql == 0)[0][0]]) if (ql == 0).any() else None,
                                      both=float(RG[np.where(both)[0][0]]) if both.any() else None)), lo, hi


def simband(D_, qf, ql):
    run = (qf > 0) | (ql > 0); sd = D_[1:].std(0, ddof=1); use = run & (sd > 0)
    t = (D_[1:][:, use] - D_[0][use]) / sd[use]; cstar = float(np.percentile(np.abs(t).max(1), 95))
    lo = np.where(use, D_[0] - cstar * sd, np.nan); hi = np.where(use, D_[0] + cstar * sd, np.nan)
    im = int(np.argmax(np.where(use, D_[0], -np.inf)))
    return dict(c_star=cstar, n_r_points_used=int(use.sum()), n_r_points_sd0_while_running=int((run & (sd == 0)).sum()),
                r_range_simultaneous_lower_above_0=runs(np.nan_to_num(lo, nan=-1) > 0, RG),
                max_gain_x1000=dict(est=1000 * float(D_[0, im]), simultaneous_band=[1000 * float(lo[im]), 1000 * float(hi[im])], at_r=float(RG[im]))), lo, hi, sd


est = lambda v: dict(est=float(v[0]), ci=pct(v[1:]))
OUTJ = dict(post_hoc=True, B=B, seed=L.P['bootstrap']['cheap_seed'], gate_dev=gate_dev, cox_censoring=cox_info, by_score={}); rows = []
for sc in ('loc', 'g2'):
    PF, PL, Fall, IP, CB = (R[sc][k] for k in ('PF', 'PL', 'Fall', 'IP', 'CB'))
    F1f = PF[:, :, 2, i25].mean(1); F1l = PL[:, :, :, 2, i25].mean((1, 2))
    nf, nl = 1 / F1f, 1 / F1l
    o = dict(inspections_per_represented_event_25=dict(federated=est(nf), avg_random_fleet=est(nl), reduction_fed_minus_avg=est(nf - nl)),
             F_list_25=dict(federated=est(F1f), avg_random_fleet=est(F1l)),
             F_off_25=dict(federated=est(PF[:, :, 3, i25].mean(1)), avg_random_fleet=est(PL[:, :, :, 3, i25].mean((1, 2)))),
             capture_25=dict(federated=est(PF[:, :, 0, i25].mean(1)), avg_random_fleet=est(PL[:, :, :, 0, i25].mean((1, 2)))),
             censoring_note=dict(censored_before_200_share=dict(federated=dict(list=CB[0, 0], off=CB[0, 1]), avg_random_fleet=dict(list=CB[1, 0], off=CB[1, 1])),
                                 ipcw_cox_F_list=dict(federated=est(IP[:, 0, 0]), avg_random_fleet=est(IP[:, 1, 0])),
                                 ipcw_cox_F_off=dict(federated=est(IP[:, 0, 1]), avg_random_fleet=est(IP[:, 1, 1])),
                                 ipcw_cox_inspections_per_event=dict(federated=est(1 / IP[:, 0, 0]), avg_random_fleet=est(1 / IP[:, 1, 0]),
                                                                     reduction=est(1 / IP[:, 0, 0] - 1 / IP[:, 1, 0]))),
             by_e={})
    EVf = np.concatenate([np.zeros((B + 1, 1)), (PF[:, :, 1] * PF[:, :, 2]).mean(1)], 1)
    EVj = np.concatenate([np.zeros((B + 1, K, 1)), (PL[:, :, :, 1] * PL[:, :, :, 2]).mean(1)], 2)
    for e in ES:
        qf, ql = choose(*evd[sc], e); NBf, NBl, D_ = curve(EVf, EVj, qf, ql, e)
        sm, lo, hi = summary(D_, qf, ql); sb, slo, shi, sd = simband(D_, qf, ql)
        o['by_e'][str(e)] = dict(pointwise=sm, simultaneous=sb)
        for k, r in enumerate(RG):
            rows.append(dict(score=sc, e=e, r=r, q_dev_fed=Q[qf[k]], q_dev_local=Q[ql[k]], NB_fed_x1000=1000 * NBf[0, k], NB_local_x1000=1000 * NBl[0, k],
                             diff_x1000=1000 * D_[0, k], pw_lo_x1000=1000 * lo[k], pw_hi_x1000=1000 * hi[k], sd_x1000=1000 * sd[k],
                             sim_lo_x1000=1000 * slo[k], sim_hi_x1000=1000 * shi[k]))
    OUTJ['by_score'][sc] = o
    print(sc, json.dumps({k: o[k] for k in ('inspections_per_represented_event_25',)}), json.dumps({e: (v['pointwise']['r_range_pointwise_lower_above_0'], v['pointwise']['max_gain_x1000'], v['simultaneous']['r_range_simultaneous_lower_above_0'], v['simultaneous']['max_gain_x1000']) for e, v in o['by_e'].items()}), flush=True)
comparison_dir = L.fleetpaths.get('records_root') / 'v97_checks_261103/trucks/out'
if (comparison_dir / 'e1_trucks.json').is_file() and (comparison_dir / 'e2_trucks.json').is_file():
    V97 = json.loads((comparison_dir / 'e1_trucks.json').read_text())
    V97b = json.loads((comparison_dir / 'e2_trucks.json').read_text())
    lo_ = OUTJ['by_score']['loc']; e1 = V97['E1']
    g = dict(fed=lo_['inspections_per_represented_event_25']['federated']['est'], fed_v97=e1['eq3_form']['federated']['est'],
             avg=lo_['inspections_per_represented_event_25']['avg_random_fleet']['est'], avg_v97=e1['eq3_form']['avg_random_fleet']['est'],
             fed_ci=lo_['inspections_per_represented_event_25']['federated']['ci'], fed_ci_v97=e1['eq3_form']['federated']['ci'],
             range_e1=lo_['by_e']['1.0']['pointwise']['r_range_pointwise_lower_above_0'], range_e1_v97=e1['netbenefit_e1']['E_form_primary']['r_range_pointwise_lower_above_0'],
             max_e1=lo_['by_e']['1.0']['pointwise']['max_gain_x1000'], max_e1_v97=e1['netbenefit_e1']['E_form_primary']['max_gain_x1000'],
             sim_e1=lo_['by_e']['1.0']['simultaneous']['r_range_simultaneous_lower_above_0'], sim_e1_v97=V97b['E2']['extra_E_form_e1_described']['r_range_simultaneous_lower_above_0'])
    g['passed'] = bool(abs(g['fed'] - g['fed_v97']) < 1e-9 and abs(g['avg'] - g['avg_v97']) < 1e-9 and np.allclose(g['fed_ci'], g['fed_ci_v97'], atol=1e-9)
                       and g['range_e1'] == g['range_e1_v97'] and abs(g['max_e1']['est'] - g['max_e1_v97']['est']) < 1e-9 and g['sim_e1'] == g['sim_e1_v97'])
    OUTJ['gate_v97'] = g
    print('GATE v97 E-form', json.dumps(g), flush=True)
    if not g['passed']:
        json.dump(dict(gate_dev=gate_dev, gate_v97=g, status='GATE FAILED: no G3 number may be used'), open(os.path.join(L.OUT, 'g3_trucks.json'), 'w'), indent=1, default=float)
        raise SystemExit('G3 gate failed')
else:
    OUTJ['gate_v97'] = {'status': 'historical comparison unavailable'}
OUTJ['runtime_s'] = round(time.time() - T0, 1)
pd.DataFrame(rows).to_csv(os.path.join(L.OUT, 'g3_curves.csv'), index=False)
json.dump(OUTJ, open(os.path.join(L.OUT, 'g3_trucks.json'), 'w'), indent=1, default=float)
print('done', OUTJ['runtime_s'], flush=True)
