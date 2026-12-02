import sys
from pathlib import Path
if "fleetpaths" not in sys.modules:
    project = next(parent for parent in Path(__file__).resolve().parents if (parent / "scripts" / "fleetpaths.py").is_file())
    sys.path.insert(0, str(project / "scripts"))
import fleetpaths
import json, os, sys, time, types
import numpy as np, pandas as pd
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(BASE))
T6 = str(fleetpaths.get("scania_prepared"))
stub = types.ModuleType('shared'); stub_d = types.ModuleType('shared.data')
stub_d.load = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('not used'))
stub.data = stub_d; sys.modules['shared'] = stub; sys.modules['shared.data'] = stub_d
sys.path.insert(0, os.path.join(BASE, 'vendor', 'list', 'vendor')); sys.path.insert(0, os.path.join(BASE, 'vendor', 'list'))
import harness as Hn

T0 = time.time()
P = json.load(open(os.path.join(BASE, 'vendor', 'list', 'PROTOCOL.json')))['settings']
PD = json.load(open(os.path.join(T6, 'eval', 'dryrun', 'protocol_dev_K10.json')))
assert PD['settings'] == P, 'development protocol settings differ from the frozen settings'
REC = json.load(open(os.path.join(T6, 'eval', 'final', 'results.json')))
RDEV = json.load(open(os.path.join(T6, 'eval', 'dryrun', 'K10_timing', 'results.json')))
H = float(P['measure']['H']); b0 = P['measure']['budget']; NS = P['seeds']['n_fold_seeds']; K = P['fleets']['K']
B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
Q = np.array([0.0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]); Qp = Q[1:]
RG = np.logspace(-3, 0, 61)
order = lambda v: np.argsort(v, kind='stable')
pct = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


class Role:
    def __init__(self, T, E):
        self.T, self.E, self.n = T, E, len(T); self.S = Hn.Surv(T, E)
        uT, inv = np.unique(T, return_inverse=True); self.tH = int(np.searchsorted(uT, H, side='right'))
        self.Am = sparse.csr_matrix((np.ones(self.n), (np.minimum(inv, self.tH), np.arange(self.n))), shape=(self.tH + 1, self.n))

    def km_cols(self, Wm):
        cnt = self.Am @ Wm; d = self.Am @ (Wm * self.E[:, None])
        Y = np.cumsum(cnt[::-1], 0)[::-1][:self.tH]; d = d[:self.tH]
        return 1 - np.prod(np.where(Y > 0, 1 - d / np.where(Y > 0, Y, 1), 1.0), 0)

    def caps(self, o, w, qs):
        n = self.n; pos = np.empty(n, int); pos[o] = np.arange(n); cwi = np.cumsum(w[o])[pos]; W = w.sum()
        mem = (cwi[:, None] <= qs[None, :] * W + 1e-9).astype(float)
        Wl = w[:, None] * mem; Wr = w[:, None] * (1 - mem)
        a = Wl.sum(0) / W; F1 = self.km_cols(Wl); F0 = self.km_cols(Wr); den = a * F1 + (1 - a) * F0
        return np.where(den > 0, a * F1 / np.where(den > 0, den, 1), np.nan)


zd = np.load(os.path.join(T6, 'eval', 'dryrun', 'K10_timing', 'scores.npz'))
Dv = Role(zd['T'].astype(float), zd['E'].astype(float)); w1d = np.ones(Dv.n)
Od_f = [order(zd[f'mu__fed70__seed{s}'].astype(np.float64)) for s in range(NS)]
Od_l = [[order(zd[f'mu__single70__seed{s}'][:, j].astype(np.float64)) for j in range(K)] for s in range(NS)]
capd_f = np.array([Dv.caps(o, w1d, Qp) for o in Od_f]).mean(0)
capd_j = np.array([[Dv.caps(o, w1d, Qp) for o in Od_l[s]] for s in range(NS)]).mean(0)
Fd = float(Dv.S.km_event(w1d, H)[0])
i25 = int(np.where(Qp == b0)[0][0])
gate_dev = dict(n=Dv.n, fed70=float(capd_f[i25]), fed70_record_dryrun=RDEV['arms']['fed70']['est'],
                single70_avg=float(capd_j[:, i25].mean()), single70_avg_record_dryrun=RDEV['arms']['single70/*']['est'])
gate_dev['max_abs_diff'] = max(abs(gate_dev['fed70'] - gate_dev['fed70_record_dryrun']), abs(gate_dev['single70_avg'] - gate_dev['single70_avg_record_dryrun']))
print('GATE dev (stored float32 dry-run scores)', gate_dev, flush=True)
assert gate_dev['max_abs_diff'] < 1e-4

NBd_f = np.r_[0.0, Fd * capd_f][None, :] - RG[:, None] * Q[None, :]
NBd_j = np.concatenate([np.zeros((K, 1)), Fd * capd_j], 1)[None] - RG[:, None, None] * Q[None, None, :]
qf = NBd_f.argmax(1)
ql = NBd_j.mean(1).argmax(1)
qj = NBd_j.argmax(2)

z = np.load(os.path.join(T6, 'eval', 'final', 'scores.npz'))
rf64 = np.load(os.path.join(ROOT, 'validation', 'trucks_posthoc', 'out', 'scores_refit_f64.npz'))
assert np.array_equal(rf64['vehicle_id'], z['vehicle_id'])
Ev = Role(z['T'].astype(float), z['E'].astype(float)); n = Ev.n; w1 = np.ones(n)
O_f = [order(rf64[f'fed70__seed{s}']) for s in range(NS)]
O_l = [[order(rf64[f'single70__seed{s}'][:, j]) for j in range(K)] for s in range(NS)]
capv = lambda o, w, b: float(Hn.km_capture(Ev.S, Hn.sel_top(o, w, b), w, np.array([H]))[0])
gate = dict(fed70=float(np.mean([capv(o, w1, b0) for o in O_f])), fed70_record=REC['arms']['fed70']['est'],
            single70_avg=float(np.mean([np.mean([capv(o, w1, b0) for o in O_l[s]]) for s in range(NS)])), single70_avg_record=REC['arms']['single70/*']['est'])
gate['max_abs_diff'] = max(abs(gate['fed70'] - gate['fed70_record']), abs(gate['single70_avg'] - gate['single70_avg_record']))
print('GATE eval', gate, flush=True)
assert gate['max_abs_diff'] < 1e-12
wchk = np.random.default_rng(999).multinomial(n, np.ones(n) / n).astype(float)
vec = max(abs(Ev.caps(O_f[0], w, Qp)[i] - capv(O_f[0], w, Qp[i])) for w in (w1, wchk) for i in range(len(Qp)))
assert vec < 1e-12, vec

capF = np.empty((B + 1, len(Qp))); capJ = np.empty((B + 1, K, len(Qp))); Fall = np.empty(B + 1)
rng = np.random.default_rng(P['bootstrap']['cheap_seed']); t1 = time.time()
for i in range(B + 1):
    w = w1 if i == 0 else rng.multinomial(n, np.ones(n) / n).astype(float)
    Fall[i] = Ev.S.km_event(w, H)[0]
    capF[i] = np.mean([Ev.caps(o, w, Qp) for o in O_f], 0)
    for j in range(K): capJ[i, j] = np.mean([Ev.caps(O_l[s][j], w, Qp) for s in range(NS)], 0)
    if i % 200 == 0: print(f'draw {i}/{B} {time.time() - t1:.0f}s', flush=True)
s1 = capF[:, i25] - capJ[:, :, i25].mean(1)
gate['S1_cheap_ci_first1000'] = pct(s1[1:1001]); gate['S1_cheap_ci_record'] = REC['contrasts']['S1_fed_minus_single']['cheap_ci']
gate['max_abs_diff_cheap_ci'] = float(np.abs(np.subtract(gate['S1_cheap_ci_first1000'], gate['S1_cheap_ci_record'])).max())
print('GATE eval cheap interval', gate['S1_cheap_ci_first1000'], gate['S1_cheap_ci_record'], flush=True)
assert gate['max_abs_diff_cheap_ci'] < 1e-12

EVf = np.concatenate([np.zeros((B + 1, 1)), Fall[:, None] * capF], 1)
EVj = np.concatenate([np.zeros((B + 1, K, 1)), Fall[:, None, None] * capJ], 2)
NBf = EVf[:, qf] - (RG * Q[qf])[None, :]
NBl = EVj[:, :, ql].mean(1) - (RG * Q[ql])[None, :]
NBl_s = np.stack([EVj[:, j, qj[:, j]] - (RG * Q[qj[:, j]])[None, :] for j in range(K)], 1).mean(1)
NBo_f = (EVf[:, None, :] - RG[None, :, None] * Q[None, None, :]).max(2)
NBo_l = (EVj[:, None, :, :] - RG[None, :, None, None] * Q[None, None, None, :]).max(3).mean(2)
D = NBf - NBl; Ds = NBf - NBl_s; Do = NBo_f - NBo_l


def runs(mask, xs):
    out, cur = [], None
    for m_, x in zip(mask, xs):
        if m_ and cur is None: cur = [x, x]
        elif m_: cur[1] = x
        elif cur is not None: out.append(cur); cur = None
    if cur is not None: out.append(cur)
    return [[float(a), float(b)] for a, b in out]


rows = []
for k, r in enumerate(RG):
    rows.append(dict(r=r, q_dev_fed=Q[qf[k]], q_dev_local=Q[ql[k]], q_dev_local_perfleet_mean=float(Q[qj[k]].mean()),
                     NB_fed_x1000=1000 * NBf[0, k], NB_local_x1000=1000 * NBl[0, k],
                     diff_x1000=1000 * D[0, k], diff_lo_x1000=1000 * pct(D[1:, k])[0], diff_hi_x1000=1000 * pct(D[1:, k])[1],
                     diff_sens_x1000=1000 * Ds[0, k], diff_sens_lo_x1000=1000 * pct(Ds[1:, k])[0], diff_sens_hi_x1000=1000 * pct(Ds[1:, k])[1],
                     oracle_diff_x1000=1000 * Do[0, k], oracle_diff_lo_x1000=1000 * pct(Do[1:, k])[0], oracle_diff_hi_x1000=1000 * pct(Do[1:, k])[1]))
nb = pd.DataFrame(rows)
nb.round(6).to_csv(os.path.join(BASE, 'out', 'c4_netbenefit_dev.csv'), index=False)

rfine = np.logspace(-3, 0, 30001)
def first_nolist(ev_row):
    q = (ev_row[None, :] - rfine[:, None] * Q[None, :]).argmax(1); i = np.where(q == 0)[0]; return float(rfine[i[0]]) if len(i) else None
evd_f = np.r_[0.0, Fd * capd_f]; evd_l = np.concatenate([[0.0], Fd * capd_j.mean(0)])
lo = nb.diff_lo_x1000.values; los = nb.diff_sens_lo_x1000.values
res = dict(post_hoc=True, check='C4 trucks: capacity chosen on development trucks', B=B, H=H, Q=Q.tolist(), r_grid='logspace(-3, 0, 61)',
           development=dict(source='thesis/chapters/6/cc_v05_scania/eval/dryrun/K10_timing (stored dry-run models, no new fit)',
                            n_trucks=Dv.n, F_all_H=Fd, gate=gate_dev, capture_fed=dict(zip(map(str, Qp), capd_f.tolist())),
                            capture_avg_fleet=dict(zip(map(str, Qp), capd_j.mean(0).tolist())),
                            r_first_no_list=dict(federated=first_nolist(evd_f), local_avg_curve=first_nolist(evd_l)),
                            r_first_no_list_grid61=dict(federated=float(RG[np.where(qf == 0)[0][0]]) if (qf == 0).any() else None,
                                                        local=float(RG[np.where(ql == 0)[0][0]]) if (ql == 0).any() else None,
                                                        both=float(RG[np.where((qf == 0) & (ql == 0))[0][0]]) if ((qf == 0) & (ql == 0)).any() else None)),
           evaluation=dict(F_all_H=float(Fall[0]), gate=gate),
           primary=dict(local_rule='one capacity from the averaged development fleet curve',
                        r_range_lower_above_0=runs(lo > 0, RG), diff_max_x1000=float(nb.diff_x1000.max()), at_r=float(nb.r[nb.diff_x1000.idxmax()]),
                        diff_max_ci_x1000=[float(nb.diff_lo_x1000[nb.diff_x1000.idxmax()]), float(nb.diff_hi_x1000[nb.diff_x1000.idxmax()])]),
           sensitivity_perfleet=dict(local_rule='evaluation fleet j uses development fleet j choice', r_range_lower_above_0=runs(los > 0, RG),
                                     diff_max_x1000=float(nb.diff_sens_x1000.max()), at_r=float(nb.r[nb.diff_sens_x1000.idxmax()])),
           oracle_envelope_eval=dict(r_range_lower_above_0=runs(nb.oracle_diff_lo_x1000.values > 0, RG), diff_max_x1000=float(nb.oracle_diff_x1000.max())),
           runtime_s=round(time.time() - T0, 1))
print(json.dumps({k: res[k] for k in ('primary', 'sensitivity_perfleet', 'oracle_envelope_eval')}), flush=True)
print('dev no-list', res['development']['r_first_no_list'], res['development']['r_first_no_list_grid61'])
json.dump(res, open(os.path.join(BASE, 'out', 'c4_capacity_dev.json'), 'w'), indent=1, default=float)
print('done', res['runtime_s'])
