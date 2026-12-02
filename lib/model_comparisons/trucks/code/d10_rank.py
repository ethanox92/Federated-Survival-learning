import json, os, sys, time
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rk, x2obj
hz, x2lib, pct = rk.hz, rk.x2lib, rk.pct

T0 = time.time(); C_ = 150; B = 2000; GRID_A = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
d, split = rk.load_eval(); d = rk.set_folds(d); fold = d.fold.values; n = len(d)
Tc, Ec = x2lib.censor(d, C_); fl = d.fleet_random.values; K = 5
TE, W = rk.boot_W(d, B)
oof = pd.read_parquet(os.path.join(rk.T4, 'eval', 'results_eval', 'oof.parquet')); o150 = oof[oof.c == C_]
CON = pd.read_csv(os.path.join(rk.T4, 'eval', 'results_eval', 'contrasts.csv')).set_index('id')
getr = lambda arm, k: o150[(o150.fold == k) & (o150.arm == arm)].risk.values
S1 = rk.fold_c(d, TE, W, [getr('S1', k) for k in range(5)], B).mean(0)

rec_hold = []; mx = 0.0; chk = []
for g in range(K):
    R = []
    for k in range(5):
        tr = np.where(fold != k)[0]; r, _ = hz._holder(d, tr[fl[tr] == g], TE[k], Tc, Ec); R.append(r)
        mx = max(mx, float(np.abs(r - getr(f'S1_one|{g}', k)).max()))
    rec_hold.append(rk.fold_c(d, TE, W, R, B).mean(0))
AVG_REC = np.mean(rec_hold, 0); dl = S1 - AVG_REC; rr = CON.loc['H1_c150']
gate = dict(holder_risk_max_abs_diff=mx, H1_c150=[float(dl[0])] + pct(dl[1:]), record=[float(rr.est), float(rr.lo), float(rr.hi)])
gate['H1_max_abs_diff'] = float(np.abs(np.subtract(gate['H1_c150'], gate['record'])).max())
tr0 = np.where(fold != 0)[0]; Xa, cats0 = x2lib.onehot(d.iloc[tr0]); m = x2lib.fit_lognormal(Xa, Tc[tr0], Ec[tr0], lam=hz.S1_LAM)
th = np.r_[m['b0'], m['b'], np.log(m['sigma'])]; f_, g_ = x2obj.obj(th, Xa, Tc[tr0], Ec[tr0], hz.S1_LAM)
gate['x2obj_grad_norm_at_x2lib_optimum'] = float(np.linalg.norm(g_)); gate['S1_risk_vs_oof'] = float(np.abs(-(m['b0'] + x2lib.onehot(d.iloc[TE[0]], cats0)[0] @ m['b']) - getr('S1', 0)).max())
print('GATE', gate, flush=True)
assert mx < 1e-12 and gate['H1_max_abs_diff'] < 1e-12 and gate['x2obj_grad_norm_at_x2lib_optimum'] < 1e-4 and gate['S1_risk_vs_oof'] < 1e-12

def tune_holder(idx):
    v = np.sort(d.vehicle_id.values[idx]); pos = {x: i for i, x in enumerate(d.vehicle_id.values[idx])}
    order = np.array([pos[x] for x in v]); idx_s = idx[order]
    sc = np.zeros(len(GRID_A)); used = 0
    for a_, b_ in KFold(5, shuffle=True, random_state=7).split(idx_s):
        a, b = idx_s[a_], idx_s[b_]
        if Ec[a].sum() < 5 or Ec[b].sum() < 1: continue
        used += 1; Xa_, c_ = x2lib.onehot(d.iloc[a]); Xb_, _ = x2lib.onehot(d.iloc[b], c_)
        for gi, lam in enumerate(GRID_A):
            mm = x2lib.fit_lognormal(Xa_, Tc[a], Ec[a], lam=lam)
            sc[gi] += x2lib.harrell_c(Tc[b], Ec[b], -x2lib.ln_mu(mm, Xb_))
    if used < 3: return hz.S1_LAM, used
    return GRID_A[int(np.argmax(sc))], used


A_ser, lam_a = [], []
for g in range(K):
    R = []
    for k in range(5):
        tr = np.where(fold != k)[0]; idx = tr[fl[tr] == g]
        if Ec[idx].sum() < hz.MIN_EVENTS_ONE: R.append(None); lam_a.append(dict(fleet=g, fold=k, fallback=True)); continue
        lam, used = tune_holder(idx); lam_a.append(dict(fleet=g, fold=k, lam=lam, usable_inner_folds=used))
        Xi, c_ = x2lib.onehot(d.iloc[idx]); Xt, _ = x2lib.onehot(d.iloc[TE[k]], c_)
        mm = x2lib.fit_lognormal(Xi, Tc[idx], Ec[idx], lam=lam); r = -x2lib.ln_mu(mm, Xt)
        R.append(r if np.all(np.isfinite(r)) else None)
    A_ser.append(rk.fold_c(d, TE, W, R, B).mean(0))
AVG_A = np.mean(A_ser, 0)
print('(a) done', f'{time.time() - T0:.0f}s', flush=True)

OS, FA, info_bc = [], [], []
for k in range(5):
    tr = np.where(fold != k)[0]; Xtr, cats = x2lib.onehot(d.iloc[tr]); Xte, _ = x2lib.onehot(d.iloc[TE[k]], cats)
    p = Xtr.shape[1]; parts = [np.where(fl[tr] == g)[0] for g in range(K)]
    TH, WE, PR = [], [], []
    for q in parts:
        mm = x2lib.fit_lognormal(Xtr[q], Tc[tr][q], Ec[tr][q], lam=hz.S1_LAM)
        TH.append(np.r_[mm['b0'], mm['b'], np.log(mm['sigma'])]); WE.append(float(Ec[tr][q].sum()))
        PR.append(Xtr[q].std(0) > 0)
    TH = np.array(TH); WE = np.array(WE); PR = np.array(PR)
    th_os = np.empty(p + 2)
    th_os[0] = (WE * TH[:, 0]).sum() / WE.sum(); th_os[-1] = (WE * TH[:, -1]).sum() / WE.sum()
    wcol = WE[:, None] * PR; th_os[1:p + 1] = np.where(wcol.sum(0) > 0, (wcol * TH[:, 1:p + 1]).sum(0) / np.maximum(wcol.sum(0), 1e-300), 0.0)
    OS.append(-(th_os[0] + Xte @ th_os[1:p + 1]))
    th = x2obj.theta0(Xtr, Tc[tr]); nk = np.array([len(q) for q in parts]); steps = []
    for q in parts:
        X_, T_, E_ = Xtr[q], Tc[tr][q], Ec[tr][q]; f0, g0 = x2obj.obj(th, X_, T_, E_, hz.S1_LAM); eta = 1.0
        while x2obj.obj(th - eta * g0, X_, T_, E_, hz.S1_LAM)[0] > f0 - 0.5 * eta * g0 @ g0 and eta > 1e-8: eta /= 2
        steps.append(eta)
    eta = min(steps); hist = []
    for rnd in range(100):
        new = np.zeros_like(th)
        for q, w_ in zip(parts, nk):
            t_ = th.copy()
            for _ in range(5): t_ = t_ - eta * x2obj.obj(t_, Xtr[q], Tc[tr][q], Ec[tr][q], hz.S1_LAM)[1]
            new += t_ * w_ / nk.sum()
        th = new
        if rnd in (0, 9, 49, 99): hist.append(float(x2obj.obj(th, Xtr, Tc[tr], Ec[tr], hz.S1_LAM)[0]))
    m_ex = x2lib.fit_lognormal(Xtr, Tc[tr], Ec[tr], lam=hz.S1_LAM)
    f_ex = float(x2obj.obj(np.r_[m_ex['b0'], m_ex['b'], np.log(m_ex['sigma'])], Xtr, Tc[tr], Ec[tr], hz.S1_LAM)[0])
    FA.append(-(th[0] + Xte @ th[1:p + 1]))
    info_bc.append(dict(fold=k, oneshot_event_weights=WE.tolist(), fedavg_step=eta, fedavg_obj_rounds_1_10_50_100=hist, exact_obj=f_ex,
                        fedavg_minus_exact_obj_final=hist[-1] - f_ex))
OS_s = rk.fold_c(d, TE, W, OS, B).mean(0); FA_s = rk.fold_c(d, TE, W, FA, B).mean(0)


def sm(v): return dict(est=float(v[0]), ci=pct(v[1:]))


res = dict(post_hoc=True, item='D10 trucks ranking (t_dec 150, K = 5 random fleets)', B=B, gate=gate,
           exact_federation_C=sm(S1), record_avg_fleet_C=sm(AVG_REC), exact_minus_record_avg_fleet=sm(S1 - AVG_REC),
           a_tuned_local=dict(avg_fleet_C=sm(AVG_A), exact_minus=sm(S1 - AVG_A), per_fleet_C=[float(x[0]) for x in A_ser],
                              best_fleet_C=float(max(x[0] for x in A_ser)), exact_minus_best_tuned_fleet=sm(S1 - A_ser[int(np.argmax([x[0] for x in A_ser]))]),
                              tuned_minus_record_avg=sm(AVG_A - AVG_REC), lam_choices=lam_a),
           b_oneshot=dict(C=sm(OS_s), exact_minus=sm(S1 - OS_s), minus_record_avg_fleet=sm(OS_s - AVG_REC)),
           c_fedavg=dict(C=sm(FA_s), exact_minus=sm(S1 - FA_s), minus_record_avg_fleet=sm(FA_s - AVG_REC)),
           fold_info=info_bc, runtime_s=round(time.time() - T0, 1))
output = os.environ.get("FEDAFT_RANK_OUTPUT", os.path.join(rk.BASE, "out"))
os.makedirs(output, exist_ok=True)
with open(os.path.join(output, "d10_rank.json"), "w", encoding="utf-8") as stream:
    json.dump(res, stream, indent=1)
for k in ('a_tuned_local', 'b_oneshot', 'c_fedavg'): print(k, json.dumps({a: b for a, b in res[k].items() if a != 'lam_choices'}))
print('done', res['runtime_s'])
