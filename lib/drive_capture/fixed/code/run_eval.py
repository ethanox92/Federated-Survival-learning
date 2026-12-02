import argparse, json, os, sys, time, resource
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import lib, use1, use2
from data import drives

P = json.load(open(os.path.join(HERE, 'settings.json')))
ap = argparse.ArgumentParser()
ap.add_argument('--role', required=True); ap.add_argument('stage'); ap.add_argument('--draws', default='0:0')
ap.add_argument('--B1', type=int, default=None); ap.add_argument('--B2', type=int, default=None)
a = ap.parse_args()
OUT = os.path.join(ROOT, 'out', a.role); os.makedirs(OUT, exist_ok=True)
CEN = use1.CENTRES
T0 = time.time()


def cpu_note(stage):
    r = resource.getrusage(resource.RUSAGE_SELF)
    with open(os.path.join(OUT, 'cpu_log.csv'), 'a') as f:
        f.write(f'{stage},{a.draws},{r.ru_utime + r.ru_stime:.1f},{time.time() - T0:.1f}\n')


def save_risks(path, R):
    np.savez(path, **{k: v for k, v in R.items() if not k.startswith('_')})


def load_risks(path):
    z = np.load(path); return {k: z[k] for k in z.files}


D = drives(a.role)
U1, U2 = P['use1'], P['use2']

if a.stage == 'point':
    meta = {}
    for dd in U1['decision_days']:
        R, LOG = use1.crossfit(D, dd, U1['lam'], arms=('pooled', 'fed', 'one', 'onetuned', 'sm', 'fin', 'clf'), seed=U1['sm_seed'])
        save_risks(os.path.join(OUT, f'point_use1_dd{dd}.npz'), R)
        meta[f'use1_dd{dd}'] = dict(
            log=LOG, lam_one={f'{k[0]}|{k[1]}': v for k, v in R['_lam_one'].items()},
            theta_pooled={f: R['_theta_pooled'][f].tolist() for f in range(5)},
            theta_fed={f: R['_theta_fed'][f].tolist() for f in range(5)},
            max_abs_theta_diff=float(max(np.abs(R['_theta_pooled'][f] - R['_theta_fed'][f]).max() for f in range(5))))
        print('use1 dd', dd, 'done', round(time.time() - T0), flush=True)
    S = use2.build(D, U2['landmark'], U2['features'])
    R, LAM, TH = use2.crossfit(S, U2['fixed_ridge'], seed=U2['sm_seed'])
    X = np.hstack([S['Xc'], S['Xr']]); ex = {}
    for f in range(5):
        tr = S['fold'] != f; te = S['fold'] == f
        A, B, _ = lib.prep_fed(X[tr], X[te], S['hold'][tr])
        th = lib.fit(lib.make_parts(A, S['t'][tr], S['e'][tr], S['a'][tr], np.ones(tr.sum()), None), LAM[(f, 'fed')])
        ex[f] = dict(max_abs_theta_diff=float(np.abs(th - TH[(f, 'fed', 'tuned')]).max()))
        R.setdefault('pooledsameprep|tuned', np.full(len(S['t']), np.nan))[te] = lib.cond_risk(th, B, S['a'][te], S['H'])
    save_risks(os.path.join(OUT, 'point_use2.npz'), R)
    meta['use2'] = dict(lams={f'{k[0]}|{k[1]}': v for k, v in LAM.items()}, exact_fed=ex, n=len(S['t']),
                        events=int(S['e'].sum()), rcols=S['rcols'],
                        theta_fed_fold0=TH[(0, 'fed', 'tuned')].tolist())
    json.dump(meta, open(os.path.join(OUT, 'point_meta.json'), 'w'), indent=1, default=float)
    cpu_note('point')

elif a.stage == 'boot':
    B1 = a.B1 or P['boot']['use1_B']; B2 = a.B2 or P['boot']['use2_B']
    W = lib.strat_boot(D.dc0.values, B1, P['boot']['use1_seed'])
    res = {}
    for dd in U1['decision_days']:
        R = load_risks(os.path.join(OUT, f'point_use1_dd{dd}.npz'))
        for uno in (False, True):
            pt = use1.score(D, R, uno=uno)
            bs = {k: [] for k in R}
            for c0 in range(0, B1, 250):
                s = use1.score(D, R, W[c0:c0 + 250], uno=uno)
                for k in R:
                    bs[k].append(s[k])
            res[f'use1_dd{dd}_{"uno" if uno else "harrell"}'] = {k: dict(point=float(pt[k][0]), boot=np.concatenate(bs[k]).tolist()) for k in R}
        print('boot use1 dd', dd, round(time.time() - T0), flush=True)
    del W
    S = use2.build(D, U2['landmark'], U2['features'])
    R = load_risks(os.path.join(OUT, 'point_use2.npz'))
    W2 = lib.strat_boot(S['D'].dc0.values, B2, P['boot']['use2_seed'])
    for b in U2['budgets']:
        pt = use2.captures(S, R, b); bs = use2.captures(S, R, b, W2)
        res[f'use2_b{b}'] = {k: dict(point=float(pt[k][0]), boot=bs[k].tolist()) for k in R}
    b = U2['budget_primary']
    for j, c in enumerate(CEN):
        m = (S['hold'] == j).astype(float)
        sub = {k: R[k] for k in ('fed|tuned', f'one_{c}|tuned')}
        pt = use2.captures(S, sub, b, mask=m); bs = use2.captures(S, sub, b, W2, mask=m)
        res[f'use2_within_{c}'] = {k: dict(point=float(pt[k][0]), boot=bs[k].tolist()) for k in sub}
    Sv = lib.Surv(S['T'], S['e']); r = R['fed|tuned']
    oe = lambda w: float(Sv.km_event(w, S['H'])[0] / (np.sum(w * r) / np.sum(w)))
    res['use2_calibration'] = dict(point=oe(np.ones(len(r))), boot=[oe(w) for w in W2],
                                   km_incidence=float(Sv.km_event(np.ones(len(r)), S['H'])[0]), mean_pred=float(r.mean()))
    deciles = pd.qcut(r, 10, labels=False, duplicates='drop')
    res['use2_calibration']['by_tenth'] = [dict(pred=float(r[deciles == q].mean()),
                                                obs=float(lib.Surv(S['T'][deciles == q], S['e'][deciles == q]).km_event(np.ones((deciles == q).sum()), S['H'])[0]))
                                           for q in range(int(deciles.max()) + 1)]
    strata = S['D'].dc0.values + '|' + S['D'].model0.values
    ip = {}
    for k in ('fed|tuned', 'cfg|tuned', 'pooled|tuned') + tuple(f'one_{c}|tuned' for c in CEN) + tuple(f'sm_{c}|tuned' for c in CEN):
        sel = use2.lists(S, R[k], b)
        ip[k] = dict(cm=lib.ipcw_capture(S['T'], S['e'], sel, np.ones(len(sel)), S['H'], strata),
                     cml=lib.ipcw_capture(S['T'], S['e'], sel, np.ones(len(sel)), S['H'], strata + '|' + sel.astype(str)))
    res['use2_ipcw'] = ip
    early = (S['e'] == 0) & (S['T'] < S['H'])
    wc = {}
    for k in ('fed|tuned', 'cfg|tuned') + tuple(f'one_{c}|tuned' for c in CEN):
        sel = use2.lists(S, R[k], b)
        ev = (S['e'] == 1) | (early & ~sel)
        ev2 = (S['e'] == 1) | (early & sel)
        wc[k] = dict(low=float((ev & sel).sum() / ev.sum()), high=float((ev2 & sel).sum() / ev2.sum()),
                     early_on_list=int((early & sel).sum()), early_off_list=int((early & ~sel).sum()))
    res['use2_worstcase'] = wc
    from scipy.stats import spearmanr
    res['use2_leak_probe'] = dict(spearman=float(spearmanr(R['fed|tuned'][early], S['T'][early])[0]), n=int(early.sum()))
    json.dump(res, open(os.path.join(OUT, 'boot.json'), 'w'))
    cpu_note('boot')

elif a.stage == 'refit':
    i0, i1 = map(int, a.draws.split(':'))
    meta = json.load(open(os.path.join(OUT, 'point_meta.json')))
    dd = U1['primary_day']
    lam_one = {(int(k.split('|')[0]), k.split('|')[1]): v for k, v in meta[f'use1_dd{dd}']['lam_one'].items()}
    lams2 = {(int(k.split('|')[0]), k.split('|')[1]): v for k, v in meta['use2']['lams'].items()}
    S = use2.build(D, U2['landmark'], U2['features'])
    pos = pd.Series(np.arange(len(D)), index=D.serial_number.values)
    os.makedirs(os.path.join(OUT, 'refit'), exist_ok=True)
    for i in range(i0, i1):
        fn = os.path.join(OUT, 'refit', f'draw{i:03d}.json')
        if os.path.exists(fn):
            continue
        w = lib.strat_boot(D.dc0.values, 1, [P['refit']['seed'], i])[0].astype(float)
        R, _ = use1.crossfit(D, dd, U1['lam'], w=w, arms=('pooled', 'one', 'onetuned', 'sm', 'fin', 'clf'), seed=U1['sm_seed'] + 1000 + i, lam_one=lam_one)
        c1 = {k: float(v[0]) for k, v in use1.score(D, R, w[None, :]).items()}
        w2 = w[pos.loc[S['D'].serial_number.values].values]
        R2, _, _ = use2.crossfit(S, U2['fixed_ridge'], w=w2, lams=lams2, seed=U2['sm_seed'] + 1000 + i)
        c2 = {}
        for b in U2['budgets']:
            c2[str(b)] = {k: float(v[0]) for k, v in use2.captures(S, R2, b, w2[None, :]).items()}
        json.dump(dict(use1=c1, use2=c2), open(fn, 'w'))
        print('draw', i, round(time.time() - T0), flush=True)
    cpu_note('refit')

elif a.stage == 'assemble':
    import assemble
    assemble.main(D, P, OUT)
    cpu_note('assemble')
