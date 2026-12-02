import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r12lib as Q
L, Hn = Q.L, Q.Hn
RB = L.P['bootstrap']; Z = RB['z']; ND = 200
OD = os.path.join(Q.OUT, 'refit_draws'); os.makedirs(OD, exist_ok=True)
COLS = ['fed70', 'fed0', 'fed30', 'single70', 'feds3', 'singles3', 'singles3_largest', 'single70_largest']
G2COLS = ['fed70', 'single70', 'feds3', 'singles3', 'singles3_largest', 'single70_largest']
ARMS = ['fed70', 'fed0', 'fed30', 'single70', 'feds3', 'singles3']


def draw(D, i):
    t0 = time.time(); n = D['n']
    idx = np.sort(np.random.default_rng([RB['refit_seed'], i]).integers(0, n, n))
    fleet_r = Hn.random_fleets(n, Q.K10, RB['refit_fleet_seed_start'] + i); fseed = RB['refit_fold_seed_start'] + i
    fo = Hn.folds(n, fseed)[idx]; inn = Hn.inner_folds(n, fseed, L.P['seeds']['inner_base'])[idx]
    T, E = D['T'][idx], D['E'][idx]; tm = {}
    R, LAM, G = Q.crossfit(D, fo, inn, idx, fleet_r[idx], D['fs'][idx], ARMS, T, E)
    S = Hn.Surv(T, E); r = {'c1': Q.rvec(T, E, G['C1']), 'c2': Q.rvec(T, E, G['C2'])}
    big3 = int(np.argmax(np.bincount(D['fs']))); bigr = int(np.argmax(np.bincount(fleet_r)))
    out = {}
    for en in ('km', 'c1', 'c2'):
        def cap(mu, sg):
            o = Q.order_of(mu, sg)
            return L.cap_list(S, -L.cond_p(mu, sg), np.ones(n)) if en == 'km' else Q.ipcw_cap(o, r[en])
        v = {}
        for a in ('fed70', 'fed0', 'fed30', 'feds3'): v[a] = cap(*R[a])
        for a in ('single70', 'singles3'):
            caps = {}
            mu, sg = R[a]; ok = [j for j in range(mu.shape[1]) if not np.isnan(mu[:, j]).any()]
            caps = {j: cap(mu[:, j], sg[:, j]) for j in ok}
            v[a] = float(np.mean(list(caps.values()))); v[a + '_largest'] = caps.get(big3 if a == 'singles3' else bigr, np.nan)
        out[en] = [v[c] for c in COLS]
    ev = (E == 1) & (T <= Q.H)
    return dict(i=i, cols=COLS, **out, minG_C1=float(G['C1'][ev].min()), minG_C2=float(G['C2'][ev].min()), sec=time.time() - t0)


def gate(row):
    st = json.load(open(os.path.join(Q.G2OUT, 'g2_refit_draws', f'draw{row["i"]:03d}.json')))['g2']
    return max(abs(row['km'][COLS.index(c)] - st[k]) for k, c in enumerate(G2COLS))


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode in ('worker', 'pilot'):
        D = Q.load()
        draws = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else '0,1,2').split(',')] if mode == 'pilot' else \
            [i for i in range(int(sys.argv[4]) if len(sys.argv) > 4 else ND) if i % int(sys.argv[3]) == int(sys.argv[2])]
        for i in draws:
            fp = os.path.join(OD if mode == 'worker' else os.path.join(Q.OUT, 'pilot_draws'), f'draw{i:03d}.json')
            os.makedirs(os.path.dirname(fp), exist_ok=True)
            if os.path.exists(fp) and mode == 'worker': continue
            row = draw(D, i); gd = gate(row); row['gate_max_abs_diff'] = gd
            print(f'draw {i} {row["sec"]:.0f}s gate {gd:.2e} R1a km {row["km"][0] - row["km"][1]:+.4f} R1b {row["km"][0] - row["km"][2]:+.4f} '
                  f'R2a km {row["km"][0] - row["km"][3]:+.4f} c1 {row["c1"][0] - row["c1"][3]:+.4f} c2 {row["c2"][0] - row["c2"][3]:+.4f} minG {row["minG_C1"]:.3f} {row["minG_C2"]:.3f}', flush=True)
            if gd > 1e-9: raise SystemExit(f'GATE FAILED draw {i}: {gd}')
            json.dump(row, open(fp + '.tmp', 'w')); os.replace(fp + '.tmp', fp)
    elif mode == 'assemble':
        N = int(sys.argv[2]) if len(sys.argv) > 2 else ND
        rows = [json.load(open(os.path.join(OD, f'draw{i:03d}.json'))) for i in range(N)]
        assert max(r['gate_max_abs_diff'] for r in rows) < 1e-9
        FX = json.load(open(os.path.join(Q.OUT, 'r12_fixed.json')))
        V = {en: {c: np.array([r[en][k] for r in rows]) for k, c in enumerate(COLS)} for en in ('km', 'c1', 'c2')}
        def con(en, a, c): return V[en][a] - V[en][c]
        C = {'R1a_fed70_minus_fed0': ('fed70', 'fed0'), 'R1b_fed70_minus_fed30': ('fed70', 'fed30'), 'R2a_fed_minus_avg_random': ('fed70', 'single70'),
             'R2b_feds3_minus_avg_config': ('feds3', 'singles3'), 'R2c_fed_minus_largest_random': ('fed70', 'single70_largest'),
             'R2d_feds3_minus_largest_config': ('feds3', 'singles3_largest')}
        res = dict(post_hoc=True, n_draws=N, cpu_s=float(sum(r['sec'] for r in rows)), contrasts={}, ipcw_minus_km={},
                   minG=dict(C1=float(min(r['minG_C1'] for r in rows)), C2=float(min(r['minG_C2'] for r in rows))))
        for en in ('km', 'c1', 'c2'):
            for nm, (a, c) in C.items():
                d = con(en, a, c); ok = ~np.isnan(d); est = FX['contrasts'][f'{en}:{nm}']['est']; sd = float(d[ok].std(ddof=1))
                res['contrasts'][f'{en}:{nm}'] = dict(est=est, refit_sd=sd, interval=[est - Z * sd, est + Z * sd], refit_mean=float(d[ok].mean()),
                                                      refit_pct_ci=L.pct(d[ok]), share_positive=float((d[ok] > 0).mean()), n_draws=int(ok.sum()))
        for en in ('c1', 'c2'):
            for nm, (a, c) in C.items():
                if nm.startswith('R1'): continue
                d = con(en, a, c) - con('km', a, c); ok = ~np.isnan(d); est = FX['ipcw_minus_km'][f'{en}:{nm}']['est']; sd = float(d[ok].std(ddof=1))
                res['ipcw_minus_km'][f'{en}:{nm}'] = dict(est=est, refit_sd=sd, interval=[est - Z * sd, est + Z * sd], share_positive=float((d[ok] > 0).mean()))
        json.dump(res, open(os.path.join(Q.OUT, 'r12_refit.json'), 'w'), indent=1)
        for k, v in res['contrasts'].items(): print(k, round(v['est'], 4), [round(x, 4) for x in v['interval']])
