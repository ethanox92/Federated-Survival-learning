import os, sys, time, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib as L
Hn = L.Hn
RB = L.P['bootstrap']; Z = RB['z']; NDRAW = 200
OD = os.path.join(L.OUT, 'g2_refit_draws'); os.makedirs(OD, exist_ok=True)
COLS = ['fed70', 'single70', 'feds3', 'singles3', 'singles3_largest', 'single70_largest']
REC_COLS = {'fed70': 0, 'single70': 2, 'feds3': 4, 'singles3': 5}


def crossfit_idx(D, idx, fold_seed, fleet_r):
    n = D['n']; m = len(idx)
    Di = dict(n=m, T=D['T'][idx], E=D['E'][idx], A70=D['A70'][idx], fr=fleet_r[idx], fs=D['fs'][idx], s3_cats=D['s3_cats'])
    fo = Hn.folds(n, fold_seed)[idx]; inn = Hn.inner_folds(n, fold_seed, L.P['seeds']['inner_base'])[idx]
    T, E, A70, fr, fs = Di['T'], Di['E'], Di['A70'], Di['fr'], Di['fs']; K = int(fleet_r.max()) + 1; Ks = len(D['s3_cats'])
    R = {}

    def put(name, te, r, col=None, shape=()):
        for rule in ('rec', 'g2'):
            k = (name, rule)
            if k not in R: R[k] = (np.full((m,) + shape, np.nan), np.full((m,) + shape, np.nan))
            mu, sg, _ = r[rule]
            if col is None: R[k][0][te] = mu; R[k][1][te] = sg
            else: R[k][0][te, col] = mu; R[k][1][te, col] = sg

    for f in range(5):
        tr, te = fo != f, fo == f
        put('fed70', te, L.tuned_fit2(A70[tr], T[tr], E[tr], inn[tr], A70[te], fleet=fr[tr]))
        for j in range(K):
            mj = tr & (fr == j)
            put('single70', te, L.tuned_fit2(A70[mj], T[mj], E[mj], inn[mj], A70[te]), col=j, shape=(K,))
        put('feds3', te, L.tuned_fit2(A70[tr], T[tr], E[tr], inn[tr], A70[te], fleet=fs[tr]))
        for j in range(Ks):
            mj = tr & (fs == j)
            if mj.sum() < 20: continue
            put('singles3', te, L.tuned_fit2(A70[mj], T[mj], E[mj], inn[mj], A70[te]), col=j, shape=(Ks,))
    return R, Di


def draw(D, i):
    t0 = time.time(); n = D['n']
    idx = np.sort(np.random.default_rng([RB['refit_seed'], i]).integers(0, n, n))
    fleet_r = Hn.random_fleets(n, L.K10, RB['refit_fleet_seed_start'] + i)
    R, Di = crossfit_idx(D, idx, RB['refit_fold_seed_start'] + i, fleet_r)
    S = Hn.Surv(Di['T'], Di['E']); w = np.ones(n)
    cap = lambda v: L.cap_list(S, v, w)
    big3 = int(np.argmax(np.bincount(D['fs']))); bigr = int(np.argmax(np.bincount(fleet_r)))
    out = {}
    for rule, scr in (('rec', 'loc'), ('g2', 'cond')):
        def key(mu, sg): return mu if scr == 'loc' else -L.cond_p(mu, sg)
        v = {}
        for a in ('fed70', 'feds3'): v[a] = cap(key(*R[(a, rule)]))
        for a in ('single70', 'singles3'):
            mu, sg = R[(a, rule)]; ok = [j for j in range(mu.shape[1]) if not np.isnan(mu[:, j]).any()]
            caps = {j: cap(key(mu[:, j], sg[:, j])) for j in ok}
            v[a] = float(np.mean(list(caps.values())))
            v[a + '_largest'] = caps.get(big3 if a == 'singles3' else bigr, np.nan)
        out[rule] = [v[c] for c in COLS]
    return out, time.time() - t0


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode in ('worker', 'time'):
        D = L.load('eval'); RF = np.load(os.path.join(L.T6, 'eval', 'final', 'refit_draws.npy'))
        draws = [0] if mode == 'time' else [i for i in range(int(sys.argv[4]) if len(sys.argv) > 4 else NDRAW) if i % int(sys.argv[3]) == int(sys.argv[2])]
        for i in draws:
            fp = os.path.join(OD, f'draw{i:03d}.json')
            if os.path.exists(fp) and mode == 'worker': continue
            out, sec = draw(D, i)
            gd = max(abs(out['rec'][COLS.index(c)] - RF[i, j]) for c, j in REC_COLS.items())
            print(f'draw {i} {sec:.0f}s gate |diff| {gd:.2e} g2 S1 {out["g2"][0] - out["g2"][1]:+.4f} rec S1 {out["rec"][0] - out["rec"][1]:+.4f}', flush=True)
            if gd > 1e-9: raise SystemExit(f'GATE FAILED at draw {i}: record-rule capture differs from stored draw by {gd}')
            if mode == 'worker':
                json.dump(dict(i=i, cols=COLS, rec=out['rec'], g2=out['g2'], sec=sec, gate_max_abs_diff=gd), open(fp + '.tmp', 'w')); os.replace(fp + '.tmp', fp)
    elif mode == 'assemble':
        from scipy.stats import norm
        N = int(sys.argv[2]) if len(sys.argv) > 2 else NDRAW
        rows = [json.load(open(os.path.join(OD, f'draw{i:03d}.json'))) for i in range(N)]
        REC = json.load(open(os.path.join(L.T6, 'eval', 'final', 'results.json'))); RF = np.load(os.path.join(L.T6, 'eval', 'final', 'refit_draws.npy'))
        G2 = json.load(open(os.path.join(L.OUT, 'g2_trucks.json')))
        g = {c: np.array([r['g2'][k] for r in rows]) for k, c in enumerate(COLS)}
        rr = {c: np.array([r['rec'][k] for r in rows]) for k, c in enumerate(COLS)}
        gate = {}
        for nm, a, c, key in (('S1', 0, 2, 'S1_fed_minus_single'), ('S2', 4, 5, 'S2_fed_minus_single_spec3')):
            est = REC['contrasts'][key]['est']; d = RF[:, a] - RF[:, c]
            rec_ioc = REC['contrasts'][key]['interval_of_record']; mine = [est - Z * d.std(ddof=1), est + Z * d.std(ddof=1)]
            ca, cc = {0: 'fed70', 2: 'single70', 4: 'feds3', 5: 'singles3'}[a], {0: 'fed70', 2: 'single70', 4: 'feds3', 5: 'singles3'}[c]
            d2 = rr[ca] - rr[cc]
            gate[nm] = dict(est=est, interval_record=rec_ioc, interval_from_stored_draws=mine, interval_from_this_run=[est - Z * d2.std(ddof=1), est + Z * d2.std(ddof=1)],
                            max_abs_diff=float(max(np.abs(np.subtract(mine, rec_ioc)).max(), np.abs(np.subtract([est - Z * d2.std(ddof=1), est + Z * d2.std(ddof=1)], rec_ioc)).max())))
        gate['max_abs_diff_draws'] = float(max(r['gate_max_abs_diff'] for r in rows))
        print('GATE', json.dumps(gate), flush=True)
        assert gate['max_abs_diff_draws'] < 1e-9 and gate['S1']['max_abs_diff'] < 1e-9 and gate['S2']['max_abs_diff'] < 1e-9
        zf = norm.ppf(1 - 0.01 / 2)
        bonf = lambda e, lo, hi: e - zf * (hi - lo) / (2 * 1.96)
        bon_gate = dict(record_inputs=[0.076, 0.036, 0.115], value=bonf(0.076, 0.036, 0.115), record_reported=0.024)
        assert round(bon_gate['value'], 3) == 0.024
        res = dict(post_hoc=True, method='record refit bootstrap (harness.refit_draw scheme): seed 77, fold seed 100+i, fleets 5000+i, every model and penalty refitted; '
                   'interval = point estimate (10 fold seeds) +/- 1.959964 x SD (ddof 1) of the refit draws', n_draws=N, gate=gate, bonferroni_gate=bon_gate,
                   cpu_s=float(sum(r['sec'] for r in rows)), contrasts={})
        C = [('fed_minus_avg_random_fleet', 'fed70', 'single70', 'fed_minus_avg_random_fleet', True),
             ('fed_minus_avg_config_fleet', 'feds3', 'singles3', 'fed_minus_avg_config_fleet', True),
             ('fed_minus_largest_config_fleet', 'feds3', 'singles3_largest', 'fed_minus_largest_config_fleet', False),
             ('fed_minus_largest_random_fleet', 'fed70', 'single70_largest', 'fed_minus_largest_random_fleet', False)]
        for nm, a, c, k2, inrec in C:
            for sc, dd, pt in (('g2', g, G2['g2']), ('location_record_rule', rr, G2['loc'])):
                d = dd[a] - dd[c]; ok = ~np.isnan(d); est = pt['contrasts'][k2]['est']; sd = float(d[ok].std(ddof=1))
                res['contrasts'].setdefault(nm, {})[sc] = dict(est=est, refit_sd=sd, interval=[est - Z * sd, est + Z * sd], refit_mean=float(d[ok].mean()),
                                                              refit_pct_ci=L.pct(d[ok]), share_positive=float((d[ok] > 0).mean()), n_draws=int(ok.sum()),
                                                              in_record_refit=inrec)
        e = res['contrasts']['fed_minus_avg_random_fleet']['g2']
        res['bonferroni_99_lower_g2_random_fleet'] = dict(unrounded=bonf(e['est'], *e['interval']),
                                                          rounded_inputs=bonf(round(e['est'], 3), round(e['interval'][0], 3), round(e['interval'][1], 3)),
                                                          rule='est - Phi^-1(0.995) x (hi - lo)/(2 x 1.96), Bonferroni over 5, two-sided 0.01 each (v94 family.py)')
        res['arms_refit_mean'] = {sc: {c: float(np.nanmean(dd[c])) for c in COLS} for sc, dd in (('g2', g), ('location_record_rule', rr))}
        json.dump(res, open(os.path.join(L.OUT, 'g2_refit.json'), 'w'), indent=1)
        print(json.dumps({k: {s: (round(v['est'], 4), [round(x, 4) for x in v['interval']], round(v['refit_sd'], 4)) for s, v in d.items()} for k, d in res['contrasts'].items()}), flush=True)
        print('bonferroni', res['bonferroni_99_lower_g2_random_fleet'], 'cpu', res['cpu_s'], flush=True)
