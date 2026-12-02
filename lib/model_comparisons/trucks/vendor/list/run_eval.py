import argparse, os, sys, json, time, subprocess, datetime
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)


def development_inputs(Hn, D, S, out, log):
    indices = np.arange(D['n'])
    fleets = Hn.random_fleets(D['n'], S['fleets']['K'], S['seeds']['fleet'])
    scores = {'fed70': {}, 'single70': {}, 'fed0': {}}
    arrays = dict(vehicle_id=D['vids'], T=D['T'], E=D['E'])
    for s in range(S['seeds']['n_fold_seeds']):
        fitted, _, _ = Hn.crossfit(D, S, indices, S['seeds']['fold_seed_start'] + s, fleets, {'development'})
        for arm in scores:
            scores[arm][s] = fitted[arm]
            arrays[f'mu__{arm}__seed{s}'] = fitted[arm].astype(np.float32)
        log(f'[development] fold seed {s} done')
    captures = Hn.Captures(D, S, dict(SC=scores, fleet_r=fleets), 0)
    arms = {name: {'est': float(captures.arm(name)[0].mean())} for name in ('fed70', 'single70/*', 'fed0')}
    # Full inputs minus configuration only, paired by fold seed.
    difference = captures.arm('fed70')[0] - captures.arm('fed0')[0]
    contrasts = {'fed70_minus_fed0': {'est': float(difference.mean())}}
    np.savez_compressed(os.path.join(out, 'scores.npz'), **arrays)
    with open(os.path.join(out, 'results.json'), 'w') as f:
        json.dump(dict(arms=arms, contrasts=contrasts), f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--role', required=True, choices=['dev', 'eval']); ap.add_argument('--protocol', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--boot', type=int, required=True)
    ap.add_argument('--refit', type=int, default=None); ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--worker', type=int, default=None, help='internal: refit worker index')
    ap.add_argument('--development-inputs', action='store_true', help='fit the development scores used for threshold selection')
    a = ap.parse_args()
    if a.development_inputs and a.role != 'dev':
        ap.error('--development-inputs requires --role dev')
    import harness as Hn
    P = json.load(open(a.protocol)); S = P['settings']; S['hypotheses'] = P['hypotheses']; os.makedirs(a.out, exist_ok=True)
    n_refit = S['bootstrap']['refit_draws'] if a.refit is None else a.refit
    logf = open(os.path.join(a.out, 'run.log' if a.worker is None else f'refit_worker_{a.worker}.log'), 'a')
    def log(msg):
        print(msg, flush=True); logf.write(msg + '\n'); logf.flush()
    t0 = time.time()
    D = Hn.load_role(a.role, a.protocol, [S['features']['age'], S['features']['age_early']])
    t_load = time.time() - t0
    if a.role == 'eval' and S['fleets']['source'] == 'split_column': raise SystemExit('split_column fleets are for development reproduction only')

    if a.development_inputs:
        development_inputs(Hn, D, S, a.out, log)
        return

    if a.worker is not None:
        draws = [i for i in range(n_refit) if i % a.jobs == a.worker]
        V, sec = Hn.refit_block(D, S, draws, log)
        np.savez(os.path.join(a.out, f'refit_worker_{a.worker}.npz'), V=V, draws=np.array(draws), sec=sec)
        return

    log(f'[run] role {a.role}: {D["n"]} trucks, {int(D["E"].sum())} repairs, features age {S["features"]["age"]}: {D["X"][S["features"]["age"]].shape[1]} columns '
        f'({D["n_readout_features"]} readout), load {t_load:.0f}s')
    assert D['n_readout_features'] == S['features']['n_readout_features']
    t1 = time.time(); R = Hn.point_run(D, S, log); t_point = time.time() - t1
    t1 = time.time(); C = Hn.Captures(D, S, R, a.boot, log); t_cheap = time.time() - t1
    RF = None; t_refit = 0.0; t_refit_wall = 0.0
    if n_refit > 0:
        t1 = time.time(); procs = []
        for w in range(a.jobs):
            cmd = [sys.executable, os.path.abspath(__file__), '--role', a.role, '--protocol', a.protocol, '--out', a.out, '--boot', '0', '--refit', str(n_refit), '--jobs', str(a.jobs), '--worker', str(w)]
            procs.append(subprocess.Popen(cmd))
        rc = [p.wait() for p in procs]; assert all(r == 0 for r in rc), f'refit worker failed: {rc}'
        parts = [np.load(os.path.join(a.out, f'refit_worker_{w}.npz')) for w in range(a.jobs)]
        RF = np.full((n_refit, len(Hn.REFIT_COLS)), np.nan)
        for z in parts:
            if len(z['draws']): RF[z['draws']] = z['V']
        t_refit = float(sum(float(z['sec']) for z in parts)); t_refit_wall = time.time() - t1
        assert not np.isnan(RF).any()
        np.save(os.path.join(a.out, 'refit_draws.npy'), RF)
    meta = dict(role=a.role, n_trucks=int(D['n']), n_repairs=int(D['E'].sum()), K=S['fleets']['K'], n_fold_seeds=S['seeds']['n_fold_seeds'],
                H=S['measure']['H'], budget=S['measure']['budget'], B_cheap=a.boot, B_refit=int(n_refit), jobs=a.jobs,
                protocol_file=os.path.abspath(a.protocol), protocol_sha256=Hn.sha256_file(a.protocol),
                harness_sha256=Hn.sha256_file(os.path.join(HERE, 'harness.py')), run_eval_sha256=Hn.sha256_file(os.path.abspath(__file__)),
                trucks_leaving_before_feature_age=int((D['T'] < S['features']['age']).sum()), min_T=float(D['T'].min()),
                refit_cols=Hn.REFIT_COLS, command=' '.join(sys.argv), finished=datetime.datetime.now().isoformat(timespec='seconds'),
                timing_seconds=dict(load=round(t_load, 1), point=round(t_point, 1), point_per_seed=[round(x, 1) for x in R['sec_per_seed']],
                                    cheap_bootstrap=round(t_cheap, 1), refit_cpu=round(t_refit, 1), refit_wall=round(t_refit_wall, 1), refit_per_draw=round(t_refit / max(n_refit, 1), 2), wall=round(time.time() - t0, 1)))
    res = Hn.assemble(D, S, R, C, RF, meta)
    json.dump(res, open(os.path.join(a.out, 'results.json'), 'w'), indent=1)
    open(os.path.join(a.out, 'results.txt'), 'w').write(Hn.results_text(res))
    np.savez_compressed(os.path.join(a.out, 'scores.npz'), vehicle_id=D['vids'], T=D['T'], E=D['E'], fleet_random=R['fleet_r'], fleet_spec3=D['fleet_s3'],
                        **{f'mu__{k}__seed{s}': v.astype(np.float32) for k, per in R['SC'].items() for s, v in per.items()},
                        **{f'sg__{k}__seed{s}': v.astype(np.float32) for k, per in R['SG'].items() for s, v in per.items()})
    from scipy.special import ndtr
    tab = pd.DataFrame(dict(vehicle_id=D['vids'], T=D['T'], E=D['E'].astype(int), fleet_random=R['fleet_r'], fleet_spec3=D['spec3_label']))
    e = f"fed{S['features']['age_early']}"; H = float(S['measure']['H']); n = D['n']
    for k in ['fed70', 'pool70', 'fed0', e, 'feds3']:
        tab[f'mu_{k}_seed0'] = R['SC'][k][0]; tab[f'mu_{k}_mean'] = np.mean([v for v in R['SC'][k].values()], 0)
    tab['p_repair_by_H_fed70_seed0'] = ndtr((np.log(H) - R['SC']['fed70'][0]) / R['SG']['fed70'][0])
    tab['on_list_fed70_seed0'] = Hn.sel_top(np.argsort(R['SC']['fed70'][0], kind='stable'), np.ones(n), S['measure']['budget']).astype(int)
    tab['mu_single_mean_partners_seed0'] = R['SC']['single70'][0].mean(1)
    tab['share_of_partner_lists_seed0'] = np.mean([Hn.sel_top(np.argsort(R['SC']['single70'][0][:, j], kind='stable'), np.ones(n), S['measure']['budget']) for j in range(S['fleets']['K'])], 0)
    tab.to_csv(os.path.join(a.out, 'scores_per_truck.csv'), index=False)
    log(open(os.path.join(a.out, 'results.txt')).read())


if __name__ == '__main__':
    main()
