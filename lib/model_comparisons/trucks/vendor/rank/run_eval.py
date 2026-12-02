import argparse, json, os, sys, time, platform
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harness as hz

CONTRASTS = [
    ('H1_c150', 150, 'C', 'S1', 'S1_one', 'H1'), ('H1_c200', 200, 'C', 'S1', 'S1_one', 'H1'),
    ('H2_c100', 100, 'C', 'S3', 'S1', 'H2'),
    ('Sb_c100', 100, 'C', 'S1', 'S0a', 'S-b'), ('Sb_c150', 150, 'C', 'S1', 'S0a', 'S-b'), ('Sb_c200', 200, 'C', 'S1', 'S0a', 'S-b'),
    ('Sc_c100', 100, 'C_beyond', 'T', 'S1', 'S-c'), ('Sc_c150', 150, 'C_beyond', 'T', 'S1', 'S-c'),
    ('Sc_c200', 200, 'C_beyond', 'T', 'S1', 'S-c'),
    ('Sd_wpair_c100', 100, 'wpair_conc', 'S3', 'S1', 'S-d'), ('Sd_regret_c100', 100, 'regret_mean', 'S3', 'S1', 'S-d'),
    ('Se_c200', 200, 'C', 'S1', 'S1_maker', 'S-e'),
    ('Sf_c150', 150, 'C', 'S1', 'S1_spec3', 'S-f'), ('Sf_c200', 200, 'C', 'S1', 'S1_spec3', 'S-f'),
    ('D_one_c100', 100, 'C', 'S1', 'S1_one', 'described'),
    ('D_kd_c150', 150, 'C', 'S3', 'S1', 'described'), ('D_kd_c200', 200, 'C', 'S3', 'S1', 'described'),
    ('D_teacher_all_c100', 100, 'C', 'T', 'S1', 'described'), ('D_teacher_all_c150', 150, 'C', 'T', 'S1', 'described'),
    ('D_teacher_all_c200', 200, 'C', 'T', 'S1', 'described'),
    ('D_maker_c150', 150, 'C', 'S1', 'S1_maker', 'described'), ('D_spec3_c100', 100, 'C', 'S1', 'S1_spec3', 'described'),
    ('D_S0_c100', 100, 'C', 'S1', 'S0', 'described'), ('D_S0_c150', 150, 'C', 'S1', 'S0', 'described'),
    ('D_S0_c200', 200, 'C', 'S1', 'S0', 'described'),
]


def log(msg, fh=None):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    if fh:
        fh.write(line + '\n'); fh.flush()


def boot_c(c, folds, B, levels):
    d = hz.G['d']
    n_per = [len(f['te']) for f in folds]
    W = hz.boot_counts(n_per, B)
    W = [np.hstack([np.ones((n, 1), np.float32), w]) for n, w in zip(n_per, W)]
    out = {}
    for k, f in enumerate(folds):
        te = f['te']; T = d['T'].values[te].astype(float); E = d['E'].values[te].astype(int)
        beyond = (T > c).astype(np.float32)
        for arm, risk in f['risks'].items():
            if risk is None:
                vals = np.full(B + 1, hz.FALLBACK_C)
            else:
                ev, comp, conc = hz.conc_parts(T, E, risk)
                vals = hz.weighted_c(ev, comp, conc, W[k])
            out.setdefault(('C', arm), np.full((len(folds), B + 1), np.nan))[k] = vals
            if arm in ('S1', 'T', 'S3') and risk is not None:
                ev, comp, conc = hz.conc_parts(T, E, risk)
                m = beyond[ev][:, None] * beyond[None, :]
                vals = hz.weighted_c(ev, comp * m, conc * m, W[k])
                out.setdefault(('C_beyond', arm), np.full((len(folds), B + 1), np.nan))[k] = vals
        if c == 100 and f['p300'].get('S3') is not None:
            dte = d.iloc[te]
            P = {a: f['p300'][a] for a in ('S1', 'S3')}
            for b in range(B + 1):
                res = hz.cat_measures(dte, levels, P, W[k][:, b].astype(float))
                for a, mm in res.items():
                    for key in ('wpair_conc', 'regret_mean', 'pair_conc', 'spearman_mean'):
                        out.setdefault((key, a), np.full((len(folds), B + 1), np.nan))[k, b] = mm[key]
    return c, out


def composite(per):
    arms = {}
    for (metric, arm), M in per.items():
        arms[(metric, arm)] = M.mean(0)
    for tag in ('S1_one', 'S1_spec3'):
        keys = [k for k in arms if k[0] == 'C' and k[1].startswith(tag + '|')]
        if keys:
            arms[('C', tag)] = np.mean([arms[k] for k in keys], 0)
    return arms


def verdict(lo, hi):
    return 'favours A' if lo > 0 else ('favours B' if hi < 0 else 'inconclusive')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--role', required=True, choices=['dev', 'eval'])
    ap.add_argument('--addendum', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--no-flower', action='store_true')
    a = ap.parse_args()
    workers = max(1, min(a.workers, 2))
    if a.role == 'eval':
        assert a.addendum, '--addendum is required for --role eval'
    os.makedirs(a.out, exist_ok=True)
    fh = open(os.path.join(a.out, 'log.txt'), 'w')
    t00 = time.time(); timing = {}
    log(f'role={a.role} boot={a.boot} workers={workers} out={a.out}', fh)

    t0 = time.time()
    d, ro = hz.get_role_data(a.role, a.addendum)
    n_lt70 = int((d['T'] < 70).sum())
    log(f'loaded {len(d)} trucks, {int(d.E.sum())} full-study repairs, readouts {len(ro)} rows; trucks with T<70: {n_lt70}', fh)
    R2, X1T = hz.build_features(d, ro)
    levels = hz.x3common.ranked_levels(d, 300)
    del ro
    timing['load_features_s'] = time.time() - t0
    log(f'features built ({timing["load_features_s"]:.0f}s); ranked categories: {sum(len(v) for v in levels.values())} '
        f'in {len(levels)} fields {sorted(levels)}', fh)

    payload = dict(d=d, R2=R2, X1T=X1T)
    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=hz.init_worker, initargs=(payload,)) as ex:
        futs = [ex.submit(hz.fit_fold, c, k) for c in hz.CS for k in range(hz.N_FOLDS)]
        fits = []
        for fu in futs:
            r = fu.result(); fits.append(r)
            log(f"fit c={r['c']} fold={r['k']} {r['timing']['total']:.0f}s "
                + ' '.join(f'{k}={v:.0f}' for k, v in r['timing'].items() if k != 'total'), fh)
    timing['fits_s'] = time.time() - t0
    byc = {c: sorted([f for f in fits if f['c'] == c], key=lambda f: f['k']) for c in hz.CS}

    rows = []
    for f in fits:
        for arm, rk in f['risks'].items():
            if rk is not None:
                rows.append(pd.DataFrame(dict(c=f['c'], fold=f['k'], arm=arm, vehicle_id=d.vehicle_id.values[f['te']],
                                              risk=rk)))
        for arm, p in f['p300'].items():
            rows.append(pd.DataFrame(dict(c=f['c'], fold=f['k'], arm=arm + '_p300', vehicle_id=d.vehicle_id.values[f['te']],
                                          risk=p)))
    oof = pd.concat(rows, ignore_index=True)
    oof.to_parquet(os.path.join(a.out, 'oof.parquet'), index=False)

    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=hz.init_worker, initargs=(dict(d=d),)) as ex:
        futs = [ex.submit(boot_c, c, [dict(te=f['te'], risks=f['risks'], p300=f['p300']) for f in byc[c]], a.boot, levels)
                for c in hz.CS]
        per_c = {}
        for fu in futs:
            c, out = fu.result(); per_c[c] = out
            log(f'bootstrap c={c} done ({time.time() - t0:.0f}s)', fh)
    timing['bootstrap_s'] = time.time() - t0

    f0 = byc[150][0]; te = f0['te']
    chk = hz.x2lib.harrell_c(d['T'].values[te], d['E'].values[te], f0['risks']['S1'])
    assert abs(chk - per_c[150][('C', 'S1')][0, 0]) < 1e-9, (chk, per_c[150][('C', 'S1')][0, 0])

    arm_rows, arms_by_c = [], {}
    for c in hz.CS:
        arms = composite(per_c[c]); arms_by_c[c] = arms
        for (metric, arm), s in sorted(arms.items()):
            bs = s[1:]
            arm_rows.append(dict(c=c, metric=metric, arm=arm, est=s[0], lo=np.percentile(bs, 2.5),
                                 hi=np.percentile(bs, 97.5), per_fold=json.dumps(np.round(per_c[c][(metric, arm)][:, 0], 5).tolist())
                                 if (metric, arm) in per_c[c] else ''))
    arm_df = pd.DataFrame(arm_rows); arm_df.to_csv(os.path.join(a.out, 'arm_c.csv'), index=False)

    pooled = {}
    for c in hz.CS:
        for arm in ['S1', 'S0', 'S0a', 'S3', 'T', 'S1_maker']:
            o = oof[(oof.c == c) & (oof.arm == arm)]
            if len(o) == len(d):
                dd = d.set_index('vehicle_id').loc[o.vehicle_id]
                pooled[f'{arm}_c{c}'] = float(hz.x2lib.harrell_c(dd['T'].values, dd['E'].values, o.risk.values))

    probes = {}
    for c in hz.CS:
        for arm in ('T', 'S1', 'S3'):
            o = oof[(oof.c == c) & (oof.arm == arm)]
            dd = d.set_index('vehicle_id').loc[o.vehicle_id]
            m = (dd['E'].values == 0) & (dd['T'].values < c)
            probes[f'{arm}_c{c}'] = dict(n=int(m.sum()), rho=float(hz.spearmanr(o.risk.values[m], dd['T'].values[m])[0])
                                         if m.sum() > 10 else None)

    con_rows = []
    for cid, c, metric, A, Bm, fam in CONTRASTS:
        sa, sb = arms_by_c[c].get((metric, A)), arms_by_c[c].get((metric, Bm))
        if sa is None or sb is None:
            con_rows.append(dict(id=cid, family=fam, c=c, metric=metric, A=A, B=Bm, est=np.nan, lo=np.nan, hi=np.nan,
                                 verdict='not computable')); continue
        dlt = sa - sb; lo, hi = np.percentile(dlt[1:], [2.5, 97.5])
        con_rows.append(dict(id=cid, family=fam, c=c, metric=metric, A=A, B=Bm, A_est=sa[0], B_est=sb[0], est=dlt[0],
                             lo=lo, hi=hi, boot_sd=float(np.std(dlt[1:], ddof=1)), verdict=verdict(lo, hi)))
    con = pd.DataFrame(con_rows)

    flower = None
    t0 = time.time()
    if not a.no_flower:
        try:
            import flower_check
            flower = flower_check.run(d, c=150, fold=0)
        except ImportError as ex:
            flower = dict(status=f'skipped: {ex}')
    timing['flower_s'] = time.time() - t0
    if flower and 'dC' in flower:
        con = pd.concat([con, pd.DataFrame([dict(id='Sa_c150', family='S-a', c=150, metric='C', A='S1_flower', B='S1_pooled',
                                                  est=flower['dC'], lo=np.nan, hi=np.nan,
                                                  verdict='pass' if abs(flower['dC']) < 1e-3 else 'fail')])])
    con.to_csv(os.path.join(a.out, 'contrasts.csv'), index=False)

    C = con.set_index('id')
    h1_pass = bool(C.loc['H1_c150', 'lo'] > 0 and C.loc['H1_c200', 'lo'] > 0)
    h2_lo = float(C.loc['H2_c100', 'lo'])
    verdicts = dict(
        H1=dict(rule='lower 95% bound of C(S1)-C(S1_one) > 0 at BOTH c=150 and c=200', pass_=h1_pass,
                c150=C.loc['H1_c150', ['est', 'lo', 'hi']].astype(float).to_dict(),
                c200=C.loc['H1_c200', ['est', 'lo', 'hi']].astype(float).to_dict()),
        H2=dict(rule='lower 95% bound of C(S3)-C(S1) at c=100 > 0; tested only if H1 passes (fixed sequence)',
                tested=h1_pass, pass_=(h2_lo > 0) if h1_pass else None,
                status=('tested' if h1_pass else 'NOT TESTED (H1 failed; fixed sequence stops). Shown descriptively only'),
                descriptive_pass=h2_lo > 0, c100=C.loc['H2_c100', ['est', 'lo', 'hi']].astype(float).to_dict()),
        secondary={r['id']: dict(est=r['est'], lo=r['lo'], hi=r['hi'], verdict=r['verdict'])
                   for _, r in con.iterrows() if r['family'].startswith('S-')},
    )

    counts = {c: [dict(fold=f['k'], **f['counts']) for f in byc[c]] for c in hz.CS}
    holders = {}
    for c in hz.CS:
        for f in byc[c]:
            for key, inf in f['info'].items():
                if isinstance(inf, dict) and 'fallback' in inf:
                    holders.setdefault(c, []).append(dict(fold=f['k'], holder=key, **{k: v for k, v in inf.items()}))
    failed = {c: dict(S1_one=sum(h['fallback'] for h in holders[c] if h['holder'].startswith('S1_one|')),
                      S1_spec3=sum(h['fallback'] for h in holders[c] if h['holder'].startswith('S1_spec3|')),
                      S1_maker=sum(h['fallback'] for h in holders[c] if h['holder'] == 'S1_maker'),
                      of=dict(S1_one=25, S1_spec3=20, S1_maker=5)) for c in hz.CS}
    optim_flags = {c: dict(S1_ok=[f['info']['S1_ok'] for f in byc[c]], S3=[f['info']['S3'] for f in byc[c]]) for c in hz.CS}

    timing['total_s'] = time.time() - t00
    res = dict(role=a.role, n_trucks=int(len(d)), n_repairs=int(d.E.sum()), trucks_T_lt_70=n_lt70, boot_B=a.boot,
               boot_seed=hz.BOOT_SEED, verdicts=verdicts, contrasts=con.to_dict('records'),
               arms=arm_df.drop(columns='per_fold').to_dict('records'), pooled_oof_C=pooled, leak_probe=probes,
               counts=counts, holders=holders, failed_fits=failed, optimiser=optim_flags, flower=flower,
               ranked_categories={k: list(map(str, v)) for k, v in levels.items()}, timing=timing)
    json.dump(res, open(os.path.join(a.out, 'results.json'), 'w'), indent=1, default=_js)

    files = [os.path.join(hz.ROOT, p) for p in ('splits/split.csv', 'data/tte.parquet',
                                                 'data/specs.parquet', 'data/readouts.parquet')]
    code = sorted([os.path.join(HERE, p) for p in os.listdir(HERE) if p.endswith('.py')] +
                  [os.path.join(HERE, 'vendor', p) for p in os.listdir(os.path.join(HERE, 'vendor')) if p.endswith('.py')])
    from shared import data as loader
    code.append(loader.__file__)
    import scipy, sklearn, lifelines
    vers = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__, lifelines=lifelines.__version__)
    try:
        import flwr; vers['flwr'] = flwr.__version__
    except ImportError:
        pass
    man = dict(argv=sys.argv, role=a.role, addendum=a.addendum, addendum_sha256=hz.sha(a.addendum) if a.addendum else None,
               inputs={os.path.relpath(p, hz.ROOT): hz.sha(p) for p in files},
               code={os.path.relpath(p, hz.project): hz.sha(p) for p in code}, versions=vers, timing=timing,
               started=time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t00)), host=platform.node(),
               env={k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                                                   'VECLIB_MAXIMUM_THREADS')})
    json.dump(man, open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1)
    show = con[['id', 'c', 'metric', 'A', 'B', 'est', 'lo', 'hi', 'verdict']].copy()
    log('\n' + show.to_string(index=False, float_format=lambda x: f'{x:+.4f}'), fh)
    log(f"H1 pass={h1_pass}; H2 {verdicts['H2']['status']} (lo={h2_lo:+.4f}); total {timing['total_s']:.0f}s", fh)


def _js(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


if __name__ == '__main__':
    main()
