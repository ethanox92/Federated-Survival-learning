import argparse, json, os, sys, time, glob
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harness as hz
import ph_arms as ph

ROOT = hz.ROOT
ADDENDUM = os.path.join(ROOT, 'freeze', 'evaluation_scania_addendum.json')
FROZEN = os.path.join(ROOT, 'eval', 'results_eval')
OUT = os.path.join(ROOT, 'posthoc', 'out')
SEEDS = list(range(1000, 1020))
REC_SEED = 11

CONTRASTS = []
for c in hz.CS:
    CONTRASTS += [
        (f'H1_S1-S1_one_c{c}', c, 'C', 'S1', 'S1_one', 'H1' if c in (150, 200) else 'described'),
        (f'H2_S3-S1_c{c}', c, 'C', 'S3', 'S1', 'H2' if c == 100 else 'described'),
        (f'KD_S3-K1_c{c}', c, 'C', 'S3', 'K1', 'R-KD' if c == 100 else 'described'),
        (f'KD_S3-K2_c{c}', c, 'C', 'S3', 'K2', 'R-KD' if c == 100 else 'described'),
        (f'KD_S3-K3_c{c}', c, 'C', 'S3', 'K3', 'R-KD' if c == 100 else 'described'),
        (f'K1-S1_c{c}', c, 'C', 'K1', 'S1', 'described'),
        (f'SIZE_P1_one-S1_one_c{c}', c, 'C', 'P1_one', 'S1_one', 'R-SIZE'),
        (f'SIZE_P1_spec3-S1_spec3_c{c}', c, 'C', 'P1_spec3', 'S1_spec3', 'R-SIZE'),
        (f'S1-S0_c{c}', c, 'C', 'S1', 'S0', 'described'),
        (f'S1-S0a_c{c}', c, 'C', 'S1', 'S0a', 'S-b'),
        (f'T-S1_beyond_c{c}', c, 'C_beyond', 'T', 'S1', 'S-c'),
        (f'T-S1_all_c{c}', c, 'C', 'T', 'S1', 'described'),
        (f'S1-S1_maker_c{c}', c, 'C', 'S1', 'S1_maker', 'S-e' if c == 200 else 'described'),
        (f'S1-S1_spec3_c{c}', c, 'C', 'S1', 'S1_spec3', 'S-f' if c in (150, 200) else 'described'),
    ]
LARGEST_FLEET = 'PF_S1-S1_spec3|Cat0_c150'
CONTRASTS.append((LARGEST_FLEET, 150, 'C', 'S1', 'S1_spec3|Cat0', 'per_fleet'))
UNO = {'C': 'U', 'C_beyond': 'U_beyond'}
GROUP_TAGS = ('S1_one', 'S1_spec3', 'P1_one', 'P1_spec3')


def log(msg, fh=None):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    if fh:
        fh.write(line + '\n'); fh.flush()


def _composite(per):
    arms = {key: M.mean(0) for key, M in per.items()}
    for metric in ('C', 'U'):
        for tag in GROUP_TAGS:
            keys = [k for k in arms if k[0] == metric and k[1].startswith(tag + '|')]
            if keys:
                arms[(metric, tag)] = np.mean([arms[k] for k in keys], 0)
    return arms


def run_seed(split_seed, B, boot_seed):
    t0 = time.time()
    hz.G['d'] = ph.set_folds(hz.G['d0'], split_seed)
    d = hz.G['d']
    fits = {c: [ph.fit_fold_ph(c, k, split_seed) for k in range(hz.N_FOLDS)] for c in hz.CS}
    t_fit = time.time() - t0
    arm_rows, con_rows, info = [], [], {}
    for c in hz.CS:
        folds = fits[c]
        n_per = [len(f['te']) for f in folds]
        W = hz.boot_counts(n_per, B, seed=boot_seed)
        W = [np.hstack([np.ones((n, 1), np.float32), w]) for n, w in zip(n_per, W)]
        per = {}
        for k, f in enumerate(folds):
            te = f['te']
            T = d['T'].values[te].astype(float); E = d['E'].values[te].astype(int)
            K = ph.FoldKernel(T, E, W[k], c)
            for arm, risk in f['risks'].items():
                s = K.series(risk)
                h, u = (np.full(B + 1, hz.FALLBACK_C),) * 2 if s is None else s
                per.setdefault(('C', arm), np.full((len(folds), B + 1), np.nan))[k] = h
                per.setdefault(('U', arm), np.full((len(folds), B + 1), np.nan))[k] = u
                if arm in ph.BEYOND_ARMS and risk is not None:
                    h, u = K.series(risk, beyond=True)
                    per.setdefault(('C_beyond', arm), np.full((len(folds), B + 1), np.nan))[k] = h
                    per.setdefault(('U_beyond', arm), np.full((len(folds), B + 1), np.nan))[k] = u
        arms = _composite(per)
        for (metric, arm), s in sorted(arms.items()):
            arm_rows.append(dict(seed=split_seed, c=c, metric=metric, arm=arm, est=s[0], lo=np.percentile(s[1:], 2.5),
                                 hi=np.percentile(s[1:], 97.5), boot_sd=float(np.std(s[1:], ddof=1))))
        for cid, cc, base, A, Bm, role in CONTRASTS:
            if cc != c:
                continue
            for mname, metric in (('Harrell', base), ('Uno', UNO[base])):
                sa, sb = arms.get((metric, A)), arms.get((metric, Bm))
                if sa is None or sb is None:
                    con_rows.append(dict(seed=split_seed, id=cid, c=c, metric=mname, A=A, B=Bm, role=role, est=np.nan))
                    continue
                dl = sa - sb
                con_rows.append(dict(seed=split_seed, id=cid, c=c, metric=mname, base_metric=metric, A=A, B=Bm, role=role,
                                     A_est=sa[0], B_est=sb[0], est=dl[0], lo=np.percentile(dl[1:], 2.5),
                                     hi=np.percentile(dl[1:], 97.5), boot_sd=float(np.std(dl[1:], ddof=1)),
                                     boot_var=float(np.var(dl[1:], ddof=1))))
        fb = {}
        for f in folds:
            for key, inf in f['info'].items():
                tag = key.split('|')[0]
                if isinstance(inf, dict) and 'fallback' in inf:
                    fb.setdefault(tag, [0, 0]); fb[tag][1] += 1; fb[tag][0] += int(inf['fallback'])
            for arm in ('S3', 'K2', 'K3'):
                fb.setdefault(f'{arm}_none', [0, 0]); fb[f'{arm}_none'][1] += 1
                fb[f'{arm}_none'][0] += int(f['risks'].get(arm) is None)
        info[str(c)] = dict(fallbacks=fb, optimiser_not_ok={a: int(sum(not f['info'].get(a, {}).get('ok', True)
                                                                         for f in folds)) for a in ('K1', 'K2', 'K3')},
                            S1_not_ok=int(sum(not f['info']['S1_ok'] for f in folds)))
    return dict(seed=split_seed, B=B, boot_seed=boot_seed, arms=arm_rows, contrasts=con_rows, info=info,
                timing=dict(fits_s=t_fit, total_s=time.time() - t0))


def _js(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def load_payload(fh):
    t0 = time.time()
    d, ro = hz.get_role_data('eval', ADDENDUM)
    R2, X1T = hz.build_features(d, ro)
    del ro
    log(f'loaded eval role: {len(d)} trucks, {int(d.E.sum())} repairs; features {time.time() - t0:.0f}s', fh)
    return dict(d=d, d0=d.copy(), R2=R2, X1T=X1T)


def run_tasks(tasks, payload, workers, fh):
    os.makedirs(os.path.join(OUT, 'seeds'), exist_ok=True)
    with ProcessPoolExecutor(workers, initializer=hz.init_worker, initargs=(payload,)) as ex:
        futs = {ex.submit(run_seed, s, B, bs): s for s, B, bs in tasks}
        for fu in futs:
            r = fu.result()
            json.dump(r, open(os.path.join(OUT, 'seeds', f'seed_{r["seed"]:04d}.json'), 'w'), default=_js)
            log(f'seed {r["seed"]} done: fits {r["timing"]["fits_s"]:.0f}s total {r["timing"]["total_s"]:.0f}s', fh)


def repro_check(fh):
    r = json.load(open(os.path.join(OUT, 'seeds', f'seed_{REC_SEED:04d}.json')))
    arms = pd.DataFrame(r['arms']); con = pd.DataFrame(r['contrasts'])
    fa = pd.read_csv(os.path.join(FROZEN, 'arm_c.csv')); fc = pd.read_csv(os.path.join(FROZEN, 'contrasts.csv'))
    rows = []
    fa = fa[fa.metric.isin(['C', 'C_beyond'])]
    for _, x in fa.iterrows():
        m = arms[(arms.c == x.c) & (arms.metric == x.metric) & (arms.arm == x.arm)]
        for col in ('est', 'lo', 'hi'):
            rows.append(dict(kind='arm', key=f'{x.arm}|{x.metric}|c{x.c}', field=col, frozen=x[col],
                             posthoc=float(m[col].iloc[0]) if len(m) else np.nan))
    fc = fc[fc.metric.isin(['C', 'C_beyond']) & (fc.A != 'S1_flower')]
    for _, x in fc.iterrows():
        m = con[(con.c == x.c) & (con.base_metric == x.metric) & (con.A == x.A) & (con.B == x.B)]
        for col in ('A_est', 'B_est', 'est', 'lo', 'hi', 'boot_sd'):
            if pd.isna(x.get(col)):
                continue
            rows.append(dict(kind='contrast', key=f'{x.id}', field=col, frozen=x[col],
                             posthoc=float(m[col].iloc[0]) if len(m) else np.nan))
    df = pd.DataFrame(rows); df['abs_diff'] = (df.frozen - df.posthoc).abs()
    df.to_csv(os.path.join(OUT, 'repro_check.csv'), index=False)
    ok = bool(df.abs_diff.notna().all() and (df.abs_diff < 1e-9).all())
    log(f'REPRO: {len(df)} values compared ({(df.kind == "arm").sum()} arm, {(df.kind == "contrast").sum()} contrast); '
        f'max |diff| = {df.abs_diff.max():.2e}; identical to 1e-9: {ok}', fh)
    return ok, float(df.abs_diff.max()), int(len(df))


def summarize(fh):
    files = sorted(glob.glob(os.path.join(OUT, 'seeds', 'seed_*.json')))
    R = [json.load(open(f)) for f in files]
    seeds_done = sorted(r['seed'] for r in R if r['seed'] in SEEDS)
    assert seeds_done == SEEDS, f'missing seeds: {sorted(set(SEEDS) - set(seeds_done))}'
    con = pd.concat([pd.DataFrame(r['contrasts']) for r in R], ignore_index=True)
    arms = pd.concat([pd.DataFrame(r['arms']) for r in R], ignore_index=True)
    con.to_csv(os.path.join(OUT, 'seed_contrasts.csv'), index=False)
    arms.to_csv(os.path.join(OUT, 'seed_arms.csv'), index=False)

    def agg(df, keys, var_col):
        out = []
        for key, g in df.groupby(keys, sort=False):
            s11 = g[g.seed == REC_SEED]; gs = g[g.seed.isin(SEEDS)]
            est = gs.est.values
            mean = float(np.mean(est)); bvar = float(np.var(est, ddof=1)); mbv = float(np.mean(gs[var_col].values))
            half = 1.96 * np.sqrt(mbv + bvar)
            row = dict(zip(keys, key))
            row.update(seed11_est=float(s11.est.iloc[0]) if len(s11) else np.nan,
                       seed11_lo=float(s11.lo.iloc[0]) if len(s11) else np.nan,
                       seed11_hi=float(s11.hi.iloc[0]) if len(s11) else np.nan,
                       n_seeds=len(gs), mean=mean, min=float(est.min()), max=float(est.max()),
                       share_gt0=float(np.mean(est > 0)), mean_boot_var=mbv, between_seed_var=bvar,
                       comb_lo=mean - half, comb_hi=mean + half)
            out.append(row)
        return pd.DataFrame(out)

    arms['boot_var'] = arms.boot_sd ** 2
    sc = agg(con.dropna(subset=['est']), ['id', 'c', 'metric', 'A', 'B', 'role'], 'boot_var'); sc.insert(0, 'kind', 'contrast')
    sa = agg(arms, ['arm', 'c', 'metric'], 'boot_var'); sa.insert(0, 'kind', 'arm'); sa['share_gt0'] = np.nan
    sa = sa.rename(columns={'arm': 'A'}); sa['id'] = sa.A + '_c' + sa.c.astype(str)
    summ = pd.concat([sc, sa], ignore_index=True)
    summ.to_csv(os.path.join(OUT, 'summary.csv'), index=False)

    log(f'Summary written with {len(sc)} contrast rows and {len(sa)} arm rows.', fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['repro', 'seeds', 'summarize', 'all'])
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--boot-other', type=int, default=2000)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--seeds', default=None, help='comma list subset of 1000-1019 (timing runs)')
    a = ap.parse_args()
    workers = max(1, min(a.workers, 2))
    os.makedirs(os.path.join(OUT, 'seeds'), exist_ok=True)
    fh = open(os.path.join(OUT, 'log.txt'), 'a')
    log(f'argv={sys.argv}', fh)
    tinfo_p = os.path.join(OUT, 'run_timing.json')
    tinfo = json.load(open(tinfo_p)) if os.path.exists(tinfo_p) else {}
    payload = None
    if a.stage in ('repro', 'all'):
        t0 = time.time(); payload = load_payload(fh)
        run_tasks([(REC_SEED, a.boot, hz.BOOT_SEED)], payload, 1, fh)
        ok, mx, n = repro_check(fh)
        tinfo['repro'] = dict(wall_s=time.time() - t0, ok=ok, max_abs_diff=mx, n_values=n)
        json.dump(tinfo, open(tinfo_p, 'w'), indent=1)
        if not ok:
            log('REPRODUCTION FAILED - stopping', fh); sys.exit(2)
    if a.stage in ('seeds', 'all'):
        t0 = time.time()
        payload = payload or load_payload(fh)
        want = SEEDS if a.seeds is None else [int(s) for s in a.seeds.split(',')]
        todo = []
        for seed in want:
            path = os.path.join(OUT, 'seeds', f'seed_{seed:04d}.json')
            if os.path.isfile(path):
                with open(path) as stream:
                    saved = json.load(stream)
                if (saved['B'] == a.boot_other and saved['boot_seed'] == hz.BOOT_SEED + seed
                        and any(row['id'] == LARGEST_FLEET for row in saved['contrasts'])):
                    continue
            todo.append(seed)
        run_tasks([(s, a.boot_other, hz.BOOT_SEED + s) for s in todo], payload, workers, fh)
        tinfo.setdefault('seeds', []).append(dict(seeds=todo, workers=workers, B=a.boot_other, wall_s=time.time() - t0))
        json.dump(tinfo, open(tinfo_p, 'w'), indent=1)
    if a.stage in ('summarize', 'all'):
        summarize(fh)


if __name__ == '__main__':
    main()
