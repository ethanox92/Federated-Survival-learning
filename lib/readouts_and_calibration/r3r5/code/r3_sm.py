import sys, time
from common import *

OD = os.path.join(OUT, 'pilot' if os.environ.get('R3_PILOT') else '', 'r3_sm'); os.makedirs(os.path.join(OD, 'refit'), exist_ok=True)
PARTS = [('70', 0), ('s3', 1)]


def sm_fits(D, idx, fold_seed, fleet_r, variants=('sm', 'sme')):
    n = D['n']; m = len(idx); T, E = D['T'][idx], D['E'][idx]; A70 = D['A70'][idx]
    fo = Hn.folds(n, fold_seed)[idx]; inn = Hn.inner_folds(n, fold_seed, L.P['seeds']['inner_base'])[idx]
    fls = [fleet_r[idx], D['fs'][idx]]
    R = {}; sizes = {}
    for f in range(5):
        tr, te = fo != f, fo == f; trpos = np.where(tr)[0]
        for (suffix, pid), fl in zip(PARTS, fls):
            K = int(fl.max()) + 1
            for j in range(K):
                mj = tr & (fl == j); nj = int(mj.sum())
                if suffix == 's3' and nj < 20: continue
                for v in variants:
                    if v == 'sm':
                        pick = np.sort(np.random.default_rng([BASE_SM, fold_seed, f, pid, j]).choice(trpos, nj, replace=False))
                    else:
                        pk = []
                        for st in (0, 1):
                            pool = trpos[E[trpos] == st]; k = int((mj & (E == st)).sum())
                            pk.append(np.random.default_rng([BASE_SM, fold_seed, f, pid + 2, j, st]).choice(pool, k, replace=False))
                        pick = np.sort(np.concatenate(pk))
                    r = L.tuned_fit2(A70[pick], T[pick], E[pick], inn[pick], A70[te])
                    name = v + suffix
                    for rule in ('rec', 'g2'):
                        if (name, rule) not in R: R[(name, rule)] = (np.full((m, K), np.nan), np.full((m, K), np.nan))
                        R[(name, rule)][0][te, j] = r[rule][0]; R[(name, rule)][1][te, j] = r[rule][1]
                    sizes.setdefault(name, []).append((f, j, len(pick), float(E[pick].sum())))
    return R, sizes


def arm_cap(S, R, name, rule):
    mu, sg = R[(name, rule)]
    cols = [j for j in range(mu.shape[1]) if not np.isnan(mu[:, j]).any()]
    key = (lambda j: key_cond(mu[:, j], sg[:, j])) if rule == 'g2' else (lambda j: mu[:, j])
    return float(np.mean([cap_of(S, key(j)) for j in cols]))


def point(D, s):
    t0 = time.time(); R, sizes = sm_fits(D, np.arange(D['n']), L.P['seeds']['fold_seed_start'] + s, D['fr'])
    arr = {}
    for (a, rule), (mu, sg) in R.items():
        if rule == 'g2' or a in ('sm70', 'sms3'): arr[f'mu__{a}__{rule}'] = mu
        if rule == 'g2': arr[f'sg__{a}__{rule}'] = sg
    np.savez(os.path.join(OD, f'point_seed{s}.npz'), sec=time.time() - t0, **arr, **{f'_n_{k}': np.array(v) for k, v in sizes.items()})
    return R, time.time() - t0


def refit_draw(D, i):
    t0 = time.time(); n = D['n']
    idx = np.sort(np.random.default_rng([RB['refit_seed'], i]).integers(0, n, n))
    fleet_r = Hn.random_fleets(n, K10, RB['refit_fleet_seed_start'] + i)
    R, _ = sm_fits(D, idx, RB['refit_fold_seed_start'] + i, fleet_r, variants=('sm',))
    S = Hn.Surv(D['T'][idx], D['E'][idx])
    row = {rule: {a: arm_cap(S, R, a, rule) for a in ('sm70', 'sms3')} for rule in ('rec', 'g2')}
    return row, time.time() - t0


def assemble(D, N, NSEED=NS):
    from common import Role
    n = D['n']; Ev = Role(D['T'], D['E']); S = Ev.S; t0 = time.time()
    NS = NSEED
    SC = [np.load(os.path.join(OD, f'point_seed{s}.npz')) for s in range(NS)]
    ST = [load_stored_fits(s)[0] for s in range(NS)]
    names = ['fed70', 'feds3', 'single70', 'singles3', 'sm70', 'sms3', 'sme70', 'smes3']
    orders = []
    for s in range(NS):
        o = [('fed70', 0, order(key_cond(ST[s]['mu__fed70__g2'], ST[s]['sg__fed70__g2']))),
             ('feds3', 0, order(key_cond(ST[s]['mu__feds3__g2'], ST[s]['sg__feds3__g2'])))]
        for a, K, src in (('single70', 10, ST[s]), ('singles3', 4, ST[s]), ('sm70', 10, SC[s]), ('sms3', 4, SC[s]), ('sme70', 10, SC[s]), ('smes3', 4, SC[s])):
            mu, sg = src[f'mu__{a}__g2'], src[f'sg__{a}__g2']
            for j in range(K):
                if not np.isnan(mu[:, j]).any(): o.append((a, j, order(key_cond(mu[:, j], sg[:, j]))))
        orders.append(o)
    Os = [np.stack([x[2] for x in o], 1) for o in orders]
    def stat(w):
        out = np.empty((NS, len(names)))
        for s in range(NS):
            c = Ev.caps(Os[s], w); lab = [x[0] for x in orders[s]]
            for k, a in enumerate(names): out[s, k] = np.mean([c[i] for i, l in enumerate(lab) if l == a])
        return out
    PT = stat(np.ones(n)); B = 1000; rng = np.random.default_rng(L.P['bootstrap']['cheap_seed']); BS = np.empty((B, NS, len(names)))
    for b in range(B):
        BS[b] = stat(rng.multinomial(n, np.ones(n) / n).astype(float))
        if b % 200 == 0: print(f'cheap draw {b} {time.time() - t0:.0f}s', flush=True)
    ix = {a: k for k, a in enumerate(names)}
    rows = [json.load(open(os.path.join(OD, 'refit', f'draw{i:03d}.json'))) for i in range(N)]
    st = [json.load(open(os.path.join(V10OUT, 'g2_refit_draws', f'draw{i:03d}.json'))) for i in range(N)]
    cols = st[0]['cols']
    rf = {c: np.array([r['g2'][cols.index(c)] for r in st]) for c in ('fed70', 'single70', 'feds3', 'singles3')}
    rf.update({a: np.array([r['g2'][a] for r in rows]) for a in ('sm70', 'sms3')})
    rfrec = {a: np.array([r['rec'][a] for r in rows]) for a in ('sm70', 'sms3')}
    res = dict(post_hoc=True, spec='final truck specification', n_refit=N, arms={}, contrasts={}, sizes={})
    for a in names:
        p = PT[:, ix[a]]; sd = p.std(ddof=1)
        res['arms'][a] = dict(est=float(p.mean()), cheap_ci=L.pct(BS[:, :, ix[a]].mean(1)), seed_min=float(p.min()), seed_max=float(p.max()),
                              seed_interval=[float(p.mean() - Z * sd), float(p.mean() + Z * sd)])
    def con(nm, a, c, refit=True):
        d = PT[:, ix[a]] - PT[:, ix[c]]; q = (BS[:, :, ix[a]] - BS[:, :, ix[c]]).mean(1)
        o = dict(definition=f'{a} - {c}', est=float(d.mean()), fixed_model_ci=L.pct(q), seeds_positive=int((d > 0).sum()), seed_min=float(d.min()), seed_max=float(d.max()))
        if refit: o['refit'] = summ_refit(d.mean(), rf[a] - rf[c])
        res['contrasts'][nm] = o
    for p, fed, sing, sm, sme in (('random', 'fed70', 'single70', 'sm70', 'sme70'), ('configuration', 'feds3', 'singles3', 'sms3', 'smes3')):
        con(f'{p}: federation - single fleet', fed, sing); con(f'{p}: C_size SM - single', sm, sing); con(f'{p}: C_qty federation - SM', fed, sm)
        con(f'{p}: SME - single (fixed-model only)', sme, sing, False); con(f'{p}: federation - SME (fixed-model only)', fed, sme, False); con(f'{p}: SME - SM (fixed-model only)', sme, sm, False)
        tot = res['contrasts'][f'{p}: federation - single fleet']['est']; cs = res['contrasts'][f'{p}: C_size SM - single']
        cs['share_of_federation_gain'] = cs['est'] / tot
        res['contrasts'][f'{p}: reading'] = dict(C_size_lower=cs['refit']['interval'][0], coverage_gain=bool(cs['refit']['interval'][0] > 0),
                                                 C_qty_lower=res['contrasts'][f'{p}: C_qty federation - SM']['refit']['interval'][0],
                                                 quantity_credited=bool(res['contrasts'][f'{p}: C_qty federation - SM']['refit']['interval'][0] > 0))
    res['rec_rule_refit_sm_columns_mean'] = {a: float(v.mean()) for a, v in rfrec.items()}
    res['seed_values'] = {a: PT[:, ix[a]].tolist() for a in names}
    z0 = [np.load(os.path.join(OD, f'point_seed{s}.npz')) for s in range(NS)]
    for a in ('sm70', 'sms3', 'sme70', 'smes3'):
        v = np.array(z0[0][f'_n_{a}']); res['sizes'][a] = dict(mean_trucks=float(v[:, 2].mean()), mean_repairs=float(v[:, 3].mean()), min_trucks=float(v[:, 2].min()), max_trucks=float(v[:, 2].max()))
    res['cpu_s'] = dict(point=float(sum(float(z['sec']) for z in z0)), refit=float(sum(r['sec'] for r in rows)))
    json.dump(res, open(os.path.join(OD, 'results.json'), 'w'), indent=1)
    for k, v in res['contrasts'].items():
        if 'refit' in v: print(f"{k:45s} {v['est']:+.4f} refit [{v['refit']['interval'][0]:+.4f}, {v['refit']['interval'][1]:+.4f}] fixed {np.round(v['fixed_model_ci'], 4).tolist()}")
        elif 'est' in v: print(f"{k:45s} {v['est']:+.4f} fixed {np.round(v['fixed_model_ci'], 4).tolist()}")
        else: print(k, v)


if __name__ == '__main__':
    mode = sys.argv[1]; D = L.load('eval')
    if mode == 'point':
        seeds = [int(sys.argv[2])] if len(sys.argv) > 2 else range(NS)
        for s in seeds:
            R, sec = point(D, s)
            print(f'point seed {s} {sec:.0f}s caps g2: ' + ' '.join(f'{a} {arm_cap(Hn.Surv(D["T"], D["E"]), R, a, "g2"):.4f}' for a in ('sm70', 'sms3', 'sme70', 'smes3')), flush=True)
    elif mode == 'time':
        nd = int(sys.argv[2]) if len(sys.argv) > 2 else 2
        for i in range(nd):
            row, sec = refit_draw(D, i); print(f'refit draw {i} {sec:.0f}s {json.dumps(row["g2"])}', flush=True)
    elif mode == 'refit':
        W, J = int(sys.argv[2]), int(sys.argv[3]); N = int(sys.argv[4]) if len(sys.argv) > 4 else 200
        for i in [i for i in range(N) if i % J == W]:
            fp = os.path.join(OD, 'refit', f'draw{i:03d}.json')
            if os.path.exists(fp): continue
            row, sec = refit_draw(D, i); json.dump(dict(i=i, rec=row['rec'], g2=row['g2'], sec=sec), open(fp + '.tmp', 'w')); os.replace(fp + '.tmp', fp)
            print(f'draw {i} {sec:.0f}s', flush=True)
    elif mode == 'assemble': assemble(D, int(sys.argv[2]) if len(sys.argv) > 2 else 200, int(sys.argv[3]) if len(sys.argv) > 3 else NS)
