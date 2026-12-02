import sys, glob, time
from common import *

OD = os.path.join(OUT, 'pilot' if os.environ.get('R3_PILOT') else '', 'r3_factorial'); os.makedirs(OD, exist_ok=True)
CELLS = [('k1', 1), ('k2', 1), ('kall', 1), ('k2', 2), ('kall', 2)]
CELLN = ['k1_nf', 'k2_nf', 'kall_nf', 'k2_2nf', 'kall_2nf']
CON = {'coverage_all_minus_1_at_nf': (2, 0), 'coverage_2_minus_1_at_nf': (1, 0), 'size_2nf_minus_nf_at_all': (4, 2),
       'size_2nf_minus_nf_at_k2': (3, 1), 'coverage_all_minus_2_at_nf': (2, 1)}
PARTN = ['random', 'spec3']


def draws_for_split(D, s):
    n, E = D['n'], D['E']; PARTS = [D['fr'], D['fs']]
    fo = Hn.folds(n, s); TR = [np.where(fo != k)[0] for k in range(5)]
    picks, gsel = {}, {}
    for part, fl in enumerate(PARTS):
        K = int(fl.max()) + 1
        cnt = lambda tr, j, st: int(((fl[tr] == j) & (E[tr] == st)).sum())
        for f in range(K):
            el1 = [g for g in range(K) if g != f and all(cnt(tr, g, st) >= cnt(tr, f, st) - cnt(tr, f, st) // 2 for tr in TR for st in (0, 1))]
            g = int(np.random.default_rng([BASE_FX, 2, part, s, f]).choice(el1)) if el1 else None
            g2ok = g is not None and all(cnt(tr, g, st) >= cnt(tr, f, st) for tr in TR for st in (0, 1))
            gsel[(part, f)] = dict(g=g, eligible=el1, g_ok_2nf=bool(g2ok))
            for ci, (kind, m) in enumerate(CELLS):
                Lk = []
                for k, tr in enumerate(TR):
                    own = tr[fl[tr] == f]
                    if kind == 'k1': Lk.append(own); continue
                    pk = []
                    for st in (0, 1):
                        c = cnt(tr, f, st); rng = np.random.default_rng([BASE_FX, 2, part, s, k, f, ci, st])
                        if kind == 'kall':
                            pool = tr[E[tr] == st]
                            if m * c > len(pool): Lk = None; break
                            pk.append(rng.choice(pool, m * c, replace=False))
                        else:
                            if g is None or (m == 2 and not g2ok): Lk = None; break
                            fo_ = own[E[own] == st]; gp = tr[(fl[tr] == g) & (E[tr] == st)]
                            a = c // 2 if m == 1 else c
                            pk.append(rng.choice(fo_, a, replace=False) if a < c else fo_)
                            pk.append(rng.choice(gp, m * c - a, replace=False))
                    if Lk is None: break
                    Lk.append(np.sort(np.concatenate(pk)))
                picks[(part, f, ci)] = Lk
    return fo, picks, gsel


def run_split(D, s, B, tag=''):
    f_out = os.path.join(OD, f'split{s}{tag}.npz')
    if os.path.exists(f_out): return
    n, T, E, A70 = D['n'], D['T'], D['E'], D['A70']; Ro = Role(T, E)
    t0 = time.time(); inn = Hn.inner_folds(n, s, L.P['seeds']['inner_base']); fo, picks, gsel = draws_for_split(D, s)
    MU, infos = {}, []
    for (part, f, ci), Lk in picks.items():
        if Lk is None: continue
        arr = {k: np.full(n, np.nan) for k in ('mu_g2', 'sg_g2', 'mu_fx', 'sg_fx', 'mu_rec')}
        for k, pick in enumerate(Lk):
            te = fo == k; r = L.tuned_fit2(A70[pick], T[pick], E[pick], inn[pick], A70[te])
            arr['mu_g2'][te], arr['sg_g2'][te] = r['g2'][0], r['g2'][1]; arr['mu_rec'][te] = r['rec'][0]
            arr['mu_fx'][te], arr['sg_fx'][te] = fixed_fit(A70[pick], T[pick], E[pick], A70[te])
            infos.append(dict(part=part, f=f, cell=ci, fold=k, n=int(len(pick)), events=int(E[pick].sum()), lam=r['g2'][2], lam_rec=r['rec'][2]))
        MU[f'g2|{part}|{f}|{ci}'] = order(key_cond(arr['mu_g2'], arr['sg_g2']))
        MU[f'fixed|{part}|{f}|{ci}'] = order(key_cond(arr['mu_fx'], arr['sg_fx']))
        if s == 0: MU[f'loc|{part}|{f}|{ci}'] = order(arr['mu_rec']); MU[f'locfx|{part}|{f}|{ci}'] = order(arr['mu_fx'])
    t1 = time.time(); keys = list(MU); O = np.stack([MU[k] for k in keys], 1)
    pt = Ro.caps(O, np.ones(n))
    boot_cols = np.array([not k.startswith('loc') for k in keys]); Ob = O[:, boot_cols]
    bs = np.empty((B, int(boot_cols.sum()))); rng = np.random.default_rng([L.P['bootstrap']['cheap_seed'], s])
    for i in range(B): bs[i] = Ro.caps(Ob, rng.multinomial(n, np.ones(n) / n).astype(float))
    np.savez_compressed(f_out, keys=np.array(keys), pt=pt, bs=bs, boot_keys=np.array([k for k, b in zip(keys, boot_cols) if b]),
                        meta=json.dumps(dict(split=s, B=B, fit_s=t1 - t0, boot_s=time.time() - t1, gsel={f'{a}|{b}': v for (a, b), v in gsel.items()}, fits=infos), default=int))
    print(f'split {s}: fits {t1 - t0:.0f}s boot {time.time() - t1:.0f}s lists {len(keys)}', flush=True)


def gate():
    z = np.load(os.path.join(OD, 'split0.npz')); old = np.load(os.path.join(V96OUT, 'd12_list', 'split0.npz'))
    ko = [str(k) for k in old['keys']]; kn = [str(k) for k in z['keys']]; mx = {'tuned': 0.0, 'fixed': 0.0}; cnt = {'tuned': 0, 'fixed': 0}
    for k, v in zip(kn, z['pt']):
        for pre, oldp in (('loc|', 'tuned'), ('locfx|', 'fixed')):
            if k.startswith(pre):
                ok = oldp + '|' + k[len(pre):]
                assert ok in ko, ok
                mx[oldp] = max(mx[oldp], abs(v - old['pt'][ko.index(ok)])); cnt[oldp] += 1
    assert cnt['tuned'] == sum(1 for k in ko if k.startswith('tuned|')) and cnt['fixed'] == sum(1 for k in ko if k.startswith('fixed|')), cnt
    res = dict(lists_compared=cnt, max_abs_diff=mx, passed=bool(max(mx.values()) < 1e-9)); json.dump(res, open(os.path.join(OUT, 'gate_r3_factorial.json'), 'w')); print(res, flush=True); return res['passed']


def comb(pts, vars_):
    pts = np.asarray(pts); m = float(pts.mean()); half = 1.96 * np.sqrt(np.mean(vars_) + (np.var(pts, ddof=1) if len(pts) > 1 else 0.0))
    return dict(est=m, ci=[m - half, m + half], n_splits=len(pts), split_min=float(pts.min()), split_max=float(pts.max()), share_splits_gt0=float(np.mean(pts > 0)),
                mean_boot_var=float(np.mean(vars_)), between_split_var=float(np.var(pts, ddof=1)) if len(pts) > 1 else 0.0)


def summary():
    fl = sorted(glob.glob(os.path.join(OD, 'split*.npz')), key=lambda x: int(os.path.basename(x)[5:-4])); Ls = []
    for f in fl:
        z = np.load(f); bk = [str(k) for k in z['boot_keys']]; pk = [str(k) for k in z['keys']]; ser = {}
        for k in bk: ser[k] = np.r_[z['pt'][pk.index(k)], z['bs'][:, bk.index(k)]]
        Ls.append(dict(series=ser, meta=json.loads(str(z['meta']))))
    res = dict(n_splits=len(Ls), by={}, spec='final truck specification')
    for p in ('g2', 'fixed'):
        for part, pn in enumerate(PARTN):
            fleets = sorted({int(k.split('|')[2]) for k in Ls[0]['series'] if k.startswith(f'{p}|{part}|')}); e = dict(cells={}, contrasts={}, fleets_used={})
            for ci, cn in enumerate(CELLN):
                pts, vs, used = [], [], []
                for sp in Ls:
                    S = [sp['series'][f'{p}|{part}|{f}|{ci}'] for f in fleets if f'{p}|{part}|{f}|{ci}' in sp['series']]
                    if not S: continue
                    a = np.mean(S, 0); pts.append(a[0]); vs.append(np.var(a[1:], ddof=1)); used.append(len(S))
                if pts: e['cells'][cn] = dict(comb(pts, vs), fleets_per_split=[int(min(used)), int(max(used))])
            for cn, (ca, cb) in CON.items():
                pts, vs, used = [], [], []
                for sp in Ls:
                    fs = [f for f in fleets if f'{p}|{part}|{f}|{ca}' in sp['series'] and f'{p}|{part}|{f}|{cb}' in sp['series']]
                    if not fs: continue
                    dl = np.mean([sp['series'][f'{p}|{part}|{f}|{ca}'] - sp['series'][f'{p}|{part}|{f}|{cb}'] for f in fs], 0)
                    pts.append(dl[0]); vs.append(np.var(dl[1:], ddof=1)); used.append(tuple(fs))
                if pts: e['contrasts'][cn] = comb(pts, vs); e['fleets_used'][cn] = sorted({str(list(u)) for u in used})
            res['by'][f'{p}|{pn}'] = e
    fits = [x for sp in Ls for x in sp['meta']['fits']]
    res['mean_train_size_by_cell'] = {f'{PARTN[pa]}|{CELLN[ci]}': float(np.mean([x['n'] for x in fits if x['part'] == pa and x['cell'] == ci])) for pa in range(2) for ci in range(5) if any(x['part'] == pa and x['cell'] == ci for x in fits)}
    res['cpu_s_per_split_mean'] = float(np.mean([sp['meta']['fit_s'] + sp['meta']['boot_s'] for sp in Ls]))
    rd = {}
    for pn in PARTN:
        lows = {p: res['by'][f'{p}|{pn}']['contrasts']['coverage_all_minus_1_at_nf']['ci'][0] for p in ('g2', 'fixed')}
        rd[pn] = dict(coverage_lower_ends=lows, reading='composition effect at fixed size' if all(v > 0 for v in lows.values()) else 'no composition effect shown at fixed size (sample-composition contrast)')
    res['reading'] = rd; json.dump(res, open(os.path.join(OD, 'summary.json'), 'w'), indent=1)
    for k, e in res['by'].items(): print(k, {c: f"{v['est']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]" for c, v in e['contrasts'].items()})
    print(json.dumps(rd))


if __name__ == '__main__':
    if sys.argv[1] == 'summary': summary()
    elif sys.argv[1] == 'gate': sys.exit(0 if gate() else 1)
    else:
        D = L.load('eval'); s0 = int(sys.argv[2]); s1 = int(sys.argv[3]) if len(sys.argv) > 3 else s0 + 1; B = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
        for s in range(s0, s1): run_split(D, s, B)
