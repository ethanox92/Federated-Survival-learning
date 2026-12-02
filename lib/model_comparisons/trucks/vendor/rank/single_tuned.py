import json, os, sys, time
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.model_selection import KFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harness as hz
import run_eval as rv
x2lib = hz.x2lib
ADDENDUM = os.path.join(hz.ROOT, 'freeze', 'evaluation_scania_addendum.json')
SEALED = os.path.join(hz.ROOT, 'eval', 'results_eval')
OUT = hz.fleetpaths.get('thesis_records') / '4/single_tuned_261019/out'
os.makedirs(OUT, exist_ok=True)

G9 = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
G3 = [1e-3, 1e-2, 1e-1]
POOLED_LAM = hz.S1_LAM
TUNE_SEED, TUNE_MIN_EV, TUNE_MIN_FOLDS = 7, 5, 3
B = 2000
FLEETS = [0, 1, 2, 3, 4]
LOG = open(os.path.join(OUT, 'log.txt'), 'w')


def log(m):
    line = f'[{time.strftime("%H:%M:%S")}] {m}'
    print(line, flush=True); LOG.write(line + '\n'); LOG.flush()


def s1_fit(d, tr, te, Tc, Ec, lam):
    Xtr, cats = x2lib.onehot(d.iloc[tr])
    Xte, _ = x2lib.onehot(d.iloc[te], cats)
    m = x2lib.fit_lognormal(Xtr, Tc[tr], Ec[tr], lam=lam)
    return -x2lib.ln_mu(m, Xte), bool(m['ok'])


def holder(d, idx, te, Tc, Ec, lam):
    ne = int(Ec[idx].sum())
    info = dict(n=int(len(idx)), events_c=ne, fallback=False, reason='', ok=None, lam=lam)
    if ne < hz.MIN_EVENTS_ONE:
        info.update(fallback=True, reason=f'<{hz.MIN_EVENTS_ONE} events at c'); return None, info
    try:
        rk, ok = s1_fit(d, idx, te, Tc, Ec, lam)
    except Exception as ex:
        info.update(fallback=True, reason=f'exception {type(ex).__name__}'); return None, info
    info['ok'] = ok
    if not np.all(np.isfinite(rk)):
        info.update(fallback=True, reason='non-finite predictions'); return None, info
    return rk, info


def tune():
    d, ro = hz.get_role_data('dev'); del ro
    rows = []
    for c in hz.CS:
        Tc, Ec = x2lib.censor(d, c)
        for f in FLEETS:
            idx = np.where(d.fleet_random.values == f)[0]
            for k, (a, b) in enumerate(KFold(5, shuffle=True, random_state=TUNE_SEED).split(idx)):
                tr, va = idx[a], idx[b]
                ne = int(Ec[tr].sum()); usable = ne >= TUNE_MIN_EV
                for lam in G9:
                    C = np.nan; ok = None
                    if usable:
                        rk, ok = s1_fit(d, tr, va, Tc, Ec, lam)
                        C = x2lib.harrell_c(d['T'].values[va], d['E'].values[va], rk)
                    rows.append(dict(c=c, fleet=f, fold=k, lam=lam, n_train=len(tr), events_c_train=ne,
                                     usable=usable, C=C, ok=ok))
            log(f'tune c={c} fleet={f} done')
    t = pd.DataFrame(rows); t.to_csv(os.path.join(OUT, 'tune_folds.csv'), index=False)
    choice = []
    for (c, f), g in t.groupby(['c', 'fleet']):
        nus = int(g[g.lam == G9[0]].usable.sum())
        sc = g[g.usable].groupby('lam').C.mean()
        for gname, grid in (('G9', G9), ('G3', G3)):
            if nus < TUNE_MIN_FOLDS:
                lam, why = POOLED_LAM, f'only {nus} usable folds: pooled penalty kept'
            else:
                s = sc.loc[grid]; lam = float(s.index[np.argmax(s.values)]); why = 'max mean C (first = smaller lam)'
            choice.append(dict(c=c, fleet=f, grid=gname, lam=lam, usable_folds=nus, why=why,
                               score=float(sc.get(lam, np.nan)) if len(sc) else np.nan,
                               score_at_pooled_lam=float(sc.get(POOLED_LAM, np.nan)) if len(sc) else np.nan))
    ch = pd.DataFrame(choice); ch.to_csv(os.path.join(OUT, 'tune_choice.csv'), index=False)
    log('tuning choice\n' + ch.to_string(index=False))
    return ch


def evaluate(ch):
    d, ro = hz.get_role_data('eval', ADDENDUM); del ro
    hz.G['d'] = d
    sealed_oof = pd.read_parquet(os.path.join(SEALED, 'oof.parquet'))
    folds = {c: [] for c in hz.CS}; info_rows = []; fit_rows = []
    for c in hz.CS:
        Tc, Ec = x2lib.censor(d, c)
        fold = d.fold.values; fl = d.fleet_random.values
        for k in range(hz.N_FOLDS):
            tr = np.where(fold != k)[0]; te = np.where(fold == k)[0]
            risks = {}
            risks['S1'], _ = s1_fit(d, tr, te, Tc, Ec, POOLED_LAM)
            for f in FLEETS:
                idx = tr[fl[tr] == f]
                for lam in G9:
                    rk, inf = holder(d, idx, te, Tc, Ec, lam)
                    risks[f'L{lam:g}|{f}'] = rk
                    info_rows.append(dict(c=c, fold=k, fleet=f, **inf))
            so = sealed_oof[(sealed_oof.c == c) & (sealed_oof.fold == k)]
            vids = d.vehicle_id.values[te]
            for arm, mine in [('S1', risks['S1'])] + [(f'S1_one|{f}', risks[f'L0.001|{f}']) for f in FLEETS]:
                s = so[so.arm == arm]
                if mine is None:
                    fit_rows.append(dict(c=c, fold=k, arm=arm, sealed_rows=len(s), maxdiff=np.nan)); continue
                s = s.set_index('vehicle_id').loc[vids].risk.values
                fit_rows.append(dict(c=c, fold=k, arm=arm, sealed_rows=len(s), maxdiff=float(np.max(np.abs(s - mine)))))
            folds[c].append(dict(te=te, risks=risks, p300={}))
        log(f'eval fits c={c} done')
    rep = pd.DataFrame(fit_rows); rep.to_csv(os.path.join(OUT, 'repro_oof.csv'), index=False)
    assert (rep[rep.maxdiff.isna()].sealed_rows == 0).all(), 'REPRODUCTION FAILED (fallback mismatch)'
    assert (rep.maxdiff.fillna(0) == 0).all(), 'REPRODUCTION FAILED (oof)'
    pd.DataFrame(info_rows).to_csv(os.path.join(OUT, 'eval_holder_info.csv'), index=False)
    log('reproduction of sealed OOF risks: bit-identical (S1, S1_one|0..4, all c, all folds)')

    per = {}
    for c in hz.CS:
        _, out = rv.boot_c(c, folds[c], B, None); per[c] = {arm: M.mean(0) for (m, arm), M in out.items() if m == 'C'}
        log(f'bootstrap c={c} done')

    sc = pd.read_csv(os.path.join(SEALED, 'contrasts.csv')).set_index('id')
    rp = {}
    for cid, c in (('H1_c150', 150), ('H1_c200', 200), ('D_one_c100', 100)):
        one = np.mean([per[c][f'L0.001|{f}'] for f in FLEETS], 0); dl = per[c]['S1'] - one
        mine = np.r_[dl[0], np.percentile(dl[1:], [2.5, 97.5])]
        ref = sc.loc[cid, ['est', 'lo', 'hi']].values.astype(float)
        rp[cid] = dict(mine=mine.tolist(), sealed=ref.tolist(), maxdiff=float(np.max(np.abs(mine - ref))))
    json.dump(rp, open(os.path.join(OUT, 'repro_contrasts.json'), 'w'), indent=1)
    assert all(v['maxdiff'] < 1e-12 for v in rp.values()), ('REPRODUCTION FAILED (contrasts)', rp)
    log(f'reproduction of sealed H1_c150, H1_c200, D_one_c100: ' + ', '.join(f'{k} {v["maxdiff"]:.1e}' for k, v in rp.items()))
    return per


def ci(x):
    return float(x[0]), float(np.percentile(x[1:], 2.5)), float(np.percentile(x[1:], 97.5))


def summarise(ch, per):
    arm_rows, con_rows, sel = [], [], {}
    for c in hz.CS:
        S1 = per[c]['S1']
        variants = {'untuned': {f: POOLED_LAM for f in FLEETS}}
        for g in ('G9', 'G3'):
            variants[g] = {f: float(ch[(ch.c == c) & (ch.fleet == f) & (ch.grid == g)].lam.iloc[0]) for f in FLEETS}
        variants['oracle'] = {f: max(G9, key=lambda l: (per[c][f'L{l:g}|{f}'][0], -l)) for f in FLEETS}
        for v, lams in variants.items():
            ser = {f: per[c][f'L{lams[f]:g}|{f}'] for f in FLEETS}
            best = max(FLEETS, key=lambda f: ser[f][0])
            sel[(c, v)] = dict(lams=lams, best=best)
            mean = np.mean([ser[f] for f in FLEETS], 0)
            for f in FLEETS:
                arm_rows.append(dict(c=c, variant=v, arm=f'fleet{f}', lam=lams[f], **dict(zip(['est', 'lo', 'hi'], ci(ser[f])))))
            arm_rows.append(dict(c=c, variant=v, arm='mean5', lam=np.nan, **dict(zip(['est', 'lo', 'hi'], ci(mean)))))
            def add(name, other, extra=''):
                est, lo, hi = ci(S1 - other)
                con_rows.append(dict(c=c, variant=v, contrast=name, note=extra, S1=float(S1[0]), other=float(other[0]),
                                     est=est, lo=lo, hi=hi, verdict=rv.verdict(lo, hi)))
            add('P1 S1 - mean of 5 fleets', mean)
            add('P2 S1 - best fleet', ser[best], f'best = fleet {best} (lam {lams[best]:g}), chosen on eval')
            for f in FLEETS:
                add(f'P3 S1 - fleet {f}', ser[f], f'lam {lams[f]:g}')
        arm_rows.append(dict(c=c, variant='pooled', arm='S1', lam=POOLED_LAM, **dict(zip(['est', 'lo', 'hi'], ci(S1)))))
    A = pd.DataFrame(arm_rows); K = pd.DataFrame(con_rows)
    A.to_csv(os.path.join(OUT, 'arms.csv'), index=False); K.to_csv(os.path.join(OUT, 'contrasts.csv'), index=False)
    curve = pd.DataFrame([dict(c=c, fleet=f, lam=l, **dict(zip(['est', 'lo', 'hi'], ci(per[c][f'L{l:g}|{f}']))))
                          for c in hz.CS for f in FLEETS for l in G9])
    curve.to_csv(os.path.join(OUT, 'eval_curve.csv'), index=False)
    p2 = K[(K.variant == 'G9') & K.contrast.str.startswith('P2')].set_index('c')
    p1 = K[(K.variant == 'G9') & K.contrast.str.startswith('P1')].set_index('c')
    met = bool(p2.loc[150, 'lo'] > 0 and p2.loc[200, 'lo'] > 0)
    partly = bool(p1.loc[150, 'lo'] > 0 and p1.loc[200, 'lo'] > 0)
    verdict = 'met' if met else ('partly met' if partly else 'not met')
    json.dump(dict(verdict=verdict, rule='met: P2 (G9) lower bound > 0 at c=150 and 200; partly: P1 only',
                   selections={f'c{c}_{v}': s for (c, v), s in sel.items()}), open(os.path.join(OUT, 'summary.json'), 'w'),
              indent=1, default=str)
    pd.set_option('display.width', 200)
    log('\n' + K.to_string(index=False, float_format=lambda x: f'{x:+.4f}'))
    log(f'VERDICT {verdict}')


if __name__ == '__main__':
    t0 = time.time()
    ch = tune()
    per = evaluate(ch)
    summarise(ch, per)
    log(f'total {time.time() - t0:.0f}s wall; CPU {time.process_time():.0f}s')
