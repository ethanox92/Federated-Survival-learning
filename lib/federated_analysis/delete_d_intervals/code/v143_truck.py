import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v143_common as V
import numpy as np
V.verify_vendor()
import c_common as C
import c_truck_lib as TL
Hn, L, Q = TL.Hn, TL.L, TL.Q


def sub_split(D, i, idx, k, arms=TL.ARMS):
    n = D['n']; m = len(idx); TL.CTX.update(i=i, k=k); TL.set_labels(arms); C.CTX_FIT.update(draw=i, k=k, seed=k); del TL.INADM[:]
    fo = Hn.folds(n, k)[idx]; inn = Hn.inner_folds(n, k, L.P['seeds']['inner_base'])[idx]
    T, E = D['T'][idx], D['E'][idx]; fleet_r = D['fr']
    R, LAM, G = Q.crossfit(D, fo, inn, idx, fleet_r[idx], D['fs'][idx], arms, T, E)
    Dm = dict(D); Dm['n'] = m
    tb = TL.split_table(Dm, idx, fleet_r, R, G, T, E)
    tb['lam'] = {a: [float(x) for x in v] for a, v in LAM.items()}; tb['inadmissible'] = list(TL.INADM)
    tb['unavailable_cells'] = [dict(f) for f in TL.FAILS if f.get('i') == i and f.get('k') == k]; tb['k'] = int(k)
    return tb


def run_draw(D, i, ks=range(V.NSPLIT)):
    t0 = time.time(); pl = V.plan_truck(D['n'], i); TL.FAILS.clear(); c0 = dict(C.COUNT); sp = [sub_split(D, i, pl['idx'], k) for k in ks]
    return dict(i=int(i), cols=TL.COLS, quotas=TL.QUOTAS, n_kept=int(len(pl['idx'])), d=pl['d'], m=pl['m'], s=pl['s'], splits=sp, fails=list(TL.FAILS),
                fit_counts={k: C.COUNT[k] - c0[k] for k in C.COUNT}, sec=time.time() - t0)


def run_reference(D, arms, fleet_r, ks=range(V.NSPLIT)):
    t0 = time.time(); TL.FAILS.clear(); c0 = dict(C.COUNT); a0 = len(C.ATTEMPTS); n = D['n']
    sp = []
    for k in ks:
        tb, _ = TL.truck_split(D, 0, k, idx=np.arange(n), fleet_r=fleet_r, arms=arms, fold_seed=k); tb['k'] = int(k); sp.append(tb)
    return dict(cols=TL.COLS, quotas=TL.QUOTAS, splits=sp, fails=list(TL.FAILS), fit_counts={k: C.COUNT[k] - c0[k] for k in C.COUNT},
                attempts=len(C.ATTEMPTS) - a0, sec=time.time() - t0)


if __name__ == '__main__':
    mode = sys.argv[1]; D = Q.load(); n = D['n']
    if mode == 'ref':
        if V.read_draw('truck', 'ref', 0, ('splits',)) is None:
            pl = run_reference(D, TL.ARMS, D['fr']); V.write_draw('truck', 'ref', 0, pl)
            print(f'truck reference {pl["sec"]:.0f}s fits {pl["fit_counts"]} retried-attempts {pl["attempts"]} failed_cells {len(pl["fails"])}', flush=True)
    elif mode == 'fleetrep':
        W, J = int(sys.argv[2]), int(sys.argv[3])
        for r in range(V.R_FLEET):
            if r % J != W or V.read_draw('truck', 'fleetrep', r, ('splits',)) is not None: continue
            pl = run_reference(D, ['fed70', 'single70'], Hn.random_fleets(n, TL.K10, V.FLEET_SEED0 + r)); pl['r'] = r; pl['fleet_seed'] = V.FLEET_SEED0 + r
            V.write_draw('truck', 'fleetrep', r, pl); print(f'fleet replicate {r} {pl["sec"]:.0f}s fits {pl["fit_counts"]} failed_cells {len(pl["fails"])}', flush=True)
    elif mode == 'worker':
        W, J = int(sys.argv[2]), int(sys.argv[3]); share = float(sys.argv[4]) if len(sys.argv) > 4 else None
        for i in range(V.B):
            if i % J != W or V.read_draw('truck', 'primary', i, ('splits',)) is not None: continue
            pl = run_draw(D, i); V.write_draw('truck', 'primary', i, pl)
            print(f'draw {i} {pl["sec"]:.0f}s splits {len(pl["splits"])} fits {pl["fit_counts"]} failed_cells {len(pl["fails"])}', flush=True)
    elif mode == 'pilot':
        for i in (0, 1):
            t0 = time.time(); pl = run_draw(D, i, ks=range(1)); print(f'pilot draw {i} {pl["sec"]:.0f}s kept {pl["n_kept"]} fits {pl["fit_counts"]} failed_cells {len(pl["fails"])}', flush=True)
