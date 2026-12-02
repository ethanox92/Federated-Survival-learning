import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c_common as C
import c_truck_lib as TL

MODE = 'primary'


def run_draw(D, i, ks=range(C.K_SPLITS)):
    t0 = time.time(); n = D['n']; sd = C.truck_seeds(i)
    idx = np.sort(np.random.default_rng(sd['resample']).integers(0, n, n)); fleet_r = TL.Hn.random_fleets(n, TL.K10, sd['fleet'])
    TL.FAILS.clear(); nf0 = dict(C.COUNT); splits = []
    for k in ks:
        tb, _ = TL.truck_split(D, i, k, idx=idx, fleet_r=fleet_r); tb['k'] = int(k); tb['fold_seed'] = C.truck_seeds(i, k)['fold']; splits.append(tb)
    return dict(i=int(i), cols=TL.COLS, quotas=TL.QUOTAS, n_unique=int(len(np.unique(idx))), splits=splits, fails=list(TL.FAILS),
                fit_counts={k: C.COUNT[k] - nf0[k] for k in C.COUNT}, sec=time.time() - t0)


if __name__ == '__main__':
    mode = sys.argv[1]
    C.require_freeze(f'truck {mode}')
    D = TL.Q.load()
    if mode == 'worker':
        W, J = int(sys.argv[2]), int(sys.argv[3]); N = int(sys.argv[4]) if len(sys.argv) > 4 else C.B_TRUCK
        draws = [i for i in range(N) if i % J == W]; ks = range(C.K_SPLITS)
    else:
        a, b = sys.argv[2].split(','); draws = list(range(int(a), int(b))); ks = range(int(sys.argv[3]) if len(sys.argv) > 3 else 1)
    for i in draws:
        if mode == 'worker' and C.read_draw('truck', MODE if mode == 'worker' else 'pilot', i, required=('splits',)) is not None: continue
        pl = run_draw(D, i, ks)
        C.write_draw('truck', MODE if mode == 'worker' else 'pilot', i, pl)
        print(f'draw {i} {pl["sec"]:.0f}s splits {len(pl["splits"])} fits {pl["fit_counts"]} failed_cells {len(pl["fails"])}', flush=True)
