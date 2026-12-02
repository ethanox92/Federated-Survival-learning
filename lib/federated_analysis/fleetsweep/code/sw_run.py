import os, sys, json, time
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import sw_lib as W


def stored_partcdraw(i):
    return W.C.primary_anchor('truck', i)


def run_many(mode, draws, ks, settings):
    D, spec1 = W.load_data()
    for i in draws:
        idx = np.sort(np.random.default_rng(W.seeds(i)['resample']).integers(0, D['n'], D['n']))
        for name in settings:
            if mode == 'primary' and W.read_draw(mode, name, i) is not None: continue
            W.TL.FAILS.clear()
            pl = W.run_setting(D, i, name, ks=ks, idx=idx, spec1_code=spec1)
            W.write_draw(mode, name, i, pl)
            print(f'draw {i} {name} K={pl["K"]} members={pl["members"]} {pl["sec"]:.0f}s splits {len(pl["splits"])} fits {pl["fit_counts"]} '
                  f'unavailable_cells {pl["n_unavailable_cells"]} inadmissible {sum(len(s["inadmissible"]) for s in pl["splits"])}', flush=True)


def gate_g1(draws, nsplit):
    D, spec1 = W.load_data(); worst = {}
    for i in draws:
        st = stored_partcdraw(i); idx = np.sort(np.random.default_rng(W.seeds(i)['resample']).integers(0, D['n'], D['n']))
        for name, cols in (('rK10', ('fed70', 'single70', 'single70_largest')), ('cfg4', ('feds3', 'singles3', 'singles3_largest'))):
            W.TL.FAILS.clear(); pl = W.run_setting(D, i, name, ks=range(nsplit), idx=idx, spec1_code=spec1)
            for k, sp in enumerate(pl['splits']):
                s = st['splits'][k]; assert s['k'] == k
                for en_col, mine in zip(cols, (sp['fed'], sp['single_mean'], sp['single_largest'])):
                    ref = s['km'][st['cols'].index(en_col)]
                    d = 0.0 if (np.isnan(ref) and np.isnan(mine)) else abs(ref - mine)
                    worst[(name, en_col)] = max(worst.get((name, en_col), 0.0), d)
                    print(f'  draw {i} split {k} {name} {en_col} abs diff {d:.2e}', flush=True)
    bad = {k: v for k, v in worst.items() if not v <= 1e-9}
    print('G1 max abs diff per column:', {f'{a}:{b}': v for (a, b), v in worst.items()}); print('G1', 'FAILED' if bad else 'PASS')
    if bad: raise SystemExit(1)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'gate':
        a, b = sys.argv[3].split(','); gate_g1(range(int(a), int(b)), int(sys.argv[4]) if len(sys.argv) > 4 else 2)
    elif mode == 'pilot':
        a, b = sys.argv[2].split(','); ks = range(int(sys.argv[3]) if len(sys.argv) > 3 else W.K_SPLITS)
        st = sys.argv[4].split(',') if len(sys.argv) > 4 else W.PRIMARY_NEW
        run_many('pilot', range(int(a), int(b)), ks, st)
    elif mode == 'worker':
        W.require_freeze('primary draws')
        wk, J = int(sys.argv[2]), int(sys.argv[3]); N = int(sys.argv[4]) if len(sys.argv) > 4 else W.B_DRAWS
        st = sys.argv[5].split(',') if len(sys.argv) > 5 else W.PRIMARY_NEW
        run_many('primary', [i for i in range(N) if i % J == wk], range(W.K_SPLITS), st)
    else: raise SystemExit('Choose gate, pilot, or worker for the fleet sweep.')
