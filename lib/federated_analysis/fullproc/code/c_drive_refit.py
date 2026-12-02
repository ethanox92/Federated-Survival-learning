import os, sys, time, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c_common as C
import c_drive_lib as DL


def run_draw(D, S0, pos, i):
    t0 = time.time(); DL.CTX['i'] = i; c0 = dict(C.COUNT)
    plan = DL.resample_plan(D, S0, pos, i); S = DL.take(S0, plan['idx'], plan['fold'], plan['inner'])
    del DL.INADM[:]; R, LAM, fail = DL.groups_crossfit(S)
    st = DL.draw_statistics(S, R)
    fold_units = np.bincount(plan['fold'][plan['w2'] > 0], minlength=5).tolist()
    cen_fold = [[int(((S['hold'] == j) & (S['fold'] == f)).sum()) for f in range(5)] for j in range(len(DL.CEN))]
    return dict(i=int(i), n_rows=int(len(S['t'])), n_unique=int((plan['w2'] > 0).sum()), fold_units=fold_units, centre_by_fold_rows=cen_fold,
                lams={f'{f}|{a}': float(v) for (f, a), v in LAM.items()}, fails=fail, fit_counts={k: C.COUNT[k] - c0[k] for k in C.COUNT},
                sec=time.time() - t0, inadmissible=list(DL.INADM), **st)


if __name__ == '__main__':
    mode = sys.argv[1]; C.require_freeze(f'drive {mode}')
    D, S0, pos = DL.load_eval()
    if mode == 'worker':
        W, J = int(sys.argv[2]), int(sys.argv[3]); N = int(sys.argv[4]) if len(sys.argv) > 4 else C.B_DRIVE
        draws = [i for i in range(N) if i % J == W]; m = 'primary'
    else:
        a, b = sys.argv[2].split(','); draws = list(range(int(a), int(b))); m = 'pilot'
    for i in draws:
        if m == 'primary' and C.read_draw('drive', m, i, required=('caps',)) is not None: continue
        pl = run_draw(D, S0, pos, i); C.write_draw('drive', m, i, pl)
        print(f'draw {i} {pl["sec"]:.0f}s rows {pl["n_rows"]} unique {pl["n_unique"]} fits {pl["fit_counts"]} failed_groups {len(pl["fails"])}', flush=True)
