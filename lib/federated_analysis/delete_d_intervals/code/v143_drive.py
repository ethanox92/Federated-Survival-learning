import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v143_common as V
import numpy as np
V.verify_vendor()
import c_common as C
import c_drive_lib as DL


def run_stat(S, i, kind):
    t0 = time.time(); DL.CTX['i'] = i; c0 = dict(C.COUNT); del DL.INADM[:]
    R, LAM, fail = DL.groups_crossfit(S); st = DL.draw_statistics(S, R)
    return dict(i=i if isinstance(i, str) else int(i), kind=kind, n_rows=int(len(S['t'])), lams={f'{f}|{a}': float(v) for (f, a), v in LAM.items()}, fails=fail,
                fit_counts={k: C.COUNT[k] - c0[k] for k in C.COUNT}, sec=time.time() - t0, inadmissible=list(DL.INADM), **st)


def run_draw(D, S0, pos, i):
    pl = V.plan_drive(D.dc0.values, i); w = pl['keep'][pos.loc[S0['D'].serial_number.values].values]
    S = DL.take(S0, np.where(w)[0])
    out = run_stat(S, i, 'sub'); out.update(d=pl['d'], m=pl['m'], s=pl['s']); return out


if __name__ == '__main__':
    mode = sys.argv[1]; D, S0, pos = DL.load_eval()
    if mode == 'ref':
        if V.read_draw('drive', 'ref', 0, ('caps',)) is None:
            pl = run_stat(S0, 'ref', 'ref'); V.write_draw('drive', 'ref', 0, pl); print(f'drive reference {pl["sec"]:.0f}s fits {pl["fit_counts"]} failed_groups {len(pl["fails"])}', flush=True)
    elif mode == 'worker':
        W, J = int(sys.argv[2]), int(sys.argv[3])
        for i in range(V.B):
            if i % J != W or V.read_draw('drive', 'primary', i, ('caps',)) is not None: continue
            pl = run_draw(D, S0, pos, i); V.write_draw('drive', 'primary', i, pl)
            print(f'draw {i} {pl["sec"]:.0f}s rows {pl["n_rows"]} fits {pl["fit_counts"]} failed_groups {len(pl["fails"])}', flush=True)
    elif mode == 'pilot':
        for i in (0, 1):
            pl = run_draw(D, S0, pos, i); print(f'pilot draw {i} {pl["sec"]:.0f}s rows {pl["n_rows"]} fits {pl["fit_counts"]} failed_groups {len(pl["fails"])}', flush=True)
