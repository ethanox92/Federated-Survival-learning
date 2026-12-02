import json, os, re, time
import numpy as np
from dcommon import (lib, use1, load, models, per_model_fold_mean, spearman, DD, LAM, CEN, HERE, BASE,
                     REC_RESULTS, REC_NPZ, REC_BOOT, P)

T0 = time.time()
D = load(); M = models(D)
R, LOG = use1.crossfit(D, DD, LAM, arms=('pooled', 'one'), seed=P['use1']['sm_seed'])
pt = use1.score(D, R)
rec = json.load(open(REC_BOOT))['use1_dd90_harrell']
z = np.load(REC_NPZ)
repro = dict(
    C_pooled=float(pt['pooled'][0]), record_C_pooled=rec['pooled']['point'],
    C_avg_single=float(np.mean([pt[f'one_{c}'][0] for c in CEN])),
    record_C_avg_single=float(np.mean([rec[f'one_{c}']['point'] for c in CEN])),
    max_abs_C_diff=float(max(abs(pt[k][0] - rec[k]['point']) for k in ['pooled'] + [f'one_{c}' for c in CEN])),
    max_abs_pred_diff_vs_record_npz=float(max(np.nanmax(np.abs(R[k] - z[k])) for k in ['pooled'] + [f'one_{c}' for c in CEN])))
print('repro', repro, flush=True)
assert repro['max_abs_C_diff'] < 1e-12 and repro['max_abs_pred_diff_vs_record_npz'] < 1e-9

dd_days = D.exit_day.values + 1.0
tab = []
for m in M:
    s = D.model0.values == m
    f = int(D.event.values[s].sum()); dday = float(dd_days[s].sum())
    tab.append(dict(model=m, n=int(s.sum()), failures=f, drive_days=dday, AFR_pct=100 * f / dday * 365,
                    drive_days_nseen=float(D.n_seen.values[s].sum()),
                    AFR_pct_nseen=100 * f / float(D.n_seen.values[s].sum()) * 365,
                    centres_holding=[c for c in CEN if ((D.dc0.values == c) & s).sum() > 0],
                    median_age0_years=float(np.median(D.age0.values[s]) / 365.25)))
afr = np.array([r['AFR_pct'] for r in tab])
mu_pooled = -per_model_fold_mean(D, R['pooled'])
for r, mu in zip(tab, mu_pooled):
    r['pooled_mu'] = float(mu); r['pooled_median_life_years'] = float(np.exp(mu) / 365.25)
risk = {k: per_model_fold_mean(D, R[k]) for k in ['pooled'] + [f'one_{c}' for c in CEN]}
rho = {k: spearman(v, afr) for k, v in risk.items()}
rho_avg_single = float(np.mean([rho[f'one_{c}'] for c in CEN]))
rng = np.random.default_rng(20261026); Bm = 200
bs_p, bs_s = [], []
for b in range(Bm):
    i = rng.integers(0, len(M), len(M))
    if len(np.unique(afr[i])) < 3:
        continue
    rp = spearman(risk['pooled'][i], afr[i])
    rs = [spearman(risk[f'one_{c}'][i], afr[i]) for c in CEN]
    bs_p.append(rp); bs_s.append(np.nanmean(rs))
bs_p, bs_s = np.array(bs_p), np.array(bs_s)
m1 = dict(window='evaluation drives, study days 0-181 (2025-10-01 to 2026-03-31), the outcome window of the day-90 C',
          drive_days_def='sum of exit_day + 1 over drives (n_seen = days with a record given as a check)',
          table=tab, total_failures=int(D.event.sum()), spearman=rho, spearman_avg_single=rho_avg_single,
          single_values_constant={c: bool(np.ptp(risk[f'one_{c}']) == 0) for c in CEN},
          resample=dict(B=len(bs_p), seed=20261026, kind='models resampled with replacement, fixed predictions',
                        pooled=lib.ci(bs_p), avg_single=lib.ci(bs_s), diff=lib.ci(bs_p - bs_s),
                        diff_est=rho['pooled'] - rho_avg_single))
late_dd = np.clip(D.exit_day.values - DD, 0, None).astype(float)
late_f = ((D.event.values == 1) & (D.exit_day.values > DD)).astype(int)
afr_late = np.array([100 * late_f[D.model0.values == m].sum() / late_dd[D.model0.values == m].sum() * 365 for m in M])
for r, v, fl_ in zip(tab, afr_late, [int(late_f[D.model0.values == m].sum()) for m in M]):
    r['AFR_pct_days91_181'] = float(v); r['failures_days91_181'] = fl_
rho_late = {k: spearman(v, afr_late) for k, v in risk.items()}
m1['late_window'] = dict(window='study days 91-181 (never in any training label)', spearman=rho_late,
                         spearman_avg_single=float(np.mean([rho_late[f'one_{c}'] for c in CEN])),
                         failures=int(late_f.sum()))
print('M1', json.dumps({k: m1[k] for k in ['spearman', 'spearman_avg_single', 'resample', 'late_window']}, indent=1), flush=True)

t, e, a = use1.full(D)
B4 = 200; W = lib.strat_boot(D.dc0.values, B4, P['boot']['use1_seed'])
hold = D.dc0.values
m4 = {}
for c in CEN:
    per = dict(pooled=[], single=[], pooled_b=[], single_b=[], held=[], n_pairs_drives=[])
    for f in range(5):
        tr = (D.fold.values != f); te = np.where(D.fold.values == f)[0]
        Dc = D[tr & (hold == c)]
        held = use1.catalogue(Dc, np.ones(len(Dc)), None)['model0']
        sub = te[np.isin(D.model0.values[te], held)]
        K = lib.AgeC(t[sub], e[sub], a[sub]); Kb = lib.AgeC(t[sub], e[sub], a[sub], W[:, sub])
        per['pooled'].append(float(K.series(R['pooled'][sub])[0])); per['single'].append(float(K.series(R[f'one_{c}'][sub])[0]))
        per['pooled_b'].append(Kb.series(R['pooled'][sub])); per['single_b'].append(Kb.series(R[f'one_{c}'][sub]))
        per['held'].append(held); per['n_pairs_drives'].append([int(len(sub)), int(e[sub].sum())])
    pb, sb = np.mean(per['pooled_b'], 0), np.mean(per['single_b'], 0)
    m4[c] = dict(held_models_by_fold=per['held'], n_test_drives_events_by_fold=per['n_pairs_drives'],
                 chance_folds=[L['fold'] for L in LOG if L['arm'] == f'one_{c}' and L.get('chance')],
                 C_pooled=float(np.mean(per['pooled'])), C_single=float(np.mean(per['single'])),
                 diff=float(np.mean(per['pooled']) - np.mean(per['single'])), diff_range=lib.ci(pb - sb),
                 boot_pooled=pb, boot_single=sb,
                 C_single_allpairs=float(pt[f'one_{c}'][0]), diff_allpairs=float(pt['pooled'][0] - pt[f'one_{c}'][0]))
avg_d = float(np.mean([m4[c]['diff'] for c in CEN]))
avg_b = np.mean([m4[c]['boot_pooled'] - m4[c]['boot_single'] for c in CEN], 0)
Ball = use1.score(D, {k: R[k] for k in ['pooled'] + [f'one_{c}' for c in CEN]}, W)
all_b = Ball['pooled'] - np.mean([Ball[f'one_{c}'] for c in CEN], 0)
m4_sum = dict(avg_diff_held=avg_d, avg_diff_held_range=lib.ci(avg_b),
              avg_diff_held_excl_ams5=float(np.mean([m4[c]['diff'] for c in CEN if c != 'ams5'])),
              allpairs_diff=float(pt['pooled'][0] - np.mean([pt[f'one_{c}'][0] for c in CEN])),
              allpairs_range_same200=lib.ci(all_b), record_allpairs='+0.0558 [0.0424, 0.0690] (2,000 draws)',
              B=B4, boot='fixed predictions, drives resampled within centre, lib.strat_boot seed 11 with B = 200')
for c in CEN:
    del m4[c]['boot_pooled'], m4[c]['boot_single']
print('M4', json.dumps(m4_sum, indent=1), {c: (round(m4[c]['C_pooled'], 4), round(m4[c]['C_single'], 4), round(m4[c]['diff'], 4)) for c in CEN}, flush=True)

txt = open(os.path.join(BASE, 'backblaze', 'out', 'eval', 'results.txt')).read()
t7 = {}
for c in CEN:
    mm = re.search(rf'U1_centre_{c}_dd90\s+\S+\s+est ([+-]\d\.\d+) \[([+-]\d\.\d+), ([+-]\d\.\d+)\]\s+\|\s+(\d\.\d+) vs (\d\.\d+)', txt)
    t7[c] = dict(gain=float(mm.group(1)), lo=float(mm.group(2)), hi=float(mm.group(3)), C_pooled=float(mm.group(4)),
                 C_centre=float(mm.group(5)), n_models_held=len(m1['table']) - sum(c not in r['centres_holding'] for r in tab),
                 recomputed_gain=float(pt['pooled'][0] - pt[f'one_{c}'][0]))
print('task7', t7, flush=True)

out = dict(post_hoc=True, decision_day=DD, lam=LAM, repro=repro, M1=m1, M4=dict(per_centre=m4, summary=m4_sum), task7=t7,
           fit_log=LOG, runtime_s=round(time.time() - T0, 1))
json.dump(out, open(os.path.join(HERE, 'out', 'drives_m1_m4.json'), 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o))
print('done', out['runtime_s'])
