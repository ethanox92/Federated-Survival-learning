from common import *
T0 = time.time()
D = load_drives()
S = use2.build(D, L30, P['use2']['features'])
R = load_npz(F_U2); meta = json.load(open(META))
lams = meta['use2']['lams']
X = np.hstack([S['Xc'], S['Xr']])
res = dict(post_hoc=True, protocol='capture_and_workload/protocol.md G2 (drives)', folds={})
age_check = float(np.abs(S['a'] - (S['D'].age0.values + L30 + 1.0)).max())
for f in range(5):
    tr = np.where(S['fold'] != f)[0]; te = np.where(S['fold'] == f)[0]
    out, lam, Bs = use2.tuned(X[tr], X[te], S['t'][tr], S['e'][tr], S['a'][tr], np.ones(len(tr)), S['inner'][tr],
                              S['hold'][tr], False, P['use2']['fixed_ridge'], lam=lams[f'{f}|fed'])
    th = out['tuned']
    r = lib.cond_risk(th, Bs, S['a'][te], S['H'])
    d = float(np.abs(r - R['fed|tuned'][te]).max())
    r0 = lib.cond_risk(th, Bs, S['D'].age0.values[te] + 1.0, S['H'])
    from scipy.stats import spearmanr
    res['folds'][f] = dict(lam=lam, sigma=float(np.exp(th[-1])), max_abs_diff_vs_record=d, n_lot=int(len(te)),
                           spearman_record_vs_location_only=float(spearmanr(r, -lib.mu_of(th, Bs)).correlation),
                           spearman_record_vs_age_day0=float(spearmanr(r, r0).correlation))
    if f == 0:
        res['folds'][f]['theta_equal_meta_fold0_maxdiff'] = float(np.abs(th - np.array(meta['use2']['theta_fed_fold0'])).max())
    print(f, res['folds'][f], round(time.time() - T0), flush=True)
res['attained_age_vector_check_max_abs'] = age_check
res['answer'] = dict(
    own_scale_per_fold_model=True, conditioned_on_attained_age_at_landmark=True,
    lists_formed_within_each_fold_lot=True,
    code_refs=['vendor/use2.py:69 a = age0 + L + 1 (attained age at day-30 landmark, entry age of the selection fit)',
               'vendor/use2.py:73 H = END - L = 151 days (day 31..181)',
               'vendor/use2.py:101 each fold fits its own theta (incl. log sigma theta[-1])',
               'vendor/use2.py:120 r = lib.cond_risk(th, Bs, S["a"][te], S["H"]) with that fold theta',
               'vendor/lib.py:127-131 cond_risk = 1 - S(a + H)/S(a), s = exp(theta[-1])',
               'vendor/use2.py:154-162 (LISTFIX) each list is formed within one test fold (one fold model per lot)',
               'vendor/use1.py:78-81 Use 1 ranking score is -mu (location; ranking, not selection)'])
res['passed_reproduction'] = bool(max(v['max_abs_diff_vs_record'] for v in res['folds'].values()) < 1e-12)
res['runtime_s'] = round(time.time() - T0, 1); res['cpu_s'] = cpu()
dump('g2_drive_score.json', res)
print(json.dumps(res, indent=1))
