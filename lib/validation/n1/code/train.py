import json, os, time
import numpy as np
from common import *

assert not os.path.exists(os.path.join(CACHE, 'new_drives.parquet')), 'new cohort already built: training must come first'
os.makedirs(FROZEN, exist_ok=True)
log = Log(os.path.join(OUT, 'train.log'))
T0 = time.time()
tl = lambda a: [float(x) for x in np.asarray(a, float).ravel()]


def st_json(st):
    return {k: (v if k == 'kind' else ([bool(x) for x in v] if k == 'keep' else tl(v))) for k, v in st.items()}


D = old_cohort()
log('old cohort drives', len(D), 'failures', int(D.event.sum()), 'centres', D.dc0.value_counts().to_dict())
assert len(D) == 261014

use_record_panel()
S = use2.build(D, L, P['use2']['features'])
n = len(S['t']); X = np.hstack([S['Xc'], S['Xr']]); Xc = S['Xc']; w = np.ones(n)
log('use2 old candidates', n, 'events after day 30', int(S['e'].sum()), 'readout cols', S['rcols'])
cats2 = {'model0': sorted(S['D'].model0.unique()), 'mfr': sorted(S['D'].mfr.unique())}
U2 = dict(landmark=L, features='A', score_horizon_days=H_SCORE, cats=cats2, rcols=S['rcols'],
          n_train=n, events_train=int(S['e'].sum()), arms={})
specs = [('fed', X, np.arange(n), S['hold'], False), ('cfg', Xc, np.arange(n), S['hold'], False),
         ('pooled', X, np.arange(n), None, True)] + \
        [(f'one_{c}', X, np.where(S['hold'] == j)[0], None, True) for j, c in enumerate(CEN)]
for name, A, idx, holder, central in specs:
    t0 = time.time()
    h = None if holder is None else holder[idx]
    out, lam, Bs = use2.tuned(A[idx], A, S['t'][idx], S['e'][idx], S['a'][idx], w[idx], S['inner'][idx], h, central, FIXED)
    st = central_stats(A[idx], w[idx]) if central else fed_stats(A[idx], h, w[idx])
    Bf = apply_stats(st, A)
    assert np.array_equal(Bf, Bs), name
    r_tuned = lib.cond_risk(out['tuned'], Bf, S['a'], H_SCORE)
    U2['arms'][name] = dict(design='config' if name == 'cfg' else 'config+readouts', preprocessing=st['kind'],
                            federated=holder is not None, ridge=lam, theta=tl(out['tuned']), theta_fixed_ridge=tl(out['fixed']),
                            stats=st_json(st), n_train=int(len(idx)), events_train=int(S['e'][idx].sum()),
                            old_candidates_mean_risk=float(r_tuned.mean()))
    log(f'use2 {name}: n {len(idx)} events {int(S["e"][idx].sum())} ridge {lam} ({time.time() - t0:.0f} s)')
A, _, _ = lib.prep_fed(X, X, S['hold'])
th = lib.fit(lib.make_parts(A, S['t'], S['e'], S['a'], w, None), U2['arms']['fed']['ridge'])
U2['exact_fed_vs_pooled_same_prep_max_abs_theta'] = float(np.abs(th - np.array(U2['arms']['fed']['theta'])).max())
log('use2 exact fed vs pooled same prep', U2['exact_fed_vs_pooled_same_prep_max_abs_theta'])
json.dump(U2, open(os.path.join(FROZEN, 'use2_models.json'), 'w'), indent=1)

DD = 181
w = np.ones(len(D)); hold = pd.Categorical(D.dc0.values, categories=CEN).codes
_, e181 = use1.labels(D, DD)
assert np.array_equal(e181, D.event.values.astype(float))
U1 = dict(lam=LAM1, label_day=DD, chance_min_events=P['use1']['chance_min_events'], arms={})


def fit1(Dtr, wtr, holder):
    cats = use1.catalogue(Dtr, wtr, holder)
    A = use1.design(Dtr, cats)
    st = fed_stats(A, holder, wtr)
    As = apply_stats(st, A)
    assert np.array_equal(As, lib.prep_fed(A, A, holder, wtr)[0])
    t, e = use1.labels(Dtr, DD); info = {}
    th = lib.fit(lib.make_parts(As, t, e, Dtr.age0.values, wtr, holder), LAM1, log=info)
    mu_chk, th_chk, _ = use1.fit_arm(Dtr, wtr, Dtr.iloc[:50], DD, LAM1, holder=holder)
    assert np.array_equal(th, th_chk)
    return dict(cats=cats, stats=st_json(st), theta=tl(th), events_train=float((wtr * e).sum()), n_train=int(len(Dtr)),
                fit=info, chance=False)


U1['arms']['pooled'] = fit1(D, w, None)
U1['arms']['fed'] = fit1(D, w, hold)
U1['exact_fed_vs_pooled_max_abs_theta'] = float(np.abs(np.array(U1['arms']['fed']['theta']) - np.array(U1['arms']['pooled']['theta'])).max())
log('use1 pooled', U1['arms']['pooled']['fit'], 'events', U1['arms']['pooled']['events_train'], '| fed vs pooled', U1['exact_fed_vs_pooled_max_abs_theta'])
for j, c in enumerate(CEN):
    m = hold == j
    nev = float(e181[m].sum())
    if nev < U1['chance_min_events']:
        U1['arms'][f'one_{c}'] = dict(chance=True, events_train=nev, n_train=int(m.sum()))
    else:
        U1['arms'][f'one_{c}'] = fit1(D.iloc[np.where(m)[0]], w[m], None)
    log(f'use1 one_{c}: n {int(m.sum())} events {nev} chance {U1["arms"][f"one_{c}"]["chance"]}')
json.dump(U1, open(os.path.join(FROZEN, 'use1_models.json'), 'w'), indent=1, default=float)

BT2 = json.load(open(os.path.join(REC2, 'boot.json'))); BT1 = json.load(open(os.path.join(REC1, 'boot.json')))
c2 = {c: BT2['use2_b0.02'][f'one_{c}|tuned']['point'] for c in CEN}
c1 = {c: BT1['use1_dd90_harrell'][f'one_{c}']['point'] for c in CEN}
choices = dict(
    status='choices computed from the original-period cohort',
    recorded_protocol_sha256=recorded_protocol_hash(),
    best_centre_use2=max(c2, key=c2.get), best_centre_use2_record_captures_2pct=c2,
    best_centre_use2_source='drive_capture/fixed/out/eval/boot.json use2_b0.02 one_<c>|tuned point',
    best_centre_use1=max(c1, key=c1.get), best_centre_use1_record_C_dd90=c1,
    best_centre_use1_source='backblaze/out/eval/boot.json use1_dd90_harrell one_<c> point',
    use2_ridges={k: v['ridge'] for k, v in U2['arms'].items()},
    use1_chance={k: v['chance'] for k, v in U1['arms'].items()},
    old_cohort=dict(drives=len(D), failures=int(D.event.sum()), use2_candidates=n, use2_events_after_day30=int(S['e'].sum())),
    files={f: sha(os.path.join(FROZEN, f)) for f in sorted(os.listdir(FROZEN))},
    code={f: sha(os.path.join(HERE, f)) for f in ('common.py', 'train.py')})
json.dump(choices, open(os.path.join(N1, 'frozen_choices.json'), 'w'), indent=1)
log('best centres: use2', choices['best_centre_use2'], 'use1', choices['best_centre_use1'])
log('frozen files', choices['files'])
log('train done', round(time.time() - T0), 's')
