import json, os, glob
import numpy as np, pandas as pd
import lib, use1
from data import drives

CEN = use1.CENTRES
Z = 1.959964


def main(D, P, OUT):
    BT = json.load(open(os.path.join(OUT, 'boot.json')))
    meta = json.load(open(os.path.join(OUT, 'point_meta.json')))
    draws = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, 'refit', 'draw*.json')))]
    U1, U2, TOL = P['use1'], P['use2'], P['tolerances']
    rows = []

    def b1(dd, arm, kind='harrell'):
        x = BT[f'use1_dd{dd}_{kind}'][arm]; return x['point'], np.array(x['boot'])

    def b2(arm, b=U2['budget_primary']):
        x = BT[f'use2_b{b}'][arm]; return x['point'], np.array(x['boot'])

    def avg(getter, arms):
        ps, bs = zip(*[getter(a) for a in arms]); return float(np.mean(ps)), np.mean(bs, axis=0)

    def r1(arm):
        return np.array([d['use1'][arm] for d in draws])

    def r2(arm, b=U2['budget_primary']):
        return np.array([d['use2'][str(b)][arm] for d in draws])

    def add(id_, label, status, est, boot=None, refit=None, record='fixed', rule=None, a_val=None, c_val=None, unit='C'):
        row = dict(id=id_, label=label, status=status, estimate=float(est), unit=unit)
        if a_val is not None:
            row['first'] = float(a_val); row['second'] = float(c_val)
        if boot is not None:
            row['range_fixed'] = lib.ci(boot)
        if refit is not None and len(refit) > 1:
            sd = float(np.nanstd(refit, ddof=1)); row['range_refit_sd'] = [est - Z * sd, est + Z * sd]
            row['range_refit_pct'] = lib.ci(refit); row['refit_draws'] = int(np.isfinite(refit).sum())
        rec = row.get('range_refit_sd') if record == 'refit' else row.get('range_fixed')
        row['range_of_record'] = rec; row['record'] = record
        if rule is not None and rec is not None:
            row['verdict'] = rule(est, rec)
        rows.append(row); return row

    above = lambda e, r: 'passed' if r[0] > 0 else 'not passed'

    dd0 = U1['primary_day']
    chance = {c: sum(1 for l in meta[f'use1_dd{dd0}']['log'] if l.get('arm') == f'one_{c}' and l.get('chance')) for c in CEN}
    fitted = [c for c in CEN if chance[c] == 0]
    for dd in U1['decision_days']:
        st = 'pre-registered' if dd == dd0 else 'described'
        pp, pb = b1(dd, 'pooled'); op, ob = avg(lambda a: b1(dd, a), [f'one_{c}' for c in CEN])
        rf = (r1('pooled') - np.mean([r1(f'one_{c}') for c in CEN], axis=0)) if (dd == dd0 and draws) else None
        add(f'H1_dd{dd}' if dd == dd0 else f'U1_pool_vs_one_dd{dd}', f'Use 1, dd {dd}: pooled - average single centre (Harrell C, age scale)',
            st, pp - op, pb - ob, rf, rule=above if dd == dd0 else None, a_val=pp, c_val=op)
        up, ub = b1(dd, 'pooled', 'uno'); uop, uob = avg(lambda a: b1(dd, a, 'uno'), [f'one_{c}' for c in CEN])
        add(f'U1_uno_dd{dd}', f'Use 1, dd {dd}: pooled - average single centre (Uno-type C)', 'described', up - uop, ub - uob, a_val=up, c_val=uop)
        fp, fb = b1(dd, 'fin')
        add(f'U1_S2_fin_dd{dd}', f'Use 1, dd {dd}: pooled - finished only', 'pre-registered' if dd == dd0 else 'described',
            pp - fp, pb - fb, rule=above if dd == dd0 else None, a_val=pp, c_val=fp)
        cp, cb = b1(dd, 'clf')
        def same(e, r): return 'same ranking' if (r[0] >= -TOL['use1_pooled_vs_classifier_same_ranking'] and r[1] <= TOL['use1_pooled_vs_classifier_same_ranking']) else ('censored likelihood ranks better' if r[0] > 0 else ('classifier ranks better' if r[1] < 0 else 'undecided'))
        add(f'U1_S3_clf_dd{dd}', f'Use 1, dd {dd}: pooled - classifier', 'pre-registered' if dd == dd0 else 'described',
            pp - cp, pb - cb, rule=same if dd == dd0 else None, a_val=pp, c_val=cp)
        smp, smb = avg(lambda a: b1(dd, a), [f'sm_{c}' for c in CEN])
        rfs = (np.mean([r1(f'sm_{c}') - r1(f'one_{c}') for c in CEN], axis=0)) if (dd == dd0 and draws) else None
        rfq = (r1('pooled') - np.mean([r1(f'sm_{c}') for c in CEN], axis=0)) if (dd == dd0 and draws) else None
        add(f'U1_S5_size_dd{dd}', f'Use 1, dd {dd}: size-matched - own centre (coverage at equal size)', 'pre-registered' if dd == dd0 else 'described',
            smp - op, smb - ob, rfs, rule=(lambda e, r: 'coverage gain' if r[0] > 0 else 'no coverage gain shown') if dd == dd0 else None, a_val=smp, c_val=op)
        add(f'U1_S5_qty_dd{dd}', f'Use 1, dd {dd}: pooled - size-matched (more drives)', 'pre-registered' if dd == dd0 else 'described',
            pp - smp, pb - smb, rfq, rule=(lambda e, r: 'volume adds' if r[0] > 0 else 'no volume gain shown') if dd == dd0 else None, a_val=pp, c_val=smp)
        tp, tb = avg(lambda a: b1(dd, a), [f'onet_{c}' for c in CEN])
        add(f'U1_S6_tuned_dd{dd}', f'Use 1, dd {dd}: pooled - average single centre with own ridge', 'pre-registered' if dd == dd0 else 'described',
            pp - tp, pb - tb, rule=above if dd == dd0 else None, a_val=pp, c_val=tp)
        best = max(CEN, key=lambda c: b1(dd, f'one_{c}')[0]); bp, bb = b1(dd, f'one_{best}')
        add(f'U1_S1_best_dd{dd}', f'Use 1, dd {dd}: pooled - best single centre ({best}, picked on evaluation drives)', 'described', pp - bp, pb - bb, a_val=pp, c_val=bp)
        if fitted:
            fp2, fb2 = avg(lambda a: b1(dd, a), [f'one_{c}' for c in fitted])
            add(f'U1_fitted_dd{dd}', f'Use 1, dd {dd}: pooled - average of centres fitted in every fold ({",".join(fitted)})', 'described', pp - fp2, pb - fb2, a_val=pp, c_val=fp2)
        for c in CEN:
            x, xb = b1(dd, f'one_{c}'); s, sb = b1(dd, f'sm_{c}')
            add(f'U1_centre_{c}_dd{dd}', f'Use 1, dd {dd}: pooled - centre {c} alone', 'described', pp - x, pb - xb, a_val=pp, c_val=x)
            add(f'U1_smc_{c}_dd{dd}', f'Use 1, dd {dd}: size-matched - centre {c} alone', 'described', s - x, sb - xb, a_val=s, c_val=x)
        fx, fxb = b1(dd, 'fed')
        add(f'U1_S4_fed_dd{dd}', f'Use 1, dd {dd}: federated - pooled C', 'pre-registered' if dd == dd0 else 'described', fx - pp, fxb - pb,
            rule=(lambda e, r: 'passed' if abs(e) <= TOL['fed_vs_pooled_same_prep_C'] else 'not passed') if dd == dd0 else None, a_val=fx, c_val=pp)
    b0 = U2['budget_primary']
    for b in U2['budgets']:
        st = 'pre-registered' if b == b0 else 'described'
        fp, fb = b2('fed|tuned', b); op, ob = avg(lambda a: b2(a, b), [f'one_{c}|tuned' for c in CEN])
        rf = (r2('fed|tuned', b) - np.mean([r2(f'one_{c}|tuned', b) for c in CEN], axis=0)) if draws else None
        add(f'H2_b{b}' if b == b0 else f'U2_fed_vs_one_b{b}', f'Use 2, budget {b:.0%}: federated - average single centre (capture)', st,
            fp - op, fb - ob, rf, record='refit', rule=above if b == b0 else None, a_val=fp, c_val=op, unit='capture')
        cp, cb = b2('cfg|tuned', b); rfc = (r2('fed|tuned', b) - r2('cfg|tuned', b)) if draws else None
        add(f'U2_S1_readouts_b{b}', f'Use 2, budget {b:.0%}: readouts - model identity only', st, fp - cp, fb - cb, rfc, record='refit',
            rule=above if b == b0 else None, a_val=fp, c_val=cp, unit='capture')
        pp, pb = b2('pooled|tuned', b); rfp = (r2('fed|tuned', b) - r2('pooled|tuned', b)) if draws else None
        tol = TOL['use2_fed_vs_pooled_own_prep_capture']
        add(f'U2_S2_pooled_b{b}', f'Use 2, budget {b:.0%}: federated - pooled (each own preprocessing and ridge)', st, fp - pp, fb - pb, rfp, record='refit',
            rule=(lambda e, r: 'passed' if (r[0] >= -tol and r[1] <= tol) else 'not passed') if b == b0 else None, a_val=fp, c_val=pp, unit='capture')
        smp, smb = avg(lambda a: b2(a, b), [f'sm_{c}|tuned' for c in CEN])
        rfs = np.mean([r2(f'sm_{c}|tuned', b) - r2(f'one_{c}|tuned', b) for c in CEN], axis=0) if draws else None
        rfq = (r2('fed|tuned', b) - np.mean([r2(f'sm_{c}|tuned', b) for c in CEN], axis=0)) if draws else None
        add(f'U2_S3_size_b{b}', f'Use 2, budget {b:.0%}: size-matched - own centre', st, smp - op, smb - ob, rfs, record='refit',
            rule=(lambda e, r: 'coverage gain' if r[0] > 0 else 'no coverage gain shown') if b == b0 else None, a_val=smp, c_val=op, unit='capture')
        add(f'U2_S3_qty_b{b}', f'Use 2, budget {b:.0%}: federated - size-matched', st, fp - smp, fb - smb, rfq, record='refit',
            rule=(lambda e, r: 'volume adds' if r[0] > 0 else 'no volume gain shown') if b == b0 else None, a_val=fp, c_val=smp, unit='capture')
        fxp, fxb = b2('fed|fixed', b); oxp, oxb = avg(lambda a: b2(a, b), [f'one_{c}|fixed' for c in CEN])
        rfx = (r2('fed|fixed', b) - np.mean([r2(f'one_{c}|fixed', b) for c in CEN], axis=0)) if draws else None
        add(f'U2_fixed_fed_vs_one_b{b}', f'Use 2, budget {b:.0%}, fixed ridge {U2["fixed_ridge"]}: federated - average single centre', 'described',
            fxp - oxp, fxb - oxb, rfx, record='refit', a_val=fxp, c_val=oxp, unit='capture')
        cxp, cxb = b2('cfg|fixed', b)
        add(f'U2_fixed_readouts_b{b}', f'Use 2, budget {b:.0%}, fixed ridge: readouts - model identity only', 'described', fxp - cxp, fxb - cxb,
            a_val=fxp, c_val=cxp, unit='capture')
        best = max(CEN, key=lambda c: b2(f'one_{c}|tuned', b)[0]); bp, bb = b2(f'one_{best}|tuned', b)
        add(f'U2_best_b{b}', f'Use 2, budget {b:.0%}: federated - best single centre ({best}, picked on evaluation drives)', 'described',
            fp - bp, fb - bb, a_val=fp, c_val=bp, unit='capture')
        sp, sb = b2('pooledsameprep|tuned', b)
        add(f'U2_S2exact_b{b}', f'Use 2, budget {b:.0%}: federated - pooled with the same preprocessing and ridge', st, fp - sp, fb - sb,
            rule=(lambda e, r: 'passed' if abs(e) <= 0.001 else 'not passed') if b == b0 else None, a_val=fp, c_val=sp, unit='capture')
        for c in CEN:
            x, xb = b2(f'one_{c}|tuned', b); s, sbb = b2(f'sm_{c}|tuned', b)
            add(f'U2_centre_{c}_b{b}', f'Use 2, budget {b:.0%}: federated - centre {c} forecast on all drives', 'described', fp - x, fb - xb,
                a_val=fp, c_val=x, unit='capture')
            add(f'U2_smc_{c}_b{b}', f'Use 2, budget {b:.0%}: size-matched - centre {c}', 'described', s - x, sbb - xb, a_val=s, c_val=x, unit='capture')
    for c in CEN:
        x = BT[f'use2_within_{c}']; fp, fb = x['fed|tuned']['point'], np.array(x['fed|tuned']['boot'])
        op, ob = x[f'one_{c}|tuned']['point'], np.array(x[f'one_{c}|tuned']['boot'])
        add(f'U2_within_{c}', f'Use 2, 2% list within centre {c}\'s own drives: federated - own forecast', 'described', fp - op, fb - ob,
            a_val=fp, c_val=op, unit='capture')
    cal = BT['use2_calibration']
    lo, hi = TOL['calibration_range']
    add('U2_S4_calibration', 'Use 2: observed / expected failures by day 181, federated forecast', 'pre-registered', cal['point'], np.array(cal['boot']),
        rule=lambda e, r: 'passed' if lo <= e <= hi else 'not passed', unit='ratio')
    exact = dict(use1_max_abs_theta=max(meta[f'use1_dd{dd}']['max_abs_theta_diff'] for dd in U1['decision_days']),
                 use2_max_abs_theta=max(v['max_abs_theta_diff'] for v in meta['use2']['exact_fed'].values()))
    out = dict(rows=rows, exact=exact, calibration=cal | {'boot': None}, ipcw=BT['use2_ipcw'], worstcase=BT['use2_worstcase'],
               leak_probe=BT['use2_leak_probe'], n_refit_draws=len(draws), chance_folds_dd_primary=chance,
               ridge_use2=meta['use2']['lams'], ridge_use1_onetuned=meta[f'use1_dd{dd0}']['lam_one'],
               counts=counts(D, P), plain=plain(BT, P))
    json.dump(out, open(os.path.join(OUT, 'results.json'), 'w'), indent=1, default=float)
    with open(os.path.join(OUT, 'results.txt'), 'w') as f:
        for r in rows:
            rr = r.get('range_of_record'); rr = f'[{rr[0]:+.4f}, {rr[1]:+.4f}]' if rr else ''
            f.write(f"{r['id']:28s} {r['status']:15s} est {r['estimate']:+.4f} {rr} {r.get('verdict', '')} | "
                    f"{r.get('first', float('nan')):.4f} vs {r.get('second', float('nan')):.4f} | {r['label']}\n")
        f.write(json.dumps(dict(exact=exact, ipcw=BT['use2_ipcw'], worstcase=BT['use2_worstcase'], leak=BT['use2_leak_probe'],
                                chance=chance, plain=out['plain'], n_refit=len(draws)), indent=1, default=float))
    print(open(os.path.join(OUT, 'results.txt')).read())


def counts(D, P):
    L = P['use2']['landmark']; dd = P['use1']['primary_day']
    g = D.assign(fail=D.event.eq(1), left=(D.event.eq(0) & (D.last_day < 181)), running=(D.event.eq(0) & (D.last_day >= 181)),
                 fail_by_dd=(D.event.eq(1) & (D.exit_day <= dd)),
                 cand=(((D.event == 0) & (D.last_day >= L)) | ((D.event == 1) & (D.exit_day > L))),
                 fail_after_L=(D.event.eq(1) & (D.exit_day > L)))
    t = g.groupby('dc0')[['fail', 'left', 'running', 'fail_by_dd', 'cand', 'fail_after_L']].sum()
    t.insert(0, 'drives', g.groupby('dc0').size()); t.insert(1, 'models', g.groupby('dc0').model0.nunique())
    t.loc['all'] = t.sum(); t.loc['all', 'models'] = g.model0.nunique()
    return t.astype(int).reset_index().to_dict(orient='records')


def plain(BT, P):
    b = P['use2']['budget_primary']; F = BT['use2_calibration']['km_incidence']; out = dict(km_incidence=F, per1000_failures=1000 * F)
    for k in ('fed|tuned', 'cfg|tuned', 'pooled|tuned'):
        cap = BT[f'use2_b{b}'][k]['point']; caught = cap * 1000 * F
        out[k] = dict(capture=cap, caught_per1000=caught, replacements_per_caught=1000 * b / caught)
    caps = [BT[f'use2_b{b}'][f'one_{c}|tuned']['point'] for c in CEN]
    cap = float(np.mean(caps)); out['one_avg'] = dict(capture=cap, caught_per1000=cap * 1000 * F, replacements_per_caught=1000 * b / (cap * 1000 * F))
    out['random'] = dict(capture=b, caught_per1000=b * 1000 * F, replacements_per_caught=1 / F)
    return out
