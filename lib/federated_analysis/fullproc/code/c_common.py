import os, sys, json, hashlib, glob
import numpy as np
from pathlib import Path
if "fleetpaths" not in sys.modules:
    project = next(parent for parent in Path(__file__).resolve().parents if (parent / "scripts" / "fleetpaths.py").is_file())
    sys.path.insert(0, str(project / "scripts"))
import fleetpaths


HERE = os.path.dirname(os.path.abspath(__file__)); FULL = os.path.dirname(HERE)
J = os.path.dirname(os.path.dirname(FULL))
OUT = os.environ.get('C_OUT', os.path.join(FULL, 'out')); LOGS = os.path.join(FULL, 'logs')
for _d in (OUT, LOGS): os.makedirs(_d, exist_ok=True)
RECORD_OUT = Path(FULL) / 'out'
SPEC = Path(FULL).parent / 'resampling.json'
DESIGN = json.loads(SPEC.read_text())['full_procedure']
FREEZE_FILE = os.path.join(FULL, 'FREEZE_DONE')
B_TRUCK, B_DRIVE = DESIGN['truck_draws'], DESIGN['drive_draws']
K_SPLITS = DESIGN['splits']
sha_file = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()


def require_freeze(what):
    if not os.path.exists(FREEZE_FILE):
        raise SystemExit(f'{what} requires the protocol freeze marker at {FREEZE_FILE}.')


def truck_seeds(i, k=0):
    return dict(resample=[77, int(i)], fleet=5000 + int(i), fold=100 + int(i) + 1000 * int(k))


def drive_seeds(i):
    return dict(weights=[77, int(i)], salt=f'fp{int(i)}')


def code_sha():
    h = hashlib.sha256()
    for p in sorted(glob.glob(os.path.join(HERE, '*.py'))):
        if os.path.basename(p).startswith(('gate', 'test_')): continue
        h.update(os.path.basename(p).encode()); h.update(open(p, 'rb').read())
    return h.hexdigest()


def manifest(cohort, mode, i, k=None):
    m = dict(protocol_sha=sha_file(SPEC),
             vendor_sha=sha_file(os.path.join(FULL, 'VENDOR.txt')), code_sha=code_sha(), cohort=cohort, mode=mode, i=int(i))
    if k is not None: m['k'] = int(k)
    return m


def key_of(m): return hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()


def draw_path(cohort, mode, i):
    d = os.path.join(OUT, f'{cohort}_{mode}'); os.makedirs(d, exist_ok=True)
    return os.path.join(d, f'draw{int(i):03d}.json')


def write_draw(cohort, mode, i, payload, k=None):
    m = manifest(cohort, mode, i, k); fp = draw_path(cohort, mode, i)
    rec = dict(manifest=m, key=key_of(m), payload=payload)
    with open(fp + '.tmp', 'w') as f: json.dump(rec, f)
    os.replace(fp + '.tmp', fp); return fp


def read_draw(cohort, mode, i, required=()):
    fp = draw_path(cohort, mode, i)
    if not os.path.exists(fp): return None
    rec = json.load(open(fp))
    if rec['manifest'].get('i') != int(i) or rec['key'] != key_of(manifest(cohort, mode, i, rec['manifest'].get('k'))): return None
    if any(r not in rec['payload'] for r in required): return None
    return rec['payload']


def primary_anchor(cohort, i):
    path = RECORD_OUT / f'{cohort}_primary' / f'draw{i:03d}.json'
    if not path.is_file():
        raise FileNotFoundError(f'Missing anchor {path}. Generate the anchors with scripts/19_resampling_inputs.py.')
    record = json.loads(path.read_text())
    design = manifest(cohort, 'primary', i)
    if record['manifest'] != design or record['key'] != key_of(design):
        raise ValueError(f'Anchor {path} was made with different code or resampling settings')
    return record['payload']


class FitFailed(Exception):
    pass


ATTEMPTS = []
COUNT = dict(fits=0, retried=0, failed=0, accepted_abnormal=0)
GRAD_TOL = 1e-6
RUNG1_ONLY = False
CTX_FIT = {}
NONCONV = []


def ladder(run, theta_cold, theta0, maxiter, tag):
    rungs = [(1, theta0 if theta0 is not None else theta_cold, maxiter), (2, theta_cold, maxiter), (3, theta_cold, 5 * maxiter)]
    last = None
    if RUNG1_ONLY:
        r = run(rungs[0][1], maxiter); gmax = float(np.abs(r.jac).max()) if getattr(r, 'jac', None) is not None else float('inf')
        finite = bool(np.isfinite(r.x).all()) and bool(np.isfinite(r.fun)); conv = bool(r.success) or (finite and gmax <= GRAD_TOL)
        COUNT['fits'] += 1
        if not conv or not bool(r.success):
            NONCONV.append(dict(CTX_FIT, tag=tag, converged_by_rule=bool(conv), success=bool(r.success), nit=int(r.nit), maxiter=maxiter, max_abs_grad=gmax, msg=str(r.message)))
            COUNT['failed' if not conv else 'accepted_abnormal'] += 1
        return r
    for rung, th0, mi in rungs:
        if rung == 2 and theta0 is None: continue
        r = run(th0, mi); gmax = float(np.abs(r.jac).max()) if getattr(r, 'jac', None) is not None else float('inf')
        finite = bool(np.isfinite(r.x).all()) and bool(np.isfinite(r.fun))
        conv = bool(r.success) or (finite and gmax <= GRAD_TOL)
        ok = finite and conv; abnormal = ok and not bool(r.success)
        if rung > 1 or not ok or abnormal:
            ATTEMPTS.append(dict(tag=tag, rung=rung, success=bool(r.success), ok=ok, accepted_abnormal=abnormal, nit=int(r.nit), maxiter=mi, fun=float(r.fun),
                                 msg=str(r.message), max_abs_grad=gmax))
        last = r
        if ok:
            COUNT['fits'] += 1; COUNT['retried'] += int(rung > 1); COUNT['accepted_abnormal'] += int(abnormal)
            return r
    COUNT['fits'] += 1; COUNT['failed'] += 1
    raise FitFailed(f'{tag}: failed after rung 3 (success={last.success}, msg={last.message})')


def flush_attempts(path=None, note=''):
    import csv
    path = path or os.path.join(OUT, 'fit_attempts.csv'); new = not os.path.exists(path)
    cols = ['note', 'tag', 'rung', 'success', 'ok', 'accepted_abnormal', 'nit', 'maxiter', 'fun', 'msg', 'max_abs_grad']
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        if new: w.writeheader()
        for a in ATTEMPTS: w.writerow(dict(a, note=note))


def flush_nonconv(path=None, note=''):
    import csv
    path = path or os.path.join(OUT, 'nonconverged_stored_fits.csv')
    if not NONCONV: return
    new = not os.path.exists(path)
    cols = ['note', 'draw', 'k', 'seed', 'fold', 'arm', 'fleet', 'tag', 'converged_by_rule', 'success', 'nit', 'maxiter', 'max_abs_grad', 'msg']
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        if new: w.writeheader()
        for a in NONCONV: w.writerow(dict(a, note=note))
