import os, sys, json, hashlib, glob
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); V3 = os.path.dirname(HERE)
CHK = os.path.dirname(V3); FULL = os.path.join(CHK, 'fullproc')
OUT = os.path.join(V3, 'out'); os.makedirs(OUT, exist_ok=True)
os.environ['C_OUT'] = OUT
sys.path.insert(0, os.path.join(FULL, 'code'))
SPEC = os.path.join(CHK, 'resampling.json')
with open(SPEC) as source:
    design = json.load(source)['delete_d']
G, B, NSPLIT = design['deletion_fraction'], design['draws'], design['splits']
R_FLEET, FLEET_SEED0, SEED_KEY = design['fleet_replicates'], design['first_fleet_seed'], design['seed_key']
sha_file = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()


def verify_vendor():
    bad = []
    for ln in open(os.path.join(V3, 'VENDOR.txt')):
        if ln.startswith('#') or '|' not in ln: continue
        rel, h = [x.strip() for x in ln.split('|')][:2]
        p = os.path.join(CHK, rel)
        if not os.path.exists(p) or sha_file(p) != h: bad.append(rel)
    if bad: raise SystemExit('REFUSED: frozen files changed or missing: ' + ', '.join(bad[:5]))
    return True


def code_sha(kind='truck'):
    h = hashlib.sha256()
    for p in [os.path.join(HERE, 'v143_common.py'), os.path.join(HERE, f'v143_{kind}.py')]: h.update(os.path.basename(p).encode()); h.update(open(p, 'rb').read())
    return h.hexdigest()


def manifest(kind, mode, i):
    return dict(spec_sha=sha_file(SPEC), code_sha=code_sha(kind), vendor_sha=sha_file(os.path.join(V3, 'VENDOR.txt')), kind=kind, mode=mode, i=int(i), g=G)


def key_of(m): return hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()


def draw_path(kind, mode, i):
    d = os.path.join(OUT, f'{kind}_{mode}'); os.makedirs(d, exist_ok=True); return os.path.join(d, f'draw{int(i):03d}.json')


def write_draw(kind, mode, i, payload):
    m = manifest(kind, mode, i); fp = draw_path(kind, mode, i); rec = dict(manifest=m, key=key_of(m), payload=payload)
    with open(fp + '.tmp', 'w') as f: json.dump(rec, f, default=float)
    os.replace(fp + '.tmp', fp); return fp


def read_draw(kind, mode, i, required=()):
    fp = draw_path(kind, mode, i)
    if not os.path.exists(fp): return None
    rec = json.load(open(fp))
    if rec['key'] != key_of(manifest(kind, mode, i)) or any(r not in rec['payload'] for r in required): return None
    return rec['payload']


def n_delete(n, g=G): return int(round(g * n))


def plan_truck(n, i):
    d = n_delete(n); drop = np.random.default_rng([SEED_KEY, int(i)]).choice(n, d, replace=False)
    keep = np.ones(n, bool); keep[drop] = False
    return dict(idx=np.where(keep)[0], d=d, m=int(n - d), s=float(np.sqrt((n - d) / d)))


def plan_drive(dc0, i):
    rng = np.random.default_rng([SEED_KEY, int(i)]); keep = np.ones(len(dc0), bool); dsum = 0
    for c in sorted(set(dc0)):
        ids = np.where(dc0 == c)[0]; d = n_delete(len(ids)); keep[rng.choice(ids, d, replace=False)] = False; dsum += d
    m = int(keep.sum())
    return dict(keep=keep, d=dsum, m=m, s=float(np.sqrt(m / dsum)))


Z = 1.959964


def interval(theta_n, T):
    T = np.asarray(T, float); T = T[~np.isnan(T)]; n = len(T)
    if n < 40: return dict(n_draws=int(n), too_few=True)
    # T holds rescaled delete-d deviations; reflect their quantiles around the full estimate.
    q = np.quantile(T, [0.025, 0.975], method='weibull'); lo, hi = theta_n - q[1], theta_n - q[0]; sd = float(T.std(ddof=1))
    return dict(n_draws=int(n), est=float(theta_n), CI=[float(lo), float(hi)], sd=sd, mean_T=float(T.mean()), mean_T_se=sd / np.sqrt(n), displacement_ratio=float(T.mean() / sd) if sd > 0 else float('nan'),
                N=[float(theta_n - Z * sd), float(theta_n + Z * sd)], resolved=bool(lo > 0 or hi < 0), clamped=False)


def mc_flag(theta_n, T, nboot=2000, seed=41):
    T = np.asarray(T, float); T = T[~np.isnan(T)]; rng = np.random.default_rng(seed); E = np.empty((nboot, 2))
    for b in range(nboot):
        q = np.quantile(T[rng.integers(0, len(T), len(T))], [0.025, 0.975], method='weibull'); E[b] = [theta_n - q[1], theta_n - q[0]]
    se = E.std(0, ddof=1); iv = interval(theta_n, T)['CI']; j = 0 if abs(iv[0]) < abs(iv[1]) else 1
    return dict(flag=bool(abs(iv[j]) < 2 * se[j]), endpoint_se=se.tolist())
