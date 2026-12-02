import os, sys, json, hashlib, time
sys.dont_write_bytecode = True
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
HERE = os.path.dirname(os.path.abspath(__file__)); FS = os.path.dirname(HERE)
V141 = os.path.dirname(FS); FULL = os.path.join(V141, 'fullproc'); FULLCODE = os.path.join(FULL, 'code')
os.environ.setdefault('C_OUT', os.path.join(FS, 'out', '_scratch'))
sys.path.insert(0, FULLCODE)
import numpy as np
import c_common as C
import c_truck_lib as TL
L, Hn, Q = TL.L, TL.Hn, TL.Q

with open(C.SPEC) as source:
    design = json.load(source)['fleet_sweep']
B_DRAWS, K_SPLITS = design['draws'], design['splits']
QUOTA = L.B0
N_FULL_K5 = 3140

SETTINGS = {
    'rK2':       dict(kind='random', K=2,  q=1.0),
    'rK5':       dict(kind='random', K=5,  q=1.0),
    'rK10':      dict(kind='random', K=10, q=1.0),
    'rK20':      dict(kind='random', K=20, q=1.0),
    'rK5_n800':  dict(kind='random', K=5,  q=800.0 / N_FULL_K5),
    'rK5_n1570': dict(kind='random', K=5,  q=0.5),
    'niK5':      dict(kind='blocks', K=5,  q=1.0),
    'niK10':     dict(kind='blocks', K=10, q=1.0),
    'cfg4':      dict(kind='spec3',  K=4,  q=1.0),
}
PRIMARY_NEW = ['rK2', 'rK5', 'rK20', 'rK5_n800', 'rK5_n1570', 'niK5', 'niK10']
STORED = ['rK10', 'cfg4']


def seeds(i, k=0):
    return dict(resample=[77, int(i)], fleet=5000 + int(i), thin=[66, int(i)], fold=100 + int(i) + 1000 * int(k))


def block_labels(fs_code, spec1_code, vids, K):
    # Non-random fleets are near-equal contiguous blocks after sorting by specification, then ID.
    n = len(vids); o = np.lexsort((np.asarray(vids), np.asarray(spec1_code), np.asarray(fs_code)))
    lab = np.empty(n, int); lab[o] = (np.arange(n) * K) // n
    return lab


def partition(D, i, name, spec1_code=None):
    s = SETTINGS[name]; n = D['n']; K = s['K']; sd = seeds(i)
    if s['kind'] == 'random': fleet = Hn.random_fleets(n, K, sd['fleet'])
    elif s['kind'] == 'spec3': fleet = np.asarray(D['fs']).copy()
    else:
        assert spec1_code is not None; fleet = block_labels(D['fs'], spec1_code, D['vids'], K)
    member = np.ones(n, bool) if s['q'] >= 1.0 else (np.random.default_rng(sd['thin']).random(n) < s['q'])
    return fleet, member, K


def crossfit_sweep(A, T, E, fold, inn, fleet, member, K):
    m = len(T); mu_f = np.full(m, np.nan); sg_f = np.full(m, np.nan); mu_s = np.full((m, K), np.nan); sg_s = np.full((m, K), np.nan)
    lam_f = np.full(5, np.nan); lam_s = np.full((5, K), np.nan)
    TL.set_labels([])
    for f in range(5):
        tr, te = (fold != f) & member, fold == f
        C.CTX_FIT.update(fold=f, arm='fed70', fleet=None)
        mu, sg, lam = TL.tuned_g2_strict(A[tr], T[tr], E[tr], inn[tr], A[te], fleet=fleet[tr])
        mu_f[te] = mu; sg_f[te] = sg; lam_f[f] = lam
        for j in range(K):
            mj = tr & (fleet == j)
            C.CTX_FIT.update(fold=f, arm='single70', fleet=j)
            mu, sg, lam = TL.tuned_g2_strict(A[mj], T[mj], E[mj], inn[mj], A[te])
            mu_s[te, j] = mu; sg_s[te, j] = sg; lam_s[f, j] = lam
    return mu_f, sg_f, mu_s, sg_s, lam_f, lam_s


def cap25(S, mu, sg, ones):
    if np.isnan(mu).any() or np.isnan(sg).any(): return float('nan')
    return float(L.cap_list(S, -L.cond_p(mu, sg), ones))


def sweep_split(D, i, k, idx, fleet_o, member_o, K, name=''):
    n = D['n']; fs_ = seeds(i, k)['fold']; t0 = time.time()
    TL.CTX.update(i=i, k=k); C.CTX_FIT.update(draw=i, k=k, seed=fs_); del TL.INADM[:]; n_fail0 = len(TL.FAILS)
    fo = Hn.folds(n, fs_)[idx]; inn = Hn.inner_folds(n, fs_, L.P['seeds']['inner_base'])[idx]
    A, T, E = D['A70'][idx], D['T'][idx], D['E'][idx]; fleet, member = fleet_o[idx], member_o[idx]
    mu_f, sg_f, mu_s, sg_s, lam_f, lam_s = crossfit_sweep(A, T, E, fo, inn, fleet, member, K)
    S = Hn.Surv(T, E); ones = np.ones(len(T))
    cf = cap25(S, mu_f, sg_f, ones); cs = [cap25(S, mu_s[:, j], sg_s[:, j], ones) for j in range(K)]
    nz = np.isnan(cs).any()
    bigr = int(np.argmax(np.bincount(fleet_o[member_o], minlength=K)))
    return dict(k=int(k), fold_seed=int(fs_), fed=cf, singles=[float(x) for x in cs], single_mean=float('nan') if nz else float(np.mean(cs)),
                single_largest=float(cs[bigr]), largest=bigr,
                gain=float('nan') if (nz or np.isnan(cf)) else float(cf - np.mean(cs)),
                lam_fed=[float(x) for x in lam_f], lam_single=[[float(x) for x in r] for r in lam_s],
                fleet_trucks_train_pool=[int(x) for x in np.bincount(fleet[member], minlength=K)],
                fleet_events_train_pool=[int(x) for x in np.bincount(fleet[member], weights=E[member], minlength=K)],
                inadmissible=[dict(d) for d in TL.INADM], unavailable=[dict(f) for f in TL.FAILS[n_fail0:]], sec=time.time() - t0)


def run_setting(D, i, name, ks=range(K_SPLITS), idx=None, spec1_code=None):
    t0 = time.time(); n = D['n']
    if idx is None: idx = np.sort(np.random.default_rng(seeds(i)['resample']).integers(0, n, n))
    fleet_o, member_o, K = partition(D, i, name, spec1_code)
    nf0 = dict(C.COUNT); sp = [sweep_split(D, i, k, idx, fleet_o, member_o, K, name) for k in ks]
    return dict(i=int(i), setting=name, K=K, q=SETTINGS[name]['q'], n_unique=int(len(np.unique(idx))), members=int(member_o.sum()),
                fleet_sizes=[int(x) for x in np.bincount(fleet_o[member_o], minlength=K)], splits=sp,
                fit_counts={a: C.COUNT[a] - nf0[a] for a in C.COUNT}, n_unavailable_cells=int(sum(len(s['unavailable']) for s in sp)), sec=time.time() - t0)


def load_data():
    import pandas as pd
    D = Q.load()
    sp = pd.read_parquet(os.path.join(L.T6, 'data', 'specs.parquet')).set_index('vehicle_id').loc[D['vids']]
    spec1 = pd.factorize(sp['Spec_1'].astype(str), sort=True)[0]
    return D, spec1


def sha_file(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def code_sha():
    h = hashlib.sha256()
    for p in sorted(os.listdir(HERE)):
        if p.endswith('.py') and not p.startswith(('test_', 'gate')): h.update(p.encode()); h.update(open(os.path.join(HERE, p), 'rb').read())
    return h.hexdigest()


def spec_path(): return C.SPEC


def manifest(mode, name, i):
    return dict(spec_sha=sha_file(spec_path()), vendor_sha=sha_file(os.path.join(FS, 'VENDOR.txt')), code_sha=code_sha(), mode=mode, setting=name, i=int(i))


def key_of(m): return hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()


def draw_path(mode, name, i):
    d = os.path.join(FS, 'out', f'{mode}_{name}'); os.makedirs(d, exist_ok=True)
    return os.path.join(d, f'draw{int(i):03d}.json')


def write_draw(mode, name, i, payload):
    m = manifest(mode, name, i); fp = draw_path(mode, name, i)
    with open(fp + '.tmp', 'w') as f: json.dump(dict(manifest=m, key=key_of(m), payload=payload), f)
    os.replace(fp + '.tmp', fp); return fp


def read_draw(mode, name, i):
    fp = draw_path(mode, name, i)
    if not os.path.exists(fp): return None
    rec = json.load(open(fp))
    return rec['payload'] if rec['key'] == key_of(manifest(mode, name, i)) else None


FREEZE_FILE = os.path.join(FS, 'FREEZE_DONE')


def require_freeze(what):
    if not os.path.exists(FREEZE_FILE):
        raise SystemExit(f'REFUSED: {what} needs {FREEZE_FILE} (protocol freeze required). Pilot and gates only.')
