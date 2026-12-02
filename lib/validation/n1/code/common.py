import json, os, sys, hashlib
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
N1 = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(N1))
V = os.path.join(N1, 'vendor')
sys.path.insert(0, V)
import lib, use1, use2

P = json.load(open(os.path.join(V, 'settings.json')))
CEN = use1.CENTRES
REC_CACHE = os.path.join(ROOT, 'backblaze', 'cache')
REC1 = os.path.join(ROOT, 'backblaze', 'out', 'eval')
REC2 = os.path.join(ROOT, 'drive_capture', 'fixed', 'out', 'eval')
FROZEN = os.path.join(N1, 'frozen')
CACHE = os.path.join(N1, 'cache')
OUT = os.path.join(N1, 'out')
L = P['use2']['landmark']
LAM1 = P['use1']['lam']
GRID = P['use2']['grid']
FIXED = P['use2']['fixed_ridge']
H_SCORE = 151.0


def sha(p):
    with open(p, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def recorded_protocol_hash():
    with open(os.path.join(os.path.dirname(N1), 'FROZEN.txt')) as manifest:
        for line in manifest:
            fields = line.split()
            if len(fields) == 2 and fields[1] == 'protocol.md':
                return fields[0]
    raise ValueError("Missing validation protocol identifier in FROZEN.txt")


def load_record_drives(role):
    d = pd.read_parquet(os.path.join(REC_CACHE, f'drives_{role}.parquet'))
    return d[d.age0.notna()].reset_index(drop=True)


def old_cohort():
    D = pd.concat([load_record_drives('dev'), load_record_drives('eval')], ignore_index=True)
    D = D[D.poh0.notna()]
    return D.sort_values('serial_number').reset_index(drop=True)


def panel_from(path):
    def panel(serials, max_day):
        p = pd.read_parquet(path)
        p = p[(p.day <= max_day) & p.serial_number.isin(set(serials))]
        return p
    return panel


def use_record_panel():
    use2.panel = panel_from(os.path.join(REC_CACHE, 'panel_d0_60.parquet'))


def use_new_panel():
    use2.panel = panel_from(os.path.join(CACHE, 'new_panel_d0_30.parquet'))


def fed_stats(A, holder, w=None):
    if w is None:
        w = np.ones(len(A))
    hs = np.zeros(len(A), int) if holder is None else holder
    cnt = np.zeros(A.shape[1]); s1 = np.zeros(A.shape[1]); s2 = np.zeros(A.shape[1])
    for j in np.unique(hs):
        q = A[hs == j]; ww = w[hs == j][:, None]; ok = ~np.isnan(q)
        cnt += (ok * ww).sum(0); s1 += np.nansum(q * ww, 0); s2 += np.nansum(q * q * ww, 0)
    mu = s1 / np.maximum(cnt, 1e-12); var = s2 / np.maximum(cnt, 1e-12) - mu ** 2
    keep = (var > 1e-10) & (cnt > 0)
    sd = np.sqrt(np.where(keep, var, 1))
    return dict(kind='fed', mu=mu, sd=sd, keep=keep)


def central_stats(A, w=None):
    if w is None:
        w = np.ones(len(A))
    med = np.array([np.nanmedian(A[:, j]) if np.isfinite(A[:, j]).any() else 0.0 for j in range(A.shape[1])])
    a = np.where(np.isnan(A), med, A)
    mu = np.average(a, axis=0, weights=w); sd = np.sqrt(np.average((a - mu) ** 2, axis=0, weights=w))
    keep = sd > 1e-5
    return dict(kind='central', med=med, mu=mu, sd=sd, keep=keep)


def apply_stats(st, B):
    if st['kind'] == 'fed':
        mu, sd, keep = st['mu'], st['sd'], st['keep'].astype(bool)
        return ((np.where(np.isnan(B), mu, B) - mu) / sd)[:, keep]
    med, mu, sd, keep = st['med'], st['mu'], st['sd'], st['keep'].astype(bool)
    b = np.where(np.isnan(B), med, B)
    return ((b - mu) / np.where(keep, sd, 1))[:, keep]


def strat_boot_u8(groups, B, seed):
    rng = np.random.default_rng(seed)
    n = len(groups); W = np.zeros((B, n), np.uint8)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        for b in range(B):
            c = np.bincount(rng.integers(0, len(idx), len(idx)), minlength=len(idx))
            assert c.max() < 256
            W[b, idx] = c
    return W


class Log:
    def __init__(self, path):
        self.f = open(path, 'a')

    def __call__(self, *a):
        s = ' '.join(str(x) for x in a)
        print(s, flush=True); self.f.write(s + '\n'); self.f.flush()
