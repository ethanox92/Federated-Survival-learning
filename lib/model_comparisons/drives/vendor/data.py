import os, hashlib
import pandas as pd
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(HERE, 'cache')


def _check_frozen():
    fz = os.path.join(HERE, 'FROZEN.txt')
    if not os.path.exists(fz):
        raise PermissionError('evaluation drives are sealed until FROZEN.txt exists')
    bad = []
    for line in open(fz):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        h, p = line.split(None, 1)
        q = os.path.join(HERE, p)
        if hashlib.sha256(open(q, 'rb').read()).hexdigest() != h:
            bad.append(p)
    if bad:
        raise PermissionError(f'frozen files changed: {bad}')


def drives(role):
    if role == 'eval':
        _check_frozen()
    assert role in ('dev', 'eval')
    d = pd.read_parquet(os.path.join(CACHE, f'drives_{role}.parquet'))
    d = d[d.age0.notna()].reset_index(drop=True)
    return d


def panel(serials, max_day):
    p = pd.read_parquet(os.path.join(CACHE, 'panel_d0_60.parquet'))
    p = p[(p.day <= max_day) & p.serial_number.isin(set(serials))]
    return p
