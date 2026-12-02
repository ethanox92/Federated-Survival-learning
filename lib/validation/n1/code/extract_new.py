import sys
from pathlib import Path
if "fleetpaths" not in sys.modules:
    project = next(parent for parent in Path(__file__).resolve().parents if (parent / "scripts" / "fleetpaths.py").is_file())
    sys.path.insert(0, str(project / "scripts"))
import fleetpaths
import zipfile, io, json, os, sys, time, hashlib
import numpy as np, pandas as pd
from common import *

SRC = str(fleetpaths.get("backblaze_raw"))
ZIP = os.path.join(SRC, 'data_Q2_2026.zip')
fc = json.load(open(os.path.join(N1, 'frozen_choices.json')))
for f, h in fc['files'].items():
    assert sha(os.path.join(FROZEN, f)) == h, f
log = Log(os.path.join(OUT, 'extract.log'))
T0 = time.time()
cohort = json.load(open(os.path.join(REC_CACHE, 'cohort.json')))
MODELS, SITES = set(cohort['models']), set(cohort['sites'])
SM = [5, 9, 187, 188, 194, 197, 198, 199]
SMC = [f'smart_{k}_raw' for k in SM]
PAN = [f'smart_{k}_raw' for k in [5, 187, 188, 194, 197, 198, 199]]
COLS = ['date', 'serial_number', 'model', 'capacity_bytes', 'failure', 'datacenter'] + SMC

with zipfile.ZipFile(os.path.join(SRC, 'data_Q1_2026.zip')) as z:
    nm = sorted(n for n in z.namelist() if n.endswith('.csv'))[-1]
    with z.open(nm) as fh:
        rec_hdr = fh.readline().decode().strip().split(',')
archive_digest = sha(ZIP)
log('zip', ZIP, 'size', os.path.getsize(ZIP), 'sha256', archive_digest)
z = zipfile.ZipFile(ZIP)
names = sorted(n for n in z.namelist() if n.endswith('.csv') and not os.path.basename(n).startswith('._') and '__MACOSX' not in n)
days = [os.path.basename(n)[:-4] for n in names]
exp = [d.strftime('%Y-%m-%d') for d in pd.date_range('2026-04-01', '2026-06-30')]
log('csv members', len(names), 'first', days[0], 'last', days[-1], 'other members', [n for n in z.namelist() if n not in names][:10])
assert days == exp, 'unexpected daily files'

schema = dict(record_file=nm, record_columns=len(rec_hdr), days={}, missing_needed={}, record_cols_absent=set(), new_cols=set())
idx = None
agg = None
pan = []
for i, (n, day) in enumerate(zip(names, days)):
    with z.open(n) as fh:
        raw = fh.read()
    hdr = raw[:20000].split(b'\n')[0].decode().strip().split(',')
    schema['record_cols_absent'] |= set(rec_hdr) - set(hdr); schema['new_cols'] |= set(hdr) - set(rec_hdr)
    use = [c for c in COLS if c in hdr]
    miss = [c for c in COLS if c not in hdr]
    if miss:
        schema['missing_needed'][day] = miss
    d = pd.read_csv(io.BytesIO(raw), usecols=use, dtype={'serial_number': str, 'model': str, 'datacenter': str,
                    'date': str, 'capacity_bytes': 'float64', 'failure': 'float64', **{c: 'float64' for c in SMC if c in hdr}})
    del raw
    for c in miss:
        d[c] = np.nan
    for c in SMC:
        d[c] = d[c].astype(np.float32)
    assert (d['date'] == day).all(), day
    schema['days'][day] = int(len(d))
    if i == 0:
        n_all = len(d)
        b = d[d.model.isin(MODELS) & d.datacenter.isin(SITES)].drop_duplicates('serial_number')
        assert b.serial_number.is_unique
        log('day 0 rows', n_all, 'in 11 models x 5 centres', len(b), 'datacenter null', int(d.datacenter.isna().sum()),
            'rows of 11 models outside the 5 centres', int((d.model.isin(MODELS) & ~d.datacenter.isin(SITES)).sum()))
        idx = pd.Index(b.serial_number.values)
        nb = len(idx)
        agg = dict(model0=b.model.values, cap0=b.capacity_bytes.values, dc0=b.datacenter.values,
                   poh_day0=b.smart_9_raw.values.astype(np.float32),
                   last_day=np.full(nb, -1, np.int16), n_seen=np.zeros(nb, np.int16), fail_day=np.full(nb, -1, np.int16),
                   n_fail_flags=np.zeros(nb, np.int16), poh_first_day=np.full(nb, -1, np.int16),
                   poh_first=np.full(nb, np.nan, np.float32), moved=np.zeros(nb, bool), model_changed=np.zeros(nb, bool),
                   seen_after_fail=np.zeros(nb, bool))
    pos = idx.get_indexer(d.serial_number.values)
    k = pos >= 0
    d = d[k]; pos = pos[k]
    a = agg
    a['seen_after_fail'][pos] |= (a['fail_day'][pos] >= 0)
    a['last_day'][pos] = np.maximum(a['last_day'][pos], i)
    np.add.at(a['n_seen'], pos, 1)
    f1 = d.failure.values == 1
    np.add.at(a['n_fail_flags'], pos[f1], 1)
    nf = pos[f1][a['fail_day'][pos[f1]] < 0]
    a['fail_day'][nf] = i
    pv = d.smart_9_raw.values
    okp = ~np.isnan(pv) & (pv > 0)
    first = pos[okp][a['poh_first_day'][pos[okp]] < 0]
    fv = pv[okp][a['poh_first_day'][pos[okp]] < 0]
    a['poh_first'][first] = fv; a['poh_first_day'][first] = i
    a['moved'][pos] |= (d.datacenter.values != a['dc0'][pos])
    a['model_changed'][pos] |= (d.model.values != a['model0'][pos])
    if i <= L:
        p = d[['serial_number', 'datacenter'] + PAN].copy(); p.insert(1, 'day', np.int16(i))
        pan.append(p)
    if i % 10 == 0 or i == len(names) - 1:
        log(day, 'rows', schema['days'][day], 'cohort rows', int(k.sum()), round(time.time() - T0), 's')
z.close()

D = pd.DataFrame({'serial_number': idx.values, **{c: agg[c] for c in agg}})
D['h'] = [int(hashlib.sha256(s.encode()).hexdigest()[:12], 16) for s in D.serial_number.values]
D['fold_hash'] = (D.h // 3) % 5
D['fold'] = 0
D['mfr'] = np.where(D.model0.str.startswith('ST'), 'SEAGATE', D.model0.str.split(' ').str[0])
p0 = D.poh_day0.astype(float); pf = D.poh_first.astype(float) - 24.0 * D.poh_first_day.astype(float)
D['poh0'] = np.where(p0.notna() & (p0 > 0), p0, np.where(D.poh_first_day >= 0, pf, np.nan))
D['age0'] = np.maximum(D.poh0, 1.0) / 24.0
D.loc[D.poh0.isna(), 'age0'] = np.nan
D['fail_day'] = D.fail_day.where(D.fail_day >= 0, np.nan)
D['exit_day'] = np.where(D.fail_day.notna(), D.fail_day, D.last_day).astype(int)
D['event'] = D.fail_day.notna().astype(np.int8)
old = set(pd.read_parquet(os.path.join(REC_CACHE, 'drives_dev.parquet'), columns=['serial_number']).serial_number) | \
      set(pd.read_parquet(os.path.join(REC_CACHE, 'drives_eval.parquet'), columns=['serial_number']).serial_number)
D['in_old'] = D.serial_number.isin(old)
D = D.sort_values('serial_number').reset_index(drop=True)
os.makedirs(CACHE, exist_ok=True)
D.to_parquet(os.path.join(CACHE, 'new_drives.parquet'))
Pn = pd.concat(pan, ignore_index=True)
Pn.to_parquet(os.path.join(CACHE, 'new_panel_d0_30.parquet'))
schema['record_cols_absent'] = sorted(schema['record_cols_absent']); schema['new_cols'] = sorted(schema['new_cols'])
schema['needed_columns'] = COLS
schema['day0_rows'] = int(n_all)
schema['n_cohort'] = int(len(D)); schema['missing_poh_throughout'] = int(D.poh0.isna().sum())
schema['moved'] = int(D.moved.sum()); schema['model_changed'] = int(D.model_changed.sum())
schema['multi_fail_flags'] = int((D.n_fail_flags > 1).sum()); schema['seen_after_fail'] = int(D.seen_after_fail.sum())
schema['models_seen'] = sorted(D.model0.unique()); schema['centres_seen'] = sorted(D.dc0.unique())
schema['zip_sha256'] = archive_digest
json.dump(schema, open(os.path.join(OUT, 'schema.json'), 'w'), indent=1)
log('cohort', len(D), 'missing poh', schema['missing_poh_throughout'], 'moved', schema['moved'], 'model changed',
    schema['model_changed'], 'multi flags', schema['multi_fail_flags'], 'seen after fail', schema['seen_after_fail'])
log('by centre', D.dc0.value_counts().to_dict())
log('schema: record cols absent', schema['record_cols_absent'], 'new cols', schema['new_cols'], 'missing needed', schema['missing_needed'])
log('done', round(time.time() - T0), 's')
