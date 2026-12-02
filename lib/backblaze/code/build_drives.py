import os, glob, hashlib, json
import numpy as np, polars as pl
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.environ.get("FEDAFT_BACKBLAZE_CACHE") or os.path.join(HERE, "cache")
DAYS = sorted(glob.glob(os.path.join(CACHE, 'days', '*.parquet')))
assert len(DAYS) == 182
SMC = [f'smart_{k}_raw' for k in [5, 9, 12, 187, 188, 194, 197, 198, 199, 241, 242]]
frames = []
for i, f in enumerate(DAYS):
    d = pl.read_parquet(f, columns=['serial_number', 'model', 'capacity_bytes', 'failure', 'datacenter'] + SMC)
    frames.append(d.with_columns(pl.lit(i, pl.Int16).alias('day')))
L = pl.concat(frames); del frames
b = L.filter(pl.col('day') == 0).select(['serial_number', 'model', 'capacity_bytes', 'datacenter', 'smart_9_raw']) \
     .rename({'model': 'model0', 'capacity_bytes': 'cap0', 'datacenter': 'dc0', 'smart_9_raw': 'poh_day0'})
g = L.group_by('serial_number').agg(
    pl.col('day').max().alias('last_day'), pl.len().alias('n_seen'),
    pl.col('day').filter(pl.col('failure') == 1).min().alias('fail_day'),
    (pl.col('failure') == 1).sum().alias('n_fail_flags'),
    pl.col('day').filter(pl.col('smart_9_raw').is_not_null() & (pl.col('smart_9_raw') > 0)).min().alias('poh_first_day'),
    pl.col('smart_9_raw').filter(pl.col('smart_9_raw').is_not_null() & (pl.col('smart_9_raw') > 0)).first().alias('poh_first'),
    (pl.col('datacenter') != pl.col('datacenter').first()).any().alias('moved'),
    (pl.col('model') != pl.col('model').first()).any().alias('model_changed'))
D = b.join(g, on='serial_number', how='left')
D = D.with_columns(
    pl.col('serial_number').map_elements(lambda s: int(hashlib.sha256(s.encode()).hexdigest()[:12], 16), return_dtype=pl.Int64).alias('h'))
D = D.with_columns((pl.col('h') % 3 == 0).alias('is_dev'), ((pl.col('h') // 3) % 5).alias('fold'),
                   pl.when(pl.col('model0').str.starts_with('ST')).then(pl.lit('SEAGATE'))
                     .otherwise(pl.col('model0').str.split(' ').list.first()).alias('mfr'))
# If day-zero power-on hours are unusable, back-project from the first positive reading.
D = D.with_columns(pl.when(pl.col('poh_day0').is_not_null() & (pl.col('poh_day0') > 0)).then(pl.col('poh_day0'))
                   .otherwise(pl.col('poh_first') - 24.0 * pl.col('poh_first_day')).alias('poh0'))
D = D.with_columns((pl.max_horizontal(pl.col('poh0'), 1.0) / 24.0).alias('age0'))
D = D.with_columns(pl.when(pl.col('fail_day').is_not_null()).then(pl.col('fail_day')).otherwise(pl.col('last_day')).alias('exit_day'),
                   pl.col('fail_day').is_not_null().cast(pl.Int8).alias('event'))
cols = ['serial_number', 'h', 'fold', 'model0', 'mfr', 'cap0', 'dc0', 'age0', 'poh0', 'poh_day0', 'exit_day', 'event', 'last_day',
        'n_seen', 'n_fail_flags', 'moved', 'model_changed']
D = D.select(cols + ['is_dev']).sort('serial_number')
D.filter(pl.col('is_dev')).drop('is_dev').write_parquet(os.path.join(CACHE, 'drives_dev.parquet'))
D.filter(~pl.col('is_dev')).drop('is_dev').write_parquet(os.path.join(CACHE, 'drives_eval.parquet'))
P = L.filter(pl.col('day') <= 60).select(['serial_number', 'day', 'datacenter'] + SMC)
P.write_parquet(os.path.join(CACHE, 'panel_d0_60.parquet'))
cnt = D.group_by(['is_dev', 'dc0']).len().sort(['is_dev', 'dc0'])
print(cnt); print('missing poh0', D.filter(pl.col('poh0').is_null()).height)
json.dump(dict(n=D.height, n_dev=int(D['is_dev'].sum()), by_role_centre=cnt.to_dicts()),
          open(os.path.join(CACHE, 'cohort_counts.json'), 'w'), indent=1, default=str)
