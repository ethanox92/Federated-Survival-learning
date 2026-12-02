import sys
from pathlib import Path
if "fleetpaths" not in sys.modules:
    project = next(parent for parent in Path(__file__).resolve().parents if (parent / "scripts" / "fleetpaths.py").is_file())
    sys.path.insert(0, str(project / "scripts"))
import fleetpaths
import zipfile, io, json, os, sys
from concurrent.futures import ThreadPoolExecutor
import polars as pl
SRC = str(fleetpaths.get("backblaze_raw"))
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.environ.get("FEDAFT_BACKBLAZE_CACHE") or os.path.join(HERE, "cache")
OUT = os.path.join(CACHE, 'days'); os.makedirs(OUT, exist_ok=True)
SM = [5, 9, 12, 187, 188, 194, 197, 198, 199, 241, 242]
SMC = [f'smart_{k}_raw' for k in SM]
COLS = ['date', 'serial_number', 'model', 'capacity_bytes', 'failure', 'datacenter'] + SMC
jobs = []
for a in ['data_Q4_2025.zip', 'data_Q1_2026.zip']:
    with zipfile.ZipFile(os.path.join(SRC, a)) as z:
        jobs += [(a, n) for n in sorted(z.namelist()) if n.endswith('.csv')]
assert len(jobs) == 182, len(jobs)

def read(job):
    a, n = job
    with zipfile.ZipFile(os.path.join(SRC, a)) as z:
        raw = z.read(n)
    hdr = raw[:20000].split(b'\n')[0].decode().strip().split(',')
    use = [c for c in COLS if c in hdr]
    d = pl.read_csv(io.BytesIO(raw), columns=use, schema_overrides={**{c: pl.Float64 for c in SMC if c in hdr},
                    'capacity_bytes': pl.Float64, 'failure': pl.Int64}, infer_schema_length=0)
    for c in SMC:
        if c not in hdr:
            d = d.with_columns(pl.lit(None, pl.Float64).alias(c))
    return n, d

base = None
with ThreadPoolExecutor(3) as ex:
    for n, d in ex.map(read, jobs):
        day = os.path.basename(n)[:-4]
        # The first day alone fixes the cohort; every day is then filtered to those serial numbers.
        if base is None:
            assert day == '2025-10-01'
            mc = d.group_by('model').len().filter(pl.col('len') >= 10000)['model'].to_list()
            sc = d.group_by('datacenter').len().filter(pl.col('len') >= 20000)['datacenter'].to_list()
            b = d.filter(pl.col('model').is_in(mc) & pl.col('datacenter').is_in(sc))
            base = set(b['serial_number'].to_list())
            json.dump(dict(models=sorted(mc), sites=sorted(sc), n=len(base), rule='first-day counts only'),
                      open(os.path.join(CACHE, 'cohort.json'), 'w'), indent=1)
        d = d.filter(pl.col('serial_number').is_in(list(base)))
        d = d.with_columns([pl.col(c).cast(pl.Float32) for c in SMC])
        d.write_parquet(os.path.join(OUT, day + '.parquet'))
        print(day, d.height, flush=True)
