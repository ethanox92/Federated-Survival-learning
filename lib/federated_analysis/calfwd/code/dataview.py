import os, glob, hashlib
import numpy as np, pandas as pd, polars as pl
from common import DAYS_DIR, CACHE, hash_of_serial, END

SMART = [5, 187, 188, 194, 197, 198, 199]
SMC = [f'smart_{k}_raw' for k in SMART]


class FutureAccess(Exception):
    pass


class ReadAudit:
    def __init__(self):
        self.paths = []
    def __enter__(self):
        self._pl, self._pd = pl.read_parquet, pd.read_parquet
        def rp(p, *a, **k):
            self.paths.append(str(p)); return self._pl(p, *a, **k)
        def rd(p, *a, **k):
            self.paths.append(str(p)); return self._pd(p, *a, **k)
        pl.read_parquet, pd.read_parquet = rp, rd
        return self
    def __exit__(self, *a):
        pl.read_parquet, pd.read_parquet = self._pl, self._pd
    def bad(self, s, files):
        late = set(files[s + 1:])
        return [p for p in self.paths if os.path.abspath(p) in late or os.path.basename(p).startswith('drives_')]


class DataView:
    def __init__(self, s, days_dir=DAYS_DIR, subset_mod=None, use_cache=False):
        self.s = int(s); self.days_dir = days_dir
        self.files = [os.path.abspath(f) for f in sorted(glob.glob(os.path.join(days_dir, '*.parquet')))]
        assert len(self.files) >= self.s + 1, (len(self.files), self.s)
        self.subset_mod = subset_mod
        self._table = None; self.use_cache = use_cache

    def _path(self, d):
        if d > self.s:
            raise FutureAccess(f'day {d} is after the selection date {self.s}')
        return self.files[d]

    def read(self, d, cols):
        return pl.read_parquet(self._path(d), columns=cols)

    def table(self):
        if self._table is not None:
            return self._table
        cpath = os.path.join(CACHE, 'scan_%s_%d_%s.parquet' % (hashlib.sha1(self.days_dir.encode()).hexdigest()[:8], self.s, self.subset_mod))
        if self.use_cache and os.path.exists(cpath):
            self._table = pd.read_parquet(cpath); return self._table
        b = self.read(0, ['serial_number', 'model', 'capacity_bytes', 'datacenter', 'smart_9_raw']).to_pandas()
        b = b.sort_values('serial_number').reset_index(drop=True)
        h = hash_of_serial(b.serial_number.values)
        if self.subset_mod:
            keep = ((h // 1000) % self.subset_mod) == 0
            b = b[keep].reset_index(drop=True); h = h[keep]
        n = len(b); idx = pd.Index(b.serial_number.values)
        last = np.full(n, -1, np.int32); fail = np.full(n, -1, np.int32)
        pres30 = np.zeros(n, bool); presS = np.zeros(n, bool)
        pf = np.full(n, np.nan); pfd = np.full(n, -1, np.int32)
        for d in range(self.s + 1):
            df = self.read(d, ['serial_number', 'failure', 'smart_9_raw'])
            ser = df['serial_number'].to_numpy(); pos = idx.get_indexer(ser)
            ok = pos >= 0; pos = pos[ok]
            fl = df['failure'].to_numpy()[ok]; p9 = df['smart_9_raw'].to_numpy()[ok].astype(float)
            last[pos] = d
            newf = (fl == 1) & (fail[pos] < 0)
            fail[pos[newf]] = d
            newp = np.isfinite(p9) & (p9 > 0) & (pfd[pos] < 0)
            pf[pos[newp]] = p9[newp]; pfd[pos[newp]] = d
            if d == L0_DAY:
                pres30[pos] = True
            if d == self.s:
                presS[pos] = True
        poh_day0 = b.smart_9_raw.values.astype(float)
        poh0 = np.where(np.isfinite(poh_day0) & (poh_day0 > 0), poh_day0, pf - 24.0 * pfd)
        age0 = np.maximum(poh0, 1.0) / 24.0
        mfr = np.where(b.model.str.startswith('ST'), 'SEAGATE', b.model.str.split(' ').str[0])
        T = pd.DataFrame(dict(serial_number=b.serial_number.values, model0=b.model.values, mfr=mfr, cap0=b.capacity_bytes.values.astype(float),
                              dc0=b.datacenter.values, h=h, fold=(h // 3) % 5, inner=(h // 15) % 3, age0=age0, poh0=poh0,
                              fail_day=fail, last_seen=last, present30=pres30, present_s=presS))
        T['is_dev'] = (T.h % 3) == 0
        self._table = T
        if self.use_cache:
            T.to_parquet(cpath)
        return T

    def panel(self, serials, lo, hi):
        sset = pl.Series(list(serials))
        frames = []
        for d in range(lo, hi + 1):
            df = self.read(d, ['serial_number'] + SMC).filter(pl.col('serial_number').is_in(sset)).with_columns(pl.lit(d, pl.Int16).alias('day'))
            frames.append(df)
        return pl.concat(frames).to_pandas()


L0_DAY = 30


def join_outcomes(serials, days_dir=DAYS_DIR, subset_mod=None, cache_tag=None):
    path = os.path.join(CACHE, f'outcomes_{cache_tag}.parquet') if cache_tag else None
    if path and os.path.exists(path):
        O = pd.read_parquet(path)
    else:
        v = DataView(END, days_dir=days_dir, subset_mod=subset_mod)
        T = v.table()
        exit_day = np.where(T.fail_day.values >= 0, T.fail_day.values, T.last_seen.values)
        O = pd.DataFrame(dict(serial_number=T.serial_number.values, exit_day=exit_day.astype(np.int32), event=(T.fail_day.values >= 0).astype(np.int8),
                              last_day=T.last_seen.values, fail_day=T.fail_day.values))
        if path:
            O.to_parquet(path)
    O = O.set_index('serial_number')
    return O.loc[serials]
