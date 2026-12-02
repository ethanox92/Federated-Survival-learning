import sys
from pathlib import Path
if "fleetpaths" not in sys.modules:
    project = next(parent for parent in Path(__file__).resolve().parents if (parent / "scripts" / "fleetpaths.py").is_file())
    sys.path.insert(0, str(project / "scripts"))
import fleetpaths
import pandas as pd, pyarrow as pa, pyarrow.csv as pc, pyarrow.parquet as pq
SRC = str(fleetpaths.get("scania_raw")) + "/"
pd.read_csv(SRC + 'train_tte.csv').to_parquet('data/tte.parquet')
pd.read_csv(SRC + 'train_specifications.csv').to_parquet('data/specs.parquet')
pq.write_table(pc.read_csv(SRC + 'train_operational_readouts.csv'), 'data/readouts.parquet', compression='zstd')
print('done')
