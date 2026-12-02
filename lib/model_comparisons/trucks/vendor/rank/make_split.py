import numpy as np, pandas as pd
t = pd.read_parquet('data/tte.parquet'); s = pd.read_parquet('data/specs.parquet')
d = t[['vehicle_id', 'in_study_repair']].merge(s[['vehicle_id', 'Spec_3']], on='vehicle_id').sort_values('vehicle_id')
rng = np.random.default_rng(20261003)
d['role'] = 'eval'
for e, g in d.groupby('in_study_repair'):
    idx = rng.permutation(g.index.values); d.loc[idx[: len(idx) // 3], 'role'] = 'dev'
d['fleet_random'] = np.random.default_rng(20261004).integers(0, 5, len(d))
d['fleet_spec3'] = d['Spec_3']
out = d[['vehicle_id', 'role', 'fleet_random', 'fleet_spec3']]
out.to_csv('splits/split.csv', index=False)
print(out.role.value_counts().to_dict(), d.groupby('role').in_study_repair.sum().to_dict())
