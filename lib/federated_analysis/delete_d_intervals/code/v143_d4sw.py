import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v143_common as V
import numpy as np
V.verify_vendor()
import c_common as C
cen = ['ams5', 'iad1', 'phx1', 'sac0', 'sac2']
sh = json.load(open(os.path.join(C.RECORD_OUT, 'drive_point.json')))['shares']
f = lambda p: sum(sh[c] * (p['within'][c]['fed|tuned'] - p['within'][c][f'one_{c}|tuned']) for c in cen)
th = float(f(V.read_draw('drive', 'ref', 0)))
vals = np.array([f(V.read_draw('drive', 'primary', i)) for i in range(V.B)], float); s = V.read_draw('drive', 'primary', 0)['s']
T = s * (vals - th); iv = V.interval(th, T); iv['mc'] = V.mc_flag(th, T); iv['shares'] = sh
iv['stored_point'] = float(sum(sh[c] * json.load(open(os.path.join(C.RECORD_OUT, 'drive_point.json')))[f'D4_within_{c}'] for c in cen))
json.dump(iv, open(os.path.join(V.OUT, 'v143_d4_size_weighted.json'), 'w'), indent=1, default=float); print('done')
