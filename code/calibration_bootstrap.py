"""Post hoc uncertainty of the calibration-loss floor selection (Section 6.2).
Resamples calibration profiles within each factorial cell (10,000 resamples, seed 20261216)."""
from pathlib import Path
import numpy as np, pandas as pd, sys
P = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('.')
cal = pd.read_csv(P / 'synthetic_calibration.csv')
w = cal.pivot_table(index=['cell', 'trial'], columns='floor', values='loss').sort_index()
floors = list(w.columns); X = w.to_numpy(); cells = w.index.get_level_values(0).to_numpy()
groups = [np.where(cells == c)[0] for c in np.unique(cells)]
rng = np.random.default_rng(20261216); B = 10000
diff = np.empty(B); argmin = np.empty(B, int)
i2, i1 = floors.index(0.02), floors.index(0.01)
for b in range(B):
    idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
    m = X[idx].mean(0); diff[b] = m[i2] - m[i1]; argmin[b] = int(np.argmin(m))
m0 = X.mean(0)
out = dict(profiles=len(X), point_diff_020_minus_010=m0[i2] - m0[i1],
           lo=np.percentile(diff, 2.5), hi=np.percentile(diff, 97.5))
for k, f in enumerate(floors): out['argmin_freq_%g' % f] = float(np.mean(argmin == k))
pd.DataFrame([out]).to_csv('calibration_bootstrap.csv', index=False); print(pd.DataFrame([out]).T)
