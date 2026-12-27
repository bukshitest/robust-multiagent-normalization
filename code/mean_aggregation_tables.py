"""Section 7.1 (Table 6, Appendix B): simple-averaging summaries of the archived synthetic outputs.

Reads synthetic_test.csv and v16_test.csv from the directory given by SYNTHETIC_ARCHIVE. Differences are the
regularized median minus the comparator on the minority-replacement decisions; intervals are design-stratified
paired bootstrap percentile intervals (2,000 resamples, PCG64 seed 20261227)."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ['mae', 'retained', 'regret']
A = Path(os.environ['SYNTHETIC_ARCHIVE'])
a, b = (pd.read_csv(A / f) for f in ('synthetic_test.csv', 'v16_test.csv'))
columns = ['cell', 'trial', 'regime', 'method'] + METRICS
d = pd.concat([q[q.aggregation == 'Mean'][columns] for q in (a, b)])
d.groupby(['regime', 'method'], sort=False)[METRICS].mean().round(10).reset_index().to_csv('mean_summary.csv', index=False)
p = a[(a.aggregation == 'Mean') & (a.pattern == 'collapse') & (a.regime == 2)]
p.groupby('method', sort=False)[['zero'] + METRICS].mean().round(10).reset_index().to_csv('mean_constant_ratings.csv', index=False)

rng = np.random.default_rng(20261227)
r = d[d.regime == 1]
own = r[r.method == 'Regularized median'].set_index(['cell', 'trial']).sort_index()[METRICS]
rows = []
for m in r.method.unique():
    if m == 'Regularized median':
        continue
    other = r[r.method == m].set_index(['cell', 'trial']).sort_index()[METRICS]
    assert other.index.equals(own.index)
    diff = (own - other).to_numpy().reshape(48, 20, 3)
    boot = np.array([np.take_along_axis(diff, rng.integers(0, 20, (48, 20))[:, :, None], 1).mean((0, 1)) for _ in range(2000)])
    lo, hi = np.percentile(boot, [2.5, 97.5], 0)
    rows += [dict(comparator=m, metric=q, mean=round(diff[:, :, i].mean(), 10), lo=round(lo[i], 10), hi=round(hi[i], 10))
             for i, q in enumerate(METRICS)]
pd.DataFrame(rows).to_csv('mean_bootstrap.csv', index=False)
