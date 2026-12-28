"""Section 7.1 (Table 5, Appendix B): simple-averaging summaries of the archived synthetic outputs.

Reads synthetic_test.csv and v16_test.csv from the directory given by SYNTHETIC_ARCHIVE. The paired bootstrap
intervals of Section 7.1 are computed by orp_v4/Verification/verify_synthetic.py."""
import os
from pathlib import Path

import pandas as pd

METRICS = ['mae', 'retained', 'regret']
A = Path(os.environ['SYNTHETIC_ARCHIVE'])
a, b = (pd.read_csv(A / f) for f in ('synthetic_test.csv', 'v16_test.csv'))
columns = ['cell', 'trial', 'regime', 'method'] + METRICS
d = pd.concat([q[q.aggregation == 'Mean'][columns] for q in (a, b)])
d.groupby(['regime', 'method'], sort=False)[METRICS].mean().round(10).reset_index().to_csv('mean_summary.csv', index=False)
p = a[(a.aggregation == 'Mean') & (a.pattern == 'collapse') & (a.regime == 2)]
p.groupby('method', sort=False)[['zero'] + METRICS].mean().round(10).reset_index().to_csv('mean_constant_ratings.csv', index=False)
