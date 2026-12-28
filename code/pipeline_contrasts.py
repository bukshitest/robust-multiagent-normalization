"""Paired bootstrap contrasts between complete procedures (Section 7.4).

Reads the pipelines_*_all.csv.gz files written by pipeline_comparison.py from the current directory. Resampling is
within design cells (synthetic data) or panel sizes (rating data). Usage: python pipeline_contrasts.py"""
import numpy as np
import pandas as pd

RESAMPLES = 2000
MEDIAN, TRIMMED = 'Median end points, mean score', 'Trimmed min-max, mean score'
OWN_MEDIAN, OWN_MEAN = 'Own scale, median score', 'Own scale, mean score'
COLUMNS = ['data', 'procedure', 'versus', 'retained_pp', 'lo', 'hi', 'regret', 'regret_lo', 'regret_hi']


def contrast(d, a, b, strata, rng):
    """Mean paired difference a - b in retention and regret with 95% percentile intervals."""
    p = d.set_index(strata + ['trial', 'procedure'])[['retained', 'regret']].unstack('procedure').astype(float)
    x = p.xs(a, axis=1, level=1) - p.xs(b, axis=1, level=1)
    groups = [v.to_numpy() for _, v in x.groupby(level=list(range(len(strata))))]
    n = sum(map(len, groups))
    means = np.array([sum(v[rng.integers(0, len(v), len(v))].sum(0) for v in groups) / n for _ in range(RESAMPLES)])
    return x.mean().to_numpy(), np.percentile(means, [2.5, 97.5], 0)


def read(part, condition):
    d = pd.read_csv(f'pipelines_{part}_all.csv.gz')
    return d[d.condition == condition].copy()


if __name__ == '__main__':
    writing = read('writing', 'tenfold error')
    writing['trial'] = writing.groupby(['cell', 'procedure']).cumcount()
    sets = {'synthetic minority': (read('synthetic', 'minority'), ['cell']),
            'all criteria, nearly flat': (read('magnitude', 'all criteria, nearly flat'), ['cell']),
            'public tenfold': (read('panels', 'tenfold error'), ['data', 'cell']),
            'writing tenfold': (writing, ['cell'])}
    rng, rows = np.random.default_rng(2026122905), []
    for name, (d, strata) in sets.items():
        for a in (OWN_MEDIAN, OWN_MEAN):
            for b in (MEDIAN, TRIMMED):
                c, ci = contrast(d, a, b, strata, rng)
                rows.append((name, a, b, *np.round([c[0] * 100, *ci[:, 0] * 100, c[1], *ci[:, 1]], 4)))
    t = pd.DataFrame(rows, columns=COLUMNS)
    t.to_csv('pipelines_contrasts.csv', index=False)
    print(t.to_string())
