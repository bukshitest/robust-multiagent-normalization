"""Section 7.4: complete robust procedures compared on the synthetic, magnitude and public-panel decisions.

The profiles are those of synthetic.py (test seed 2026121505), magnitude.py (seed 2026122402) and panels.py
(seed 2026122401), plus the student-writing panels. No parameter was tuned for this comparison: the floors are
those of the earlier experiments and the screening constant is the conventional 3.
Usage: PANEL_DATA=... python pipeline_comparison.py [synthetic|magnitude|panels|writing]"""
import sys

import numpy as np
import pandas as pd

from synthetic import C, gen, winner

W = np.array([.40, .35, .25])
NAMES = ['Median end points, mean score', 'Trimmed min-max, mean score', 'Own scale, mean score',
         'Own scale, median score', 'Median rating, then min-max', 'Screening, then min-max',
         'Median end points, median score']


def unit(x, lo, width):
    y = np.clip((x - lo) / np.where(width > 0, width, 1), 0, 1)
    return np.where(np.broadcast_to(width > 0, y.shape), y, 1.0)


def procedures(x, tau):
    """Collective scores of the seven procedures for a panel x[assessor, alternative, criterion]."""
    lo, hi = np.median(x.min(1), 0), np.median(x.max(1), 0)
    common = unit(x, lo, np.maximum(hi - lo, tau))
    s = np.sort(x, 1)
    trimmed = unit(x, s[:, 1].min(0), s[:, -2].max(0) - s[:, 1].min(0))
    own = unit(x, x.min(1, keepdims=True), np.ptp(x, 1, keepdims=True))
    centre = np.median(x, 0)
    middle = unit(centre, centre.min(0), np.ptp(centre, 0))
    distance = np.abs(x - centre).mean(1)
    keep = distance <= 3 * np.median(distance, 0) + 1e-12
    screened = np.empty(x.shape[1:])
    for j in range(x.shape[2]):
        v = x[keep[:, j], :, j]
        screened[:, j] = unit(v, v.min(), np.asarray(np.ptp(v))).mean(0)
    return [common.mean(0), trimmed.mean(0), own.mean(0), np.median(own, 0), middle, screened, np.median(common, 0)]


def choose(F, w=W):
    s = np.round((w * (F.max(0) - F)).max(1), 12)
    return int(np.lexsort((np.arange(len(F)), -np.round(F @ w, 12), s))[0])


def record(rows, key, x, tau, ref, u, w=W):
    for name, F in zip(NAMES, procedures(x, tau)):
        c = choose(F, w)
        rows.append((*key, name, c == ref, u[ref] - u[c]))


def synthetic():
    rng, rows = np.random.default_rng(2026121505), []
    for cell, c in enumerate(C):
        for trial in range(20):
            z, _, b, _ = gen(rng, *c)
            ref, u = winner(z)
            record(rows, ('synthetic', ['none', 'minority', 'half or more'][c[1]], cell, trial), b, .02, ref, u)
    return rows


def magnitude():
    rng, rows, cell = np.random.default_rng(2026122402), [], 0
    extra = np.random.default_rng(2026122902)
    for K in (3, 4, 7, 12):
        for h in ('low', 'high'):
            for t in range(120):
                z, a, _, _ = gen(rng, K, 0, 'wide', h, 'shift')
                span, b = np.array([.5, .5, 1.]), (K - 1) // 2
                bad = rng.choice(K, b, replace=False)
                sign, cj = rng.choice([-1, 1], 3), rng.integers(3)
                ref, u = winner(z)
                for pattern in ('all criteria', 'one criterion'):
                    for M in (10, 1000):
                        x, s = a.copy(), sign * M * span
                        x[bad] += s if pattern == 'all criteria' else s * (np.arange(3) == cj)
                        record(rows, ('magnitude', f'{pattern}, {M} spans', cell, t), x, .02, ref, u)
                    # Nearly indifferent assessors: rating differences shrink to 2% and the noise stays.
                    x, col = a.copy(), slice(None) if pattern == 'all criteria' else [cj]
                    level = a[bad].mean(1, keepdims=True)
                    flat = level + .02 * (a[bad] - level) + extra.normal(0, .004, a[bad].shape)
                    x[np.ix_(bad, range(35), range(3) if pattern == 'all criteria' else [cj])] = flat[:, :, col]
                    record(rows, ('magnitude', f'{pattern}, nearly flat', cell, t), x, .02, ref, u)
            cell += 1
    return rows


def sampled(name, X, lo, hi, Ks, draws, rng, rows):
    A, _, J = X.shape
    for K in Ks:
        for t in range(draws):
            p = rng.permutation(A)
            cj = rng.choice(J, 3, replace=False)
            x, z = X[p[:K]][:, :, cj], X[p[K:]][:, :, cj].mean(0)
            z = (z - z.min(0)) / np.ptp(z, 0)
            u, ref = -(W * (1 - z)).max(1), choose(z)
            b = (K - 1) // 2
            bad = rng.choice(K, b, replace=False)
            good = np.setdiff1d(np.arange(K), bad)
            rng.uniform(lo, hi, (b, 1, 3))
            wrong = x.copy()
            wrong[bad, :, rng.integers(3)] *= 10
            rng.choice(good), rng.choice([-1, 1])
            for condition, v in (('as recorded', x), ('tenfold error', wrong)):
                record(rows, (name, condition, K, t), v, .02 * (hi - lo), ref, u)


def panels():
    from panels import data
    rng, rows = np.random.default_rng(2026122401), []
    for name, (X, lo, hi, Ks) in data().items():
        sampled(name, X, lo, hi, Ks, 2000, rng, rows)
    return rows


def writing():
    from writing_case import texts
    rng, rows = np.random.default_rng(2026122901), []
    for task in ('l1', 'l2', 's1', 's2'):
        sampled('Student writing', texts(task)[0], 0, 7, (3, 5, 7), 500, rng, rows)
    return rows


if __name__ == '__main__':
    part = sys.argv[1]
    d = pd.DataFrame(globals()[part](), columns=['data', 'condition', 'cell', 'trial', 'procedure', 'retained', 'regret'])
    d.to_csv(f'pipelines_{part}_all.csv.gz', index=False)
    s = d.groupby(['data', 'condition', 'procedure'], sort=False)[['retained', 'regret']].mean().round(10).reset_index()
    s.to_csv(f'pipelines_{part}.csv', index=False)
    s['v'] = (100 * s.retained).map('{:.1f}'.format) + ' / ' + s.regret.map('{:.4f}'.format)
    print(s.pivot_table(index='procedure', columns=['data', 'condition'], values='v', aggfunc='first', sort=False).to_string())
