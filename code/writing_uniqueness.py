"""Section 6.1, Table 4: for which sets of raters is the choice of a student text the unique primary minimizer?

Closed-inequality variant of Theorem 2 (potential_competitors) for every set of one, two and three of the 43 raters.
K = 43 is odd and the floor is inactive, so the mathematical test is exact; numerically, near ties count as ties.
Usage: PANEL_DATA=... python writing_uniqueness.py"""
from itertools import combinations
from multiprocessing import Pool

import numpy as np
import pandas as pd

from decision_robustness import TASKS, writing
from exact_choice import choose, criteria, overtakers, potential_competitors, scale


def examine(job):
    task, bad = job
    Y, w, tau, cost = writing(task)
    A, N = np.delete(Y, bad, 0), scale(Y, tau, cost)
    out = dict(task=task, b=len(bad), sets=1)
    for everyone, key in ((False, 'fixed'), (True, 'all')):
        x = choose((N if everyone else np.delete(N, bad, 0)).mean(0), w)
        cs = criteria(A, len(bad), tau, cost, everyone)
        assert all(c.floor_inactive for c in cs)
        strict, possible = set(overtakers(cs, w, x)), potential_competitors(cs, w, x)
        assert strict <= possible
        out[f'no_strict_{key}'], out[f'unique_{key}'] = int(not strict), int(not possible)
    return out


if __name__ == '__main__':
    jobs = [(t, s) for t in TASKS for b in (1, 2, 3) for s in combinations(range(43), b)]
    with Pool() as pool:
        d = pd.DataFrame(pool.map(examine, jobs, chunksize=32))
    t = d.groupby(['task', 'b']).sum().reset_index()
    t.to_csv('uniqueness_writing.csv', index=False)
    print(t.to_string())
