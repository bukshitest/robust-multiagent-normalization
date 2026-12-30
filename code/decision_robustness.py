"""Section 6: which primary minimizers cannot be strictly overtaken?

For every set of b assessors the script applies Corollary 2 (sufficient) and the strict-overtaking test of Theorem 2, first for
the average of the unaffected assessors (scale effect alone), then with the replaced assessors' own scores averaged.
Usage: PANEL_DATA=... python decision_robustness.py university RATINGS.csv | writing | small"""
import csv
import itertools
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from exact_choice import choose, criteria, end_limits, interval_search, overtakers, reverses, scale, shortfall
from writing_case import CRITERIA, texts

TASKS = ('l1', 'l2', 's1', 's2')


def university(path):
    rows = list(csv.DictReader(open(path)))
    names = list(rows[0])[2:]
    Y = np.array([[float(r[c]) for c in names] for r in rows]).reshape(8, 12, 3)
    return Y, np.array([.4, .35, .25]), np.full(3, 2.), np.array([False, False, True])


def writing(task):
    return texts(task)[0], np.full(4, .25), np.full(4, 4.), np.zeros(4, bool)


def corollary(A, b, w, tau, cost, margin):
    """Corollary 2 with the score envelopes of Proposition 4."""
    worst = 0
    for j in range(A.shape[2]):
        l, u = end_limits(A[:, :, j].min(1), b), end_limits(A[:, :, j].max(1), b)
        ends = [np.clip((A[:, :, j] - l[i]) / max(u[i] - l[i], tau[j]), 0, 1) for i in (0, 1)]
        worst = max(worst, w[j] * np.abs(ends[0] - ends[1]).max())
    return margin > 4 * worst + 1e-12


def examine(job):
    Y, w, tau, cost, bad = job
    b, A = len(bad), np.delete(Y, bad, 0)
    N = scale(Y, tau, cost)
    out = dict(b=b)
    for everyone in (False, True):
        F = (N if everyone else np.delete(N, bad, 0)).mean(0)
        x, S = choose(F, w), np.sort(shortfall(F, w))
        cs = criteria(A, b, tau, cost, everyone)
        rivals = overtakers(cs, w, x)
        built = {r for r, R in rivals.items() if reverses(A, R, w, tau, cost, x, r, everyone)}
        if everyone and rivals and not built:
            built = interval_search(A, b, w, tau, cost, x)
            assert built <= set(rivals)
        key = 'all' if everyone else 'fixed'
        # Historical CSV field 'safe' means no strict primary overtaking,
        # not necessarily a unique winner under the secondary tie-break.
        out[f'safe_{key}'], out[f'reversible_{key}'] = not rivals, bool(built)
        if not everyone:
            out['corollary'] = corollary(A, b, w, tau, cost, S[1] - S[0])
            out['min_width'] = [c.d_min for c in cs]
            out['floor_inactive'] = all(c.floor_inactive for c in cs)
    assert not (out['corollary'] and not out['safe_fixed'])
    return out


def every_set(pool, case, b):
    Y = case[0]
    return pd.DataFrame(pool.map(examine, [(*case, s) for s in itertools.combinations(range(len(Y)), b)], chunksize=8))


def summary(d):
    w = np.array(d.min_width.tolist()).min(0)
    keys = ['corollary', 'safe_fixed', 'reversible_fixed', 'safe_all', 'reversible_all', 'floor_inactive']
    return dict(sets=len(d), **{k: int(d[k].sum()) for k in keys}, min_width=' '.join(f'{v:g}' for v in w.round(4)))


def small_panel(job):
    """One random panel of seven raters: tests for every b and a tenfold error in every set and criterion."""
    task, trial, members = job
    Y, w, tau, cost = writing(task)
    Y = Y[members]
    rows = []
    for b in (1, 2, 3):
        d = pd.DataFrame([examine((Y, w, tau, cost, s)) for s in itertools.combinations(range(7), b)])
        rows.append(dict(task=task, trial=trial, b=b, **{k: d[k].mean() for k in
                    ('corollary', 'safe_fixed', 'safe_all', 'reversible_fixed', 'reversible_all', 'floor_inactive')},
                    **{f'{k}_every': d[k].all() for k in ('corollary', 'safe_fixed', 'safe_all')}, **tenfold(Y, b)))
    return rows


def pooled(Y, rule):
    s = np.sort(Y, 1)
    lo, hi = (s[:, 1].min(0), s[:, -2].max(0)) if rule == 'trimmed' else (s[:, 0].min(0), s[:, -1].max(0))
    return np.clip((Y - lo) / np.where(hi > lo, hi - lo, 1), 0, 1)


def tenfold(Y, b):
    """Share of cases in which the choice of all assessors changes after a tenfold error in one criterion."""
    w, tau, cost = np.full(4, .25), np.full(4, 4.), np.zeros(4, bool)
    rules = dict(median=lambda v: scale(v, tau, cost), trimmed=lambda v: pooled(v, 'trimmed'),
                 minmax=lambda v: pooled(v, 'minmax'))
    out = {}
    for name, rule in rules.items():
        before, changed = choose(rule(Y).mean(0), w), []
        for bad in itertools.combinations(range(len(Y)), b):
            for j in range(4):
                v = Y.copy()
                v[list(bad), :, j] *= 10
                changed.append(choose(rule(v).mean(0), w) != before)
        out[f'tenfold_{name}'] = np.mean(changed)
    return out


if __name__ == '__main__':
    part = sys.argv[1]
    with Pool() as pool:
        if part == 'university':
            case = university(sys.argv[2])
            t = pd.DataFrame([dict(b=b, **summary(every_set(pool, case, b))) for b in (1, 2, 3)])
        elif part == 'writing':
            rows = []
            for task in TASKS:
                case = writing(task)
                Y, w, tau, cost = case
                S = shortfall(scale(Y, tau, cost).mean(0), w)
                order, ids = np.argsort(S, kind='stable'), texts(task)[1]
                for b in (1, 2, 3):
                    d = every_set(pool, case, b)
                    rows.append(dict(task=task, texts=Y.shape[1], choice=ids[order[0]], second=ids[order[1]],
                                     margin=round(S[order[1]] - S[order[0]], 4),
                                     lower=' '.join(f'{v:g}' for v in np.median(Y.min(1), 0)),
                                     upper=' '.join(f'{v:g}' for v in np.median(Y.max(1), 0)), b=b, **summary(d)))
            t = pd.DataFrame(rows)
        else:
            rng = np.random.default_rng(2026122904)
            jobs = [(k, i, np.sort(rng.choice(43, 7, replace=False))) for k in TASKS for i in range(250)]
            d = pd.DataFrame([r for q in pool.imap(small_panel, jobs, chunksize=4) for r in q])
            d.to_csv('robustness_small_all.csv', index=False)
            t = d.groupby('b').mean(numeric_only=True).drop(columns='trial').round(6).reset_index()
    t.to_csv(f'robustness_{part}.csv', index=False)
    print(t.to_string())
