"""Random checks of exact_choice.py (Section 7.6).

For random panels, (1) explicit replacement ratings found by random search must never beat the selected alternative
unless Theorem 2 predicts it, and (2) for odd panels every predicted reversal must be realized by explicit ratings
when the claim of Proposition 7 applies. Usage: python check_exact_choice.py [PANELS_PER_SEED]"""
import json
import sys
from collections import Counter
from multiprocessing import Pool

import numpy as np

from exact_choice import choose, criteria, overtakers, reverses, scale, shortfall


def attack(A, b, w, tau, cost, x, rng, trials, everyone):
    h, n, J = A.shape
    values = [np.unique(A[:, :, j]) for j in range(J)]
    fine = [np.unique(np.r_[v, (v[1:] + v[:-1]) / 2]) for v in values]
    found = set()
    for _ in range(trials):
        R, rival = np.empty((b, n, J)), rng.integers(n)
        for j in range(J):
            s, u = np.sort(rng.choice(fine[j], 2))
            worst, best = (u, s) if cost[j] else (s, u)
            R[:, :, j] = rng.choice([worst, best], n) if rng.random() < .5 else worst
            R[:, rival, j] = best
            if x != rival:
                R[:, x, j] = worst
            if rng.random() < .3:
                R[:, :, j] = rng.uniform(values[j][0], values[j][-1], (b, n))
        F = scale(np.concatenate([A, R]), tau, cost)
        S = shortfall((F if everyone else F[:h]).mean(0), w)
        found |= set(np.flatnonzero(S < S[x] - 1e-9).tolist())
    return found


def run(job):
    seed, panels = job
    rng, out = np.random.default_rng([2026122906, seed]), Counter()
    for _ in range(panels):
        K = int(rng.integers(3, 8))
        b, n, J = int(rng.integers(1, (K - 1) // 2 + 1)), int(rng.integers(3, 6)), int(rng.integers(1, 4))
        centre = rng.uniform(*((1, 9) if rng.random() < .5 else (4, 6)), (n, J))
        A = np.clip(centre + rng.normal(0, rng.choice([.6, 1.5]), (K - b, n, J)), 0, 10).round(int(rng.integers(0, 2)))
        w, tau, cost = rng.dirichlet(np.ones(J)), np.full(J, rng.choice([.5, 2.])), rng.random(J) < .3
        x = choose(scale(A, tau, cost).mean(0), w)
        out['panels'] += 1
        for everyone in (False, True):
            cs = criteria(A, b, tau, cost, everyone)
            predicted = overtakers(cs, w, x)
            attacked = attack(A, b, w, tau, cost, x, rng, 500, everyone)
            out['rival checks'] += n - 1
            out['reversals found by search'] += len(attacked)
            out['violations'] += len(attacked - set(predicted))
            if K % 2 and (not everyone or all(c.floor_inactive for c in cs)):
                real = sum(reverses(A, R, w, tau, cost, x, r, everyone) for r, R in predicted.items())
                out['odd panels: predicted reversals'] += len(predicted)
                out['odd panels: realized by explicit ratings'] += real
    return out


if __name__ == '__main__':
    panels = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    with Pool() as pool:
        total = sum(pool.map(run, [(s, panels) for s in range(4)]), Counter())
    total['violations'] += 0
    assert total['violations'] == 0
    assert total['odd panels: predicted reversals'] == total['odd panels: realized by explicit ratings']
    json.dump(total, open('exact_choice_checks.json', 'w'), indent=1)
    print(json.dumps(total, indent=1))
