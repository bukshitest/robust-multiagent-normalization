"""Section 6 (Tables 2-5, minimum widths of Fig. 1): complete decision with eight assessors and twelve variants.

Uses the first replicate of the TVbo ratings (CRAN package lmerTest); see README for obtaining the data.
Criteria, orientations and weights are illustrative assumptions fixed before the results were computed."""
import csv
import itertools

import numpy as np
import pyreadr

from panel_loader import D
from panels import data

X = data()['Televisions'][0]
NAMES = list(pyreadr.read_r(D + '/lmerTest/data/TVbo.rda')['TVbo'].columns[4:])
VARIANTS = [f'TV{a}-{b}' for a in (1, 2, 3) for b in (1, 2, 3, 4)]
K = len(X)
FLOOR = .02 * (X.max() - X.min())
W = np.array([.40, .35, .25])
COST = {'Noise', 'Flickeringstationary', 'Flickeringmovement', 'Distortion', 'Dimglasseffect',
        'Cutting', 'Flossyedges', 'Elasticeffect'}
CRITERIA = ('Sharpness', 'Noise', 'Distortion')
METHODS = ('median_floor', 'trimmed', 'minmax')
K1, K2 = (K + 1) // 2, (K + 2) // 2


def scale(x, method):
    """Lower end and divisor for each criterion of an assessors x alternatives x criteria array."""
    if method == 'minmax':
        low = x.min((0, 1))
        return low, x.max((0, 1)) - low
    if method == 'trimmed':
        t = np.sort(x, 1)
        low = t[:, 1].min(0)
        return low, t[:, -2].max(0) - low
    low = np.median(x.min(1), 0)
    return low, np.maximum(np.median(x.max(1), 0) - low, FLOOR)


def normalize(x, low, width, cost):
    y = np.where(width > 0, np.clip((x - low) / np.where(width > 0, width, 1), 0, 1), 1.)
    return np.where(cost, 1 - y, y)


def shortfall(F):
    return np.round((W * (F.max(0) - F)).max(1), 12)


def choose(F):
    return int(np.lexsort((np.arange(len(F)), -np.round((W * F).sum(1), 12), shortfall(F)))[0])


def choice(x, method, cost, members=slice(None)):
    return choose(normalize(x, *scale(x, method), cost)[members].mean(0))


def corners(low, high, b):
    """Attainable limits of the two medians (Proposition 1)."""
    low, high = np.sort(low, 0), np.sort(high, 0)
    mean = lambda a, i, j: (a[i - 1] + a[j - 1]) / 2
    return mean(low, K1 - b, K2 - b), mean(low, K1, K2), mean(high, K1 - b, K2 - b), mean(high, K1, K2)


def minimum_width(low, high, b):
    """Algorithm 1 for one criterion: exact minimum width and common witness point."""
    z = np.unique(np.r_[low, high])
    g = lambda c: int(c >= K1) + int(c >= K2)
    total, witness = 0., None
    for left, right in zip(z[:-1], z[1:]):
        A, B = (low <= left).sum(), (high <= left).sum()
        c0, cb = g(A) - g(B), g(A + b) - g(B + b)
        total += (right - left) * min(c0, cb)
        if witness is None and cb < c0:
            witness = left
    witness = z[-1] if witness is None else witness
    direct = np.median(np.r_[high, [witness] * b]) - np.median(np.r_[low, [witness] * b])
    assert abs(direct - total / 2) < 1e-9
    return total / 2, witness


def write(name, rows):
    with open(name, 'w', newline='', encoding='utf-8') as f:
        out = csv.DictWriter(f, rows[0])
        out.writeheader()
        out.writerows(rows)


def limits(x, cost):
    """Table 3 and the scale search of Step 6."""
    low, high = x.min(1), x.max(1)
    rows = []
    for b in (1, 2, 3):
        width_min, width_max, gap, certified, changed = [], [], [], 0, 0
        sets = [list(s) for s in itertools.combinations(range(K), K - b)]
        for s in sets:
            l, h = low[s], high[s]
            exact = [minimum_width(l[:, j], h[:, j], b) for j in range(3)]
            Llo, Lhi, Hlo, Hhi = corners(l, h, b)
            width_min.append([e[0] for e in exact])
            width_max.append(Hhi - Llo)
            top = normalize(x[s], Llo, np.maximum(Hlo - Llo, FLOOR), False)
            bottom = normalize(x[s], Lhi, np.maximum(Hhi - Lhi, FLOOR), False)
            delta = (top - bottom).max((0, 1))
            gap.append(delta)
            F = normalize(x[s], *scale(x, 'median_floor'), cost).mean(0)
            order = np.sort(shortfall(F))
            certified += bool(order[1] - order[0] > 4 * (W * delta).max())
            options = []
            for j in range(3):
                point = [exact[j][1]] * b
                options.append([(Llo[j], Hlo[j]), (Lhi[j], Hhi[j]), (Llo[j], Hhi[j]),
                                (np.median(np.r_[l[:, j], point]), np.median(np.r_[h[:, j], point]))])
            changed += any(
                choose(normalize(x[s], np.array(c)[:, 0],
                                 np.maximum(np.array(c)[:, 1] - np.array(c)[:, 0], FLOOR), cost).mean(0)) != choose(F)
                for c in itertools.product(*options))
        row = dict(b=b, sets=len(sets))
        for j, name in enumerate(CRITERIA):
            row[name + '_min_width'] = round(min(w[j] for w in width_min), 10)
            row[name + '_max_width'] = round(max(w[j] for w in width_max), 10)
            row[name + '_max_score_gap'] = round(max(g[j] for g in gap), 10)
        rows.append(row | dict(certified_sets=certified, sets_with_changed_choice=changed))
    write('television_limits.csv', rows)


def recording_errors(attribute_sets):
    """Changed choices after a tenfold error by b assessors in one criterion."""
    count = {(b, m): [0, 0, 0] for b in (1, 2, 3) for m in METHODS}
    for t in attribute_sets:
        x, cost = X[:, :, list(t)], np.array([NAMES[j] in COST for j in t])
        base = {m: choice(x, m, cost) for m in METHODS}
        for b in (1, 2, 3):
            for s in itertools.combinations(range(K), b):
                good = [i for i in range(K) if i not in s]
                ref = {m: choice(x, m, cost, good) for m in METHODS}
                for j in range(3):
                    y = x.copy()
                    y[list(s), :, j] *= 10
                    for m in METHODS:
                        F = normalize(y, *scale(y, m), cost)
                        c = count[b, m]
                        c[0] += 1
                        c[1] += choose(F.mean(0)) != base[m]
                        c[2] += choose(F[good].mean(0)) != ref[m]
    return [dict(b=b, method=m, cases=c[0], changed_all=c[1], changed_unaffected=c[2]) for (b, m), c in count.items()]


def main():
    index = [NAMES.index(c) for c in CRITERIA]
    x, cost = X[:, :, index], np.array([c in COST for c in CRITERIA])
    F = normalize(x, *scale(x, 'median_floor'), cost).mean(0)
    S = shortfall(F)
    write('television_scores.csv', [dict(variant=VARIANTS[i], **{c: round(F[i, j], 10) for j, c in enumerate(CRITERIA)},
                                         shortfall=S[i]) for i in np.argsort(S, kind='stable')])
    assert len({choice(x, m, cost) for m in METHODS}) == 1
    limits(x, cost)
    write('television_errors.csv', recording_errors([index]))
    write('television_errors_all_triples.csv', recording_errors(itertools.combinations(range(len(NAMES)), 3)))


if __name__ == '__main__':
    main()
