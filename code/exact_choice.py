"""Exact test of whether a selected alternative can be overtaken (Theorem 2, Proposition 7).

A panel is an array Y[assessor, alternative, criterion]. For a fixed set of h = K - b assessors, the other b
may report anything. overtakers(...) returns the alternatives that can obtain a strictly smaller largest
weighted shortfall than a given alternative for some admissible pair of scale ends in every criterion.

The admissible pairs are the box [L_lo, L_hi] x [H_lo, H_hi] intersected with H - L >= d_min (Algorithm 1).
On the cells between neighbouring ratings all scores are affine in (1/D, L/D), so each condition of Theorem 2
is decided by clipping polygons. Where H - L < tau the divisor is tau and the cells are segments in L.
Tolerance: 1e-10.
"""
import itertools
import math

import numpy as np

TOL = 1e-10


def scan_width(l, u, b):
    """Algorithm 1: exact minimum width for the fixed intervals [l_i, u_i] and b replaceable assessors."""
    k = len(l) + b
    r1, r2 = (k + 1) // 2, k // 2 + 1
    def g(c):
        return int(c >= r1) + int(c >= r2)
    # Sort the endpoints once, group tied endpoints and update cumulative counts.
    # np.unique sorts in O(h log h); the following scan is O(h).
    values, inverse = np.unique(np.r_[l, u], return_inverse=True)
    lower_counts = np.bincount(inverse[:len(l)], minlength=len(values))
    upper_counts = np.bincount(inverse[len(l):], minlength=len(values))
    A = B = 0
    total = 0.0
    for i, (left, right) in enumerate(zip(values, values[1:])):
        A += int(lower_counts[i])
        B += int(upper_counts[i])
        total += (right - left) * min(g(A) - g(B), g(A + b) - g(B + b))
    return total / 2


def end_limits(v, b):
    """Smallest and largest attainable median when b values are added to the fixed values v (Proposition 1)."""
    v = np.sort(v)
    k = len(v) + b
    k1, k2 = (k + 1) // 2 - 1, k // 2
    return (v[k1 - b] + v[k2 - b]) / 2, (v[k1] + v[k2]) / 2


def clip(poly, value):
    """Part of a convex polygon where value >= 0. Rows are vertices, columns are affine quantities."""
    out = []
    n = len(poly)
    for i in range(n):
        p, q, a, c = poly[i], poly[(i + 1) % n], value[i], value[(i + 1) % n]
        if a >= 0:
            out.append(p)
        if (a > 0 > c) or (a < 0 < c):
            out.append(p + (q - p) * (a / (a - c)))
    return np.array(out).reshape(-1, poly.shape[1])


class Criterion:
    """Admissible collective scores of one criterion for the fixed ratings A[assessor, alternative]."""

    def __init__(self, A, b, tau, cost, everyone):
        self.b, self.everyone, self.k = b, everyone, len(A) + b
        l, u = A.min(1), A.max(1)
        (self.l_lo, self.l_hi), (self.h_lo, self.h_hi) = end_limits(l, b), end_limits(u, b)
        self.d_min = scan_width(l, u, b)
        self.tau, self.floor_inactive = tau, bool(self.d_min >= tau - TOL)
        s = np.sort(l)
        t = np.sort(u)
        k1, k2 = (self.k + 1) // 2 - 1, self.k // 2
        # Every pair in the admissible region can be produced by b copies of one interval.
        self.pairs_exact = bool(self.k % 2 or b == 0 or s[k2] <= t[k1 - b])
        self.A, self.cost = A, cost
        self.cells = list(self._cells())
        self.table = np.vstack(self.cells)

    def _cells(self):
        grid = np.unique(self.A)
        ls = np.r_[self.l_lo, grid[(grid > self.l_lo) & (grid < self.l_hi)], self.l_hi]
        hs = np.r_[self.h_lo, grid[(grid > self.h_lo) & (grid < self.h_hi)], self.h_hi]
        for i in range(max(1, len(ls) - 1)):
            for j in range(max(1, len(hs) - 1)):
                a, c = ls[i], ls[min(i + 1, len(ls) - 1)]
                e, f = hs[j], hs[min(j + 1, len(hs) - 1)]
                v = np.array([[a, e], [c, e], [c, f], [a, f]], float)
                v = clip(v, v[:, 1] - v[:, 0] - max(self.d_min, self.tau) + TOL)
                if len(v):
                    yield self.score(v)
        if self.floor_inactive:
            return
        lo, hi = max(self.l_lo, self.h_lo - self.tau), min(self.l_hi, self.h_hi - self.d_min)
        if lo <= hi + TOL:
            cut = np.unique(np.r_[grid, grid - self.tau])
            cut = np.r_[lo, cut[(cut > lo) & (cut < hi)], hi]
            for a, c in zip(cut, cut[1:]):
                L = np.array([a, c])
                yield self.score(np.column_stack([L, np.minimum(self.h_hi, L + self.tau)]))

    def score(self, v):
        """Mean scores of the fixed assessors at the scale ends v = (L, H), followed by 1/D and L/D."""
        L, D = v[:, 0], np.maximum(v[:, 1] - v[:, 0], self.tau)
        s = np.clip((self.A[None] - L[:, None, None]) / D[:, None, None], 0, 1)
        return np.column_stack([((1 - s) if self.cost else s).mean(1), 1 / D, L / D])

    def _mix(self, F, high):
        """Add the scores of the replaced assessors, 1 for the alternatives in high and 0 otherwise."""
        if not self.everyone:
            return F
        extra = np.zeros(self.A.shape[1])
        extra[high] = 1
        out = F.copy()
        out[:, :-2] = ((self.k - self.b) * F[:, :-2] + self.b * extra) / self.k
        return out

    def _ends(self, row):
        """Scale ends (L, H) of a vertex."""
        return row[-1] / row[-2], min(self.h_hi, (1 + row[-1]) / row[-2])

    def least_gap(self, x):
        """Smallest attainable distance of alternative x from the best score, and the scale ends attaining it."""
        n = self.A.shape[1]
        G = self._mix(self.table, [x])
        gap = G[:, :n].max(1) - G[:, x]
        i = int(gap.argmin())
        best, at = gap[i], G[i]
        for F in self.cells:
            F = self._mix(F, [x])
            if F[:, :n].min(0).max() - F[:, x].max() >= best - TOL:
                continue
            for y in range(n):
                part = F
                for z in range(n):
                    if z != y and len(part):
                        part = clip(part, part[:, y] - part[:, z])
                if len(part):
                    gap = part[:, y] - part[:, x]
                    if gap.min() < best:
                        best, at = gap.min(), part[int(gap.argmin())]
        return best, self._ends(at)

    def exceed(self, x, rival, level):
        """Scale ends with F_rival > F_x and best score - F_x > level, or None if there are none."""
        n = self.A.shape[1]
        high = [y for y in range(n) if y != x]
        G = self._mix(self.table, high)
        gap, lead = G[:, :n].max(1) - G[:, x], G[:, rival] - G[:, x]
        if gap.max() <= level + TOL or lead.max() <= TOL:
            return None
        ok = np.minimum(gap - level, lead)
        if ok.max() > TOL:
            return self._ends(G[int(ok.argmax())])
        for F in self.cells:
            F = self._mix(F, high)
            part = clip(F, F[:, rival] - F[:, x] - TOL)
            if len(part):
                gap = part[:, :n].max(1) - part[:, x]
                if gap.max() > level + TOL:
                    return self._ends(part[int(gap.argmax())])
        return None

    def reaches(self, x, rival, level):
        """Conservative numerical feasibility of both NON-STRICT inequalities.

        At a candidate scale, F_rival >= F_x and max(F)-F_x >= level.
        Expanding closed halfspaces by TOL deliberately treats near ties as
        potential competitors, rather than certifying uniqueness from rounding.
        This is not a secondary tie-break test.
        """
        n = self.A.shape[1]
        high = [y for y in range(n) if y != x]
        G = self._mix(self.table, high)
        gap, lead = G[:, :n].max(1) - G[:, x], G[:, rival] - G[:, x]
        if gap.max() < level - TOL or lead.max() < -TOL:
            return False
        if np.any((lead >= -TOL) & (gap >= level - TOL)):
            return True
        for F in self.cells:
            F = self._mix(F, high)
            part = clip(F, F[:, rival] - F[:, x] + TOL)
            if len(part) and (part[:, :n].max(1)-part[:, x]).max() >= level - TOL:
                return True
        return False

    def report(self, ends, high):
        """Ratings of the b replaced assessors: one common value for the alternatives in high, another for the rest.

        The two values are chosen by bisection so that the medians equal the requested scale ends."""
        l, u = self.A.min(1), self.A.max(1)

        def solve(v, target):
            lo, hi = self.A.min() - 1, self.A.max() + 1
            for _ in range(80):
                mid = (lo + hi) / 2
                if np.median(np.r_[v, np.repeat(mid, self.b)]) < target:
                    lo = mid
                else:
                    hi = mid
            return hi

        s, t = ends if self.k % 2 else (solve(l, ends[0]), solve(u, ends[1]))
        top, rest = (s, t) if self.cost else (t, s)
        R = np.full((self.b, self.A.shape[1]), rest)
        R[:, high] = top
        return R


def criteria(A, b, tau, cost, everyone=False):
    return [Criterion(A[:, :, j], b, tau[j], cost[j], everyone) for j in range(A.shape[2])]


def overtakers(cs, w, x):
    """Alternatives that can obtain a strictly smaller largest weighted shortfall than x (Theorem 2).

    Returns {rival: replacement ratings R[assessor, alternative, criterion]} that realize the reversal whenever the
    pair of scale ends can be produced by a common interval; check them with reverses(...)."""
    n, J = cs[0].A.shape[1], len(cs)
    out = {}
    for rival in range(n):
        if rival == x:
            continue
        least = [c.least_gap(rival) for c in cs]
        for j, c in enumerate(cs):
            level = max([w[i] * least[i][0] for i in range(J) if i != j], default=0) / w[j]
            ends = c.exceed(x, rival, level)
            if ends:
                others = [y for y in range(n) if y != x]
                out[rival] = np.stack([c.report(ends, others) if i == j else q.report(least[i][1], [rival])
                                       for i, q in enumerate(cs)], 2)
                break
    return out


def potential_competitors(cs, w, x):
    """Alternatives that may tie or beat x on the primary shortfall.

    Empty result certifies a unique primary minimizer (up to the numerical
    tolerance). The non-strict analogue of Theorem 2 is exact mathematically
    when the attainable score sets are compact and represented exactly;
    for relaxed endpoint regions or averaged faulty scores with an active
    floor it is conservative. Do not interpret a nonempty set as a change
    under the deterministic secondary tie-break.
    """
    n, J = cs[0].A.shape[1], len(cs)
    out = set()
    for rival in range(n):
        if rival == x:
            continue
        # least_gap can stop within TOL of the minimum. Lower the
        # returned level before weighting so a numerical overestimate
        # cannot create an artificial uniqueness certificate.
        least = [max(0., c.least_gap(rival)[0] - 2*TOL) for c in cs]
        for j, c in enumerate(cs):
            level = max([w[i] * least[i] for i in range(J) if i != j], default=0) / w[j]
            if c.reaches(x, rival, level):
                out.add(rival)
                break
    return out


def reverses(A, R, w, tau, cost, x, rival, everyone):
    """Recompute the decision with the replacement ratings R and compare rival with x."""
    F = scale(np.concatenate([A, R]), tau, cost)
    S = shortfall((F if everyone else F[:len(A)]).mean(0), w)
    return bool(S[rival] < S[x] - TOL / 10)


def interval_search(A, b, w, tau, cost, x, step=0.1):
    """Rivals that beat x when the replaced assessors' scores are averaged too, found on a grid of common reports.

    Every hit is an explicit replacement, so this complements overtakers(...) for even panels: it can prove that a
    reversal exists, not that none does."""
    h, n, J = A.shape
    k, best = h + b, []
    for j in range(J):
        l, u = A[:, :, j].min(1), A[:, :, j].max(1)
        g = np.unique(np.r_[np.arange(A[:, :, j].min(), A[:, :, j].max() + step / 2, step).round(6), l, u])
        s, t = (q.ravel() for q in np.meshgrid(g, g))
        s, t = s[s <= t], t[s <= t]
        stack = lambda v, r: np.vstack([np.repeat(v[:, None], len(r), 1), np.repeat(r[None], b, 0)])
        L, H = np.median(stack(l, s), 0), np.median(stack(u, t), 0)
        D = np.maximum(H - L, tau[j])
        N = lambda y: np.where(cost[j], 1 - np.clip((y - L) / D, 0, 1), np.clip((y - L) / D, 0, 1))
        fixed = np.array([N(A[:, y, j][:, None]).mean(0) for y in range(n)]) * h
        low, high = (N(t), N(s)) if cost[j] else (N(s), N(t))
        best.append((fixed, b * low, b * high))
    hits = set()
    for rival in range(n):
        if rival == x:
            continue
        least, reach = [], []
        for fixed, low, high in best:
            F = (fixed + low) / k
            F[rival] = (fixed[rival] + high) / k
            least.append((F.max(0) - F[rival]).min())
            F = (fixed + high) / k
            F[x] = (fixed[x] + low) / k
            gap = F.max(0) - F[x]
            reach.append(np.where(F[rival] > F[x] + 1e-9, gap, -1).max())
        for j in range(J):
            level = max([w[i] * least[i] for i in range(J) if i != j], default=0)
            if w[j] * reach[j] > level + 1e-9:
                hits.add(rival)
    return hits


def shortfall(F, w):
    return ((F.max(0) - F) * w).max(1)


def choose(F, w):
    S = shortfall(F, w)
    return int(np.lexsort((np.arange(len(S)), -(F @ w).round(12), S.round(12)))[0])


def scale(Y, tau, cost):
    """Normalized scores of all assessors with median end points and floor tau."""
    L, H = np.median(Y.min(1), 0), np.median(Y.max(1), 0)
    s = np.clip((Y - L) / np.maximum(H - L, tau), 0, 1)
    return np.where(cost, 1 - s, s)
