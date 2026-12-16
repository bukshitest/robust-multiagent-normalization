"""Randomized falsification checks for Propositions 2, 4, 7 and Corollary 2 (not proofs).
Writes theory_checks.json. Seed 2026121630."""
import itertools, json, numpy as np
rng = np.random.default_rng(2026121630)
def med(v): return float(np.median(v))
def N(y, L, H, tau=None):
    if tau is None:
        return 1.0 if H - L <= 0 else float(np.clip((y - L) / (H - L), 0, 1))
    V = max(H, L + tau); return float(np.clip((y - L) / (V - L), 0, 1))
res = {}
# Proposition 4, bound (12): |N - N'| <= (|a| + e) / max(D, D'), pairs not necessarily ordered
viol = 0; n4 = 200000
for _ in range(n4):
    L, H, L2, H2 = rng.normal(0, 1, 4); tau = rng.uniform(0.01, 2); y, y2 = rng.normal(0, 1.5, 2)
    if rng.random() < 0.2: L2, H2 = L + rng.normal(0, 1e-3), H + rng.normal(0, 1e-3)
    e = max(abs(L - L2), abs(H - H2)); a = abs(y - y2)
    D = max(H - L, tau); D2 = max(H2 - L2, tau)
    viol += abs(N(y, L, H, tau) - N(y2, L2, H2, tau)) > (a + e) / max(D, D2) + 1e-12
res['prop4_cases'] = n4; res['prop4_violations'] = int(viol)
# Proposition 2 (odd K): every replacement gives (L,H) in the rectangle with L<=H, and corners/sample points are attainable
viol2 = 0; n2 = 0
for _ in range(3000):
    q = int(rng.integers(1, 4)); K = 2 * q + 1; b = int(rng.integers(1, q + 1)); h = K - b
    lo = rng.uniform(0, 1, h); up = lo + rng.exponential(0.3, h)
    ls, us = np.sort(lo), np.sort(up)
    Llo, Lhi, Hlo, Hhi = ls[q - b], ls[q], us[q - b], us[q]
    for _ in range(20):
        p = rng.normal(0.5, 1, b); r = p + rng.exponential(0.5, b)
        L, H = med(np.r_[lo, p]), med(np.r_[up, r]); n2 += 1
        viol2 += not (Llo - 1e-12 <= L <= Lhi + 1e-12 and Hlo - 1e-12 <= H <= Hhi + 1e-12 and L <= H + 1e-12)
    s = rng.uniform(Llo, Lhi); t = rng.uniform(max(s, Hlo), max(s, Hhi)) if max(s, Hlo) <= Hhi else None
    if t is not None:
        L, H = med(np.r_[lo, [s] * b]), med(np.r_[up, [t] * b]); n2 += 1
        viol2 += abs(L - s) > 1e-12 or abs(H - t) > 1e-12
res['prop2_cases'] = n2; res['prop2_violations'] = int(viol2)
# Proposition 7: exact floor interval versus brute-force score extremes over replacements (K=3, b=1)
viol7 = 0; n7 = 0
for _ in range(3000):
    lo = rng.uniform(0, 10, 2); up = lo + rng.uniform(0, 10, 2)
    ls, us = np.sort(lo), np.sort(up); Llo, Lhi, Hlo, Hhi = ls[0], ls[1], us[0], us[1]
    dlo, dhi = Hlo - Llo, Hhi - Lhi
    y = rng.uniform(Lhi, Hlo) if Lhi < Hlo else rng.uniform(Llo, Hhi)
    a, c = sorted(rng.uniform(0, 1, 2)); v, w = y - Llo, y - Lhi
    ok23 = (a == 0 or w >= a * dhi) and (c == 1 or (v <= 0 if c == 0 else True))
    Tlo = max([0.0] + ([v / c] if 0 < c < 1 and v > c * dlo else []))
    Thi = (w / a) if a > 0 else np.inf
    grid = np.r_[ls, us, -1e6, 1e6]
    for tau in rng.uniform(0.01, 30, 15):
        feas_formula = ok23 and Tlo <= tau <= Thi
        sc = [N(y, med([*lo, p]), med([*up, r]), tau) for p in grid for r in grid if p <= r]
        feas_brute = min(sc) >= a - 1e-12 and max(sc) <= c + 1e-12
        n7 += 1; viol7 += feas_formula != feas_brute
res['prop7_cases'] = n7; res['prop7_disagreements'] = int(viol7)
# Corollary 2: perturb a collective matrix by at most delta_j per criterion; margin > 4E keeps the choice
w = np.array([.4, .35, .25]); viol_c = 0; nc = 0; cert = 0
def S(F): return (w * (F.max(0) - F)).max(1)
for _ in range(20000):
    F = rng.uniform(0, 1, (8, 3)); dl = rng.uniform(0, 0.05, 3); G = np.clip(F + rng.uniform(-1, 1, F.shape) * dl, -9, 9)
    s = S(F); x = int(np.argmin(s)); marg = np.sort(s)[1] - s[x]; E = float((w * dl).max())
    if marg > 4 * E:
        cert += 1; viol_c += int(np.argmin(S(G)) != x)
    nc += 1
res['cor2_cases'] = nc; res['cor2_certified'] = cert; res['cor2_violations'] = viol_c
json.dump(res, open('theory_checks.json', 'w'), indent=1); print(res)
