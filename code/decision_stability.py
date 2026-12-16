"""Section 6.10: decision-level stability under exact range collapse.

Extends the majority-preserving collapse design (Section 6.9) to a complete
three-criterion decision task and checks the margin condition of Corollary 2.
Writes decision_stability.csv to the working directory.
"""
import csv
import numpy as np

W = np.array([0.40, 0.35, 0.25])           # criterion weights (Section 6.3)
FLOORS = [0.002, 0.005, 0.010, 0.020, 0.040, 0.080, 0.160]
CONVENTIONS = {'zero_width_1': 1.0, 'zero_width_0': 0.0, 'zero_width_0.5': 0.5}
SEED, DRAWS, N = 2026121520, 400, 35


def normalize(mats, tau=None, conv=1.0):
    """Median-extrema clipped normalization; tau=None gives the unregularized rule (3)."""
    K, n, J = mats.shape
    out = np.empty_like(mats)
    for j in range(J):
        L = float(np.median(mats[:, :, j].min(1)))
        H = float(np.median(mats[:, :, j].max(1)))
        d = H - L
        if tau is None:
            out[:, :, j] = conv if d == 0 else np.clip((mats[:, :, j] - L) / d, 0, 1)
        else:
            out[:, :, j] = np.clip((mats[:, :, j] - L) / max(d, tau), 0, 1)
    return out


def choose(F):
    """Weighted Chebyshev selection with the tie rule of Section 6.3; returns (index, margin)."""
    ideal = F.max(0)
    S = (W * (ideal - F)).max(1)
    ws = (W * F).sum(1)
    x = np.lexsort((np.arange(len(S)), -ws, S))[0]
    srt = np.sort(S)
    return int(x), float(srt[1] - srt[0])


def main():
    rng = np.random.default_rng(SEED)
    s, eps = 1.0, 2.0 ** -14
    keys = list(CONVENTIONS) + ['floor_%g' % t for t in FLOORS]
    rows = []
    for ratio, label in [(0.0, '0'), (2.0 ** -12, '2^-12'), (2.0 ** -8, '2^-8')]:
        w = ratio * s
        st = {k: dict(changed=0, certified=0, certified_changed=0, total=0) for k in keys}
        for _ in range(DRAWS):
            lat = rng.beta(2, 2, (N, 2))
            mats = np.empty((3, N, 3))
            a = np.concatenate([[0, s], rng.uniform(0, s, N - 2)]); rng.shuffle(a)
            b = np.concatenate([[s - w, 2 * s - w], rng.uniform(s - w, 2 * s - w, N - 2)]); rng.shuffle(b)
            mats[0, :, 0], mats[1, :, 0], mats[2, :, 0] = a, b, s - w / 2
            for k in range(3):
                mats[k, :, 1:] = lat + rng.normal(0, 0.004, (N, 2)) + rng.uniform(-0.04, 0.04, 2)
            mats[2, :, 1:] += 2 * rng.choice([-1, 1], 2)   # replaced source: coherent shift
            pert = mats.copy(); pert[1, :, 0] -= eps          # translate second reliable source
            for key in keys:
                if key in CONVENTIONS:
                    tau, conv = None, CONVENTIONS[key]
                else:
                    tau, conv = float(key.split('_')[1]), 1.0
                x0, m0 = choose(normalize(mats, tau, conv).mean(0))
                x1, _ = choose(normalize(pert, tau, conv).mean(0))
                r = st[key]; r['total'] += 1; r['changed'] += int(x0 != x1)
                if tau is not None:
                    delta = min(1.0, 2 * eps / tau)            # (a + e)/tau with a = e = eps
                    if m0 > 4 * W.max() * delta:
                        r['certified'] += 1; r['certified_changed'] += int(x0 != x1)
        for key in keys:
            rows.append(dict(width_ratio=label, method=key, **st[key]))
    with open('decision_stability.csv', 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=['width_ratio', 'method', 'changed', 'certified', 'certified_changed', 'total'])
        wr.writeheader(); wr.writerows(rows)
    assert all(r['certified_changed'] == 0 for r in rows), 'Corollary 2 certificate violated'
    for r in rows:
        print(r)


if __name__ == '__main__':
    main()
