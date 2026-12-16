"""Section 6.11: coordinator-free scale agreement by W-MSR resilient consensus.

Normal agents agree on the lower and upper endpoint of each criterion by the
W-MSR iteration [18] on a fixed communication graph, while F malicious agents
broadcast stealthy values that push the endpoints towards collapse. The script
checks the envelope and current-margin certificate of Proposition 9 and writes
resilient_scale.csv, resilient_scale_summary.csv and resilient_scale_trace.csv
to the working directory. The decision aggregation averages the normal agents'
matrices only (oracle-assisted evaluation); iteration 400 is a terminal proxy for
the limit.
"""
import csv, itertools
import numpy as np

W = np.array([0.40, 0.35, 0.25])
TAUS = [0.005, 0.020, 0.080]
CONVENTIONS = {'zero_width_1': 1.0, 'zero_width_0': 0.0}
SEED, DRAWS, N, K, F = 2026121621, 400, 35, 11, 2
OFFSETS = (1, 2, 3, 4)                     # circulant graph C(11; 1, 2, 3, 4)
CHECK_T = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50]
T_REF = 400


def circulant(k, offsets):
    A = np.zeros((k, k), bool)
    for i in range(k):
        for o in offsets:
            A[i, (i + o) % k] = A[i, (i - o) % k] = True
    return A


def is_rs_robust(A, r, s):
    """Brute-force (r, s)-robustness check (LeBlanc et al. [18], Definition 5)."""
    k = len(A)
    for lab in itertools.product((0, 1, 2), repeat=k):
        S1 = [i for i in range(k) if lab[i] == 1]; S2 = [i for i in range(k) if lab[i] == 2]
        if not S1 or not S2:
            continue
        def X(S):
            out = set(range(k)) - set(S)
            return sum(1 for i in S if A[i, list(out)].sum() >= r)
        x1, x2 = X(S1), X(S2)
        if not (x1 == len(S1) or x2 == len(S2) or x1 + x2 >= s):
            return False
    return True


def wmsr_step(x, A, normal, adv_val):
    """One synchronous W-MSR update for all normal agents; adv_val gives malicious broadcasts."""
    k = len(x); new = x.copy()
    sent = x.copy(); sent[~normal] = adv_val
    for i in np.where(normal)[0]:
        nb = sent[A[i]]
        hi = np.sort(nb[nb > x[i]])[::-1]; lo = np.sort(nb[nb < x[i]])
        eq = nb[nb == x[i]]
        keep = np.concatenate([hi[F:], lo[F:], eq])
        new[i] = (x[i] + keep.sum()) / (1 + len(keep))
    return new


def run_consensus(l0, u0, A, normal, T):
    """Return trajectories of lower/upper endpoint states for T steps (stealthy attack)."""
    L, H = l0.copy(), u0.copy(); trL, trH = [L.copy()], [H.copy()]
    for _ in range(T):
        # malicious agents broadcast the largest normal lower and smallest normal upper
        # state, which survive trimming at the extreme normal agents and push towards collapse
        L = wmsr_step(L, A, normal, L[normal].max())
        H = wmsr_step(H, A, normal, H[normal].min())
        trL.append(L.copy()); trH.append(H.copy())
    return np.array(trL), np.array(trH)


def normalize(Y, L, H, tau=None, conv=1.0):
    if tau is None:
        return np.full_like(Y, conv) if H - L <= 0 else np.clip((Y - L) / (H - L), 0, 1)
    V = max(H, L + tau)
    return np.clip((Y - L) / (V - L), 0, 1)


def choose(Fm):
    ideal = Fm.max(0); S = (W * (ideal - Fm)).max(1); ws = (W * Fm).sum(1)
    x = np.lexsort((np.arange(len(S)), -ws, S))[0]; srt = np.sort(S)
    return int(x), float(srt[1] - srt[0])


def main():
    A = circulant(K, OFFSETS)
    assert is_rs_robust(A, F + 1, F + 1), 'graph is not (F+1, F+1)-robust'
    rng = np.random.default_rng(SEED)
    keys = list(CONVENTIONS) + ['floor_%g' % t for t in TAUS]
    rows, trace, resid_rows = [], [], []
    for omega_lab, omega in [('2^-8', 2.0 ** -8), ('2^-4', 2.0 ** -4), ('2^-1', 0.5)]:
        st = {(key, t): dict(agree=0, certified=0, cert_violation=0)
              for key in keys for t in CHECK_T}
        env_viol, collapse, act, resid = 0, 0, 0, 0.0
        ref_match = {key: 0 for key in keys}
        for _ in range(DRAWS):
            normal = np.ones(K, bool); normal[rng.choice(K, F, replace=False)] = False
            idx = np.where(normal)[0]; h = len(idx)
            lat = rng.beta(2, 2, (N, 3))
            Y = {}
            for i in idx:
                y = lat + rng.normal(0, 0.004, (N, 3)) + rng.uniform(-0.04, 0.04, 3)
                # criterion 1: source-specific level c_i in [0, 1] and narrow local width omega
                c = rng.uniform(0, 1, N); c[:2] = [0, 1]; rng.shuffle(c)
                y[:, 0] = rng.uniform(0, 1) + omega * c
                Y[i] = y
            # endpoint consensus per criterion
            trL = np.zeros((T_REF + 1, K, 3)); trH = np.zeros((T_REF + 1, K, 3))
            for j in range(3):
                l0 = np.zeros(K); u0 = np.zeros(K)
                for i in idx:
                    l0[i], u0[i] = Y[i][:, j].min(), Y[i][:, j].max()
                a, b = run_consensus(l0, u0, A, normal, T_REF)
                trL[:, :, j], trH[:, :, j] = a, b
                lo_env = (l0[idx].min(), l0[idx].max()); hi_env = (u0[idx].min(), u0[idx].max())
                env_viol += int(((a[:, idx] < lo_env[0] - 1e-12) | (a[:, idx] > lo_env[1] + 1e-12)).any()
                                or ((b[:, idx] < hi_env[0] - 1e-12) | (b[:, idx] > hi_env[1] + 1e-12)).any())
            Lstar = trL[T_REF, idx].mean(0); Hstar = trH[T_REF, idx].mean(0)
            collapse += int(Hstar[0] - Lstar[0] <= 0)
            for key in keys:
                tau = None if key in CONVENTIONS else float(key.split('_')[1])
                conv = CONVENTIONS.get(key, 1.0)
                # each normal source normalizes its own matrix with its own consensus state
                def collective(t):
                    mats = [np.column_stack([normalize(Y[i][:, j], trL[t, i, j], trH[t, i, j], tau, conv)
                                             for j in range(3)]) for i in idx]
                    return np.mean(mats, 0)
                xref, mref = choose(np.column_stack([np.mean([normalize(Y[i][:, j], Lstar[j], Hstar[j], tau, conv)
                                                              for i in idx], 0) for j in range(3)]))
                # attack-free reference: Algorithm 2 (median endpoints) on the reliable reports only
                Lm = [np.median([Y[i][:, j].min() for i in idx]) for j in range(3)]
                Hm = [np.median([Y[i][:, j].max() for i in idx]) for j in range(3)]
                x0, _ = choose(np.column_stack([np.mean([normalize(Y[i][:, j], Lm[j], Hm[j], tau, conv)
                                                         for i in idx], 0) for j in range(3)]))
                ref_match[key] += int(x0 == xref)
                if key == 'floor_0.02':
                    act += int(Hstar[0] - Lstar[0] < tau)
                for t in CHECK_T:
                    xt, mt = choose(collective(t))
                    r = st[(key, t)]; r['agree'] += int(xt == xref)
                    if tau is not None:
                        # current-margin certificate of Proposition 9(iv): criterion-wise spreads at step t
                        Dj = np.array([max(np.ptp(trL[t, idx, j]), np.ptp(trH[t, idx, j])) for j in range(3)])
                        E = float((W * np.minimum(1.0, Dj / tau)).max())
                        if mt > 4 * E:
                            r['certified'] += 1; r['cert_violation'] += int(xt != xref)
            resid = max(resid, max(max(np.ptp(trL[T_REF, idx, j]), np.ptp(trH[T_REF, idx, j])) for j in range(3)))
            if omega_lab == '2^-4':
                gap = [max(max(np.ptp(trL[t, idx, j]), np.ptp(trH[t, idx, j])) for j in range(3)) for t in range(0, 51)]
                trace.append(gap)
        for key in keys:
            for t in CHECK_T:
                rows.append(dict(omega=omega_lab, method=key, t=t, total=DRAWS, limit_matches_attack_free=ref_match[key],
                                 **st[(key, t)]))
        print(f'omega={omega_lab}: envelope violations={env_viol}, limit collapse={collapse}/{DRAWS}, '
              f'floor 0.020 active on criterion 1={act}/{DRAWS}, max terminal spread at t={T_REF}: {resid:.3e}')
        resid_rows.append(dict(omega=omega_lab, envelope_violations=env_viol, limit_collapse=collapse,
                               floor_0_02_active=act, terminal_spread_max=resid, total=DRAWS))
        assert env_viol == 0
    assert all(r['cert_violation'] == 0 for r in rows), 'Proposition 9 certificate violated'
    with open('resilient_scale.csv', 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=['omega', 'method', 't', 'agree', 'certified', 'cert_violation',
                                           'limit_matches_attack_free', 'total'])
        wr.writeheader(); wr.writerows(rows)
    with open('resilient_scale_summary.csv', 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=list(resid_rows[0])); wr.writeheader(); wr.writerows(resid_rows)
    tr = np.array(trace)
    with open('resilient_scale_trace.csv', 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f); wr.writerow(['t', 'median_spread', 'max_spread'])
        for t in range(tr.shape[1]):
            wr.writerow([t, float(np.median(tr[:, t])), float(tr[:, t].max())])
    for r in rows:
        if r['t'] in (1, 5, 10, 20, 50):
            print(r)


if __name__ == '__main__':
    main()
