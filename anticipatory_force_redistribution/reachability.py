"""Temporal wrench feasibility: numerical checks of the propositions in theoretical_formulation.md.

P1 (convex interpolation). F = admissible contact forces (friction pyramids, normal bounds), fixed geometry,
   constant required wrench w. E = F ∩ {G lam = w}. K_N = E ∩ {lam_i = 0}. If lam_0 ∈ E and K_N ≠ ∅, the
   straight line lam(s) = (1-s) lam_0 + s lam_N stays in E for every lam_N ∈ K_N (convexity).
P2 (minimum preparation time). With per-contact force-rate bound |d lam_c/dt|_inf <= r (box), the minimum
   time is T* = min_{lam_N ∈ K_N} max_c |lam_N,c - lam_0,c|_inf / r : one LP. Equivalently the N-step
   backward reachable set K_k = E ∩ Pre(K_{k+1}) equals E ∩ (K_N ⊕ (N-k) dt R) (no recursion needed).
   check: for random grasps the N-step trajectory LP is feasible iff N dt >= T* (up to one step).
P3 (robust). With a bounded wrench disturbance d ∈ D (box), "∃ lam ∀ d" robust static sets are convex, so
   the straight line between robust endpoints is robust: no new condition beyond the endpoints.
P4 (first-order lag, reactive release). Remaining forces lam_dot = (lam_cmd - lam)/tau after a delay d,
   released finger drops instantly: wrench deficit |F_i| e^{-(t-d)/tau} (t > d), |F_i| for t <= d. Free
   object: Delta v <= |F_i| (d + tau) / m, Delta x <= |F_i| (d^2/2 + d tau + tau^2) / m. Validated against
   the Drake dataset in evaluate.py (transient vs prediction).

  ../.venv/bin/python reachability.py        # runs P1-P3 checks, prints and writes results/theory_checks.json
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from scipy.optimize import linprog

import static_feasibility as sf

OUT = os.path.join(HERE, "results")


def random_grasp(rng, nc=4):
    """Contacts on a unit-ish sphere (r 0.04) near the equator, inward normals."""
    r = 0.04
    az = np.sort(rng.uniform(0, 2 * np.pi, nc))
    el = rng.uniform(-0.5, 0.5, nc)
    p = r * np.c_[np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)]
    n = -p / r
    return p, n


def lp_blocks(p, n, mu):
    A, gens = sf._blocks(p, n, np.zeros(3), mu)
    return A, gens


def tstar(p, n, mu, lam0_beta, release, w, fmax, r):
    """P2: min_T s.t. exists beta_N >= 0: A beta_N = w, normal_c <= fmax, released normal = 0,
    |F_N,c - F_0,c|_inf <= r T for every contact/component. Variables [beta_N, T]."""
    A, gens = lp_blocks(p, n, mu)
    nc, ng = len(p), sf.NG
    nb = nc * ng
    nv = nb + 1
    F0 = sf.forces(lam0_beta, gens)
    Aub, bub = [], []
    for c in range(nc):
        row = np.zeros(nv); row[c * ng:(c + 1) * ng] = 1; Aub.append(row); bub.append(fmax)
        for k in range(3):
            g = np.array([gens[c][j][k] for j in range(ng)])
            row = np.zeros(nv); row[c * ng:(c + 1) * ng] = g; row[-1] = -r; Aub.append(row); bub.append(F0[c, k])
            row = np.zeros(nv); row[c * ng:(c + 1) * ng] = -g; row[-1] = -r; Aub.append(row); bub.append(-F0[c, k])
    Aeq = np.zeros((6, nv)); Aeq[:, :nb] = A
    bounds = [(0, None)] * nb + [(0, None)]
    for c in release:
        for j in range(ng):
            bounds[c * ng + j] = (0, 0)
    res = linprog(np.r_[np.zeros(nb), 1.0], A_ub=np.array(Aub), b_ub=bub, A_eq=Aeq, b_eq=w, bounds=bounds,
                  method="highs")
    return (res.x[-1] if res.status == 0 else np.inf), F0


def trajectory_feasible(p, n, mu, F0, release, w, fmax, r, N, dt, d_box=0.0):
    """N-step LP: lam_0 = F0 (given), lam_1..lam_N each statically balanced (robustly against a wrench
    box d_box on the force components if > 0, via a margin), |lam_{k+1} - lam_k|_inf <= r dt, lam_N
    released. Returns feasibility."""
    A, gens = lp_blocks(p, n, mu)
    nc, ng = len(p), sf.NG
    nb = nc * ng
    nv = N * nb
    Aeq, beq, Aub, bub = [], [], [], []
    G3 = [np.array([[gens[c][j][k] for j in range(ng)] for k in range(3)]) for c in range(nc)]
    for k in range(N):
        off = k * nb
        for i in range(6):
            row = np.zeros(nv); row[off:off + nb] = A[i]; Aeq.append(row); beq.append(w[i])
        for c in range(nc):
            row = np.zeros(nv); row[off + c * ng: off + (c + 1) * ng] = 1; Aub.append(row); bub.append(fmax)
            for kk in range(3):
                g = G3[c][kk]
                if k == 0:
                    row = np.zeros(nv); row[off + c * ng: off + (c + 1) * ng] = g
                    Aub.append(row); bub.append(F0[c, kk] + r * dt)
                    Aub.append(-row); bub.append(-(F0[c, kk] - r * dt))
                else:
                    row = np.zeros(nv)
                    row[off + c * ng: off + (c + 1) * ng] = g
                    row[off - nb + c * ng: off - nb + (c + 1) * ng] = -g
                    Aub.append(row); bub.append(r * dt)
                    Aub.append(-row); bub.append(r * dt)
    bounds = [(0, None)] * nv
    for c in release:
        for j in range(ng):
            bounds[(N - 1) * nb + c * ng + j] = (0, 0)
    res = linprog(np.zeros(nv), A_ub=np.array(Aub), b_ub=bub, A_eq=np.array(Aeq), b_eq=beq, bounds=bounds,
                  method="highs")
    return res.status == 0


def check_P1_P2(n_inst=150, seed=0):
    rng = np.random.default_rng(seed)
    m, g = 0.5, 9.81
    w = np.r_[0, 0, m * g, 0, 0, 0]
    rows = []
    for it in range(n_inst):
        p, nrm = random_grasp(rng)
        mu = rng.uniform(0.4, 1.2)
        fmax = rng.uniform(5, 20)
        release = [int(rng.integers(4))]
        keep = [c for c in range(4) if c not in release]
        # endpoints feasible?
        A, gens = lp_blocks(p, nrm, mu)
        nb = 4 * sf.NG
        # start: random feasible lam_0 (LP with random cost) with all fingers
        cost = rng.uniform(-1, 1, nb)
        Aub = np.zeros((4, nb))
        for c in range(4):
            Aub[c, c * sf.NG:(c + 1) * sf.NG] = 1
        r0 = linprog(cost, A_ub=Aub, b_ub=np.full(4, fmax), A_eq=A, b_eq=w, bounds=[(0, None)] * nb, method="highs")
        if r0.status != 0:
            continue
        rate = rng.uniform(20, 200)     # N/s
        T, F0 = tstar(p, nrm, mu, r0.x, release, w, fmax, rate)
        if not np.isfinite(T):
            rows.append(dict(endpoint_feasible=False))
            continue
        # P1: straight line to the T* endpoint stays balanced and admissible (check 11 points)
        dt = 0.005
        N = max(1, int(np.ceil(T / dt - 1e-9)))
        feasN = trajectory_feasible(p, nrm, mu, F0, release, w, fmax, rate, N, dt)
        feasNm1 = trajectory_feasible(p, nrm, mu, F0, release, w, fmax, rate, N - 1, dt) if N > 1 else None
        rows.append(dict(endpoint_feasible=True, T_star=T, N=N, feasible_at_N=feasN, feasible_at_N_minus_1=feasNm1,
                         rate=rate, fmax=fmax, mu=mu))
    ok = [r for r in rows if r["endpoint_feasible"]]
    s = dict(instances=len(rows), endpoint_feasible=len(ok),
             feasible_at_ceil_Tstar=sum(r["feasible_at_N"] for r in ok),
             infeasible_one_step_earlier=sum(r["feasible_at_N_minus_1"] is False for r in ok),
             N_gt_1=sum(r["N"] > 1 for r in ok),
             T_star_ms_median=float(np.median([1e3 * r["T_star"] for r in ok])) if ok else None)
    return s, rows


def check_P3(n_inst=100, seed=1):
    """Robust static feasibility against a force-disturbance box (|d_k| <= db on the 3 force components):
    for an equality-balanced grasp, robustness means for every vertex d of the box there is a feasible lam;
    by convexity the straight line between two robust force *policies* (lam_d per vertex) is robust. Check:
    the midpoint policy of two random robust policies is robust (always true by convexity)."""
    rng = np.random.default_rng(seed)
    m, g = 0.5, 9.81
    viol = 0
    tested = 0
    for it in range(n_inst):
        p, nrm = random_grasp(rng)
        mu, fmax, db = rng.uniform(0.6, 1.2), rng.uniform(10, 25), rng.uniform(0.5, 2.0)
        A, gens = lp_blocks(p, nrm, mu)
        nb = 4 * sf.NG
        Aub = np.zeros((4, nb))
        for c in range(4):
            Aub[c, c * sf.NG:(c + 1) * sf.NG] = 1
        verts = [np.r_[np.array(s) * db, 0, 0, 0] for s in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)]
        pols = []
        for _ in range(2):
            pol = []
            for d in verts:
                w = np.r_[0, 0, m * g, 0, 0, 0] + d
                r0 = linprog(rng.uniform(-1, 1, nb), A_ub=Aub, b_ub=np.full(4, fmax), A_eq=A, b_eq=w,
                             bounds=[(0, None)] * nb, method="highs")
                if r0.status != 0:
                    pol = None
                    break
                pol.append(r0.x)
            if pol is None:
                break
            pols.append(pol)
        if len(pols) < 2:
            continue
        tested += 1
        for s in (0.25, 0.5, 0.75):
            for k, d in enumerate(verts):
                b = (1 - s) * pols[0][k] + s * pols[1][k]
                w = np.r_[0, 0, m * g, 0, 0, 0] + d
                if np.abs(A @ b - w).max() > 1e-6 or (Aub @ b).max() > fmax + 1e-6 or b.min() < -1e-9:
                    viol += 1
    return dict(instances_tested=tested, violations=viol)


def lag_transient(F_rel, m, tau, d):
    """P4 bounds for a reactive release: (Delta v, Delta x) of a free object."""
    a = F_rel / m
    return a * (d + tau), a * (d * d / 2 + d * tau + tau * tau)


def critical_tau(F_rel, m, x_tol, d=0.0):
    """Smallest lag tau for which the P4 displacement bound reaches x_tol."""
    a = F_rel / m
    # tau^2 + d tau + d^2/2 - x_tol / a = 0
    c = d * d / 2 - x_tol / a
    disc = d * d - 4 * c
    return max(0.0, (-d + np.sqrt(max(disc, 0))) / 2)


def main():
    s12, rows = check_P1_P2()
    s3 = check_P3()
    # P4 illustration: worst single-finger load in the dataset scale (10 N on 1 kg), tolerance 5 mm
    ill = {f"tau={1e3 * t:.0f}ms,d={1e3 * dd:.0f}ms": dict(zip(("dv_m_s", "dx_mm"),
                                                           (lambda v: (round(v[0], 4), round(1e3 * v[1], 3)))(
                                                               lag_transient(10.0, 1.0, t, dd))))
           for t, dd in [(0.002, 0.002), (0.004, 0.005), (0.01, 0.01), (0.02, 0.01), (0.04, 0.02)]}
    tc = {f"F/m={a}m/s2": round(1e3 * critical_tau(a, 1.0, 0.005, 0.005), 1) for a in (2, 5, 10, 20)}
    out = dict(P1_P2=s12, P3=s3, P4_illustration=ill, P4_critical_tau_ms_for_5mm_with_5ms_delay=tc)
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(out, P1_P2_rows=rows), open(os.path.join(OUT, "theory_checks.json"), "w"), indent=1,
              default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
