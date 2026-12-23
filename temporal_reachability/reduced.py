"""Temporal reachability, reduced-order checks (numpy / scipy only, no Drake).

  toy     the proposal's 1-D example (Sec. 5): open-loop constant-u table and a closed-loop
          reach-avoid value V(z0, T) from grid dynamic programming (semi-Lagrangian, the
          discrete form of the HJ reach-avoid recursion, so it carries no sign convention)
  decomp  the proposal's contribution 2 (Sec. 9): planar disk, one finger released, the
          supporting wrench set W_-i, an inscribed wrench box and the decomposed window
          T_dec = min(T_x, T_y, T_theta), compared with coupled windows computed on the
          full W_-i (LP): robust open loop (inner bound) and nominal d = 0 (outer bound).

  .venv/bin/python temporal_reachability/reduced.py toy
  .venv/bin/python temporal_reachability/reduced.py decomp [--n 400]
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import linprog, minimize

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")


# =============================================================================
# Grid DP for a 1-DoF double integrator  p' = v, v' = a + d,  a in A, d in [-dl, dl]
# V(z, T + dt) = min( g(z), max_a min_d V(z + f dt, T) ),  V(z, 0) = min(g, r)
# (time-to-go T; a and d held over dt, the controller moves first: a lower value)
# =============================================================================
class Grid2:
    def __init__(self, p_lim, v_lim, dp, dv):
        self.p = np.arange(p_lim[0], p_lim[1] + dp / 2, dp)
        self.v = np.arange(v_lim[0], v_lim[1] + dv / 2, dv)
        self.P, self.V = np.meshgrid(self.p, self.v, indexing="ij")

    def interp(self, F, p, v):
        ip = (p - self.p[0]) / (self.p[1] - self.p[0])
        iv = (v - self.v[0]) / (self.v[1] - self.v[0])
        # outside the grid = failure (the grid is chosen to contain the safe set)
        return map_coordinates(F, [ip, iv], order=1, mode="constant", cval=-1.0)

    def value_tube(self, g, r, a_set, d_lim, dt, n_steps, z0):
        """V(z0, k dt) for k = 0..n_steps (and the final V grid)."""
        V = np.minimum(g, r)
        out = [float(self.interp(V, np.array([z0[0]]), np.array([z0[1]]))[0])]
        d_set = [-d_lim, 0.0, d_lim] if d_lim > 0 else [0.0]
        for _ in range(n_steps):
            best = np.full(V.shape, -np.inf)
            for a in a_set:
                worst = np.full(V.shape, np.inf)
                for d in d_set:
                    acc = a + d
                    pn = self.P + self.V * dt + 0.5 * acc * dt * dt
                    vn = self.V + acc * dt
                    worst = np.minimum(worst, self.interp(V, pn, vn))
                best = np.maximum(best, worst)
            V = np.minimum(g, best)
            out.append(float(self.interp(V, np.array([z0[0]]), np.array([z0[1]]))[0]))
        return np.array(out), V


def windows(mask, ts):
    """Maximal intervals of ts where mask is true."""
    iv, start = [], None
    for k, m in enumerate(mask):
        if m and start is None:
            start = k
        if (not m or k == len(mask) - 1) and start is not None:
            end = k if m else k - 1
            iv.append((float(ts[start]), float(ts[end])))
            start = None
    return iv


# =============================================================================
# toy: proposal Sec. 5
# =============================================================================
TOY = dict(p0=0.0, v0=0.4, u=(-2.2, -1.8), d=0.2, p_rec=(0.030, 0.055), v_rec=0.08, p_max=0.070)


def toy_open_loop(T, n_u=401, n_t=None):
    """Proposal's test: one constant admissible u for the whole release, worst-case d
    (the extremes of a linear system are attained by constant d = +-dl). Returns the
    best u's worst-case terminal (p, v) ranges and whether it robustly recovers."""
    c = TOY
    ts = np.linspace(0, T, n_t or max(2, int(round(T / 1e-3)) + 1))
    best = None
    for u in np.linspace(*c["u"], n_u):
        p_lo = c["v0"] * T + 0.5 * (u - c["d"]) * T * T
        p_hi = c["v0"] * T + 0.5 * (u + c["d"]) * T * T
        v_lo, v_hi = c["v0"] + (u - c["d"]) * T, c["v0"] + (u + c["d"]) * T
        p_path = c["v0"] * ts + 0.5 * (u + c["d"]) * ts ** 2  # highest path
        ok = (p_lo >= c["p_rec"][0] - 1e-12 and p_hi <= c["p_rec"][1] + 1e-12
              and v_lo >= -c["v_rec"] - 1e-12 and v_hi <= c["v_rec"] + 1e-12
              and p_path.max() <= c["p_max"])
        margin = min(p_lo - c["p_rec"][0], c["p_rec"][1] - p_hi, v_lo + c["v_rec"], c["v_rec"] - v_hi)
        if best is None or (ok, margin) > (best["ok"], best["margin"]):
            best = dict(u=float(u), ok=bool(ok), margin=float(margin), v=(float(v_lo), float(v_hi)),
                        p=(float(p_lo), float(p_hi)))
    return best


def cmd_toy(args):
    c = TOY
    rows = []
    print("open loop, one constant u per duration (proposal's table):")
    for T in [0.15, 0.16, 0.18, 0.20, 0.24, 0.25, 0.30]:
        b = toy_open_loop(T)
        rows.append(dict(T=T, **b))
        print(f"  T = {1e3 * T:3.0f} ms  u = {b['u']:+.3f}  v(T) in [{b['v'][0]:+.3f}, {b['v'][1]:+.3f}]"
              f"  p(T) in [{1e3 * b['p'][0]:.1f}, {1e3 * b['p'][1]:.1f}] mm  recover: {b['ok']}")
    Ts = np.arange(0.10, 0.32, 0.001)
    ok = [toy_open_loop(T, n_u=201)["ok"] for T in Ts]
    ol = windows(ok, Ts)
    print("  open-loop window(s):", [(round(a, 3), round(b, 3)) for a, b in ol])
    # analytic: earliest T: fastest braking u_lo against worst d = +dl; latest: u_hi vs -dl
    T_lo = (c["v0"] - c["v_rec"]) / (-(c["u"][0] + c["d"]))
    T_hi = (c["v0"] + c["v_rec"]) / (-(c["u"][1] - c["d"]))
    print(f"  analytic velocity window [{T_lo:.3f}, {T_hi:.3f}] s")

    # closed loop: grid DP of the reach-avoid value
    G = Grid2((-0.03, 0.10), (-0.45, 0.70), 2.5e-4, 2e-3)
    g = (c["p_max"] - G.P) / 0.01
    r = np.minimum.reduce([(G.P - c["p_rec"][0]) / 0.0125, (c["p_rec"][1] - G.P) / 0.0125,
                           (c["v_rec"] - np.abs(G.V)) / c["v_rec"]])
    dt = 1e-3
    a_set = np.linspace(*c["u"], 5)
    Vz, _ = G.value_tube(g, r, a_set, c["d"], dt, 320, (c["p0"], c["v0"]))
    ts = dt * np.arange(len(Vz))
    cl = windows(Vz >= 0, ts)
    print("closed loop (grid DP, dp 0.25 mm, dv 2 mm/s, dt 1 ms):",
          [(round(a, 3), round(b, 3)) for a, b in cl])
    # no-disturbance reference (what nominal optimisation would certify)
    Vn, _ = G.value_tube(g, r, a_set, 0.0, dt, 320, (c["p0"], c["v0"]))
    nom = windows(Vn >= 0, ts)
    print("nominal (d = 0):", [(round(a, 3), round(b, 3)) for a, b in nom])
    res = dict(table=rows, open_loop_window=ol, analytic_window=[T_lo, T_hi], closed_loop_window=cl,
               nominal_window=nom, t=ts.tolist(), V=Vz.tolist(), V_nominal=Vn.tolist())
    json.dump(res, open(os.path.join(OUT, "toy.json"), "w"), indent=1)
    _plot_toy(res)


def _plot_toy(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    t = 1e3 * np.array(res["t"])
    ax.plot(t, res["V_nominal"], color="#9aa0a6", lw=1.5, label="nominal (d = 0)")
    ax.plot(t, res["V"], color="#1a73e8", lw=2, label="robust, closed loop (grid DP)")
    ax.axhline(0, color="#202124", lw=0.8)
    for a, b in res["open_loop_window"]:
        ax.axvspan(1e3 * a, 1e3 * b, color="#1a73e8", alpha=0.10, lw=0)
    ax.set_xlabel("release duration T [ms]")
    ax.set_ylabel("V(z0, T)")
    ax.set_xlim(100, 320)
    ax.set_ylim(-1.2, 0.8)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.set_title("1-D toy: recoverable iff V >= 0 (shaded: open-loop window)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "toy.png"), dpi=150)


# =============================================================================
# decomp: planar disk, contacts at angles alpha_j on the rim, finger i released
# =============================================================================
DISK = dict(m=0.5, R=0.04, g=9.81, lam_max=10.0,
            d_force=0.2, d_torque=2e-3,          # disturbance bounds [N], [N m]
            tol=dict(p=5e-3, v=0.05, th=0.1, w=0.5),  # |p|, |v(T)| [m, m/s]; |theta|, |omega(T)| [rad, rad/s]
            dt=5e-3, T_cap=1.0)
# sensitivity runs: TR_TOL_P [m], TR_D_FORCE [N] (environment, so spawned workers see them too)
DISK["tol"]["p"] = float(os.environ.get("TR_TOL_P", DISK["tol"]["p"]))
DISK["d_force"] = float(os.environ.get("TR_D_FORCE", DISK["d_force"]))
DISK["d_torque"] = DISK["d_force"] * 0.01
TAG = os.environ.get("TR_TAG", "")
FAST = bool(os.environ.get("TR_FAST"))   # sensitivity runs: skip the robust open-loop LP, dt 10 ms
if FAST:
    DISK["dt"] = 0.01


def disk_inertia(c):
    return 0.4 * c["m"] * c["R"] ** 2  # solid sphere about a diameter


def grasp_matrix(alphas, R):
    """w = G lam, lam = [lam_n1, lam_t1, ...]; w = (f_x, f_y, tau) on the disk."""
    G = np.zeros((3, 2 * len(alphas)))
    for j, a in enumerate(alphas):
        n = -np.array([np.cos(a), np.sin(a)])       # into the object
        t = np.array([-np.sin(a), np.cos(a)])
        G[:2, 2 * j], G[:2, 2 * j + 1] = n, t
        G[2, 2 * j + 1] = R                           # normals pass through the centre
    return G


def lam_ineq(nc, mu, lam_max):
    """A lam <= b: 0 <= lam_n <= lam_max, |lam_t| <= mu lam_n."""
    A, b = [], []
    for j in range(nc):
        for row, rhs in (({2 * j: -1.0}, 0.0), ({2 * j: 1.0}, lam_max),
                         ({2 * j + 1: 1.0, 2 * j: -mu}, 0.0), ({2 * j + 1: -1.0, 2 * j: -mu}, 0.0)):
            a = np.zeros(2 * nc)
            for k, v in row.items():
                a[k] = v
            A.append(a)
            b.append(rhs)
    return np.array(A), np.array(b)


def axis_params(c):
    I = disk_inertia(c)
    M = np.array([c["m"], c["m"], I])
    dl = np.array([c["d_force"] / c["m"], c["d_force"] / c["m"], c["d_torque"] / I])
    P = np.array([c["tol"]["p"], c["tol"]["p"], c["tol"]["th"]])
    Vr = np.array([c["tol"]["v"], c["tol"]["v"], c["tol"]["w"]])
    w_eq = np.array([0.0, c["m"] * c["g"], 0.0])     # contact wrench that cancels gravity
    return M, dl, P, Vr, w_eq


def axis_window(lo, hi, dl, P, Vr, T_cap):
    """Robust closed-loop window of p'' = a + d from rest, a in [lo, hi], |d| <= dl,
    |p(t)| <= P for t <= T, |v(T)| <= Vr: the disturbance can force a one-sided drift of
    rate res = max(dl - hi, lo + dl) (if > 0); feedback holds the other side."""
    res = max(dl - hi, lo + dl, 0.0)
    if res <= 0:
        return T_cap
    return min(T_cap, np.sqrt(2 * P / res), Vr / res)


def static_feasible(G, A, b, w_eq):
    r = linprog(np.zeros(G.shape[1]), A_ub=A, b_ub=b, A_eq=G, b_eq=w_eq, bounds=(None, None), method="highs")
    return r.status == 0


def box_corners():
    return np.array([[sx, sy, st] for sx in (0, 1) for sy in (0, 1) for st in (0, 1)])  # 0 = lo, 1 = hi


def box_task_feasible(G, A, b, c, T):
    """Exists a wrench box [lo, hi] (accel units about w_eq) inside W with the per-axis
    window >= T? Per axis: need res <= a*(T) = min(2P/T^2, Vr/T), i.e. hi >= dl - a*,
    lo <= a* - dl. LP in (lo, hi, lam^corner)."""
    M, dl, P, Vr, w_eq = axis_params(c)
    a_star = np.minimum(2 * P / T ** 2, Vr / T)
    e = dl - a_star
    nl = G.shape[1]
    C = box_corners()
    nv = 6 + 8 * nl                              # [lo(3), hi(3), lam^0..7]
    Aeq, beq, Aub, bub = [], [], [], []
    for k, s in enumerate(C):
        for ax in range(3):
            row = np.zeros(nv)
            row[6 + k * nl:6 + (k + 1) * nl] = G[ax]
            row[ax + 3 * s[ax]] = -M[ax]          # G lam = w_eq + M (lo or hi)
            Aeq.append(row)
            beq.append(w_eq[ax])
        blk = np.zeros((A.shape[0], nv))
        blk[:, 6 + k * nl:6 + (k + 1) * nl] = A
        Aub.extend(blk)
        bub.extend(b)
    for ax in range(3):
        r1 = np.zeros(nv); r1[ax] = 1.0; Aub.append(r1); bub.append(-e[ax])          # lo <= -e
        r2 = np.zeros(nv); r2[3 + ax] = -1.0; Aub.append(r2); bub.append(-e[ax])     # hi >= e
        r3 = np.zeros(nv); r3[ax] = 1.0; r3[3 + ax] = -1.0; Aub.append(r3); bub.append(0.0)
    r = linprog(np.zeros(nv), A_ub=np.array(Aub), b_ub=np.array(bub), A_eq=np.array(Aeq),
                b_eq=np.array(beq), bounds=(None, None), method="highs")
    if r.status != 0:
        return None
    return r.x[:3], r.x[3:6]


def box_logvol(G, A, b, c):
    """Proposal's box: max sum log r s.t. the box [w_c - r, w_c + r] (wrench units) is in W.
    Returned in accel units about w_eq. None if W has no interior box."""
    M, dl, P, Vr, w_eq = axis_params(c)
    nl = G.shape[1]
    C = box_corners() * 2 - 1
    # start: Chebyshev-like LP (max common scaled radius t, r = t * M) for a feasible point
    nv = 3 + 1 + 8 * nl
    Aeq, beq, Aub, bub = [], [], [], []
    for k, s in enumerate(C):
        for ax in range(3):
            row = np.zeros(nv)
            row[4 + k * nl:4 + (k + 1) * nl] = G[ax]
            row[ax] = -1.0
            row[3] = -s[ax] * M[ax]
            Aeq.append(row); beq.append(0.0)
        blk = np.zeros((A.shape[0], nv)); blk[:, 4 + k * nl:4 + (k + 1) * nl] = A
        Aub.extend(blk); bub.extend(b)
    cost = np.zeros(nv); cost[3] = -1.0
    r0 = linprog(cost, A_ub=np.array(Aub), b_ub=np.array(bub), A_eq=np.array(Aeq), b_eq=np.array(beq),
                 bounds=[(None, None)] * 3 + [(0, None)] + [(None, None)] * (8 * nl), method="highs")
    if r0.status != 0 or r0.x[3] < 1e-9:
        return None
    x0 = np.r_[r0.x[:3], 0.9 * r0.x[3] * M, r0.x[4:]]
    # small interior: keep the lam blocks free, r > 0
    nx = 6 + 8 * nl

    def eqs(x):
        out = []
        for k, s in enumerate(C):
            lam = x[6 + k * nl:6 + (k + 1) * nl]
            out.append(G @ lam - (x[:3] + s * x[3:6]))
        return np.concatenate(out)

    def ineqs(x):
        return np.concatenate([b - A @ x[6 + k * nl:6 + (k + 1) * nl] for k in range(8)])

    sol = minimize(lambda x: -np.sum(np.log(np.maximum(x[3:6], 1e-12))), x0, method="SLSQP",
                   constraints=[dict(type="eq", fun=eqs), dict(type="ineq", fun=ineqs)],
                   bounds=[(None, None)] * 3 + [(1e-9, None)] * 3 + [(None, None)] * (8 * nl),
                   options=dict(maxiter=500, ftol=1e-10))
    x = sol.x if sol.success else x0
    if np.abs(eqs(x)).max() > 1e-6 or ineqs(x).min() < -1e-6:
        x = x0
    wc, r = x[:3], x[3:6]
    return (wc - r - w_eq) / M, (wc + r - w_eq) / M


def coupled_window(G, A, b, c, robust):
    """Max T (multiple of dt, <= T_cap) for which a piecewise-constant lam(t) in Lambda
    keeps every axis inside its tolerance with the terminal velocity condition;
    robust = True tightens every constraint by the worst disturbance effect (open loop:
    an inner bound of the closed-loop robust window); robust = False: d = 0 (outer bound)."""
    M, dl, P, Vr, w_eq = axis_params(c)
    dt, nl = c["dt"], G.shape[1]
    Minv = 1.0 / M

    import scipy.sparse as sp

    def feasible(K):
        # accel_k = Minv (G lam_k - w_eq); p_j = sum_{k<j} (j-k-1/2) dt^2 a_k; v_K = dt sum a_k
        jj, kk = np.meshgrid(np.arange(1, K + 1), np.arange(K), indexing="ij")
        Cp = np.where(kk < jj, (jj - kk - 0.5) * dt * dt, 0.0)          # K x K
        t = dt * np.arange(1, K + 1)
        blocks, rhs = [], []
        for ax in range(3):
            g = (Minv[ax] * G[ax])[None, :]
            Rp = sp.kron(sp.csr_matrix(Cp), sp.csr_matrix(g))
            off = Cp.sum(1) * Minv[ax] * w_eq[ax]
            marg = P[ax] - (0.5 * dl[ax] * t * t if robust else 0.0)
            if marg.min() < 0:
                return False
            Rv = sp.kron(sp.csr_matrix(np.full((1, K), dt)), sp.csr_matrix(g))
            offv = K * dt * Minv[ax] * w_eq[ax]
            margv = Vr[ax] - (dl[ax] * K * dt if robust else 0.0)
            if margv < 0:
                return False
            blocks += [Rp, -Rp, Rv, -Rv]
            rhs += [marg + off, marg - off, [margv + offv], [margv - offv]]
        blocks.append(sp.kron(sp.eye(K), sp.csr_matrix(A)))
        rhs.append(np.tile(b, K))
        r = linprog(np.zeros(K * nl), A_ub=sp.vstack(blocks).tocsr(), b_ub=np.concatenate(rhs),
                    bounds=(None, None), method="highs")
        return r.status == 0

    Kmax = int(round(c["T_cap"] / dt))
    if feasible(Kmax):
        return c["T_cap"]
    lo, hi = 0, Kmax  # feasible(lo) assumed (K = 0), infeasible(hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if feasible(mid) else (lo, mid)
    return lo * dt


def decomp_window(G, A, b, c, box):
    M, dl, P, Vr, w_eq = axis_params(c)
    if box is None:
        return 0.0
    lo, hi = box
    return min(axis_window(lo[a], hi[a], dl[a], P[a], Vr[a], c["T_cap"]) for a in range(3))


def task_box_window(G, A, b, c):
    """Max T over all wrench boxes inside W (bisection on T with the LP above)."""
    Ts = np.arange(c["dt"], c["T_cap"] + 1e-9, c["dt"])
    if box_task_feasible(G, A, b, c, Ts[-1]) is not None:
        return c["T_cap"]
    lo, hi = -1, len(Ts) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if box_task_feasible(G, A, b, c, Ts[mid]) is not None else (lo, mid)
    return 0.0 if lo < 0 else float(Ts[lo])


def sample_grasps(n, rng, n_fingers=(3, 4), mus=(0.5, 1.0)):
    """Random full grasps that hold the disk statically with margin, then release each
    finger in turn. Returns a list of (alphas_remaining, mu, meta)."""
    c = DISK
    M, dl, P, Vr, w_eq = axis_params(c)
    out = []
    while len(out) < n:
        nf = int(rng.choice(n_fingers))
        mu = float(rng.choice(mus))
        alphas = np.sort(rng.uniform(-np.pi, np.pi, nf))
        G = grasp_matrix(alphas, c["R"])
        A, b = lam_ineq(nf, mu, c["lam_max"])
        if box_task_feasible(G, A, b, c, c["T_cap"]) is None:   # full grasp must hold robustly
            continue
        for i in range(nf):
            keep = np.delete(alphas, i)
            out.append((keep, mu, dict(nf=nf, released=i, alphas=alphas.tolist())))
    return out[:n]


def eval_case(case):
    keep, mu, meta = case
    c = DISK
    M, dl, P, Vr, w_eq = axis_params(c)
    G = grasp_matrix(keep, c["R"])
    A, b = lam_ineq(len(keep), mu, c["lam_max"])
    st = static_feasible(G, A, b, w_eq)
    box_lv = box_logvol(G, A, b, c)
    r = dict(meta, mu=mu, keep=np.asarray(keep).tolist(), static=bool(st),
             T_nom=coupled_window(G, A, b, c, robust=False),
             T_rob_ol=np.nan if FAST else coupled_window(G, A, b, c, robust=True),
             T_box_task=task_box_window(G, A, b, c),
             T_box_logvol=decomp_window(G, A, b, c, box_lv),
             logvol_box=None if box_lv is None else [box_lv[0].tolist(), box_lv[1].tolist()])
    return r


def check_axis_window_against_dp():
    """The closed-form per-axis window vs the grid DP (the decomposed HJ itself)."""
    c = DISK
    M, dl, P, Vr, w_eq = axis_params(c)
    rows = []
    for lo, hi in [(-3.0, -0.5), (-3.0, -1.5), (0.2, 2.0), (-2.0, 0.3), (-0.6, -0.55)]:
        ax = 0
        G2 = Grid2((-1.5 * P[ax], 1.5 * P[ax]), (-0.4, 0.4), P[ax] / 100, 2e-3)
        g = (P[ax] - np.abs(G2.P)) / P[ax]
        r = np.minimum(g, (Vr[ax] - np.abs(G2.V)) / Vr[ax])
        Vz, _ = G2.value_tube(g, r, np.linspace(lo, hi, 5), dl[ax], 1e-3, 400, (0.0, 0.0))
        ts = 1e-3 * np.arange(len(Vz))
        ok = np.where(Vz >= 0)[0]
        T_dp = float(ts[ok].max()) if len(ok) else 0.0
        T_cf = axis_window(lo, hi, dl[ax], P[ax], Vr[ax], 0.4)
        rows.append(dict(lo=lo, hi=hi, T_dp=T_dp, T_closed_form=float(T_cf)))
        print(f"  a in [{lo:+.2f}, {hi:+.2f}] m/s^2: DP {1e3 * T_dp:6.1f} ms, closed form {1e3 * T_cf:6.1f} ms")
    return rows


def cmd_decomp(args):
    rng = np.random.default_rng(args.seed)
    print("per-axis window: closed form vs grid DP (x axis, |d| <= %.2f m/s^2)" % axis_params(DISK)[1][0])
    dp_rows = check_axis_window_against_dp()
    cases = sample_grasps(args.n, rng)
    from multiprocessing import Pool
    with Pool(args.workers) as pool:
        rows = pool.map(eval_case, cases)
    json.dump(dict(params=DISK, dp_check=dp_rows, cases=rows), open(os.path.join(OUT, f"decomp{TAG}.json"), "w"),
              indent=1, default=float)
    summarize_decomp(rows)


def summarize_decomp(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cap = DISK["T_cap"]
    R = {k: np.array([r[k] for r in rows]) for k in ("T_nom", "T_rob_ol", "T_box_task", "T_box_logvol")}
    st = np.array([r["static"] for r in rows])
    n = len(rows)
    print(f"\n{n} single-finger releases from statically held random grasps")
    print(f"  statically feasible after release: {st.sum()} ({100 * st.mean():.0f} %)")
    inf = ~st
    for k in R:
        v = R[k][inf]
        print(f"  [static infeasible, n = {inf.sum()}] {k:13s}: median {1e3 * np.median(v):6.1f} ms,"
              f" >= 100 ms: {100 * np.mean(v >= 0.1):4.0f} %, >= 150 ms: {100 * np.mean(v >= 0.15):4.0f} %,"
              f" capped (holds): {100 * np.mean(v >= cap):3.0f} %")
    for k in ("T_box_task", "T_box_logvol", "T_rob_ol"):
        m = inf & (R["T_nom"] > 0) & (R["T_nom"] < cap)
        ratio = R[k][m] / R["T_nom"][m]
        print(f"  {k:13s} / T_nom (infeasible, finite): median {np.median(ratio):.2f},"
              f" 10th pct {np.percentile(ratio, 10):.2f}, zero in {100 * np.mean(ratio == 0):.0f} %")
    # how often does decomposition miss what the coupled (robust OL) certificate allows?
    for k in ("T_box_task", "T_box_logvol"):
        for Tf in (0.1, 0.15):
            coupled_ok = R["T_rob_ol"] >= Tf
            dec_ok = R[k] >= Tf
            miss = coupled_ok & ~dec_ok & inf
            print(f"  T_f = {1e3 * Tf:.0f} ms: {k}: certifies {dec_ok[inf].sum()} / coupled robust-OL"
                  f" {coupled_ok[inf].sum()} / nominal {(R['T_nom'][inf] >= Tf).sum()} (missed vs OL {miss.sum()})")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    m = inf
    for k, col, lab in (("T_box_task", "#1a73e8", "decomposed, task box"),
                        ("T_box_logvol", "#e8710a", "decomposed, max-log-volume box"),
                        ("T_rob_ol", "#188038", "coupled, robust open loop")):
        axs[0].scatter(1e3 * R["T_nom"][m], 1e3 * R[k][m], s=9, alpha=0.6, color=col, label=lab)
    axs[0].plot([0, 1e3 * cap], [0, 1e3 * cap], color="#5f6368", lw=0.8)
    axs[0].set_xlabel("coupled nominal window T_nom [ms] (outer bound)")
    axs[0].set_ylabel("certified window [ms]")
    axs[0].set_xscale("symlog", linthresh=10); axs[0].set_yscale("symlog", linthresh=10)
    axs[0].legend(frameon=False, fontsize=7)
    axs[0].set_title("statically infeasible releases", fontsize=9)
    bins = np.r_[0, 10, 25, 50, 75, 100, 150, 200, 300, 500, 999, 1001]
    axs[1].hist(1e3 * np.minimum(R["T_nom"][inf], cap), bins=bins, color="#9aa0a6", label="T_nom")
    axs[1].hist(1e3 * np.minimum(R["T_box_task"][inf], cap), bins=bins, histtype="step", lw=2,
                color="#1a73e8", label="decomposed (task box)")
    axs[1].set_xscale("symlog", linthresh=10)
    axs[1].set_xlabel("window [ms] (1000 = holds the whole 1 s)")
    axs[1].set_ylabel("releases")
    axs[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"decomp{TAG}.png"), dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["toy", "decomp", "summary"])
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.cmd == "toy":
        cmd_toy(a)
    elif a.cmd == "decomp":
        cmd_decomp(a)
    else:
        summarize_decomp(json.load(open(os.path.join(OUT, f"decomp{TAG}.json")))["cases"])
