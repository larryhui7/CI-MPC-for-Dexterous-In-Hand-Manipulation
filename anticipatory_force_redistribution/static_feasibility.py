"""Static grasp feasibility and force allocation on measured contact geometry (pure numpy/scipy).

Object (sphere, centre c0, mass m, scalar inertia I) held by point contacts c = 1..nc with
contact point p_c, inward unit normal n_c (force direction on the object), Coulomb friction mu
and, per finger, joint-torque budget tau_avail (effort limit minus |gravity compensation|).

Friction cone: inscribed k-sided pyramid. Generators g_cj = n_c + mu_s cos(pi/k) t_cj, F_c = sum_j
beta_cj g_cj, beta >= 0, so n_c . F_c = sum_j beta_cj (the normal force).

Object wrench balance (quasi-static, desired acceleration a_des, alpha_des):
    sum_c F_c + m g = m a_des,      sum_c (p_c - c0) x F_c = I alpha_des.
Torque limits: |J_c^T F_c| <= tau_avail_c elementwise (J_c: 3 x 4 translational Jacobian of finger c).

Functions
  allocate      LP: minimise total normal force with a friction safety factor and a minimum normal
                force, optional per-contact normal caps (used to unload a finger). Falls back to the
                minimum-residual solution when infeasible.
  load_margin   LP: largest s such that s * (gravity wrench) is supportable (s >= 1: statically
                feasible; s is also the maximum vertical acceleration in g the grasp can resist).
  min_mu        bisection on mu for feasibility.
  residual      LP: min ||residual acceleration||_inf (the temporal-reachability study's a_res).
"""
import numpy as np
from scipy.optimize import linprog

G = np.array([0.0, 0.0, -9.81])
NG = 8


def cone_basis(n, k=NG):
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = np.cross(n, a)
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    return np.array([np.cos(2 * np.pi * j / k) * t1 + np.sin(2 * np.pi * j / k) * t2 for j in range(k)])


def generators(normals, mu):
    return [n[None, :] + mu * np.cos(np.pi / NG) * cone_basis(n) for n in normals]


def _blocks(pts, normals, c0, mu):
    """A: 6 x (nc*NG) map beta -> (sum F, sum r x F); gens per contact."""
    gens = generators(normals, mu)
    nc = len(pts)
    A = np.zeros((6, nc * NG))
    for c in range(nc):
        r = pts[c] - c0
        for j, g in enumerate(gens[c]):
            A[:3, c * NG + j] = g
            A[3:, c * NG + j] = np.cross(r, g)
    return A, gens


def _torque_rows(Js, gens, tau_avail, nv, off=0):
    rows, rhs = [], []
    for c, (J, gc) in enumerate(zip(Js, gens)):
        coef = (gc @ J).T                            # (n_joints, NG): joint torques per generator
        for jj in range(coef.shape[0]):
            for sgn in (1.0, -1.0):
                row = np.zeros(nv)
                row[off + c * NG: off + (c + 1) * NG] = sgn * coef[jj]
                rows.append(row)
                rhs.append(max(float(tau_avail[c][jj]), 0.0))
    return rows, rhs


def forces(beta, gens):
    nc = len(gens)
    return np.array([beta[c * NG:(c + 1) * NG] @ gens[c] for c in range(nc)])


def required_wrench(m, I, a_des=None, alpha_des=None):
    a = np.zeros(3) if a_des is None else np.asarray(a_des)
    al = np.zeros(3) if alpha_des is None else np.asarray(alpha_des)
    return np.r_[m * (a - G), I * al]


def allocate(pts, normals, c0, m, I, mu, Js=None, tau_avail=None, w_req=None, safety=1.5,
             f_min=1.0, caps=None, f_max=np.inf, prev=None, w_prev=0.0):
    """Contact forces (nc, 3) realising w_req (default: hold against gravity) with friction mu/safety,
    normal >= f_min (contacts whose cap < f_min get no lower bound), normal <= min(cap_c, f_max), and
    torque limits. Objective: sum of normal forces (+ w_prev * L1 distance to `prev` normals if given).
    Returns (F, ok, info)."""
    nc = len(pts)
    if nc == 0:
        return np.zeros((0, 3)), False, dict(res=np.inf)
    w_req = required_wrench(m, I) if w_req is None else np.asarray(w_req, float)
    A, gens = _blocks(pts, normals, c0, mu / safety)
    nb = nc * NG
    use_prev = prev is not None and w_prev > 0
    nv = nb + (nc if use_prev else 0)
    cost = np.zeros(nv)
    cost[:nb] = 1.0
    Aub, bub = [], []
    caps = np.full(nc, np.inf) if caps is None else np.asarray(caps, float)
    for c in range(nc):
        cap = min(caps[c], f_max)
        row = np.zeros(nv); row[c * NG:(c + 1) * NG] = 1.0
        if np.isfinite(cap):
            Aub.append(row.copy()); bub.append(max(cap, 0.0))
        lo = f_min if cap >= f_min else 0.0
        if lo > 0:
            Aub.append(-row); bub.append(-lo)
    if Js is not None:
        r, b = _torque_rows(Js, gens, tau_avail, nv)
        Aub += r; bub += b
    if use_prev:  # |N_c - N_prev_c| <= e_c
        pn = np.array([float(np.dot(prev[c], normals[c])) for c in range(nc)])
        for c in range(nc):
            row = np.zeros(nv); row[c * NG:(c + 1) * NG] = 1.0; row[nb + c] = -1.0
            Aub.append(row); bub.append(pn[c])
            row = np.zeros(nv); row[c * NG:(c + 1) * NG] = -1.0; row[nb + c] = -1.0
            Aub.append(row); bub.append(-pn[c])
        cost[nb:] = w_prev
    Aeq = np.zeros((6, nv)); Aeq[:, :nb] = A
    r = linprog(cost, A_ub=np.array(Aub) if Aub else None, b_ub=np.array(bub) if bub else None,
                A_eq=Aeq, b_eq=w_req, bounds=[(0, None)] * nv, method="highs")
    if r.status == 0:
        F = forces(r.x[:nb], gens)
        return F, True, dict(res=0.0)
    # infeasible: minimum-residual wrench (weighted, inf-norm), same constraints minus f_min
    res, F = residual(pts, normals, c0, m, I, mu / safety, Js, tau_avail, w_req=w_req, caps=caps,
                      return_forces=True)
    return F, False, dict(res=res)


def residual(pts, normals, c0, m, I, mu, Js=None, tau_avail=None, w_req=None, caps=None,
             return_forces=False, R=0.04):
    """min_F max(|a_res|_inf, R |alpha_res|_inf) [m/s^2]: residual object acceleration that the best
    admissible contact forces leave (0: statically feasible)."""
    nc = len(pts)
    w_req = required_wrench(m, I) if w_req is None else np.asarray(w_req, float)
    if nc == 0:
        out = float(max(np.abs(w_req[:3]).max() / m, R * np.abs(w_req[3:]).max() / I))
        return (out, np.zeros((0, 3))) if return_forces else out
    A, gens = _blocks(pts, normals, c0, mu)
    nb = nc * NG
    nv = nb + 1
    scale = np.r_[np.full(3, 1.0 / m), np.full(3, R / I)]
    Aub, bub = [], []
    for k in range(6):
        row = np.zeros(nv); row[:nb] = scale[k] * A[k]; row[-1] = -1
        Aub.append(row); bub.append(scale[k] * w_req[k])
        row = np.zeros(nv); row[:nb] = -scale[k] * A[k]; row[-1] = -1
        Aub.append(row); bub.append(-scale[k] * w_req[k])
    if caps is not None:
        for c in range(nc):
            if np.isfinite(caps[c]):
                row = np.zeros(nv); row[c * NG:(c + 1) * NG] = 1.0
                Aub.append(row); bub.append(max(caps[c], 0.0))
    if Js is not None:
        r, b = _torque_rows(Js, gens, tau_avail, nv)
        Aub += r; bub += b
    cost = np.zeros(nv); cost[-1] = 1
    r = linprog(cost, A_ub=np.array(Aub), b_ub=np.array(bub), bounds=[(0, None)] * nv, method="highs")
    s = float(r.x[-1])
    return (s, forces(r.x[:nb], gens)) if return_forces else s


def load_margin(pts, normals, c0, m, I, mu, Js=None, tau_avail=None, s_cap=50.0):
    """Largest s <= s_cap such that s * m * (-g) (pure vertical support) is realisable (no safety
    factor, no f_min). s >= 1: statically feasible; s - 1 = extra vertical acceleration in g."""
    nc = len(pts)
    if nc == 0:
        return 0.0
    A, gens = _blocks(pts, normals, c0, mu)
    nb = nc * NG
    nv = nb + 1
    w = required_wrench(m, I)
    Aeq = np.zeros((6, nv)); Aeq[:, :nb] = A; Aeq[:, -1] = -w
    Aub, bub = [], []
    if Js is not None:
        Aub, bub = _torque_rows(Js, gens, tau_avail, nv)
    cost = np.zeros(nv); cost[-1] = -1
    r = linprog(cost, A_ub=np.array(Aub) if Aub else None, b_ub=np.array(bub) if bub else None,
                A_eq=Aeq, b_eq=np.zeros(6), bounds=[(0, None)] * nb + [(0, s_cap)], method="highs")
    return float(r.x[-1]) if r.status == 0 else 0.0


def min_mu(pts, normals, c0, m, I, Js=None, tau_avail=None, lo=0.01, hi=3.0, it=20):
    def ok(mu):
        return load_margin(pts, normals, c0, m, I, mu, Js, tau_avail, s_cap=1.0) >= 1.0 - 1e-9
    if not ok(hi):
        return np.inf
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi


def margin_class(s):
    """Static-feasibility class from the load margin s."""
    if s >= 2.0:
        return "strict"        # supports >= 2 g vertically
    if s >= 1.25:
        return "small"
    if s >= 1.0:
        return "marginal"
    return "infeasible"


def self_test():
    """Sanity checks: symmetric 2-finger horizontal pinch on a 1 kg ball needs mu*2N >= 9.81."""
    m, I, c0 = 1.0, 0.4 * 0.04 ** 2, np.zeros(3)
    pts = np.array([[0.04, 0, 0], [-0.04, 0, 0]])
    nrm = np.array([[-1.0, 0, 0], [1.0, 0, 0]])
    s = load_margin(pts, nrm, c0, m, I, 1.0)
    assert s == 50.0, s                        # unbounded normal force -> capped
    # with |N| <= 10 N via torque limits on a fake unit Jacobian (J^T F = F)
    Js = [np.c_[np.eye(3), np.zeros(3)]] * 2
    tau = [np.array([10.0, 10, 10, 0])] * 2
    s = load_margin(pts, nrm, c0, m, I, 1.0, Js, tau)
    # pyramid inscribed: tangential capacity per contact = mu cos(pi/8) N ... vertical comp limited by
    # |F_z| <= 10 too; bound: 2 * min(10, cos(pi/8)*10) / 9.81
    expect = 2 * 10 * np.cos(np.pi / 8) / 9.81
    assert abs(s - expect) < 1e-6, (s, expect)
    F, ok, _ = allocate(pts, nrm, c0, m, I, 1.0, safety=1.0, f_min=0.0)
    assert ok and abs(F[:, 2].sum() - 9.81) < 1e-6
    assert residual(pts[:1], nrm[:1], c0, m, I, 1.0) > 1.0      # one finger cannot hold it
    mu_star = min_mu(pts, nrm, c0, m, I, Js, tau)
    assert abs(mu_star - 9.81 / 20 / np.cos(np.pi / 8)) < 1e-3, mu_star
    print("static_feasibility self-test OK  (load margin", round(s, 4), " mu*", round(mu_star, 4), ")")


if __name__ == "__main__":
    self_test()
