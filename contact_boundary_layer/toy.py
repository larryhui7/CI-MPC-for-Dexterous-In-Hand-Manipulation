"""Minimal planar benchmark: a fingertip traverses tangentially ABOVE a disk without touching it.

Bodies (x-z plane, rotation about y):
  finger: point with a tip sphere (radius r_f), 2 actuated dofs (x, z), Cartesian stiffness K [N/m]
          (qsim actuated block: Q = K h^2, tau_h = K (q_cmd - q) h)
  object: disk/sphere radius R, dofs (x, z, theta); qsim quasi-dynamic block Q_o = b h M/max(diag M)
          (= CalcScaledMassMatrix with unactuated_mass_scale = K h / b), optional support spring k_s on (x, z)
          (stands in for the grasp of the other fingers)
Contact: sphere-sphere, qsim Jacobian convention (A = finger, B = object, n from B to A).
The finger starts at gap g directly above the object (n = +z) and is commanded tangentially by D (+ normal Dn).

Models compared per step:  A  smoothed CQDC (log barrier, kappa),   B  unsmoothed SOCP (Anitescu),
  C  reference: the same physics with n_sub = 400 sub-steps (boundary layer -> 0 as h -> 0; b physical),
  D  De Saxce fixed point (exact and with kappa),  E1 one-shot shift from the contact-free motion,
  E2 selective De Saxce (only contacts separated at the start of the step, phi > 0).
"""
import time

import numpy as np

import socp

R, RF, M_OBJ = 0.04, 0.012, 1.0
I_OBJ = 0.4 * M_OBJ * R ** 2


def matrices(x, q_cmd, h, K, b, k_s, mu, k_r=0.0):
    """x = [fx, fz, ox, oz, th]; returns Q, tau_h, G (3 x 5), phi (1,), mu (1,)."""
    f, o = x[:2], x[2:4]
    d = f - o
    dist = np.linalg.norm(d)
    n = d / dist
    phi = dist - R - RF
    t = np.array([n[1], -n[0]])          # in-plane tangent
    # Jc: velocity of finger point minus velocity of object's contact point (c + R n), planar rotation about y
    J = np.zeros((3, 5))
    rB = R * n                            # object contact point relative to centre (x, z)
    # world velocity rows in (x, y, z); planar: y row zero; omega about +y: (w x r) = (w rz, 0, -w rx)
    Jf = np.array([[1, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, 0, 0, 0]], float)
    Jo = np.array([[0, 0, 1, 0, rB[1]], [0, 0, 0, 0, 0], [0, 0, 0, 1, -rB[0]]], float)
    Jc = Jf - Jo
    n3, t3, t3b = np.array([n[0], 0, n[1]]), np.array([t[0], 0, t[1]]), np.array([0, 1.0, 0])
    G = np.vstack([n3 @ Jc / mu, t3 @ Jc, t3b @ Jc])
    Mo = np.diag([M_OBJ, M_OBJ, I_OBJ])
    Q = np.zeros((5, 5))
    Q[:2, :2] = K * h * h * np.eye(2)
    Q[2:, 2:] = b * h * Mo / Mo.diagonal().max()
    tau = np.zeros(5)
    tau[:2] = K * (q_cmd - f) * h
    if k_s:
        Q[2:4, 2:4] += k_s * h * h * np.eye(2)
        tau[2:4] += -k_s * (o - X0[2:4]) * h
    if k_r:
        Q[4, 4] += k_r * h * h
        tau[4] += -k_r * (x[4] - X0[4]) * h
    return Q, tau, G, np.array([phi]), np.array([mu]), n3, t3


X0 = np.zeros(5)


def start(g):
    x = np.zeros(5)
    x[1] = R + RF + g
    return x


def one_step(x, q_cmd, h, K, b, k_s, mu, model, kappa=100.0, k_r=0.0):
    Q, tau, G, phi, muv, n3, t3 = matrices(x, q_cmd, h, K, b, k_s, mu, k_r)
    t0 = time.perf_counter()
    info = {}
    if model == "cqdc":
        v, lam, _ = socp.solve(Q, tau, G, phi, muv, h, kappa)
    elif model == "exact":
        v, lam, _ = socp.solve(Q, tau, G, phi, muv, h, None)
    elif model in ("desaxce", "desaxce_k"):
        v, lam, info = socp.solve_desaxce(Q, tau, G, phi, muv, h, None if model == "desaxce" else kappa)
    elif model in ("oneshot", "oneshot_k"):
        v_free = np.linalg.solve(Q, tau)
        s = muv * socp.tangential_disp(G, muv, h, v_free)
        v, lam, _ = socp.solve(Q, tau, G, phi, muv, h, None if model == "oneshot" else kappa, shift=s)
    elif model in ("selective", "selective_k"):
        v, lam, info = socp.solve_desaxce(Q, tau, G, phi, muv, h, None if model == "selective" else kappa,
                                          mask=phi > 0)
    else:
        raise ValueError(model)
    el = time.perf_counter() - t0
    xn = x + h * v
    lam = np.atleast_2d(lam)
    F = (n3 * lam[0, 0] / muv[0] + t3 * lam[0, 1] + np.array([0, 1.0, 0]) * lam[0, 2]) / h   # force on the finger (A)
    Fn = F @ n3
    Ft = F @ t3
    return xn, dict(Fn=float(Fn), Ft=float(Ft), time=el, iters=info.get("iters", 1)), v


def reference(x, q_cmd, h, K, b, k_s, mu, n_sub=400, k_r=0.0):
    """Fine sub-stepping of the exact model with the command ramped linearly (b, K, k_s physical).
    Returns end state and the impulse-averaged normal / tangential force over the step."""
    hs = h / n_sub
    q0 = x[:2].copy()
    In = It = 0.0
    for k in range(n_sub):
        qc = q0 + (q_cmd - q0) * (k + 1) / n_sub
        x, inf, _ = one_step(x, qc, hs, K, b, k_s, mu, "exact", k_r=k_r)
        In += inf["Fn"] * hs
        It += inf["Ft"] * hs
    # Fn, Ft: force at the END of the step (what a one-step model reports); Fn_avg: impulse / h
    return x, dict(Fn=inf["Fn"], Ft=inf["Ft"], Fn_avg=In / h, Ft_avg=It / h)


def law(g, D, Dn, mu, K, b, k_s, h, k_r=0.0):
    """Boundary-layer law (derivation.md, single contact, Delassus diagonal in the contact frame):
    F_n = (mu |D_t| - g - D_n)_+ / (c_n + mu^2 c_t),  c = relative compliance over the step [m/N]."""
    Mo = np.diag([M_OBJ, M_OBJ, I_OBJ])
    Co = np.linalg.inv(b / h * Mo / Mo.diagonal().max() + np.diag([k_s, k_s, k_r]))   # object compliance
    # contact point at the top of the object (n = +z): tangential x couples to rotation (lever R)
    c_n = 1 / K + Co[1, 1]
    jt = np.array([1.0, 0.0, R])        # x-velocity of the top point = vx + R w  (sign immaterial for compliance)
    c_t = 1 / K + jt @ Co @ jt
    return max(mu * abs(D) - g - Dn, 0.0) / (c_n + mu ** 2 * c_t)
