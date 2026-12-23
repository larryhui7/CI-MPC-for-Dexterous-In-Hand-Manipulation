"""Shared pieces of the contact-discovery diagnosis (nothing here changes the planner).

Planner = core/mpc.py (box-DDP) on core/ccp.py (qsim CQDC, kappa 100, h 0.1 s), free sphere, Allegro,
the repo's free-system baseline (lab.make_cfg("free", "allegro")): W_quat 400, W_pos 1e4, W_r 0.1, W_u 1,
u_max 0.2 rad, Kp 100, N 10, contact_detection_tolerance 25 mm, 1 kg sphere, mu 1.

Control parameterisation (verified in ccp.step): u_k is NOT a command increment. qsim receives the absolute
joint target q_cmd,k = q_r,k + u_k (q_r,k = the hand joints of the state the step starts from) and solves
the quasi-static equilibrium Kp (q_cmd - q_r,k+1) + J^T lambda = 0 at the end of the step. qsim applies no
gravity to the hand (checked: 2e-4 rad drift with no contact).
Drake equivalent: implicit PD kp = Kp = 100 with hand gravity compensation, so at equilibrium
kp (q_d - q) + tau_ff + J^T lambda = 0  ->  q_cmd = q_d + tau_ff / kp ("virtual target").
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "core"))
sys.path.insert(0, os.path.join(ROOT, "anticipatory_force_redistribution"))
import copy
import json

import numpy as np

import ccp
import lab
import mpc
import scene

RES = os.path.join(HERE, "results")
TRAJ = os.path.join(HERE, "trajectories")
FIG = os.path.join(HERE, "figures")
for d in (RES, TRAJ, FIG):
    os.makedirs(d, exist_ok=True)

FINGERS = ["index", "middle", "ring", "thumb"]
NU = 16
GAP_REL, F_REL = 0.003, 0.5     # planning-model "real release": gap > 3 mm AND force < 0.5 N (exp. 12)
F_LOAD = 1.0                    # load-bearing contact: force > 1 N
POS_OK, ROT_OK = 0.010, np.radians(10)

_PROB = {}


def problem(**over):
    """lab problem for the free Allegro baseline (+ overrides); cached per override set."""
    key = repr(sorted(over.items()))
    if key not in _PROB:
        cfg = lab.make_cfg("free", "allegro", **over)
        _PROB[key] = lab.setup(cfg)
    return _PROB[key]


def hold_cfg(P, **over):
    """Task A / B config: the CI-MPC objective of the free baseline, object reference = hold (omega 0)
    unless overridden."""
    return dict(P.cfg, **({"omega_ref": 0.0} | over))


def quat_err(q_ref, q):
    w1, v1 = q_ref[0], np.asarray(q_ref[1:])
    w2, v2 = q[0], -np.asarray(q[1:])
    w = w1 * w2 - v1 @ v2
    v = w1 * v2 + w2 * v1 + np.cross(v1, v2)
    if w < 0:
        w, v = -w, -v
    s = np.linalg.norm(v)
    return np.zeros(3) if s < 1e-12 else 2 * np.arctan2(s, w) * v / s


def quat_rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# ------------------------------------------------------------------ qsim rollouts with diagnostics
def rollout_diag(P, x0, U, cfg=None, kappa=None, exact=False, clip=True, m=None):
    """Roll U out through qsim from x0 (clipped into input_bounds like mpc.rollout). Per step: state,
    applied u, per-finger signed distance phi (start of step, from the solve's contact list), contact force on
    the object (3-vector), end-of-step phi (from the next state's geometry), and failure flag."""
    cfg = cfg or P.cfg
    m = m or P.m
    N = len(U)
    X = np.zeros((N + 1, len(x0)))
    X[0] = x0
    Ua = np.array(U, float).copy()
    phi = np.full((N, 4), np.inf)
    F = np.zeros((N, 4, 3))
    ok = True
    for k in range(N):
        if clip:
            Ua[k] = np.clip(Ua[k], *mpc.input_bounds(cfg, X[k], *P.q_lim))
        try:
            xn, cl = ccp.step(m, X[k], Ua[k], contacts=True, kappa=kappa, exact=exact)
        except RuntimeError:
            ok = False
            X[k + 1:] = np.nan
            break
        ph, Fk, _ = lab.finger_contacts(cfg, X[k], cl)
        phi[k], F[k] = ph, Fk
        X[k + 1] = xn
    phi_end = np.full((N + 1, 4), np.nan)
    if ok:
        phi_end = lab.tip_phi(P, X)
    return dict(X=X, U=Ua, phi=phi, F=F, phi_end=phi_end, ok=ok)


def cost_terms(P, cfg, X, U, q_r_ref, k0=0, x_ref0=None):
    """Original CI-MPC objective split into terms (Eqs. 3-5): C_o quaternion part, C_o position part, C_r,
    C_u, terminal parts; reference built exactly as lab.make_cost (start x_ref0, MPC step k0)."""
    x_ref0 = P.x0 if x_ref0 is None else x_ref0
    N = len(U)
    t = cfg["h"] * (k0 + np.arange(N + 1))
    ref = lab.q_o_ref(cfg, x_ref0, t)
    W = np.asarray(cfg["w_obj"], float)
    e = X[:, NU:] - ref
    Cq = (W[:4] * e[:, :4] ** 2).sum(1)
    Cp = (W[4:] * e[:, 4:] ** 2).sum(1)
    w_r = np.full(N + 1, cfg["w_posture"])
    w_r[-1] *= cfg["w_posture_terminal_scale"]
    Cr = w_r * ((X[:, :NU] - q_r_ref) ** 2).sum(1)
    Cu = cfg["w_u"] * (np.asarray(U) ** 2).sum(1)
    total = Cq.sum() + Cp.sum() + Cr.sum() + Cu.sum()
    return dict(total=float(total), C_quat=float(Cq.sum()), C_pos=float(Cp.sum()), C_r=float(Cr.sum()),
                C_u=float(Cu.sum()), C_r_terminal=float(Cr[-1]), C_o_terminal=float(Cq[-1] + Cp[-1]))


def check_cost(P, cfg, X, U, q_r_ref, x_ref0=None):
    """The same objective through mpc.make_costs (must equal cost_terms total)."""
    x_ref0 = P.x0 if x_ref0 is None else x_ref0
    cost = lab.make_cost(cfg, x_ref0, 0, q_r_ref, N=len(U))
    J = sum(cost(X[i], U[i], i)[0] for i in range(len(U))) + cost(X[-1], None, len(U), terminal=True)[0]
    return float(J)


def release_events(phi, Fn, finger, dt_steps=1, n_min=1):
    """Planning-model release of `finger`: gap > 3 mm and force < 0.5 N for >= n_min consecutive steps.
    phi, Fn: (T, 4). Returns dict(released, first, n_steps, recontact (a later step with gap < 1 mm and
    force > 1 N), load_back)."""
    rel = (phi[:, finger] > GAP_REL) & (Fn[:, finger] < F_REL)
    run, first, best = 0, None, 0
    for k, r in enumerate(rel):
        run = run + 1 if r else 0
        if run >= n_min and first is None:
            first = k - run + 1
        best = max(best, run)
    rec = False
    if first is not None:
        later = np.arange(len(rel)) > first + best - 1
        rec = bool(np.any(later & (Fn[:, finger] > F_LOAD) & (phi[:, finger] < 0.001)))
    return dict(released=first is not None, first=first, n_steps=int(rel.sum()), longest=best,
                recontact=rec)


def obj_err(P, x, x_ref):
    nu = NU
    return (float(np.linalg.norm(x[nu + 4:nu + 7] - x_ref[nu + 4:nu + 7])),
            float(np.linalg.norm(quat_err(x_ref[nu:nu + 4], x[nu:nu + 4]))))


def contact_azimuth(P, x, finger):
    """Azimuth [rad] (object frame) of the finger's tip-sphere centre about the object centre."""
    s = P.s
    scene.set_x(s, x)
    c = scene.object_center(P.cfg, x)
    p = scene.tip_sphere_center(s, finger, P.cfg)
    R = quat_rot(x[NU:NU + 4])
    d = R.T @ (np.asarray(p).ravel() - c)
    return float(np.arctan2(d[1], d[0]))


def save_json(name, obj):
    path = os.path.join(RES, name)

    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.bool_):
            return bool(o)
        raise TypeError(type(o))
    with open(path, "w") as fh:
        json.dump(obj, fh, default=conv, indent=1)
    return path


def load_demo(name):
    return dict(np.load(os.path.join(TRAJ, name + ".npz"), allow_pickle=True))


# ------------------------------------------------------------------ planner-space oracle and gait metrics
FLOOR_GAP_MM = np.array([0.0, 1.0, 3.0, 5.0, 10.0, 15.0, 20.0, 24.9])        # Experiment 6, kappa = 100, h 0.1
FLOOR_F_N = np.array([16.63, 12.83, 8.19, 5.29, 3.06, 2.21, 1.04, 0.83])


def force_floor(gap_m):
    """Smoothed force of a finger held still at end-of-step gap g (kappa 100), 0 beyond 25 mm."""
    g = 1e3 * np.asarray(gap_m, float)
    return np.where(g > 25.0, 0.0, np.interp(np.clip(g, 0, 25), FLOOR_GAP_MM, FLOOR_F_N))


def abs_targets(d, idx):
    """Absolute qsim joint targets per planner step from the Drake demo: q_cmd at the end of each step."""
    return np.array([d["q_cmd"][idx[k + 1] - 1] for k in range(len(idx) - 1)])


def oracle_U(P, x0, targets, cfg=None, m=None):
    """U_abs: the planner input sequence that applies the demo's absolute targets in qsim
    (u_k = q_target,k - q_qsim,k along qsim's own rollout)."""
    m = m or P.m
    x = x0.copy()
    U = np.zeros((len(targets), NU))
    for k in range(len(targets)):
        U[k] = np.clip(targets[k] - x[:NU], *mpc.input_bounds(cfg or P.cfg, x, *P.q_lim))
        x = ccp.step(m, x, U[k])
    return U


def qsim_gait(P, ro, finger, x_ref):
    """Planning-model gait metrics of a rollout (rollout_diag output)."""
    if not ro["ok"]:
        return dict(ok=False, gait=False, lifted=False)
    X, F = ro["X"], ro["F"]
    Fn = np.linalg.norm(F, axis=2)
    gap = ro["phi_end"][1:, finger]                       # end-of-step gap of the finger
    gap0 = ro["phi_end"][:-1, finger]                     # start-of-step gap
    fl = force_floor(np.minimum(gap, gap0))
    # separated for the whole step (start AND end gap > 3 mm): force here cannot be within-step contact
    # (steps are <= 0.2 rad joint moves, the tip path stays near the chord between its endpoints)
    lifted = (gap > GAP_REL) & (gap0 > GAP_REL)
    az0, az1 = contact_azimuth(P, X[0], finger), contact_azimuth(P, X[-1], finger)
    sh = float(np.degrees((az1 - az0 + np.pi) % (2 * np.pi) - np.pi))
    pe, re = obj_err(P, X[-1], x_ref)
    pmax = max(obj_err(P, x, x_ref)[0] for x in X)
    rec = bool(gap[-1] < 0.0015 and Fn[-1, finger] > F_LOAD)
    # complementarity residual and support attributed to separated contacts (all fingers, gap > 1 mm)
    gaps_all = ro["phi_end"][1:]
    sep = gaps_all > 0.001
    resid = float((np.maximum(gaps_all, 0) * Fn).sum())
    fz = np.maximum(F[:, :, 2], 0)
    sep_support = float((fz * sep).sum() / max(fz.sum(), 1e-9))
    held = pe <= POS_OK and re <= ROT_OK
    return dict(ok=True, lifted=bool(lifted.any()), n_sep_steps=int(lifted.sum()), max_gap_mm=1e3 * float(gap.max()),
                max_force_sep=float(Fn[lifted, finger].max()) if lifted.any() else None,
                min_force=float(Fn[:, finger].min()), force_when_lifted=float(Fn[lifted, finger].mean()) if lifted.any()
                else None, floor_ratio_lifted=float((Fn[lifted, finger] / np.maximum(fl[lifted], 1e-9)).mean())
                if lifted.any() else None, strict_release=bool(np.any(lifted & (Fn[:, finger] < F_REL))),
                shift_deg=sh, recontact=rec, fn_end=float(Fn[-1, finger]), pos_end_mm=1e3 * pe, rot_end_deg=float(np.degrees(re)),
                pos_max_mm=1e3 * pmax, held=held, resid_Nm=resid, sep_support=sep_support,
                gait=bool(held and lifted.any() and abs(sh) >= 15.0 and rec))
