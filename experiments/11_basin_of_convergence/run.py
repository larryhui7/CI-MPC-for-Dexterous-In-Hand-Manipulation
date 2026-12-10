"""11 Empirical finite-time basin of convergence: free sphere, Allegro, kappa sweep.

Question  Does changing the contact smoothing kappa let more initial conditions of the
          FREE 6-DOF sphere (1 kg, gravity, held only by the fingers) converge to a
          FIXED object pose, and how do the object reference and the nominal hand
          posture (homing reference) change that set?
Studies   (kept separate; see SLICES)
  A  fixed object target + fixed nominal hand posture, vary the INITIAL STATE
     -> empirical finite-time basin of convergence (2-D slices, not a certified ROA)
       A1   object translation (dx, dy), fingers re-solved by IK around the displaced
            ball at the nominal gap ("grasp carried"; hand joints change)
       A1f  object translation (dx, dy), hand joints FIXED at the nominal grasp
            (literal coordinate slice; with touching tips every offset > ~0.2 mm penetrates -> invalid)
       A2   object tilt (roll, pitch), R0 = R_rp(roll, pitch) R_target (world-frame
            perturbation); hand joints fixed (sphere: tilt changes no contact geometry)
       A3   object yaw error x symmetric finger opening g (all tips IK'd to gap g at
            the nominal azimuths; g > 0 = no initial contact force, i.e. a CAPTURE test)
  B  fixed initial state (nominal grasp), vary the OBJECT REFERENCE
     -> reachable-goal map, not an ROA
       B1   target translation (dx, dy); nominal hand posture fixed at the grasp
  C  fixed object target, vary the NOMINAL HAND POSTURE q_r,nom used only in C_r
       (homing), on a fixed set of initial states (from A2 / A3)
Object reference q_o* = [quaternion wxyz; position] (C_o, W_o); nominal hand posture
q_r,nom (C_r, W_r). The planner sees both as constants over the whole run (no
continuous rotation): Eq. (3) with q_o,ref(t_i) = q_o* for every stage.
Models    the same initial states / targets for every kappa, executed in
  planning  the smoothed CQDC model itself (diagnostic only: force at a distance)
  exact     the unsmoothed CQDC SOCP (qsim kSocpMp), same h / Kp / tolerance
  drake     Drake second-order physics + the paper's contact controller with the gains
            tuned on the free-rotation task at kappa 100 (PRIMARY result)
  Planner kappa varies; the execution plants do not (exact ignores kappa; Drake
  parameters are core/sim.SIM + tuned gains, identical for every kappa).
Start     nominal = tips TOUCHING the ball (gap 0, zero initial force): an existing grasp.
  The repo's earlier free-sphere runs start at a 1 mm gap; in Drake that is a ball in free
  fall at t = 0 (no contact force), which kappa 5000 fails to catch while every kappa holds
  from gap 0 (results/start_gap_test). The 1 mm start is kept as a point of A3's gap axis.
  Start support label: in_contact (all tips <= 0.1 mm), near (<= 3 mm), partial, open.
Convergence (CONV): ||p - p*|| <= 5 mm, geodesic angle(R, R*) <= 5 deg, |v| <= 10 mm/s,
  |w| <= 0.1 rad/s, holding continuously from t_c to the end of the run with
  T - t_c >= 1 s, and no drop. Drop: centre > 30 mm below its start height or > 50 mm
  from the target (the run stops there).
Policy    every trial: fresh plant + controller, U = 0 cold start (paper), 100 DDP
  iterations for the first solve then 20 per step warm-started with the shifted plan;
  a solve that raises at k > 0 executes the shifted previous plan (counted); at k = 0
  it is a solver failure. Contact-controller state xi_d starts at the first plan
  (core/sim.run). Object/hand velocities start at zero (Drake). Deterministic: no
  random initialization, seed 0 recorded.

  .venv/bin/python experiments/11_basin_of_convergence/run.py check           # kappa convention, validity, timing
  .venv/bin/python experiments/11_basin_of_convergence/run.py pilot           # baseline hold + a few starts
  .venv/bin/python experiments/11_basin_of_convergence/run.py sweep A1 A2 ... [--models drake,exact,planning] [--workers 12]
  .venv/bin/python experiments/11_basin_of_convergence/run.py refine A2 ...   # bisect between differing neighbours
  .venv/bin/python experiments/11_basin_of_convergence/run.py report          # CSV + heatmaps + fractions + trajectories
Results: results/trials/<id>.json (+ .npz trajectories); a finished trial is never rerun.
"""
import hashlib
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "core"))
import numpy as np

import ccp
import lab
import mpc
import scene
import sim

# ============================ PARAMETERS =====================================
HAND, SYSTEM = "allegro", "free"
KAPPAS = [50.0, 100.0, 500.0, 1000.0, 2000.0, 5000.0]
MODELS = ["drake", "exact", "planning"]          # order = priority in the sweep
CONTROLLER = "contact"                           # paper's low-level controller
GAINS = json.load(open(os.path.join(HERE, "..", "05_planning_execution_gap", "results",
                                    "controller_tracking", "tuned_gains_free.json")))[CONTROLLER]["gains"]
T_SIM = 5.0                                      # [s] closed loop (50 MPC steps of h = 0.1)
CONV = dict(pos_mm=5.0, ang_deg=5.0, vel_mm_s=10.0, angvel_rad_s=0.1, dwell_s=1.0)
DROP = dict(fall_mm=30.0, dist_mm=50.0)
PEN_TOL_MM = 0.2                                 # admissible initial hand-object penetration
CONTACT_MM = 0.1                                 # a tip within this gap counts as in contact at t = 0
TOUCH_MM = 3.0                                   # a tip within this gap "touches" (paper contact_phi)
F_TOUCH = 0.5                                    # [N] measured force: finger loaded
NOMINAL_GAP = 0.0                                # [m] nominal grasp gap: tips touching (see START below)
# coarse grids (refined later near boundaries); ranges from geometry + pilot
SLICES = {
    "A1":  dict(study="A", axes=("dx_mm", "dy_mm"), grid=([-20, -10, 0, 10, 20], [-20, -10, 0, 10, 20])),
    "A1f": dict(study="A", axes=("dx_mm", "dy_mm"), grid=([-2, -1, 0, 1, 2], [-2, -1, 0, 1, 2])),
    "A2":  dict(study="A", axes=("roll_deg", "pitch_deg"), grid=([-40, -20, 0, 20, 40], [-40, -20, 0, 20, 40])),
    "A3":  dict(study="A", axes=("yaw_deg", "gap_mm"), grid=([-60, -30, 0, 30, 60], [0, 1, 3, 6, 12, 24])),
    "B1":  dict(study="B", axes=("tx_mm", "ty_mm"), grid=([-20, -10, 0, 10, 20], [-20, -10, 0, 10, 20])),
    # initial object velocity (world frame) from the nominal grasp: Drake only (the quasi-dynamic
    # plants have no velocity state; the planner never sees velocities)
    "A4":  dict(study="A", axes=("vx_mm_s", "vz_mm_s"), grid=([-200, -100, 0, 100, 200], [-200, -100, 0, 100, 200]),
                models=["drake"]),
    "A4w": dict(study="A", axes=("vx_mm_s", "vz_mm_s"), grid=([-800, -400, 0, 400, 800], [-800, -400, 0, 400, 800]),
                models=["drake"], base="A4"),
    # classification robustness: every A1 / A2 coarse point shifted by a tiny amount (Drake only)
    "A1j": dict(study="A-jitter", axes=("dx_mm", "dy_mm"), grid=([-19.75, -9.75, 0.25, 10.25, 20.25],
                                                                 [-20, -10, 0, 10, 20]), models=["drake"], base="A1"),
    "A2j": dict(study="A-jitter", axes=("roll_deg", "pitch_deg"), grid=([-39.5, -19.5, 0.5, 20.5, 40.5],
                                                                        [-40, -20, 0, 20, 40]), models=["drake"], base="A2"),
}
JITTER = {"A1j": ("dx_mm", 0.25), "A2j": ("roll_deg", 0.5)}
# C: nominal hand postures (homing reference only) x initial states
POSTURES = ["grasp", "start", "open5", "open15", "squeeze2"]
C_STARTS = [("A3", dict(yaw_deg=0, gap_mm=g)) for g in (3, 6, 12)] + \
           [("A2", dict(roll_deg=r, pitch_deg=0)) for r in (20, 40)] + \
           [("A1", dict(dx_mm=d, dy_mm=0)) for d in (-10, 10)]
C_KAPPAS = KAPPAS
C_MODELS = ["drake", "planning"]
# =============================================================================
OUT = lab.results_dir(__file__)
TRIALS = os.path.join(OUT, "trials")
os.makedirs(TRIALS, exist_ok=True)
CAT_ORDER = ["success", "not_converged", "dropped", "solver_failure", "numerical_failure", "invalid_start"]
CAT_COLOR = {"success": "#1aa37a", "not_converged": "#f2a516", "dropped": "#d64545",
             "solver_failure": "#7b4fd6", "numerical_failure": "#222222", "invalid_start": "#c8c8c8"}


# ------------------------------ geometry -------------------------------------
_P = {}


def problem(kappa=100.0):
    """Planner problem at kappa (one per process and kappa; geometry shared)."""
    if kappa not in _P:
        _P[kappa] = lab.setup(lab.make_cfg(SYSTEM, HAND, kappa=float(kappa)))
    return _P[kappa]


_NOM = []


def nominal():
    """Nominal state: object at identity orientation at obj_center, hand at the grasp
    with every tip sphere NOMINAL_GAP outside the ball (IK at the run_free azimuths).
    Returns (x_nom, q_o_nom = nominal object target, q_r_nom = nominal hand posture)."""
    if not _NOM:
        P = problem()
        x = P.x0.copy()  # object part: identity at obj_center
        x[:scene.NU] = grasp_ik(x[scene.NU + 4:], NOMINAL_GAP)
        _NOM.append(x)
    x = _NOM[0].copy()
    return x, x[scene.NU:].copy(), x[:scene.NU].copy()


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_rpy(roll, pitch, yaw):
    """Quaternion (wxyz) of Drake's RollPitchYaw(r, p, y): R = Rz(y) Ry(p) Rx(r)."""
    from pydrake.all import RollPitchYaw, RotationMatrix
    q = RotationMatrix(RollPitchYaw(roll, pitch, yaw)).ToQuaternion()
    return np.array([q.w(), q.x(), q.y(), q.z()])


def geodesic(q, q_ref):
    """Rotation angle between unit quaternions (rows of q) and q_ref [rad]."""
    q = np.atleast_2d(q) / np.linalg.norm(np.atleast_2d(q), axis=1, keepdims=True)
    return 2 * np.arccos(np.clip(np.abs(q @ (q_ref / np.linalg.norm(q_ref))), 0, 1))


def grasp_ik(obj_center, gap):
    """Hand joints with every tip sphere `gap` outside the ball centred at obj_center,
    at the nominal azimuths / elevations; None if IK fails (unreachable)."""
    P = problem()
    try:
        x = scene.initial_grasp(P.s, dict(P.cfg, obj_center=list(obj_center), grasp_gap=gap))
    except AssertionError:
        return None
    return x[:scene.NU]


def admissibility(x):
    """Validity of a start: joint limits, hand-object penetration (all collision
    spheres, nominal planner geometry = Drake geometry), per-tip gaps."""
    P = problem()
    q_lo, q_hi = P.q_lim
    lim = float(max(np.max(x[:scene.NU] - q_hi), np.max(q_lo - x[:scene.NU]), 0.0))
    d = scene.signed_distances(P.s, x)
    min_phi = min(p for _, p in d)
    tips = scene.tip_contacts(P.s, P.cfg, x)[0]
    n_touch = int((1e3 * tips <= TOUCH_MM).sum())
    reasons = []
    if lim > 1e-9:
        reasons.append(f"joint limit violated by {lim:.3g} rad")
    if 1e3 * min_phi < -PEN_TOL_MM:
        body = min(d, key=lambda z: z[1])[0]
        reasons.append(f"penetration {1e3 * min_phi:.2f} mm ({body})")
    g = 1e3 * tips
    support = ("in_contact" if g.max() <= CONTACT_MM else          # every tip touching: existing grasp
               "near" if g.max() <= TOUCH_MM else                  # all tips within 3 mm, no initial force
               "partial" if (g <= TOUCH_MM).sum() >= 2 else "open")  # capture test
    return dict(valid=not reasons, invalid_reason="; ".join(reasons), min_phi_mm=1e3 * min_phi,
                tip_gaps_mm=(1e3 * tips).round(3).tolist(), n_touch=n_touch, support=support,
                joint_limit_violation=lim)


def make_start(slice_name, params):
    """(x0, q_o_target, q_r_nominal_grasp, info) for a slice point; x0 None if the
    start cannot be built (IK failure) -> invalid."""
    x_nom, qo_nom, qr_nom = nominal()
    nu = scene.NU
    c_nom = qo_nom[4:]
    x0, target, note = x_nom.copy(), qo_nom.copy(), ""
    slice_name = SLICES[slice_name].get("base", slice_name)
    if slice_name == "A4":
        return x0, target, qr_nom, note
    if slice_name in ("A1", "A1f"):
        c = c_nom + 1e-3 * np.array([params["dx_mm"], params["dy_mm"], 0.0])
        x0[nu + 4:] = c
        if slice_name == "A1":
            qr = grasp_ik(c, NOMINAL_GAP)
            if qr is None:
                return None, target, qr_nom, "grasp IK unreachable"
            x0[:nu] = qr
    elif slice_name == "A2":
        x0[nu:nu + 4] = quat_mul(quat_rpy(np.radians(params["roll_deg"]), np.radians(params["pitch_deg"]), 0.0),
                                 qo_nom[:4])
    elif slice_name == "A3":
        x0[nu:nu + 4] = quat_mul(quat_rpy(0.0, 0.0, np.radians(params["yaw_deg"])), qo_nom[:4])
        qr = grasp_ik(c_nom, 1e-3 * params["gap_mm"])
        if qr is None:
            return None, target, qr_nom, "opening IK unreachable"
        x0[:nu] = qr
    elif slice_name == "B1":
        target[4:] = c_nom + 1e-3 * np.array([params["tx_mm"], params["ty_mm"], 0.0])
    else:
        raise ValueError(slice_name)
    return x0, target, qr_nom, note


def posture(name, x0):
    """Nominal hand posture q_r,nom for C (homing reference only)."""
    _, qo, qr_nom = nominal()
    if name == "grasp":
        return qr_nom
    if name == "start":
        return x0[:scene.NU].copy()
    gap = {"open5": 0.005, "open15": 0.015, "squeeze2": -0.002}[name]
    return grasp_ik(qo[4:], gap)


# ------------------------------ trial spec ------------------------------------
def trial_id(spec):
    keys = ("x0", "target", "q_r_nom", "kappa", "model", "T", "controller") + (("v0",) if spec.get("v0") else ())
    key = json.dumps({k: spec[k] for k in keys},
                     sort_keys=True, default=lambda v: np.round(np.asarray(v, float), 9).tolist())
    return hashlib.md5(key.encode()).hexdigest()[:16]


def trial_specs(slice_name, points, models, kappas, posture_name="grasp"):
    out = []
    for params in points:
        x0, target, qr_nom, note = make_start(slice_name, params)
        q_r = qr_nom if x0 is None else posture(posture_name, x0)
        v0 = [0.0, 0.0, 0.0, 1e-3 * params["vx_mm_s"], 0.0, 1e-3 * params["vz_mm_s"]] if SLICES[slice_name].get("base", slice_name) == "A4" else None
        for model in [m for m in models if m in SLICES[slice_name].get("models", MODELS)]:
            for k in kappas:
                spec = dict(slice=slice_name, study=SLICES[slice_name]["study"] if posture_name == "grasp" else "C",
                            params=params, posture=posture_name, kappa=float(k), model=model,
                            controller=CONTROLLER if model == "drake" else None, T=T_SIM, seed=0,
                            x0=None if x0 is None else np.asarray(x0).tolist(),
                            target=np.asarray(target).tolist(),
                            q_r_nom=None if q_r is None else np.asarray(q_r).tolist(), build_note=note)
                if v0 is not None:
                    spec["v0"] = v0
                spec["id"] = trial_id(spec)
                out.append(spec)
    return out


def grid_points(slice_name):
    a, b = SLICES[slice_name]["axes"]
    ga, gb = SLICES[slice_name]["grid"]
    return [{a: float(u), b: float(v)} for u in ga for v in gb]


# ------------------------------ one trial -------------------------------------
def config_snapshot(P):
    c = P.cfg
    keys = ["kappa", "h", "N", "u_max", "w_obj", "w_posture", "w_posture_terminal_scale", "w_u", "Kp",
            "hinge_damping", "contact_detection_tolerance", "mu", "obj_mass", "obj_radius", "max_iter_first",
            "max_iter_mpc", "mu_init", "tol_step", "tol_rel_cost", "use_mosek", "contact_phi"]
    snap = {k: (np.asarray(c[k]).tolist() if isinstance(c[k], np.ndarray) else c[k]) for k in keys}
    snap["q_lim"] = [np.asarray(v).tolist() for v in P.q_lim]
    return snap


def make_solver(P, target, q_r_nom, log):
    """Box DDP on the fixed-target cost (replaces the rotating reference of lab.make_cost)."""
    cost = mpc.make_costs(P.cfg, np.asarray(q_r_nom), np.tile(target, (P.cfg["N"] + 1, 1)))

    def solve(P_, x, U, _cost, it):
        X, U, info = mpc.mpc_solve(P_.m, x, U, cost, P_.cfg, P_.q_lim, it)
        log.append(dict(reason=info["reason"], iters=info["iters"], time=info["time"], cost=float(info["costs"][-1])))
        return X, U, info
    return solve


def quasi_dynamic_run(P, x0, target, q_r_nom, plant, steps, solver_log):
    """Closed loop executed in a quasi-dynamic CQDC plant (smoothed planning model or
    exact SOCP). Same failure policy as core/sim.run."""
    nu, N = scene.NU, P.cfg["N"]
    solve = make_solver(P, target, q_r_nom, solver_log)
    U = np.zeros((N, nu))
    x = np.asarray(x0, float).copy()
    L = {k: [] for k in ("x", "u", "phi", "F", "plan_fail", "plant_phi_tip")}
    status = "ok"
    for k in range(steps):
        try:
            X, U, info = solve(P, x, U, None, P.cfg["max_iter_first"] if k == 0 else P.cfg["max_iter_mpc"])
            fail = 0
        except RuntimeError:
            if k == 0:
                status = "solver_failure"
                break
            fail = 1
            solver_log.append(dict(reason="exception", iters=0, time=np.nan, cost=np.nan))
        u0 = U[0]
        try:
            x_next, contacts = ccp.step(P.m, x, u0, contacts=True, exact=(plant == "exact"))
        except RuntimeError:
            status = "plant_failure"
            break
        phi, f, _ = lab.finger_contacts(P.cfg, x, contacts)
        for key, val in (("x", x), ("u", u0), ("phi", phi), ("F", f), ("plan_fail", fail),
                         ("plant_phi_tip", scene.tip_contacts(P.s, P.cfg, x)[0])):
            L[key].append(val)
        x = x_next
        U = mpc.shift(U)
        if not np.all(np.isfinite(x)):
            status = "nan"
            break
        if dropped_now(x, x0, target):
            L["x"].append(x)
            status = "stopped_drop"
            return L, status
    L["x"].append(x)
    return L, status


def dropped_now(x, x0, target):
    nu = scene.NU
    c, c0 = np.asarray(x[nu + 4:nu + 7]), np.asarray(x0[nu + 4:nu + 7])
    return 1e3 * (c0[2] - c[2]) > DROP["fall_mm"] or 1e3 * np.linalg.norm(c - target[4:]) > DROP["dist_mm"]


def errors(t, X, target, x0):
    """Per-sample position error [mm], geodesic angle [deg], speeds [mm/s, rad/s]
    (central differences over ~50 ms for 100 Hz data), and the drop mask."""
    nu = scene.NU
    p, q = X[:, nu + 4:nu + 7], X[:, nu:nu + 4]
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    e_p = 1e3 * np.linalg.norm(p - target[4:], axis=1)
    e_R = np.degrees(geodesic(q, np.asarray(target[:4])))
    dt = np.median(np.diff(t)) if len(t) > 1 else 1.0
    s = max(1, int(round(0.025 / dt)))
    v, w = np.zeros(len(t)), np.zeros(len(t))
    for i in range(len(t)):
        a, b = max(0, i - s), min(len(t) - 1, i + s)
        if b == a:
            continue
        v[i] = 1e3 * np.linalg.norm(p[b] - p[a]) / (t[b] - t[a])
        dq = quat_mul(q[a] * np.array([1, -1, -1, -1]), q[b])
        w[i] = 2 * np.arctan2(np.linalg.norm(dq[1:]), abs(dq[0])) / (t[b] - t[a])
    c0 = np.asarray(x0[nu + 4:nu + 7])
    drop = (1e3 * (c0[2] - p[:, 2]) > DROP["fall_mm"]) | (e_p > DROP["dist_mm"])
    return e_p, e_R, v, w, drop


def classify(t, e_p, e_R, v, w, drop, T, completed):
    inside = (e_p <= CONV["pos_mm"]) & (e_R <= CONV["ang_deg"]) & (v <= CONV["vel_mm_s"]) & \
             (w <= CONV["angvel_rad_s"])
    drop_t = float(t[np.argmax(drop)]) if drop.any() else None
    out = dict(drop_time=drop_t, final_pos_mm=float(e_p[-1]), final_ang_deg=float(e_R[-1]),
               final_vel_mm_s=float(v[-1]), final_angvel=float(w[-1]),
               peak_pos_mm=float(e_p.max()), min_pos_mm=float(e_p.min()), min_ang_deg=float(e_R.min()),
               frac_inside=float(inside.mean()))
    if drop_t is not None:
        return dict(out, category="dropped", conv_time=None)
    if not completed:
        return dict(out, category="numerical_failure", conv_time=None)
    if not inside[-1]:
        return dict(out, category="not_converged", conv_time=None, subcategory="outside at end")
    last_out = np.where(~inside)[0]
    t_c = float(t[last_out[-1] + 1]) if len(last_out) else float(t[0])
    if t[-1] - t_c >= CONV["dwell_s"] - 1e-9:
        return dict(out, category="success", conv_time=t_c)
    return dict(out, category="not_converged", conv_time=None, subcategory="inside at end, dwell too short",
                late_entry_time=t_c)


def run_trial(spec):
    path = os.path.join(TRIALS, spec["id"] + ".json")
    if os.path.exists(path):
        return json.load(open(path))
    t_wall = time.time()
    rec = dict(spec)
    rec["T"], rec["conv"], rec["drop"] = T_SIM, CONV, DROP
    if spec["x0"] is None:
        rec.update(category="invalid_start", invalid_reason=spec["build_note"] or "start could not be built")
        json.dump(rec, open(path, "w"), default=float)
        return rec
    x0, target = np.asarray(spec["x0"]), np.asarray(spec["target"])
    adm = admissibility(x0)
    rec["admissibility"] = adm
    if spec["q_r_nom"] is None:
        rec.update(category="invalid_start", invalid_reason="nominal hand posture IK unreachable")
        json.dump(rec, open(path, "w"), default=float)
        return rec
    if not adm["valid"]:
        rec.update(category="invalid_start", invalid_reason=adm["invalid_reason"])
        json.dump(rec, open(path, "w"), default=float)
        return rec
    q_r_nom = np.asarray(spec["q_r_nom"])
    P = problem(spec["kappa"])
    P.x0 = x0.copy()  # start state; the cost uses `target` / q_r_nom, never P.x0
    rec["config"] = config_snapshot(P)
    steps = int(round(T_SIM / P.cfg["h"]))
    solver_log, arrays = [], {}
    nu = scene.NU
    try:
        if spec["model"] == "drake":
            rec["config"]["sim"] = {k: v for k, v in sim.SIM.items()}
            rec["config"]["gains"] = GAINS
            stop = lambda t, x: dropped_now(x, x0, target)
            o = sim.run(P, CONTROLLER, steps, true=GAINS, q_r_ref=q_r_nom,
                        solver=make_solver(P, target, q_r_nom, solver_log), stop=stop, v0_object=spec.get("v0"))
            t = np.r_[0.0, o["ll_t"]]
            X = np.vstack([x0, o["ll_x"]])
            completed = len(o["ll_t"]) >= steps * round(P.cfg["h"] / sim.SIM["ctrl_dt"]) or \
                dropped_now(X[-1], x0, target)
            Fn = np.linalg.norm(o["ll_F"], axis=-1)
            phi = 1e3 * np.asarray(o["ll_phi"])
            F_plan = np.linalg.norm(np.asarray(o["F_plan"]), axis=-1)  # per MPC step
            k_of = np.minimum((o["ll_t"] / P.cfg["h"] - 1e-9).astype(int), len(F_plan) - 1)
            far = phi > TOUCH_MM
            tau = np.asarray(o["ll_tau_cmd"])
            eff = sim.SIM["effort_limit"]
            rec.update(plan_failures=int(np.sum(o["fail"])),
                       torque_sat_frac=float((np.abs(tau) >= 0.999 * eff).mean()),
                       max_torque=float(np.abs(tau).max()),
                       faad_planned_N_on_gap_fingers=float((F_plan[k_of] * far).sum(1).max()),
                       faad_mean_N=float((F_plan[k_of] * far).sum(1).mean()),
                       max_meas_force_N=float(Fn.max()), mean_meas_force_N=float(Fn.sum(1).mean()),
                       min_tip_gap_mm=float(phi.min()), n_touch_end=int((Fn[-1] > F_TOUCH).sum()))
            arrays = dict(t=t, X=X, Fn=Fn, phi=phi, F_plan=F_plan, tau=tau, t_mpc=o["t"])
            status = "ok"
        else:
            L, status = quasi_dynamic_run(P, x0, target, q_r_nom, spec["model"], steps, solver_log)
            X = np.array(L["x"])
            t = P.cfg["h"] * np.arange(len(X))
            completed = status in ("ok", "stopped_drop")
            if status == "solver_failure":
                rec.update(category="solver_failure", failure="DDP/CQDC raised at the first solve")
            elif status in ("plant_failure", "nan"):
                rec.update(category="numerical_failure", failure=f"{spec['model']} plant: {status}")
            if len(L["phi"]):
                phi, F = 1e3 * np.array(L["phi"]), np.linalg.norm(np.array(L["F"]), axis=-1)
                far = phi > TOUCH_MM
                rec.update(plan_failures=int(np.sum(L["plan_fail"])),
                           faad_N_on_gap_fingers=float((F * far).sum(1).max()),
                           faad_mean_N=float((F * far).sum(1).mean()),
                           faad_frac=float((F * far).sum() / max(F.sum(), 1e-12)),
                           max_force_N=float(F.max()), min_tip_gap_mm=float(phi.min()),
                           n_touch_end=int((phi[-1] <= TOUCH_MM).sum()))
                arrays = dict(t=t, X=X, Fn=F, phi=phi)
    except RuntimeError as e:
        rec.update(category="solver_failure", failure=f"{type(e).__name__}: {str(e)[:200]}")
    except Exception as e:  # Drake / numerical
        rec.update(category="numerical_failure", failure=f"{type(e).__name__}: {str(e)[:200]}",
                   traceback=traceback.format_exc()[-1500:])
    if "category" not in rec:
        if not np.all(np.isfinite(X)):
            rec.update(category="numerical_failure", failure="non-finite state")
        else:
            e_p, e_R, v, w, drop = errors(t, X, target, x0)
            rec.update(classify(t, e_p, e_R, v, w, drop, T_SIM, completed))
            rec["peak_disp_from_start_mm"] = float(1e3 * np.linalg.norm(X[:, nu + 4:] - x0[nu + 4:], axis=1).max())
            rec["joint_limit_violation"] = float(max(np.max(X[:, :nu] - P.q_lim[1]), np.max(P.q_lim[0] - X[:, :nu]), 0))
            arrays.update(e_p=e_p, e_R=e_R, v=v, w=w)
    if solver_log:
        times = np.array([s["time"] for s in solver_log], float)
        reasons = [s["reason"] for s in solver_log]
        rec.update(solve_ms_mean=float(1e3 * np.nanmean(times)), solve_ms_max=float(1e3 * np.nanmax(times)),
                   n_solves=len(solver_log), solver_reasons={r: reasons.count(r) for r in set(reasons)},
                   n_mu_max=sum(r.startswith("mu_max") for r in reasons))
    rec["wall_s"] = time.time() - t_wall
    if arrays:
        np.savez_compressed(os.path.join(TRIALS, spec["id"] + ".npz"), **arrays)
    json.dump(rec, open(path + ".tmp", "w"), default=lambda v: np.asarray(v).tolist())
    os.replace(path + ".tmp", path)
    print(f"[{rec['slice']} {rec['posture']}] {rec['params']} {rec['model']} k={rec['kappa']:g}: "
          f"{rec['category']} ({rec['wall_s']:.0f} s)", flush=True)
    return rec


def _job(spec):
    try:
        return run_trial(spec)
    except Exception:
        print("JOB ERROR", spec.get("id"), traceback.format_exc()[-800:], flush=True)
        return None


def execute(specs, workers):
    todo = [s for s in specs if not os.path.exists(os.path.join(TRIALS, s["id"] + ".json"))]
    # dedupe (identical trials appear in several slices, e.g. the nominal start)
    seen, uniq = set(), []
    for s in todo:
        if s["id"] not in seen:
            seen.add(s["id"])
            uniq.append(s)
    # priority: drake first, then high kappa (slowest) first inside a model
    uniq.sort(key=lambda s: (MODELS.index(s["model"]), -s["kappa"]))
    print(f"{len(specs)} trials, {len(specs) - len(todo)} done, {len(uniq)} to run on {workers} workers", flush=True)
    if uniq:
        lab.pmap(_job, uniq, procs=workers)


# ------------------------------ commands --------------------------------------
def arg(name, default):
    for a in sys.argv:
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
    if f"--{name}" in sys.argv:
        return sys.argv[sys.argv.index(f"--{name}") + 1]
    return default


def cmd_check():
    """(1) kappa convention: smoothed force of one finger vs its gap, per kappa.
    (2) validity of the coarse grids. (3) one exact-step kappa-independence test."""
    x_nom, qo, qr = nominal()
    P = problem(100.0)
    nu = scene.NU
    print("nominal object pose", np.round(qo, 4), "\nnominal grasp", np.round(qr, 3))
    print("admissibility at nominal:", admissibility(x_nom))
    # (1) open finger 1 (index) to gaps, others at 1 mm; force on finger 1 after one step u = 0
    print("\n(1) kappa convention: |f| on the index finger after one smoothed step, u = 0")
    print("gap_mm " + " ".join(f"k={k:g}".rjust(10) for k in KAPPAS))
    for gap in (1, 3, 5, 10, 20):
        x = x_nom.copy()
        q = grasp_ik(qo[4:], [1e-3 * gap, NOMINAL_GAP, NOMINAL_GAP, NOMINAL_GAP])
        x[:nu] = q
        row = []
        for k in KAPPAS:
            _, cl = ccp.step(P.m, x, np.zeros(nu), contacts=True, kappa=k)
            phi, f, _ = lab.finger_contacts(P.cfg, x, cl)
            row.append(np.linalg.norm(f[0]))
        print(f"{gap:6g} " + " ".join(f"{v:10.3f}" for v in row))
    xa = ccp.step(P.m, x_nom, np.zeros(nu), exact=True, kappa=50.0)
    xb = ccp.step(P.m, x_nom, np.zeros(nu), exact=True, kappa=5000.0)
    print("\n(3) exact step independent of kappa:", np.allclose(xa, xb), np.abs(xa - xb).max())
    print("\n(2) validity of coarse grids")
    for name in SLICES:
        cells = []
        for p in grid_points(name):
            x0, _, _, note = make_start(name, p)
            if x0 is None:
                cells.append((p, "X " + note))
                continue
            a = admissibility(x0)
            cells.append((p, ("ok " + a["support"]) if a["valid"] else "X " + a["invalid_reason"]))
        nv = sum(c[1].startswith("ok") for c in cells)
        print(f"  {name}: {nv}/{len(cells)} valid")
        for p, c in cells:
            if not c.startswith("ok in_contact"):
                print("     ", p, c)
    for name in POSTURES:
        q = posture(name, x_nom)
        print(f"posture {name}: {'IK ok' if q is not None else 'UNREACHABLE'}",
              "" if q is None else np.round(q - qr, 3))


def cmd_pilot():
    """Baseline hold at the nominal target for every kappa and model, plus a few
    perturbed starts (all reused by the sweep: same trial ids)."""
    workers = int(arg("workers", 12))
    specs = trial_specs("A2", [dict(roll_deg=0.0, pitch_deg=0.0)], MODELS, KAPPAS)
    specs += trial_specs("A2", [dict(roll_deg=20.0, pitch_deg=0.0)], ["drake", "planning"], [100.0, 1000.0])
    specs += trial_specs("A1", [dict(dx_mm=10.0, dy_mm=0.0)], ["drake", "planning"], [100.0, 1000.0])
    specs += trial_specs("A3", [dict(yaw_deg=30.0, gap_mm=6.0)], ["drake", "planning"], [100.0, 1000.0])
    execute(specs, workers)
    for s in specs:
        r = json.load(open(os.path.join(TRIALS, s["id"] + ".json")))
        print(f"{r['slice']:3s} {str(r['params']):40s} {r['model']:8s} k={r['kappa']:6g} {r['category']:15s} "
              f"final e_p {r.get('final_pos_mm', np.nan):6.2f} mm e_R {r.get('final_ang_deg', np.nan):6.2f} deg "
              f"v {r.get('final_vel_mm_s', np.nan):6.2f} w {r.get('final_angvel', np.nan):6.3f} "
              f"conv {r.get('conv_time')} solve {r.get('solve_ms_mean', np.nan):.0f} ms wall {r.get('wall_s', 0):.0f} s")


def cmd_sweep():
    names = [a for a in sys.argv[2:] if a in SLICES or a == "C"]
    models = arg("models", ",".join(MODELS)).split(",")
    kappas = [float(k) for k in arg("kappas", ",".join(f"{k:g}" for k in KAPPAS)).split(",")]
    specs = []
    for n in names:
        if n == "C":
            for pname in POSTURES:
                for sl, p in C_STARTS:
                    specs += trial_specs(sl, [p], [m for m in models if m in C_MODELS], kappas, posture_name=pname)
        else:
            specs += trial_specs(n, grid_points(n), models, kappas)
    execute(specs, int(arg("workers", 12)))


def cmd_points():
    """Ad-hoc points: run.py points A3 yaw_deg=0,gap_mm=0 yaw_deg=0,gap_mm=-0.1 [--models ..] [--kappas ..]"""
    name = sys.argv[2]
    a, b = SLICES[name]["axes"]
    pts = [{k: float(v) for k, v in (kv.split("=") for kv in s.split(","))} for s in sys.argv[3:]
           if "=" in s and not s.startswith("--")]
    models = arg("models", ",".join(MODELS)).split(",")
    kappas = [float(k) for k in arg("kappas", ",".join(f"{k:g}" for k in KAPPAS)).split(",")]
    specs = trial_specs(name, pts, models, kappas)
    execute(specs, int(arg("workers", 12)))
    for s in specs:
        r = json.load(open(os.path.join(TRIALS, s["id"] + ".json")))
        print(f"{name} {r['params']} {r['model']:8s} k={r['kappa']:6g} {r['category']:15s} drop {r.get('drop_time')} "
              f"conv {r.get('conv_time')} final e_p {r.get('final_pos_mm', np.nan):.2f} e_R {r.get('final_ang_deg', np.nan):.2f} "
              f"start {(r.get('admissibility') or {}).get('support')}")


def load_all():
    out = []
    for f in os.listdir(TRIALS):
        if f.endswith(".json"):
            try:
                out.append(json.load(open(os.path.join(TRIALS, f))))
            except json.JSONDecodeError:
                pass
    return out


def refine_points(name, recs, model, max_new=12):
    """Midpoints between axis-adjacent points whose categories differ (invalid starts
    excluded), ranked by the number of kappas at which the pair differs; every kappa
    and model then gets the same new points."""
    import report
    a, b = SLICES[name]["axes"]
    pts = {}
    for r, _ in report.by_slice(recs)[name]:
        if r["model"] == model:
            pts.setdefault(r["kappa"], {})[(r["params"][a], r["params"][b])] = r["category"]
    votes = {}
    for k, d in pts.items():
        for (u, v), c in d.items():
            for (u2, v2), c2 in d.items():
                if c == c2 or "invalid_start" in (c, c2):
                    continue
                if v == v2 and u < u2 and not any(v == q and u < p < u2 for (p, q) in d):
                    m = ((u + u2) / 2, v)
                elif u == u2 and v < v2 and not any(u == p and v < q < v2 for (p, q) in d):
                    m = (u, (v + v2) / 2)
                else:
                    continue
                votes[m] = votes.get(m, 0) + 1
    known = {p for d in pts.values() for p in d}
    ranked = sorted((p for p in votes if p not in known), key=lambda p: (-votes[p], abs(p[0]) + abs(p[1]), p))
    return [{a: float(u), b: float(v)} for u, v in ranked[:max_new]]


def cmd_refine():
    names = [a for a in sys.argv[2:] if a in SLICES]
    models = arg("models", ",".join(MODELS)).split(",")
    recs = load_all()
    specs = []
    for n in names:
        pts = refine_points(n, recs, "drake", int(arg("max", 12)))
        print(n, "refinement points:", pts)
        specs += trial_specs(n, pts, models, KAPPAS)
    execute(specs, int(arg("workers", 12)))


# ------------------------------ report -----------------------------------------
def cmd_report():
    import report
    report.main(load_all())


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    {"check": cmd_check, "pilot": cmd_pilot, "sweep": cmd_sweep, "refine": cmd_refine,
     "points": cmd_points, "report": cmd_report}[cmd]()
