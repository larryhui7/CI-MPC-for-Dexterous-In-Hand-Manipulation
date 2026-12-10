"""13 When does the quasi-dynamic assumption break down? Free sphere, Allegro.

Hypothesis (to test, not assume): Pi_rot = J / (b T) - an inertial relaxation time J/b over the
maneuver time T - predicts when the quasi-dynamic (QD) planning model becomes inaccurate.
Derivation, units and the competing groups are in TAKEAWAYS.md; in short:

  QD planner (qsim, per step h): hand = massless springs, Kp (q_cmd - q+) = J_a^T f; object
    (b/m_hat) M v+ = m g + J_u^T f with the previous velocity set to 0 (m_hat = max diag M = m), i.e.
    a first-order damper: translational b_t = b = 0.5 N s/m, rotational b_r = b I/m (numerical
    regularization from unactuated_mass_scale = Kp h / b, NOT physical damping). Contact: log-barrier
    smoothed cone (kappa), detection tolerance 25 mm. Neglected: object inertia/momentum, hand
    inertia (links + 1e-3 kg m^2 armature per joint), hand damping, hand gravity, contact compliance.
  Drake: M v' = m g + sum f (+ optional physical viscous wrench -b_add w), hand PD + armature,
    compliant point contact (k 3e4 N/m, Hunt-Crossley 5 s/m), regularized Coulomb friction.

Maneuver  object yaw theta(t) = Theta s(t/T), s = 10 tau^3 - 15 tau^4 + 6 tau^5 (minimum jerk):
          peak w = 1.875 Theta/T, peak alpha = 5.774 Theta/T^2.
Sweeps    object inertia scale k_J (mass, radius, COM, friction, contact fixed: a NUMERICAL
          isolation, k_J > 1.67 is not realizable by mass inside the sphere), physical object
          damping b_add (viscous wrench, explicit at 1 kHz, checked dt b/J < 2), maneuver time T.
Experiments
  ident   torque step on the held ball -> J_eff, b_eff, k_theta of the grasp (stick regime) per (k_J, b_add)
  open    prescribed command q_cmd(t) = IK of the tips rotated rigidly with the ball (squeezed
          SQUEEZE into it), identical impedance Kp in Drake (PD kp = Kp, kd critical with armature,
          hand gravity compensated) and qsim; qsim one-step predictions from matched Drake states over
          windows of 0.1 s (planner h) and 0.02 s, smoothed (kappa) and exact CQDC; plus initial
          object angular velocity tests (settled grasp, constant command)
  closed  CI-MPC (kappa 100) + tuned contact controller in Drake tracking the same maneuver;
          one-step planner prediction error X_pred[k][1] vs the next measured state
Validity  (defined before the sweep) VALID if eps <= 0.2 and the position error <= 1 mm, where
          eps_rot = max over windows |yaw_qd - yaw_drake| / max over windows |commanded yaw increment|;
          eps_dyn = the same after subtracting the static bias (pre-maneuver windows; added after the
          2-case pilot showed a 0.44 deg smoothing bias at rest); sensitivity for 0.1 / 0.2 / 0.5.
Findings  TAKEAWAYS.md (Pi_rot does not collapse the error; the stiffness lag (b w + J a)/k_theta does).

  .venv/bin/python experiments/13_quasi_dynamic_validity/run.py check
  .venv/bin/python experiments/13_quasi_dynamic_validity/run.py ident  [--workers 12]
  .venv/bin/python experiments/13_quasi_dynamic_validity/run.py open   [--set main|vel|large|dt] [--workers 12]
  .venv/bin/python experiments/13_quasi_dynamic_validity/run.py closed [--set main|large|kappa] [--workers 12]
  .venv/bin/python experiments/13_quasi_dynamic_validity/run.py report
Results: results/trials/<kind>_<id>.json (+ .npz); finished trials are never rerun.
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
KAPPA = 100.0                                    # planner kappa (baseline that holds the free sphere)
KAPPAS_SECONDARY = [50.0, 100.0, 500.0, 1000.0, 2000.0, 5000.0]
GAINS = json.load(open(os.path.join(HERE, "..", "05_planning_execution_gap", "results", "controller_tracking",
                                    "tuned_gains_free.json")))["contact"]["gains"]
SQUEEZE = 0.001                                  # [m] open-loop command: tips commanded this far into the ball
THETA = 0.2                                      # [rad] small, grasp-preserving maneuver
THETA_LARGE = 0.6                                # [rad] larger rotation, run separately
SETTLE, HOLD = 0.5, 0.5                          # [s] before / after the maneuver (open loop)
J_SCALES = [1, 4, 16, 64, 256]                   # object inertia x I0 (numerical isolation)
B_ADD = [0.0, 0.03, 0.3, 1.0]                    # [N m s/rad] physical viscous damping on the object
DT_B_MAX = 0.5                                   # skip (k_J, b_add) with dt b / J above this (explicit damping)
T_LIST = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0]       # [s] maneuver duration
WINDOWS = [0.1, 0.02]                            # [s] QD prediction windows (planner h, short)
W_STRIDE = 0.02                                  # [s] window start spacing
OMEGA0 = [0.3, 1.0, 3.0]                         # [rad/s] initial object yaw rate (velocity tests)
TAU_ID = [0.02, 0.1]                             # [N m] identification torque steps about z
EPS_VALID, POS_VALID_MM = 0.2, 1.0               # validity thresholds (fixed before the sweep)
EPS_SENS = [0.1, 0.2, 0.5]
CL_T = [0.25, 0.5, 1.0, 2.0]                     # closed loop: T >= h
CL_J = [1, 16, 64, 256]
CL_B = [0.0, 0.3, 1.0]
CL_START, CL_HOLD = 0.2, 1.5                     # [s] closed loop: maneuver start, hold after
DROP_MM = 30.0
# =============================================================================
OUT = lab.results_dir(__file__)
TRIALS = os.path.join(OUT, "trials")
os.makedirs(TRIALS, exist_ok=True)
S_PEAK_V, S_PEAK_A = 1.875, 5.7735


# ------------------------------ problem ---------------------------------------
_P = {}


def problem(kappa=KAPPA, h=None):
    key = (kappa, h)
    if key not in _P:
        over = dict(kappa=float(kappa))
        if h is not None:
            over["h"] = h
        _P[key] = lab.setup(lab.make_cfg(SYSTEM, HAND, **over))
    return _P[key]


_IK = {}


def grasp(theta=0.0, gap=0.0, guess=None):
    """Hand joints with the tips at the nominal azimuths + theta, `gap` outside the ball."""
    key = (round(theta, 9), round(gap, 9))
    if key not in _IK:
        P = problem()
        cfg = dict(P.cfg, grasp_gap=gap, finger_azimuth=np.asarray(P.cfg["finger_azimuth"]) + theta)
        if guess is not None:
            cfg["grasp_ik_guess"] = [list(guess[4 * f:4 * f + 4]) for f in range(4)]
        _IK[key] = scene.initial_grasp(P.s, cfg)[:scene.NU]
    return _IK[key]


def nominal_state():
    P = problem()
    x = P.x0.copy()
    x[:scene.NU] = grasp(0.0, 0.0)
    return x


class Command:
    """q_cmd(theta): IK table over theta (tips rotated rigidly with the ball, SQUEEZE inside)."""

    def __init__(self, theta_max, n=41):
        if theta_max == 0:
            self.th, self.q = np.array([0.0, 1.0]), np.tile(grasp(0.0, -SQUEEZE), (2, 1))
            self.dq = np.zeros_like(self.q)
            return
        self.th = np.linspace(min(0.0, theta_max), max(0.0, theta_max), n)
        q, prev = [], None
        for t in self.th if theta_max >= 0 else self.th[::-1]:
            prev = grasp(float(t), -SQUEEZE, prev)
            q.append(prev)
        self.q = np.array(q if theta_max >= 0 else q[::-1])
        self.dq = np.gradient(self.q, self.th, axis=0)

    def __call__(self, theta, dtheta=0.0):
        q = np.array([np.interp(theta, self.th, self.q[:, j]) for j in range(self.q.shape[1])])
        dq = np.array([np.interp(theta, self.th, self.dq[:, j]) for j in range(self.q.shape[1])])
        return q, dq * dtheta


def profile(t, T, Theta, t0):
    tau = np.clip((t - t0) / T, 0.0, 1.0)
    s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    ds = (30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4) / T if 0 < (t - t0) < T else 0.0
    return Theta * s, Theta * ds


def quat_z(th):
    return np.array([np.cos(th / 2), 0.0, 0.0, np.sin(th / 2)])


def yaw_of(X):
    X = np.atleast_2d(X)
    nu = scene.NU
    return np.unwrap(2 * np.arctan2(X[:, nu + 3], X[:, nu]))


def I0():
    return 0.4 * problem().cfg["obj_mass"] * problem().cfg["obj_radius"] ** 2


# ------------------------------ Drake, prescribed commands --------------------
def drake_prescribed(k_J, b_add, T, Theta, dt=1e-3, omega0=0.0, tau_step=None, settle=SETTLE, hold=HOLD,
                     cmd=None):
    """Open loop in Drake: PD (kp = Kp, kd critical with armature) to q_cmd(theta_cmd(t)), hand
    gravity compensated, effort-limited. Object: inertia x k_J, viscous b_add. omega0: initial
    object yaw rate [rad/s] (settled phase skipped). tau_step = (t_on, t_off, tau_z): torque on the
    object. Returns logs at 1 ms (positions, velocities) and 10 ms (contacts)."""
    P = problem()
    nu = scene.NU
    true = dict(inertia_scale=float(k_J), dt=dt, kp_scale=1.0)
    if b_add > 0:
        true["object_damping"] = (float(b_add), 0.0)
    S = sim.build(P, true)
    plant = S["plant"]
    obj = plant.GetBodyByName("object", S["obj"])
    vs = obj.floating_velocities_start_in_v()
    I_obj = I0() * k_J
    if b_add > 0:
        assert dt * b_add / I_obj < 2, f"explicit damping unstable: dt b / J = {dt * b_add / I_obj:.2f}"
    cmd = cmd or Command(Theta if Theta else 0.0)
    x0 = nominal_state()
    sim.set_x(S, x0)
    if omega0:
        from pydrake.all import SpatialVelocity
        plant.SetFreeBodySpatialVelocity(S["pctx"], obj, SpatialVelocity(np.array([0, 0, omega0]), np.zeros(3)))
    des = plant.get_desired_state_input_port(S["hand"])
    act = plant.get_actuation_input_port()
    gen = plant.get_applied_generalized_force_input_port()
    t_end = settle + T + hold
    n = int(round(t_end / dt))
    every = int(round(0.01 / dt))
    L = {k: [] for k in ("t", "x", "v_obj", "th_cmd", "q_cmd")}
    C = {k: [] for k in ("t", "F", "tau", "slip", "tau_sat")}
    g = np.zeros(plant.num_velocities())
    t = 0.0
    for i in range(n):
        th, dth = profile(t, T, Theta, settle) if Theta else (0.0, 0.0)
        q_d, v_d = cmd(th, dth)
        des.FixValue(S["pctx"], np.r_[np.clip(q_d, *P.q_lim), v_d])
        act.FixValue(S["pctx"], np.clip(sim.gravity_comp(S), -S["effort"], S["effort"]))
        g[:] = 0.0
        if tau_step is not None and tau_step[0] <= t < tau_step[1]:
            g[vs + 2] = tau_step[2]
        gen.FixValue(S["pctx"], g)
        if True:
            L["t"].append(t)
            L["x"].append(sim.get_x(S))
            L["v_obj"].append(plant.GetVelocities(S["pctx"])[vs:vs + 6].copy())
            L["th_cmd"].append(th)
            L["q_cmd"].append(q_d)
        if i % every == 0:
            x = sim.get_x(S)
            F, tau, slip = sim.contacts(S, P.cfg, x)
            tau_net = plant.get_net_actuation_output_port().Eval(S["pctx"])
            C["t"].append(t)
            C["F"].append(F)
            C["tau"].append(tau)
            C["slip"].append(slip.max() if len(slip) else 0.0)
            C["tau_sat"].append(float((np.abs(tau_net) >= 0.999 * S["effort"]).mean()))
        t = (i + 1) * dt
        S["sim"].AdvanceTo(t)
        x = sim.get_x(S)
        if not np.all(np.isfinite(x)):
            break
        if 1e3 * (x0[nu + 6] - x[nu + 6]) > DROP_MM:
            L["t"].append(t)
            L["x"].append(x)
            L["v_obj"].append(plant.GetVelocities(S["pctx"])[vs:vs + 6].copy())
            L["th_cmd"].append(th)
            L["q_cmd"].append(q_d)
            break
    out = {k: np.array(v) for k, v in L.items()}
    out.update({f"c_{k}": np.array(v) for k, v in C.items()})
    out["cmd"] = cmd
    return out


def qd_windows(o, models, windows=WINDOWS, stride=W_STRIDE, t_from=None, t_to=None):
    """One-step QD predictions from matched Drake states: for each window [t_k, t_k + h], qsim
    starts from the Drake positions at t_k with the command q_cmd(t_k + h) (qsim's input is the
    commanded end position; same impedance Kp). Returns per (model, h): arrays over windows."""
    nu = scene.NU
    t, X, qc, thc = o["t"], o["x"], o["q_cmd"], o["th_cmd"]
    out = {}
    for h in windows:
        Pq = problem(KAPPA, None if abs(h - 0.1) < 1e-12 else h)
        idx = np.searchsorted(t, np.arange(t_from if t_from is not None else 0.0,
                                           (t_to if t_to is not None else t[-1]) - h + 1e-9, stride) - 1e-9)
        for model in models:
            rec = {k: [] for k in ("t0", "e_yaw", "e_pos_mm", "dyaw_drake", "dyaw_qd", "dyaw_cmd", "fail")}
            for i in idx:
                j = np.searchsorted(t, t[i] + h - 1e-9)
                if j >= len(t):
                    break
                x = X[i].copy()
                x[nu:nu + 4] /= np.linalg.norm(x[nu:nu + 4])
                u = qc[j] - x[:nu]
                try:
                    xq = ccp.step(Pq.m, x, u, exact=(model == "exact"))
                    fail = 0
                except RuntimeError:
                    xq, fail = np.full_like(x, np.nan), 1
                y0, yd = yaw_of(X[i])[0], yaw_of(X[j])[0]
                yq = yaw_of(xq)[0] if not fail else np.nan
                d = (yq - yd + np.pi) % (2 * np.pi) - np.pi
                rec["t0"].append(t[i])
                rec["e_yaw"].append(d)
                rec["e_pos_mm"].append(1e3 * np.linalg.norm(xq[nu + 4:] - X[j][nu + 4:]))
                rec["dyaw_drake"].append(yd - y0)
                rec["dyaw_qd"].append(yq - y0)
                rec["dyaw_cmd"].append(thc[j] - thc[i])
                rec["fail"].append(fail)
            out[(model, h)] = {k: np.array(v) for k, v in rec.items()}
    return out


def window_metrics(W, Theta, T, h, settle=SETTLE):
    """eps_rot = max |e_yaw| / max |commanded increment over a window|; eps_dyn uses the error in
    excess of the static bias (median |e| over windows ending before the maneuver starts)."""
    e = np.abs(W["e_yaw"])
    ok = np.isfinite(e)
    pre = ok & (W["t0"] + h <= settle + 1e-9)
    bias = float(np.median(e[pre])) if pre.any() else 0.0
    cmd_inc0 = max(np.abs(W["dyaw_cmd"]).max(), 1e-12) if len(W["dyaw_cmd"]) else np.nan
    extra = dict(bias_deg=float(np.degrees(bias)),
                 e_dyn_max_deg=float(np.degrees(max(e[ok].max() - bias, 0.0))) if ok.any() else np.nan,
                 eps_dyn=float(max(e[ok].max() - bias, 0.0) / cmd_inc0) if ok.any() and cmd_inc0 > 1e-9 else np.nan)
    cmd_inc = max(np.abs(W["dyaw_cmd"]).max(), 1e-12) if len(W["dyaw_cmd"]) else np.nan
    if not cmd_inc or cmd_inc < 1e-9:  # no commanded motion (velocity tests): normalize by the Drake motion
        cmd_inc = max(np.abs(W["dyaw_drake"]).max(), 1e-9)
    return dict(e_yaw_max_deg=float(np.degrees(e[ok].max())) if ok.any() else np.nan,
                e_yaw_med_deg=float(np.degrees(np.median(e[ok]))) if ok.any() else np.nan,
                e_pos_max_mm=float(np.nanmax(W["e_pos_mm"])) if ok.any() else np.nan,
                e_vel_max_rad_s=float(e[ok].max() / h) if ok.any() else np.nan,
                eps_rot=float(e[ok].max() / cmd_inc) if ok.any() else np.nan,
                cmd_inc_max_deg=float(np.degrees(cmd_inc)), n_windows=int(len(e)), qd_failures=int(W["fail"].sum()),
                **extra)


def drake_summary(o, Theta, T, k_J, b_add, settle=SETTLE):
    """Tracking, slip, contact, saturation and wrench magnitudes of a prescribed-command run."""
    nu = scene.NU
    t, X, w = o["t"], o["x"], o["v_obj"][:, 2]
    yaw = yaw_of(X) - yaw_of(X[:1])[0]
    I = I0() * k_J
    dt = np.median(np.diff(t))
    k = max(1, int(round(0.005 / dt)))
    alpha = np.gradient(np.convolve(w, np.ones(2 * k + 1) / (2 * k + 1), "same"), t)
    man = (t >= settle) & (t <= settle + T)
    m = problem().cfg["obj_mass"]
    Fn = np.linalg.norm(o["c_F"], axis=-1)
    cm = (o["c_t"] >= settle) & (o["c_t"] <= settle + T)
    pre = (o["c_t"] >= settle - 0.1) & (o["c_t"] < settle)
    z_drop = 1e3 * (X[0, nu + 6] - X[:, nu + 6])
    dropped = bool((z_drop > DROP_MM).any())
    return dict(final_yaw_deg=float(np.degrees(yaw[-1])), target_deg=float(np.degrees(Theta)),
                track_ratio=float(yaw[-1] / Theta) if Theta else np.nan,
                max_track_err_deg=float(np.degrees(np.abs(yaw - o["th_cmd"]).max())),
                sag_mm=float(z_drop[man].max()) if man.any() else float(z_drop.max()),
                dropped=dropped, drop_time=float(t[np.argmax(z_drop > DROP_MM)]) if dropped else None,
                slip_max_mm_s=float(1e3 * o["c_slip"][cm].max()) if cm.any() else float(1e3 * o["c_slip"].max()),
                slip_mean_mm_s=float(1e3 * o["c_slip"][cm].mean()) if cm.any() else np.nan,
                min_fn_N=float(Fn[cm].min()) if cm.any() else float(Fn.min()),
                fn_sum_settled_N=float(Fn[pre].sum(1).mean()) if pre.any() else float(Fn[0].sum()),
                contacts_lost=int((Fn[cm] < 0.05).any(0).sum()) if cm.any() else 0,
                torque_sat_frac=float(o["c_tau_sat"].mean()),
                peak_w=float(np.abs(w[man]).max()) if man.any() else float(np.abs(w).max()),
                peak_alpha=float(np.abs(alpha[man]).max()) if man.any() else float(np.abs(alpha).max()),
                tau_inertial_peak=float(I * np.abs(alpha[man]).max()) if man.any() else float(I * np.abs(alpha).max()),
                tau_damping_peak=float(b_add * np.abs(w).max()),
                tau_contact_peak=float(np.abs(o["c_tau"].sum(1)).max()),
                gravity_N=float(m * 9.81))


# ------------------------------ trials ------------------------------------------
def tid(kind, spec):
    return kind + "_" + hashlib.md5(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]


def save(kind, spec, rec, arrays=None):
    i = tid(kind, spec)
    if arrays:
        np.savez_compressed(os.path.join(TRIALS, i + ".npz"), **arrays)
    json.dump(dict(rec, kind=kind, spec=spec, id=i), open(os.path.join(TRIALS, i + ".json.tmp"), "w"),
              default=lambda v: np.asarray(v).tolist())
    os.replace(os.path.join(TRIALS, i + ".json.tmp"), os.path.join(TRIALS, i + ".json"))


def done(kind, spec):
    return os.path.exists(os.path.join(TRIALS, tid(kind, spec) + ".json"))


def groups(spec, ident):
    """Dimensionless groups of a trial from the identified grasp (J_eff, b_eff, k_theta) at its
    (k_J, b_add) and the maneuver; ident None -> object-only values."""
    k_J, b_add, T, Theta = spec["k_J"], spec["b_add"], spec.get("T"), spec.get("Theta", 0.0)
    J_obj = I0() * k_J
    out = dict(J_obj=J_obj, b_add=b_add)
    if ident:
        out.update(J_eff=ident["J_eff"], b_eff=ident["b_eff"], k_theta=ident["k_theta"])
    if T:
        out["Pi_obj"] = J_obj / (b_add * T) if b_add > 0 else np.inf
        if ident:
            out["Pi_rot"] = ident["J_eff"] / (ident["b_eff"] * T)
            out["Pi_k"] = ident["J_eff"] / (ident["k_theta"] * T ** 2)
            out["Pi_rot_obj_b_eff"] = J_obj / (ident["b_eff"] * T)
        out["w_peak"] = S_PEAK_V * Theta / T
        out["alpha_peak"] = S_PEAK_A * Theta / T ** 2
        out["tau_req_peak"] = J_obj * out["alpha_peak"] + b_add * out["w_peak"]
    return out


def ident_trial(args):
    k_J, b_add, tau0 = args
    spec = dict(k_J=k_J, b_add=b_add, tau=tau0)
    if done("ident", spec):
        return
    t_on, t_off = 0.4, 0.8
    o = drake_prescribed(k_J, b_add, 0.0, 0.0, tau_step=(t_on, t_off, tau0), settle=0.0, hold=1.2)
    t, yaw = o["t"], yaw_of(o["x"])
    sel = t >= t_on - 0.05
    tt, y = t[sel] - t_on, yaw[sel] - yaw[np.searchsorted(t, t_on)]
    fit = fit_second_order(tt, y, tau0, t_off - t_on)
    slip = 1e3 * o["c_slip"][(o["c_t"] >= t_on) & (o["c_t"] < t_off)].max()
    rec = dict(fit, slip_max_mm_s=float(slip), yaw_peak_deg=float(np.degrees(np.abs(y).max())),
               yaw_after_deg=float(np.degrees(y[-1])), J_obj=I0() * k_J,
               fn_sum_N=float(np.linalg.norm(o["c_F"], axis=-1)[(o["c_t"] > 0.2) & (o["c_t"] < t_on)].sum(1).mean()))
    save("ident", spec, rec, dict(t=tt, yaw=y))
    print("ident", spec, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)


def fit_second_order(t, y, tau0, t_dur):
    """Fit J y'' + b y' + k y = tau0 (0 <= t < t_dur) by least squares on the response.
    Returns J_eff, b_eff, k_theta, zeta, omega_n and the fit residual."""
    from scipy.optimize import least_squares
    from scipy.signal import lsim

    u = np.where((t >= 0) & (t < t_dur), tau0, 0.0)
    m = t >= 0

    def resp(p):
        J, b, k = np.exp(p)
        _, yy, _ = lsim(([1.0], [J, b, k]), u[m], t[m])
        return yy

    y_ss = np.median(y[m][(t[m] > 0.6 * t_dur) & (t[m] < t_dur)]) if (t[m] < t_dur).any() else y[m][-1]
    k0 = abs(tau0 / y_ss) if abs(y_ss) > 1e-9 else 100.0
    best = None
    for J0 in (1e-3, 1e-2, 1e-1):
        for b0 in (0.1, 1.0, 10.0):
            try:
                r = least_squares(lambda p: resp(p) - y[m], np.log([J0, b0, k0]), x_scale=1.0, max_nfev=400)
            except Exception:
                continue
            if best is None or r.cost < best.cost:
                best = r
    J, b, k = np.exp(best.x)
    rms = float(np.sqrt(np.mean(best.fun ** 2)))
    return dict(J_eff=float(J), b_eff=float(b), k_theta=float(k), zeta=float(b / (2 * np.sqrt(k * J))),
                omega_n=float(np.sqrt(k / J)), fit_rms_deg=float(np.degrees(rms)),
                fit_rel=float(rms / max(np.abs(y[m]).max(), 1e-12)), relax_J_over_b=float(J / b))


def load_ident():
    out = {}
    for f in os.listdir(TRIALS):
        if f.startswith("ident_") and f.endswith(".json"):
            r = json.load(open(os.path.join(TRIALS, f)))
            if r["spec"]["tau"] == TAU_ID[0]:
                out[(r["spec"]["k_J"], r["spec"]["b_add"])] = r
    return out


def open_trial(args):
    k_J, b_add, T, Theta, dt, tag = args
    spec = dict(k_J=k_J, b_add=b_add, T=T, Theta=Theta, dt=dt, squeeze=SQUEEZE, kappa=KAPPA, tag=tag)
    if done("open", spec):
        return
    t0 = time.time()
    try:
        o = drake_prescribed(k_J, b_add, T, Theta, dt=dt)
    except Exception as e:
        save("open", spec, dict(error=f"{type(e).__name__}: {str(e)[:200]}"))
        return
    rec = drake_summary(o, Theta, T, k_J, b_add)
    W = qd_windows(o, ["smoothed", "exact"] if dt == 1e-3 else ["smoothed"], t_from=SETTLE - 0.1,
                   t_to=SETTLE + T + HOLD)
    for (model, h), w in W.items():
        rec.update({f"{model}_h{h:g}_{k}": v for k, v in window_metrics(w, Theta, T, h).items()})
    rec["wall_s"] = time.time() - t0
    arr = dict(t=o["t"][::5], yaw=yaw_of(o["x"])[::5], th_cmd=o["th_cmd"][::5], z=o["x"][::5, -1],
               c_t=o["c_t"], Fn=np.linalg.norm(o["c_F"], axis=-1), slip=o["c_slip"])
    for (model, h), w in W.items():
        for k in ("t0", "e_yaw", "e_pos_mm", "dyaw_drake", "dyaw_qd", "dyaw_cmd"):
            arr[f"w_{model}_{h:g}_{k}"] = w[k]
    save("open", spec, rec, arr)
    print("open", spec, "eps(smoothed, 0.1) =", round(rec.get("smoothed_h0.1_eps_rot", np.nan), 3),
          "track", round(rec["track_ratio"], 3), "slip", round(rec["slip_max_mm_s"], 1), f"{rec['wall_s']:.0f} s",
          flush=True)


def roll_trial(args):
    """Whole-maneuver open-loop QD rollout (exact and smoothed, steps of h = 0.1 s) from the
    settled Drake state vs the Drake trajectory under the same command: accumulated error."""
    k_J, b_add, T, Theta = args
    spec = dict(k_J=k_J, b_add=b_add, T=T, Theta=Theta, kappa=KAPPA)
    if done("roll", spec):
        return
    P, nu = problem(), scene.NU
    o = drake_prescribed(k_J, b_add, T, Theta)
    t = o["t"]
    yd = yaw_of(o["x"])
    i0 = np.searchsorted(t, SETTLE - 1e-9)
    n = int(round((T + HOLD) / 0.1)) - 1
    tk = SETTLE + 0.1 * np.arange(1, n + 1)
    j = np.minimum(np.searchsorted(t, tk - 1e-9), len(t) - 1)
    rec, arr = {}, dict(tk=tk - SETTLE, drake=yd[j] - yd[i0])
    for model in ("exact", "smoothed"):
        x, ys = o["x"][i0].copy(), []
        for tc in tk:
            q, _ = o["cmd"](profile(tc, T, Theta, SETTLE)[0])
            try:
                x = ccp.step(P.m, x, q - x[:nu], exact=(model == "exact"))
            except RuntimeError:
                x = np.full_like(x, np.nan)
            ys.append(yaw_of(x)[0] - yd[i0])
        ys = np.array(ys)
        arr[model] = ys
        rec[f"{model}_max_err_deg"] = float(np.degrees(np.nanmax(np.abs(ys - arr["drake"]))))
        rec[f"{model}_final_err_deg"] = float(np.degrees(abs(ys[-1] - arr["drake"][-1])))
        rec[f"{model}_final_deg"] = float(np.degrees(ys[-1]))
    rec["drake_final_deg"] = float(np.degrees(arr["drake"][-1]))
    rec["drake_peak_deg"] = float(np.degrees(np.abs(arr["drake"]).max()))
    save("roll", spec, rec, arr)
    print("roll", spec, {k: round(v, 2) for k, v in rec.items()}, flush=True)


def vel_trial(args):
    """Settled grasp, constant command, initial object yaw rate omega0: QD predicts no coasting."""
    k_J, b_add, w0 = args
    spec = dict(k_J=k_J, b_add=b_add, omega0=w0, kappa=KAPPA)
    if done("vel", spec):
        return
    # settle first with the ball at rest, then set the yaw rate: run settle in the same plant
    o = drake_prescribed_vel(k_J, b_add, w0)
    W = qd_windows(o, ["smoothed", "exact"], t_from=o["t_kick"], t_to=o["t_kick"] + 0.1 + 1e-9, stride=0.1)
    rec = {}
    for (model, h), w in W.items():
        if len(w["e_yaw"]):
            rec[f"{model}_h{h:g}_e_yaw_deg"] = float(np.degrees(abs(w["e_yaw"][0])))
            rec[f"{model}_h{h:g}_dyaw_drake_deg"] = float(np.degrees(w["dyaw_drake"][0]))
            rec[f"{model}_h{h:g}_dyaw_qd_deg"] = float(np.degrees(w["dyaw_qd"][0]))
            rec[f"{model}_h{h:g}_e_pos_mm"] = float(w["e_pos_mm"][0])
    t, yaw = o["t"], yaw_of(o["x"])
    k = t >= o["t_kick"]
    rec.update(coast_deg=float(np.degrees(yaw[k][-1] - yaw[k][0])), coast_peak_deg=float(np.degrees(np.abs(yaw[k] - yaw[k][0]).max())),
               slip_max_mm_s=float(1e3 * o["c_slip"][o["c_t"] >= o["t_kick"]].max()))
    save("vel", spec, rec, dict(t=t[k] - o["t_kick"], yaw=yaw[k] - yaw[k][0]))
    print("vel", spec, {a: round(b, 4) for a, b in rec.items()}, flush=True)


def drake_prescribed_vel(k_J, b_add, w0, settle=SETTLE, after=0.5):
    """Settle the grasp at rest, then impose the object yaw rate w0 (velocity reset) and continue."""
    # single plant run with a velocity reset at t = settle
    P = problem()
    true = dict(inertia_scale=float(k_J), dt=1e-3, kp_scale=1.0)
    if b_add > 0:
        true["object_damping"] = (float(b_add), 0.0)
    S = sim.build(P, true)
    plant = S["plant"]
    obj = plant.GetBodyByName("object", S["obj"])
    vs = obj.floating_velocities_start_in_v()
    cmd = Command(0.0)
    sim.set_x(S, nominal_state())
    des, act = plant.get_desired_state_input_port(S["hand"]), plant.get_actuation_input_port()
    plant.get_applied_generalized_force_input_port().FixValue(S["pctx"], np.zeros(plant.num_velocities()))
    q_d, v_d = cmd(0.0)
    L = {k: [] for k in ("t", "x", "v_obj", "th_cmd", "q_cmd")}
    C = {k: [] for k in ("t", "F", "tau", "slip", "tau_sat")}
    from pydrake.all import SpatialVelocity
    n = int(round((settle + after) / 1e-3))
    for i in range(n):
        t = i * 1e-3
        if i == int(round(settle / 1e-3)):
            V = plant.EvalBodySpatialVelocityInWorld(S["pctx"], obj)
            plant.SetFreeBodySpatialVelocity(S["pctx"], obj, SpatialVelocity(V.rotational() + np.array([0, 0, w0]),
                                                                             V.translational()))
        des.FixValue(S["pctx"], np.r_[q_d, v_d])
        act.FixValue(S["pctx"], np.clip(sim.gravity_comp(S), -S["effort"], S["effort"]))
        L["t"].append(t)
        L["x"].append(sim.get_x(S))
        L["v_obj"].append(plant.GetVelocities(S["pctx"])[vs:vs + 6].copy())
        L["th_cmd"].append(0.0)
        L["q_cmd"].append(q_d)
        if i % 10 == 0:
            F, tau, slip = sim.contacts(S, P.cfg, sim.get_x(S))
            C["t"].append(t)
            C["F"].append(F)
            C["tau"].append(tau)
            C["slip"].append(slip.max() if len(slip) else 0.0)
            C["tau_sat"].append(0.0)
        S["sim"].AdvanceTo(t + 1e-3)
    out = {k: np.array(v) for k, v in L.items()}
    out.update({f"c_{k}": np.array(v) for k, v in C.items()})
    out["t_kick"] = settle
    return out


# ------------------------------ closed loop -------------------------------------
def closed_trial(args):
    k_J, b_add, T, Theta, kappa, tag = args
    spec = dict(k_J=k_J, b_add=b_add, T=T, Theta=Theta, kappa=kappa, gains=GAINS, tag=tag)
    if done("closed", spec):
        return
    t0w = time.time()
    P = problem(kappa)
    P.x0 = nominal_state()
    cfg, nu, h = P.cfg, scene.NU, P.cfg["h"]
    q_r_nom = P.x0[:nu].copy()
    c_nom = P.x0[nu + 4:].copy()
    steps = int(round((CL_START + T + CL_HOLD) / h))
    counter = [0]
    sol_log = []

    def solver(P_, x, U, _cost, it):
        k = counter[0]
        counter[0] += 1
        ts = h * (k + np.arange(cfg["N"] + 1))
        ref = np.array([np.r_[quat_z(profile(t, T, Theta, CL_START)[0]), c_nom] for t in ts])
        cost = mpc.make_costs(cfg, q_r_nom, ref)
        X, U, info = mpc.mpc_solve(P_.m, x, U, cost, cfg, P_.q_lim, it)
        sol_log.append(dict(reason=info["reason"], time=info["time"]))
        return X, U, info

    true = dict(GAINS, inertia_scale=float(k_J))
    if b_add > 0:
        true["object_damping"] = (float(b_add), 0.0)
    stop = lambda t, x: 1e3 * (P.x0[nu + 6] - x[nu + 6]) > DROP_MM
    try:
        o = sim.run(P, "contact", steps, true=true, q_r_ref=q_r_nom, solver=solver, stop=stop)
    except RuntimeError as e:
        save("closed", spec, dict(category="planner_failure", error=str(e)[:200]))
        return
    except Exception as e:
        save("closed", spec, dict(category="numerical_failure", error=f"{type(e).__name__}: {str(e)[:200]}"))
        return
    t_ll, X = o["ll_t"], o["ll_x"]
    yaw = yaw_of(X) - yaw_of(P.x0)[0]
    ref = np.array([profile(t, T, Theta, CL_START)[0] for t in t_ll])
    err = np.degrees(np.abs(yaw - ref))
    z = 1e3 * (P.x0[nu + 6] - X[:, nu + 6])
    dropped = bool((z > DROP_MM).any())
    Fn = np.linalg.norm(o["ll_F"], axis=-1)
    phi = 1e3 * o["ll_phi"]
    # one-step planner prediction error: X_pred[k][1] vs the measured state at step k + 1
    Xp, xm = np.asarray(o["X_pred"]), np.asarray(o["x"])
    K = min(len(Xp), len(xm) - 1)
    e_pred = np.degrees(np.abs(((yaw_of(Xp[:K, 1]) - yaw_of(xm[1:K + 1])) + np.pi) % (2 * np.pi) - np.pi))
    e_pred_pos = 1e3 * np.linalg.norm(Xp[:K, 1, nu + 4:] - xm[1:K + 1, nu + 4:], axis=1)
    t_mpc = h * np.arange(K)
    man = (t_mpc >= CL_START - 1e-9) & (t_mpc < CL_START + T)
    dyaw_cmd = np.degrees(np.abs(np.diff([profile(t, T, Theta, CL_START)[0] for t in h * np.arange(K + 1)])))
    F_plan = np.linalg.norm(np.asarray(o["F_plan"]), axis=-1)
    k_of = np.minimum((t_ll / h - 1e-9).astype(int), len(F_plan) - 1)
    faad = (F_plan[k_of] * (phi > 3.0)).sum(1)
    tau = np.asarray(o["ll_tau_cmd"])
    sat = float((np.abs(tau) >= 0.999 * sim.SIM["effort_limit"]).mean())
    in_man = (t_ll >= CL_START) & (t_ll <= CL_START + T)
    after = t_ll > CL_START + T
    rec = dict(dropped=dropped, drop_time=float(t_ll[np.argmax(z > DROP_MM)]) if dropped else None,
               max_err_deg=float(err.max()), err_man_max_deg=float(err[in_man].max()) if in_man.any() else np.nan,
               final_err_deg=float(err[-1]), final_yaw_deg=float(np.degrees(yaw[-1])),
               track_ratio=float(yaw[-1] / Theta), settle_err_deg=float(err[after][-50:].mean()) if after.any() else np.nan,
               sag_max_mm=float(z.max()), slip_max_mm_s=float(1e3 * np.nanmax(o["ll_slip"])),
               slip_mean_mm_s=float(1e3 * np.nanmean(o["ll_slip"][in_man])) if in_man.any() else np.nan,
               contacts_lost=int(((Fn < 0.05) & (np.arange(len(Fn))[:, None] > 10)).any(0).sum()),
               torque_sat_frac=sat, plan_failures=int(np.sum(o["fail"])),
               faad_max_N=float(faad.max()), faad_mean_man_N=float(faad[in_man].mean()) if in_man.any() else np.nan,
               pred_err_man_max_deg=float(e_pred[man].max()) if man.any() else np.nan,
               pred_err_med_deg=float(np.median(e_pred)), pred_err_pos_max_mm=float(e_pred_pos.max()),
               pred_eps_rot=float(e_pred[man].max() / max(dyaw_cmd.max(), 1e-9)) if man.any() else np.nan,
               solve_ms_mean=float(1e3 * np.nanmean([s["time"] for s in sol_log])),
               mu_max_count=sum(s["reason"].startswith("mu_max") for s in sol_log), wall_s=time.time() - t0w)
    tol = 0.25 * np.degrees(Theta)
    rec["category"] = ("dropped" if dropped else "tracked" if (rec["final_err_deg"] <= tol and rec["max_err_deg"]
                                                                   <= max(2 * tol, 5.0)) else "poor_tracking")
    save("closed", spec, rec, dict(t=t_ll[::2], yaw=yaw[::2], ref=ref[::2], z=z[::2], Fn=Fn[::2], phi=phi[::2],
                                   e_pred=e_pred, t_mpc=t_mpc, faad=faad[::2], slip=o["ll_slip"][::2]))
    print("closed", spec, rec["category"], "max err", round(rec["max_err_deg"], 2), "pred", round(rec["pred_err_man_max_deg"], 3),
          f"{rec['wall_s']:.0f} s", flush=True)


# ------------------------------ commands ------------------------------------------
def arg(name, default):
    for i, a in enumerate(sys.argv):
        if a == f"--{name}" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return default


def run_jobs(fn, jobs):
    w = int(arg("workers", 12))
    print(f"{len(jobs)} jobs on {w} workers", flush=True)
    if jobs:
        lab.pmap(fn, jobs, procs=min(w, len(jobs)))


def cmd_check():
    P = problem()
    print("I0 =", I0(), "kg m^2; m =", P.cfg["obj_mass"], "kg; r =", P.cfg["obj_radius"], "m")
    print("planner object damper: b_t =", P.cfg["hinge_damping"], "N s/m; b_r = b I/m =",
          P.cfg["hinge_damping"] * I0() / P.cfg["obj_mass"], "N m s/rad")
    print("unactuated_mass_scale = Kp h / b =", P.cfg["Kp"] * P.cfg["h"] / P.cfg["hinge_damping"])
    for th in (-THETA_LARGE, -THETA, THETA, THETA_LARGE):
        try:
            Command(th)
            print(f"IK table theta 0..{th}: ok")
        except AssertionError as e:
            print(f"IK table theta 0..{th}: FAIL {e}")
    x = nominal_state()
    print("nominal tip gaps mm", (1e3 * scene.tip_contacts(P.s, P.cfg, x)[0]).round(3))
    for kj in J_SCALES:
        for b in B_ADD:
            if b:
                print(f"k_J {kj} b {b}: dt b/J = {1e-3 * b / (I0() * kj):.3f}")


def cmd_ident():
    run_jobs(ident_trial, [(kj, b, tau) for kj in J_SCALES for b in B_ADD for tau in TAU_ID
                           if 1e-3 * b / (I0() * kj) <= DT_B_MAX])


def cmd_open():
    which = arg("set", "main")
    if which == "main":
        jobs = [(kj, b, T, THETA, 1e-3, "main") for kj in J_SCALES for b in B_ADD for T in T_LIST
                if 1e-3 * b / (I0() * kj) <= DT_B_MAX]
    elif which == "large":
        jobs = [(kj, b, T, THETA_LARGE, 1e-3, "large") for kj in J_SCALES for b in (0.0, 0.3) for T in T_LIST]
    elif which == "dt":
        jobs = [(kj, b, T, THETA, dt, "dt") for kj, b, T in ((256, 0.0, 0.125), (64, 0.0, 0.125), (256, 0.3, 0.25),
                                                             (1, 0.0, 0.125), (16, 0.03, 0.25), (4, 1.0, 0.125))
                for dt in (5e-4, 2.5e-4)]
    elif which == "roll":
        return run_jobs(roll_trial, [(kj, b, T, THETA) for kj in J_SCALES for b in B_ADD for T in T_LIST
                                     if 1e-3 * b / (I0() * kj) <= DT_B_MAX])
    elif which == "vel":
        return run_jobs(vel_trial, [(kj, b, w) for kj in J_SCALES for b in B_ADD for w in OMEGA0
                                    if 1e-3 * b / (I0() * kj) <= DT_B_MAX])
    run_jobs(open_trial, jobs)


def cmd_closed():
    which = arg("set", "main")
    if which == "main":
        jobs = [(kj, b, T, THETA, KAPPA, "main") for kj in CL_J for b in CL_B for T in CL_T
                if 1e-3 * b / (I0() * kj) <= DT_B_MAX]
    elif which == "large":
        jobs = [(kj, 0.0, T, THETA_LARGE, KAPPA, "large") for kj in CL_J for T in CL_T]
    elif which == "kappa":
        jobs = [(kj, 0.0, T, THETA, k, "kappa") for kj in (1, 256) for T in (0.25, 1.0) for k in KAPPAS_SECONDARY]
    run_jobs(closed_trial, jobs)


def load(kind):
    out = []
    for f in os.listdir(TRIALS):
        if f.startswith(kind + "_") and f.endswith(".json"):
            out.append(json.load(open(os.path.join(TRIALS, f))))
    return out


def cmd_report():
    import report
    report.main()


if __name__ == "__main__":
    {"check": cmd_check, "ident": cmd_ident, "open": cmd_open, "closed": cmd_closed,
     "report": cmd_report}[sys.argv[1] if len(sys.argv) > 1 else "check"]()
