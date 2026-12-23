"""Drake trial engine shared by every experiment in this folder.

Plant: the repo's physics plant (core/sim.build): Allegro palm up, free sphere (r 40 mm, 1 kg nominal,
mass/inertia/friction/contact/effort overridable), point contact (3e4 N/m, Hunt-Crossley 5 s/m), dt 1 ms,
implicit joint PD (kp = 100 N m/rad, kd = 2 sqrt(kp * armature), armature 1e-3 kg m^2), hand gravity
compensation, actuator effort limit (10 N m repo default; 0.7 N m = Allegro URDF).

Timeline (seconds): 0 .. T_SETTLE    PD squeeze hold for every controller (identical initial state)
                    T_SETTLE .. t_p  controller-specific hold (gc switches to force control here)
                    t_p .. t_r       preparation (length T_prep; schedule-specific)
                    t_r              lift command for the released finger(s) (position step to LIFT outside)
                    t_r .. t_end     3-finger hold (permanent removal) or relocation + recontact

Controllers (ctrl) and schedules (sched)
  pd   joint PD to the squeezed IK grasp; ff = 0.                           [A: existing PD]
  ffr  pd + tau_ff = J^T F_alloc (support allocation on the active set).    [B: existing reactive LP ff]
  gc   force control: fingers in contact are torque-controlled (PD target follows the measured joints,
       weak posture spring), tau = gc + J^T F_cmd, F_cmd = F_des + kf (F_des - F_meas);
       F_des = allocation LP (min total normal force, friction mu / 1.5, N >= 1 N, torque limits) for the
       object-impedance wrench m(a_imp - g), I alpha_imp.                  [C/D: strongest reactive]
  sched react  allocation active set switches when the lift is commanded (T_prep = wait time)
        sense  switches only when the released finger's measured force < 0.5 N (purely reactive)
        ramp   E: open-loop linear interpolation F_4(t_p) -> F_3(t_p) over T_prep, then lift
               (pd/ffr: the released finger's PD target is also ramped to 0.5 mm outside the ball)
        opt    F: closed-loop anticipatory allocation: re-solved every tick, released finger capped at
               (1 - s) N_i(t_p), endpoint = the post-release allocation nearest (L1) to the current one
        oracle G: opt at 1 kHz, endpoint = the measured steady 3-finger forces of a dry run
Actuator model (optional): first-order lag tau_a and transport delay on the feed-forward torque, torque
slew limit; Drake's implicit PD itself is ideal.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "core"))
sys.path.insert(0, HERE)
import numpy as np
from pydrake.all import ExternallyAppliedSpatialForce, SpatialForce

import lab
import scene
import sim
import static_feasibility as sf

FINGERS = ["index", "middle", "ring", "thumb"]
T_SETTLE = 0.4
T_HOLD = 0.4                # gc settles this long in force control before t_p (pd/ffr: same wait)
LIFT = 0.010
DROP_Z = 0.030
POS_OK, ROT_OK = 0.010, np.radians(10)

_P, _IK = {}, {}


def problem():
    if "P" not in _P:
        _P["P"] = lab.setup(lab.make_cfg("free", "allegro", kappa=100.0))
    return _P["P"]


def grasp(gap, azim=None):
    """IK joint vector with every tip `gap` outside the ball (gap may be per finger); azim: per-finger
    azimuth override (dict finger -> rad)."""
    key = (tuple(np.round(np.broadcast_to(gap, (4,)), 9)), tuple(sorted((azim or {}).items())))
    if key not in _IK:
        P = problem()
        cfg = dict(P.cfg, grasp_gap=np.broadcast_to(np.asarray(gap, float), (4,)).copy())
        if azim:
            az = np.array(cfg["finger_azimuth"], float).copy()
            for f, a in azim.items():
                az[f] = a
            cfg["finger_azimuth"] = az
        _IK[key] = scene.initial_grasp(P.s, cfg)[:scene.NU]
    return _IK[key].copy()


def quat_err(q_ref, q):
    """Rotation vector of R_ref R^T (world frame) from wxyz quaternions."""
    w1, v1 = q_ref[0], q_ref[1:]
    w2, v2 = q[0], -q[1:]                      # q^-1
    w = w1 * w2 - v1 @ v2
    v = w1 * v2 + w2 * v1 + np.cross(v1, v2)
    if w < 0:
        w, v = -w, -v
    s = np.linalg.norm(v)
    return np.zeros(3) if s < 1e-12 else 2 * np.arctan2(s, w) * v / s


DEFAULT = dict(
    release=(3,), plant={}, ctrl="gc", sched="react", T_prep=0.0, rate=100.0, kf=0.5,
    squeeze=0.001, safety=1.5, f_min=1.0, imp_w=20.0, imp_wr=20.0,
    act_lag=0.0, act_delay=0.0, act_slew=np.inf, lift_T=0.0,
    T_after=0.5, relocate=None, T_away=0.15, reload_T=0.0,
    dist=None, seed=0, log=False, oracle_F=None, ident=None, T_end=None,
)


class Trial:
    def __init__(self, spec):
        self.sp = sp = dict(DEFAULT, **spec)
        self.P = P = problem()
        plant_over = dict(sp["plant"])
        self.S = S = sim.build(P, dict(plant_over, dt=1e-3))
        self.plant = S["plant"]
        tr = S["tr"]
        self.m = P.cfg["obj_mass"] * plant_over.get("obj_mass_scale", 1.0)
        self.I = 0.4 * P.cfg["obj_mass"] * P.cfg["obj_radius"] ** 2 * plant_over.get(
            "obj_mass_scale", 1.0) * plant_over.get("inertia_scale", 1.0)
        self.mu = plant_over.get("mu", P.cfg["mu"])
        self.nu = scene.NU
        body = self.plant.GetBodyByName("object", S["obj"])
        self.body = body
        s0 = body.floating_velocities_start_in_v()
        self.iw, self.iv = slice(s0, s0 + 3), slice(s0 + 3, s0 + 6)
        self.des = self.plant.get_desired_state_input_port(S["hand"])
        self.act = self.plant.get_actuation_input_port()
        self.plant.get_applied_generalized_force_input_port().FixValue(
            S["pctx"], np.zeros(self.plant.num_velocities()))
        self.fport = self.plant.get_applied_spatial_force_input_port()
        self.fport.FixValue(S["pctx"], [])
        self.release = list(sp["release"])
        self.keep = [f for f in range(4) if f not in self.release]
        self.q_hold = grasp(-sp["squeeze"])
        self.q_touch = grasp(0.0)
        self.q_lift = grasp(LIFT)
        self.q_unload = grasp(np.where(np.isin(np.arange(4), self.release), 0.0005, -sp["squeeze"]))
        x0 = P.x0.copy()
        x0[:self.nu] = grasp(0.0)
        sim.set_x(S, x0)
        # all event times live on the 1 ms step grid (t = i * 1e-3 exactly as in run()); the release is
        # commanded by the controller, so it falls on a controller tick: T_prep is rounded UP to a whole
        # number of controller periods (100 Hz: 5 ms -> 10 ms). The effective value is reported.
        self.rate = 1000.0 if sp["sched"] == "oracle" else sp["rate"]
        self.n_tick = max(1, int(round(1000.0 / self.rate)))
        i_p = int(round((T_SETTLE + T_HOLD) * 1000))
        n_prep = int(np.ceil(round(sp["T_prep"] * 1000, 6) / self.n_tick)) * self.n_tick
        i_r = i_p + n_prep
        self.t_p, self.t_r = i_p * 1e-3, i_r * 1e-3
        self.T_prep_eff = n_prep * 1e-3
        if sp["relocate"] is not None:
            az = {f: P.cfg["finger_azimuth"][f] + sp["relocate"] for f in self.release}
            self.q_reloc_out = grasp(np.where(np.isin(np.arange(4), self.release), LIFT, 0.0), az)
            self.q_reloc_in = grasp(np.where(np.isin(np.arange(4), self.release), -sp["squeeze"], 0.0), az)
            i_b = i_r + int(round(sp["T_away"] * 1000))
            self.t_back = i_b * 1e-3
            self.t_end = (i_b + int(round(sp["T_after"] * 1000))) * 1e-3
        else:
            self.t_back = np.inf
            self.t_end = (i_r + int(round(sp["T_after"] * 1000))) * 1e-3
        if sp["T_end"] is not None:
            self.t_end = sp["T_end"]
        self.effort = S["effort"]

    # -------------------------------------------------------------- measurement
    def measure(self):
        S, P = self.S, self.P
        x = sim.get_x(S)
        v_all = self.plant.GetVelocities(S["pctx"])
        F, _, slip = sim.contacts(S, P.cfg, x)
        geo = sim.tip_geometry(S, P.cfg, x)
        return dict(x=x, q=x[:self.nu], v=v_all[S["v_hand"]], c=scene.object_center(P.cfg, x),
                    quat=x[self.nu:self.nu + 4], vo=v_all[self.iv], wo=v_all[self.iw], F=F, slip=slip,
                    geo=geo, gc=sim.gravity_comp(S))

    def alloc(self, M, fingers, w_req, caps=None, prev=None, w_prev=0.0, safety=None):
        geo = M["geo"]
        if not fingers:
            return np.zeros((0, 3)), False, dict(res=np.inf)
        Js = [geo[f]["J"][:, 4 * f:4 * f + 4] for f in fingers]
        tav = [self.effort[4 * f:4 * f + 4] - np.abs(M["gc"][4 * f:4 * f + 4]) for f in fingers]
        args = (np.array([geo[f]["p"] for f in fingers]), np.array([-geo[f]["n"] for f in fingers]),
                M["c"], self.m, self.I, self.mu, Js, tav)
        sfac = self.sp["safety"] if safety is None else safety
        F, ok, info = sf.allocate(*args, w_req=w_req, safety=sfac, f_min=self.sp["f_min"], caps=caps,
                                  prev=prev, w_prev=w_prev)
        if not ok and sfac > 1.0:   # degrade gracefully: full friction cone, lower force floor
            F, ok, info = sf.allocate(*args, w_req=w_req, safety=1.0, f_min=min(self.sp["f_min"], 0.2),
                                      caps=caps, prev=prev, w_prev=w_prev)
        return F, ok, info

    def margin(self, M, fingers):
        geo = M["geo"]
        Js = [geo[f]["J"][:, 4 * f:4 * f + 4] for f in fingers]
        tav = [self.effort[4 * f:4 * f + 4] - np.abs(M["gc"][4 * f:4 * f + 4]) for f in fingers]
        args = (np.array([geo[f]["p"] for f in fingers]), np.array([-geo[f]["n"] for f in fingers]),
                M["c"], self.m, self.I)
        return dict(s=sf.load_margin(*args, self.mu, Js, tav),
                    res=sf.residual(*args, self.mu, Js, tav),
                    mu_star=sf.min_mu(*args, Js, tav))

    def w_imp(self, M):
        sp = self.sp
        wx, wr = sp["imp_w"], sp["imp_wr"]
        a = wx * wx * (self.c_ref - M["c"]) - 2 * wx * M["vo"]
        al = wr * wr * quat_err(self.quat_ref, M["quat"]) - 2 * wr * M["wo"]
        return sf.required_wrench(self.m, self.I, a, al)

    # -------------------------------------------------------------- run
    def run(self):
        sp, S, nu = self.sp, self.S, self.nu
        dt = 1e-3
        n = int(round(self.t_end / dt))
        rng = np.random.default_rng(sp["seed"])
        dist_F = None
        if sp["dist"] is not None:   # (magnitude N, t_start rel. t_r, duration): random direction from seed
            mag, t0d, dur = sp["dist"]
            d = rng.normal(size=3)
            dist_F = (mag * d / np.linalg.norm(d), self.t_r + t0d, self.t_r + t0d + dur)
        mode = {f: "pos" for f in range(4)}          # pos: PD to target; force: torque control
        active = list(range(4))
        F_des = np.zeros((4, 3))
        F_cmd = np.zeros((4, 3))
        tau_ff_cmd = np.zeros(nu)
        tau_ff_app = np.zeros(nu)
        delay_n = int(round(sp["act_delay"] / dt))
        buf = [np.zeros(nu)] * (delay_n + 1)
        self.c_ref = self.quat_ref = None
        rec = {k: [] for k in ("t", "c", "vo", "wo", "F", "Fd", "phi", "u", "tau")}
        ep = {}                                       # endpoint allocations for ramp / opt
        lp_fail, lp_calls = 0, 0
        released_sensed = False
        reloaded = False
        released_phys_at, contact_back_at = None, None
        sep_run = 0
        out = dict(dropped=False, nan=False)
        stats = dict(dev=0.0, ang=0.0, vmax=0.0, wmax=0.0, slip=0.0, fc_margin=np.inf, sat=0, sat_n=0,
                     ftrk=[], dev_post=0.0)
        for i in range(n):
            t = i * dt
            M = self.measure()
            if self.c_ref is None and t >= T_SETTLE:
                self.c_ref, self.quat_ref = M["c"].copy(), M["quat"].copy()
            if t >= self.t_p and "c_p" not in out:
                out["c_p"] = M["c"].tolist()
                out["F_p"] = M["F"].tolist()
                out["margin_all"] = self.margin(M, list(range(4)))
                out["margin_keep"] = self.margin(M, self.keep)
                self.c_p, self.quat_p = M["c"].copy(), M["quat"].copy()
                if sp["ident"] is not None:
                    self.id_pat = ident_pattern(sp["ident"], M)
                    out["id_pat"] = self.id_pat.tolist()
                    if sp["ident"]["kind"] == "qstep":
                        f = sp["ident"]["finger"]
                        self.q_deep = grasp(np.where(np.arange(4) == f, -(sp["squeeze"] + sp["ident"]["dq"]),
                                                     -sp["squeeze"]))
            phase = ("settle" if t < T_SETTLE else "hold" if t < self.t_p else "prep" if t < self.t_r
                     else "away" if t < self.t_back else "back")
            # ---------------- released-finger bookkeeping
            if t >= self.t_r and self.release:
                fn = np.array([np.linalg.norm(M["F"][f]) for f in self.release])
                ph = np.array([M["geo"][f]["phi"] for f in self.release])
                if released_phys_at is None:
                    sep_run = sep_run + 1 if (fn.max() < 0.05 and ph.min() > 1e-3) else 0
                    if sep_run >= 50:
                        released_phys_at = t - 0.049 - self.t_r
                if not released_sensed and fn.max() < 0.5:
                    released_sensed = True
                if phase == "back" and contact_back_at is None and fn.min() > 1.0:
                    contact_back_at = t - self.t_r
            # ---------------- mode / active set per phase
            if sp["ctrl"] == "gc" and t >= T_SETTLE:
                for f in range(4):
                    mode[f] = "force"
            if phase == "away" or (phase == "back" and not reloaded):
                for f in self.release:
                    mode[f] = "pos"
            if phase == "back" and sp["ctrl"] == "gc" and not reloaded:
                fn = min(np.linalg.norm(M["F"][f]) for f in self.release)
                if fn > 0.3:
                    reloaded = True
                    self.t_reload = t
            if reloaded:
                for f in self.release:
                    mode[f] = "force"
            if sp["sched"] == "sense":
                in_active = (not released_sensed) if t >= self.t_r else True
            else:
                in_active = t < self.t_r
            if phase == "back":
                in_active = reloaded if sp["ctrl"] == "gc" else (t >= self.t_back)
            active = list(range(4)) if in_active else list(self.keep)
            # ---------------- position targets
            q_t = self.q_hold.copy()
            if phase in ("prep",) and sp["sched"] in ("ramp", "opt", "oracle") and sp["ctrl"] in ("pd", "ffr"):
                s = (t - self.t_p) / max(self.T_prep_eff, 1e-9)
                for f in self.release:
                    sl = slice(4 * f, 4 * f + 4)
                    q_t[sl] = (1 - s) * self.q_hold[sl] + s * self.q_unload[sl]
            if t >= self.t_r and phase == "away":
                tgt = self.q_lift if sp["relocate"] is None else self.q_reloc_out
                s = 1.0 if sp["lift_T"] <= 0 else min(1.0, (t - self.t_r) / sp["lift_T"])
                for f in self.release:
                    sl = slice(4 * f, 4 * f + 4)
                    start = self.q_unload[sl] if sp["sched"] in ("ramp", "opt", "oracle") and sp["ctrl"] != "gc" \
                        else self.q_hold[sl]
                    q_t[sl] = (1 - s) * start + s * tgt[sl]
            if phase == "back":
                for f in self.release:
                    sl = slice(4 * f, 4 * f + 4)
                    q_t[sl] = self.q_reloc_in[sl]
            q_d = q_t.copy()
            for f in range(4):
                if mode[f] == "force":
                    sl = slice(4 * f, 4 * f + 4)
                    q_d[sl] = M["q"][sl] + 0.03 * (self.q_touch[sl] - M["q"][sl])
            # ---------------- force allocation (control tick)
            if i % self.n_tick == 0 and t >= T_SETTLE and sp["ctrl"] in ("ffr", "gc"):
                F_des = np.zeros((4, 3))
                if sp["ctrl"] == "ffr":
                    w = sf.required_wrench(self.m, self.I)
                else:
                    w = self.w_imp(M)
                fing = [f for f in active if (sp["ctrl"] == "ffr" or mode[f] == "force")]
                caps = None
                prev, w_prev = None, 0.0
                sched = sp["sched"]
                if phase == "prep" and sched in ("ramp", "opt", "oracle") and not ep:
                    Fa, oka, _ = self.alloc(M, list(range(4)), w if sp["ctrl"] == "gc" else sf.required_wrench(self.m, self.I))
                    if sched == "ramp":
                        Fk, okk, _ = self.alloc(M, self.keep, sf.required_wrench(self.m, self.I))
                    elif sched == "opt":
                        Fk, okk, _ = self.alloc(M, self.keep, sf.required_wrench(self.m, self.I),
                                                prev=Fa[self.keep], w_prev=10.0)
                    else:
                        Fk = np.array(sp["oracle_F"])[self.keep] if sp["oracle_F"] is not None else \
                            self.alloc(M, self.keep, sf.required_wrench(self.m, self.I), prev=Fa[self.keep],
                                       w_prev=10.0)[0]
                    FA = np.zeros((4, 3)); FA[:] = Fa
                    FK = np.zeros((4, 3)); FK[self.keep] = Fk
                    ep = dict(FA=FA, FK=FK, Ni0=np.array([Fa[f] @ -M["geo"][f]["n"] for f in self.release]))
                if phase == "prep" and sched == "ramp":
                    s = (t - self.t_p) / max(self.T_prep_eff, 1e-9)
                    F_des = (1 - s) * ep["FA"] + s * ep["FK"]
                    if sp["ctrl"] == "ffr":
                        F_des = F_des  # support part only (PD squeeze carries the internal force)
                    lp_calls += 1
                elif phase == "prep" and sched in ("opt", "oracle"):
                    s = (t - self.t_p) / max(self.T_prep_eff, 1e-9)
                    plan = (1 - s) * ep["FA"] + s * ep["FK"]
                    idx = {f: k for k, f in enumerate(fing)}
                    caps = np.full(len(fing), np.inf)
                    for k, f in enumerate(self.release):
                        if f in idx:
                            caps[idx[f]] = max((1 - s) * ep["Ni0"][k], 0.0)
                    Fs, ok, info = self.alloc(M, fing, w, caps=caps, prev=plan[fing], w_prev=1.0)
                    lp_calls += 1; lp_fail += (not ok)
                    F_des[fing] = Fs
                else:
                    if fing:
                        Fs, ok, info = self.alloc(M, fing, w)
                        lp_calls += 1; lp_fail += (not ok)
                        F_des[fing] = Fs
                if phase == "back" and sp["ctrl"] == "gc" and reloaded and sp["reload_T"] > 0:
                    s = min(1.0, (t - self.t_reload) / sp["reload_T"])
                    idx = {f: k for k, f in enumerate(fing)}
                    caps = np.full(len(fing), np.inf)
                    for f in self.release:
                        caps[idx[f]] = max(sp["f_min"], s * 30.0)
                    Fs, ok, info = self.alloc(M, fing, w, caps=caps)
                    F_des = np.zeros((4, 3)); F_des[fing] = Fs
                if sp["ident"] is not None and t >= self.t_p and sp["ident"]["kind"] != "qstep" \
                        and not sp["ident"].get("open_loop"):
                    F_des = F_des + ident_profile(sp["ident"], t - self.t_p) * self.id_pat
                F_cmd = F_des.copy()
                if sp["ctrl"] == "gc" and sp["kf"] > 0:
                    for f in fing:
                        F_cmd[f] = F_des[f] + sp["kf"] * (F_des[f] - M["F"][f])
                tau_ff_cmd = np.zeros(nu)
                for f in range(4):
                    if (sp["ctrl"] == "ffr" and f in fing) or (sp["ctrl"] == "gc" and mode[f] == "force"):
                        tau_ff_cmd += M["geo"][f]["J"].T @ F_cmd[f]
            if sp["ctrl"] == "gc":
                for f in range(4):    # a finger switched to position mode gets no force feed-forward
                    if mode[f] == "pos":
                        tau_ff_cmd[4 * f:4 * f + 4] = 0.0
            if sp["ctrl"] == "ffr" and t >= self.t_r and phase == "away":
                for f in self.release:
                    tau_ff_cmd[4 * f:4 * f + 4] = 0.0
            # ---------------- identification inputs (force_identification.py): pd / open-loop paths
            tau_u = tau_ff_cmd
            if sp["ident"] is not None and t >= self.t_p:
                u_id = ident_profile(sp["ident"], t - self.t_p)
                if sp["ident"]["kind"] == "qstep":
                    f = sp["ident"]["finger"]; sl = slice(4 * f, 4 * f + 4)
                    q_d[sl] = q_d[sl] + u_id * (self.q_deep[sl] - self.q_hold[sl])
                elif sp["ctrl"] == "pd" or sp["ident"].get("open_loop"):
                    tau_u = tau_ff_cmd.copy()
                    for f in range(4):
                        tau_u[4 * f:4 * f + 4] += M["geo"][f]["J"][:, 4 * f:4 * f + 4].T @ (u_id * self.id_pat[f])
                if sp["log"]:
                    rec["u"].append(u_id)
            # ---------------- actuator model on the feed-forward torque
            buf.append(tau_u.copy()); u_del = buf.pop(0) if delay_n > 0 else tau_u
            if delay_n == 0:
                buf = [tau_u]
            if sp["act_lag"] > 0:
                tgt = tau_ff_app + (dt / (sp["act_lag"] + dt)) * (u_del - tau_ff_app)
            else:
                tgt = u_del
            if np.isfinite(sp["act_slew"]):
                tgt = tau_ff_app + np.clip(tgt - tau_ff_app, -sp["act_slew"] * dt, sp["act_slew"] * dt)
            tau_ff_app = tgt
            self.des.FixValue(S["pctx"], np.r_[np.clip(q_d, *self.P.q_lim), np.zeros(nu)])
            self.act.FixValue(S["pctx"], np.clip(M["gc"] + tau_ff_app, -self.effort, self.effort))
            if dist_F is not None:
                if dist_F[1] <= t < dist_F[2]:
                    f = ExternallyAppliedSpatialForce()
                    f.body_index = self.body.index(); f.p_BoBq_B = np.zeros(3)
                    f.F_Bq_W = SpatialForce(np.zeros(3), dist_F[0])
                    self.fport.FixValue(S["pctx"], [f])
                else:
                    self.fport.FixValue(S["pctx"], [])
            # ---------------- metrics (after t_p)
            if t >= self.t_p:
                dev = float(np.linalg.norm(M["c"] - self.c_p))
                stats["dev"] = max(stats["dev"], dev)
                if t >= self.t_r:
                    stats["dev_post"] = max(stats["dev_post"], dev)
                stats["ang"] = max(stats["ang"], float(np.linalg.norm(quat_err(self.quat_p, M["quat"]))))
                stats["vmax"] = max(stats["vmax"], float(np.linalg.norm(M["vo"])))
                stats["wmax"] = max(stats["wmax"], float(np.linalg.norm(M["wo"])))
                stats["slip"] += float(np.sum(M["slip"])) * dt
                for f in self.keep:
                    Fm = M["F"][f]
                    nrm = -M["geo"][f]["n"]
                    N = float(Fm @ nrm)
                    if N > 0.5:
                        ft = float(np.linalg.norm(Fm - N * nrm))
                        stats["fc_margin"] = min(stats["fc_margin"], 1.0 - ft / (self.mu * N))
                if sp["ctrl"] == "gc":
                    for f in active:
                        if mode[f] == "force":
                            stats["ftrk"].append(float(np.linalg.norm(F_des[f] - M["F"][f])))
            if sp["log"]:
                rec["t"].append(t); rec["c"].append(M["c"]); rec["vo"].append(M["vo"]); rec["wo"].append(M["wo"])
                rec["F"].append(M["F"]); rec["Fd"].append(F_des.copy())
                rec["phi"].append([g["phi"] for g in M["geo"]])
                rec["tau"].append(tau_ff_app.copy())
            S["sim"].AdvanceTo((i + 1) * dt)
            # saturation after the step: net actuation vs effort
            if t >= self.t_p:
                u = self.plant.get_net_actuation_output_port().Eval(S["pctx"])
                hand_u = np.asarray(u)[:nu] if len(u) >= nu else np.asarray(u)
                stats["sat"] += int(np.sum(np.abs(hand_u) >= 0.999 * self.effort))
                stats["sat_n"] += nu
            x = sim.get_x(S)
            c = scene.object_center(self.P.cfg, x)
            if not np.all(np.isfinite(x)):
                out["nan"] = True; out["dropped"] = True
                break
            if self.c_ref is not None and (self.c_ref[2] - c[2] > DROP_Z or np.linalg.norm(c - self.c_ref) > 0.05):
                out["dropped"] = True
                out["drop_t"] = t - self.t_r
                break
        M = self.measure()
        pos_err = float(np.linalg.norm(M["c"] - self.c_p)) if "c_p" in out else np.nan
        ang_err = float(np.linalg.norm(quat_err(self.quat_p, M["quat"]))) if "c_p" in out else np.nan
        fn_end = [float(np.linalg.norm(M["F"][f])) for f in range(4)]
        held = (not out["dropped"]) and pos_err <= POS_OK and ang_err <= ROT_OK
        keep_loaded = all(fn_end[f] > 0.5 for f in self.keep)
        out.update(spec={k: v for k, v in sp.items() if k not in ("ident", "log", "oracle_F")},
                   held=bool(held), pos_err=pos_err, ang_err=ang_err, fn_end=fn_end,
                   released_phys_at=released_phys_at, contact_back_at=contact_back_at,
                   dev_max=stats["dev"], dev_post=stats["dev_post"], ang_max=stats["ang"], vmax=stats["vmax"],
                   wmax=stats["wmax"], slip_dist=stats["slip"],
                   fc_margin_min=None if not np.isfinite(stats["fc_margin"]) else stats["fc_margin"],
                   sat_frac=stats["sat"] / max(stats["sat_n"], 1),
                   ftrk_rmse=float(np.sqrt(np.mean(np.square(stats["ftrk"])))) if stats["ftrk"] else None,
                   lp_calls=lp_calls, lp_fail=lp_fail, keep_loaded=keep_loaded, T_prep_eff=self.T_prep_eff,
                   F_end=M["F"].tolist())
        rel_ok = released_phys_at is not None if self.release else True
        if sp["relocate"] is None:
            out["success"] = bool(held and rel_ok)
        else:
            out["success"] = bool(held and rel_ok and contact_back_at is not None
                                  and min(fn_end[f] for f in self.release) > 1.0)
        if sp["log"]:
            out["log"] = {k: np.asarray(v).tolist() for k, v in rec.items() if v}
        return out


def ident_profile(idp, tau):
    """Commanded input u(tau), tau = time since t_p. kinds: step / ramp / seq (random steps, seeded) /
    qstep (u in [0, 1] scales a joint-target step). idp: dict(kind, shape, amp, t0, T_ramp, hold, seed)."""
    shape = idp.get("shape", "step")
    t0 = idp.get("t0", 0.05)
    a = idp.get("amp", 1.0)
    if tau < t0:
        return 0.0
    if shape == "step":
        return a
    if shape == "ramp":
        return a * min(1.0, (tau - t0) / idp["T_ramp"])
    if shape == "pulse":
        return a if tau < t0 + idp.get("hold", 0.1) else 0.0
    if shape == "seq":
        k = int((tau - t0) / idp.get("hold", 0.04))
        r = np.random.default_rng(1000 * idp.get("seed", 0) + k)
        return float(a * r.uniform(-1, 1))
    raise ValueError(shape)


def ident_pattern(idp, M):
    """(4, 3) force pattern per unit u. internal: normal forces with zero net force (sum alpha_c n_c = 0,
    alpha >= 0, max alpha = 1, from an LP); single: finger's inward normal; tangential: finger's
    tangential (vertical, projected) direction."""
    from scipy.optimize import linprog
    nrm = np.array([-g["n"] for g in M["geo"]])
    pat = np.zeros((4, 3))
    kind = idp["kind"]
    if kind == "internal":
        # squeeze pattern: the stacked inward normals projected onto the null space of the grasp map
        # (zero net force and torque on the object), scaled to a unit largest normal component
        c0 = M["c"]
        Gm = np.zeros((6, 12))
        for f in range(4):
            r = M["geo"][f]["p"] - c0
            Gm[:3, 3 * f:3 * f + 3] = np.eye(3)
            Gm[3:, 3 * f:3 * f + 3] = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
        nst = nrm.ravel()
        f_int = nst - np.linalg.pinv(Gm) @ (Gm @ nst)
        pat = f_int.reshape(4, 3)
        pat /= max(np.max(np.einsum("fk,fk->f", pat, nrm)), 1e-9)
    elif kind in ("single", "qstep"):
        pat[idp["finger"]] = nrm[idp["finger"]]
    elif kind == "tangential":
        f = idp["finger"]
        z = np.array([0, 0, 1.0])
        tz = z - (z @ nrm[f]) * nrm[f]
        pat[f] = tz / np.linalg.norm(tz)
    return pat


def run_trial(spec):
    try:
        return Trial(spec).run()
    except Exception as e:  # noqa: keep failures visible
        import traceback
        return dict(spec={k: v for k, v in spec.items() if k not in ("ident",)}, error=repr(e),
                    tb=traceback.format_exc()[-1500:])


def pool(fn, jobs, workers=14):
    from multiprocessing import get_context
    if workers <= 1:
        return [fn(j) for j in jobs]
    with get_context("spawn").Pool(workers, maxtasksperchild=8) as p:
        return p.map(fn, jobs, chunksize=1)


def dump(path, rows):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, float) and not np.isfinite(o):
            return str(o)
        return str(o)
    with open(path, "w") as fh:
        json.dump(rows, fh, default=conv)
