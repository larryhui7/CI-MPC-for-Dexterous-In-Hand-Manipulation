"""Second-order physics plant + low-level controllers (paper Sec. III-B, IV-B).

The planner (core/mpc.py on the smoothed quasi-dynamic CQDC model, core/ccp.py)
is unchanged. Here its plans are executed in a separate, physically different
simulator, as in the paper (Drake): a discrete MultibodyPlant with inertia,
gravity, compliant point contact (Hunt-Crossley) with Coulomb friction, a damped
object hinge, torque-limited joint actuators with reflected rotor inertia.
Deviation from the paper: point contact instead of hydroelastic contact.

Control loop (per MPC step of length h): read the state, solve CI-MPC, then run
the low-level controller at ctrl_dt (100 Hz, paper) on the interpolated plan;
the plant integrates at dt (1 kHz). Low-level controllers (CONTROLLERS):
  pd         joint PD to the planned joints               ("Ours w/o ctrl")
  ff_torque  pd + tau_ff = J^T F_plan                      ("FF+torque", Kurtz et al.)
  ff_pos     pd to q_plan + tau_ff / k_p                    ("FF+pos", Kim et al.)
  contact    compliance-based contact controller, Eqs. (6)-(19): LQ tracking of
             planned joints and forces with measured (tactile) contact forces
  osc        operational-space control of each fingertip contact point with
             force feed-forward and null-space posture (explicit torques, 1 kHz)
Joint PD (Eq. 19) is Drake's implicit PD on the actuators (stable at 1 kHz for
stiff gains); osc applies explicit torques and has no actuator PD.
"""
import numpy as np
from scipy.linalg import expm
from pydrake.all import (
    AbstractValue, AddMultibodyPlant, CoulombFriction, DiagramBuilder, ExternallyAppliedSpatialForce,
    JacobianWrtVariable, LeafSystem, SpatialForce,
    MultibodyPlantConfig, Parser, PdControllerGains, ProximityProperties, RigidTransform,
    Role, RoleAssign, RollPitchYaw, Simulator, SpatialInertia, SpatialVelocity, UnitInertia,
)

import ccp
import lab
import mpc
import scene

CONTROLLERS = ["pd", "ff_torque", "ff_pos", "contact", "osc"]

# Plant and controller parameters. TRUE_* may be overridden per run (`true`)
# for model-mismatch studies; the planner never sees them.
SIM = dict(
    dt=1e-3,                 # [s] plant time step
    ctrl_dt=1e-2,            # [s] low-level controller period (paper: 100 Hz)
    contact_stiffness=3e4,   # [N/m] point-contact stiffness (combined pair)
    dissipation=5.0,         # [s/m] Hunt-Crossley dissipation
    armature=1e-3,           # [kg m^2] reflected rotor inertia per joint
    kp=None,                 # [N m/rad] joint PD stiffness K_r (None: planner Kp)
    kd=None,                 # [N m s/rad] (None: critical damping with armature)
    effort_limit=10.0,       # [N m] matches the planner's capacity (Kp u_max = 5 N m);
                             # None: URDF limit (2 N m on the DG-3F-M), see exp. 08
    # contact controller (Eqs. 6, 17, 18)
    cc_alpha=0.2,            # tangential / normal stiffness ratio alpha, Eq. (6)
    cc_soft=1e-3,            # [m] length scale of the smooth compliant model
    cc_horizon=10,           # low-level horizon (x ctrl_dt)
    cc_w_q=1e4, cc_w_f=0.01, cc_w_u=30.0,  # W_xi [1/rad^2], W_F [1/N^2], W_u [s^2/rad^2]
                             # (tuned: larger W_F chatters, see exp. 06)
    cc_preview=False,        # True: the low-level horizon follows the plan past the current
                             # MPC step (default: the reference is held at X_ref[1] beyond it)
    # operational-space control
    osc_omega=250.0,         # [rad/s] task-space natural frequency (critically damped)
    osc_k_null=10.0,         # [N m/rad] null-space posture stiffness
)


# ------------------------------ plant ----------------------------------------
class _ObjectDamping(LeafSystem):
    """Linear viscous wrench on a free body: torque -b_rot w_WB, force -b_trans v_WBo (world)."""

    def __init__(self, plant, body, b_rot, b_trans):
        LeafSystem.__init__(self)
        self._b, self._idx = (float(b_rot), float(b_trans)), body.index()
        self._nq, s = plant.num_positions(), body.floating_velocities_start_in_v()
        self._w, self._v = slice(s, s + 3), slice(s + 3, s + 6)
        self.DeclareVectorInputPort("state", plant.num_multibody_states())
        self.DeclareAbstractOutputPort("forces", lambda: AbstractValue.Make([ExternallyAppliedSpatialForce()]),
                                       self._calc)

    def _calc(self, ctx, out):
        v = self.get_input_port(0).Eval(ctx)[self._nq:]
        f = ExternallyAppliedSpatialForce()
        f.body_index = self._idx
        f.p_BoBq_B = np.zeros(3)
        f.F_Bq_W = SpatialForce(-self._b[0] * v[self._w], -self._b[1] * v[self._v])
        out.set_value([f])


def build(P, true=None):
    """Drake plant of P's scene with true parameters `true` (keys: obj_radius,
    obj_mass_scale, inertia_scale, mu, contact_stiffness, dissipation,
    hinge_damping, effort_limit, kp_scale, armature, pd, object_damping).
    object_damping = (b_rot [N m s/rad], b_trans [N s/m]): a physical linear viscous wrench
    -b_rot w, -b_trans v on a free object (world frame, about its centre), applied explicitly
    at every plant step (stable for dt b_rot / I < 2). Default None: no such wrench."""
    tr = dict(SIM, **(true or {}))
    cfg = P.cfg
    if "obj_radius" in tr or "mu" in tr:  # different geometry / friction: own model files
        cfg = lab.make_cfg(**{**cfg, **{k: tr[k] for k in ("obj_radius", "mu") if k in tr}})
    if scene.is_rod(cfg):  # the physics rod is a true cylinder (the planner's is a row of spheres)
        cfg = lab.make_cfg(**{**cfg, "rod_shape": tr.get("rod_shape", "cylinder")})
    files = lab._write_models(cfg)
    builder = DiagramBuilder()
    plant, sg = AddMultibodyPlant(MultibodyPlantConfig(
        time_step=tr["dt"], contact_model="point", discrete_contact_approximation="similar"), builder)
    parser = Parser(plant)
    obj = parser.AddModels(files["object"])[0]
    hand = parser.AddModels(files["hand_planning"])[0]
    plant.RenameModelInstance(hand, "hand")
    if "support" in files:
        parser.AddModels(files["support"])
    plant.WeldFrames(plant.world_frame(), plant.GetFrameByName(scene.HAND["root"], hand),
                     RigidTransform(RollPitchYaw(np.radians(scene.HAND["weld_rpy_deg"])), np.zeros(3)))
    if plant.HasJointNamed(scene.OBJECT_JOINT, obj):
        plant.GetJointByName(scene.OBJECT_JOINT, obj).set_default_damping(
            tr.get("hinge_damping", P.cfg["hinge_damping"]))
    kp = (tr["kp"] or P.cfg["Kp"]) * tr.get("kp_scale", 1.0)
    kd = tr["kd"] or 2 * np.sqrt(kp * tr["armature"])
    use_pd = tr.get("pd", True)
    import xml.etree.ElementTree as ET  # URDF effort limits (Drake drops them without transmissions)
    urdf_lim = {j.get("name"): float(j.find("limit").get("effort"))
                for j in ET.parse(scene.HAND["urdf"]).getroot().iter("joint") if j.find("limit") is not None}
    # URDF <transmission>s (Allegro) already create actuators: drop them so every hand
    # gets the same actuators (limit, rotor inertia, gains) in HAND_JOINTS order
    for i in list(plant.GetJointActuatorIndices()):
        if plant.get_joint_actuator(i).joint().model_instance() == hand:
            plant.RemoveJointActuator(plant.get_joint_actuator(i))
    for j in scene.HAND_JOINTS:
        joint = plant.GetJointByName(j, hand)
        lim = tr["effort_limit"] or urdf_lim.get(j, 2.0)
        act = plant.AddJointActuator(f"act_{j}", joint, lim)
        act.set_default_rotor_inertia(tr["armature"])
        if use_pd:
            act.set_controller_gains(PdControllerGains(p=kp, d=kd))
    plant.Finalize()
    # contact parameters (each geometry gets 2k so that the combined pair is k;
    # Drake's friction combination 2 mu1 mu2 / (mu1 + mu2) keeps mu)
    insp = sg.model_inspector()
    mu = tr.get("mu", P.cfg["mu"])
    for g in insp.GetAllGeometryIds(Role.kProximity):
        props = ProximityProperties(insp.GetProximityProperties(g))
        for name, val in (("point_contact_stiffness", 2 * tr["contact_stiffness"]),
                          ("hunt_crossley_dissipation", tr["dissipation"])):
            if props.HasProperty("material", name):
                props.UpdateProperty("material", name, val)
            else:
                props.AddProperty("material", name, val)
        if insp.GetName(g).startswith("support"):
            fr = CoulombFriction(P.cfg["support_mu"], P.cfg["support_mu"])
        else:
            fr = CoulombFriction(mu, mu)
        props.UpdateProperty("material", "coulomb_friction", fr)
        sg.AssignRole(plant.get_source_id(), g, props, RoleAssign.kReplace)
    damp = tr.get("object_damping")
    if damp is not None and plant.GetBodyByName("object", obj).is_floating_base_body():
        dsys = builder.AddSystem(_ObjectDamping(plant, plant.GetBodyByName("object", obj), *damp))
        builder.Connect(plant.get_state_output_port(), dsys.get_input_port(0))
        builder.Connect(dsys.get_output_port(0), plant.get_applied_spatial_force_input_port())
    diagram = builder.Build()
    sim = Simulator(diagram)
    ctx = sim.get_mutable_context()
    pctx = plant.GetMyMutableContextFromRoot(ctx)
    body = plant.GetBodyByName("object", obj)
    M0 = body.default_spatial_inertia()
    m_true = M0.get_mass() * tr.get("obj_mass_scale", 1.0)
    G = M0.CalcRotationalInertia().CopyToFullMatrix3() / M0.get_mass() * tr.get("inertia_scale", 1.0)
    body.SetSpatialInertiaInBodyFrame(pctx, SpatialInertia(m_true, np.zeros(3), UnitInertia(
        G[0, 0], G[1, 1], G[2, 2])))
    S = dict(plant=plant, sg=sg, diagram=diagram, sim=sim, ctx=ctx, pctx=pctx, hand=hand, obj=obj, s_insp=P.s,
             x_to_q=scene.x_to_q(plant, hand, obj), kp=kp, kd=kd, pd=use_pd, tr=tr,
             v_hand=np.array([plant.GetJointByName(j, hand).velocity_start() for j in scene.HAND_JOINTS]),
             tips=[plant.GetFrameByName(n, hand) for n in scene.TIP_FRAMES],
             effort=np.array([plant.get_joint_actuator(a).effort_limit()
                              for a in plant.GetJointActuatorIndices(hand)]))
    S["scratch"] = plant.CreateDefaultContext()
    return S


def get_x(S):
    return S["plant"].GetPositions(S["pctx"])[S["x_to_q"]]


def set_x(S, x):
    q = S["plant"].GetPositions(S["pctx"])
    q[S["x_to_q"]] = x
    S["plant"].SetPositions(S["pctx"], q)
    S["plant"].SetVelocities(S["pctx"], np.zeros(S["plant"].num_velocities()))


def contacts(S, cfg, x):
    """Measured (tactile) contact data per finger: force on the object F (nf, 3),
    torque about the object's vertical axis, and per contact the slip speed."""
    plant = S["plant"]
    res = plant.get_contact_results_output_port().Eval(S["pctx"])
    nf = len(scene.FINGERS)
    F, tau, slip = np.zeros((nf, 3)), np.zeros(nf), []
    c0 = scene.object_center(cfg, x)
    for i in range(res.num_point_pair_contacts()):
        info = res.point_pair_contact_info(i)
        a, b = (plant.get_body(info.bodyA_index()).name(), plant.get_body(info.bodyB_index()).name())
        if "object" not in (a, b):
            continue
        f_obj = info.contact_force() if b == "object" else -info.contact_force()
        j = scene.LINK_INFO.get(a if b == "object" else b, (None,))[0]
        if j is None:
            continue
        F[j] += f_obj
        r = info.contact_point() - c0
        tau[j] += r[0] * f_obj[1] - r[1] * f_obj[0]
        slip.append(info.slip_speed())
    return F, tau, np.array(slip)


def tip_geometry(S, cfg, x):
    """Per finger: contact point on the tip sphere facing the object (world),
    its signed distance (nominal geometry), the normal n (object -> tip) and the
    3 x n_r translational Jacobian of that point."""
    plant, ctx = S["plant"], S["pctx"]
    r_tip = cfg["hand_spheres"]["tip"][0][-1]
    sphere = not (scene.is_rod(cfg) or scene.is_valve(cfg))
    if sphere:
        c0, r = scene.object_center(cfg, x), cfg["obj_radius"]
    else:  # any other shape: closest object point from Drake's query (as qsim), nominal geometry
        phis, pts = scene.tip_contacts(S["s_insp"], cfg, x)
    out = []
    for f, frame in enumerate(S["tips"]):
        centre, _ = scene.sphere_position(f, cfg["hand_spheres"]["tip"][0])
        p_W = plant.CalcPointsPositions(ctx, frame, centre, plant.world_frame()).ravel()
        if sphere:
            d = p_W - c0
            n = d / np.linalg.norm(d)
            phi = np.linalg.norm(d) - r - r_tip
        else:
            d = p_W - pts[f]
            phi = phis[f]
            # object -> tip; flip when the sphere centre is inside the object (phi < -r_tip)
            n = d / max(np.linalg.norm(d), 1e-9) * (1.0 if phi > -r_tip else -1.0)
        p_c = p_W - r_tip * n
        X_WB = plant.CalcRelativeTransform(ctx, plant.world_frame(), frame)
        J = plant.CalcJacobianTranslationalVelocity(ctx, JacobianWrtVariable.kV, frame,
                                                    X_WB.inverse() @ p_c, plant.world_frame(),
                                                    plant.world_frame())[:, S["v_hand"]]
        out.append(dict(p=p_c, phi=phi, n=n, J=J, frame=frame,
                        p_B=X_WB.inverse() @ p_c))
    return out


def gravity_comp(S):
    return -S["plant"].CalcGravityGeneralizedForces(S["pctx"])[S["v_hand"]]


# ------------------------------ low-level controllers ------------------------
def _contact_lq(S, cfg, geo, xi, xi_d, F_meas, xi_ref, F_ref, u_ref):
    """Eqs. (6), (15)-(18): one LQ solve over cc_horizon steps (batch least
    squares, exact discretization of the linear model (17), K_o omitted)."""
    tr, nr, nf = S["tr"], scene.NU, len(scene.FINGERS)
    kp, kd = S["kp"], S["kd"]
    J = np.zeros((3 * nf, nr))
    Kc = np.zeros((3 * nf, 3 * nf))
    for f, g in enumerate(geo):
        J[3 * f:3 * f + 3] = g["J"]
        k_n = tr["contact_stiffness"] / (1 + np.exp(g["phi"] / tr["cc_soft"]))  # d f / d phi
        Kc[3 * f:3 * f + 3, 3 * f:3 * f + 3] = k_n * (tr["cc_alpha"] * np.eye(3) + (1 - tr["cc_alpha"])
                                                       * np.outer(g["n"], g["n"]))
    M = Kc @ J                                                    # stacking of K_c J
    Sf = np.linalg.solve(np.eye(3 * nf) + M @ J.T / kp, M)        # Eq. (15), K_o terms omitted
    n = 2 * nr + 3 * nf
    A = np.zeros((n, n))
    A[:nr, :nr], A[:nr, nr:2 * nr], A[:nr, 2 * nr:] = -kp / kd * np.eye(nr), kp / kd * np.eye(nr), -J.T / kd
    B = np.vstack([np.eye(nr), np.eye(nr), Sf])                   # Eq. (17)
    E = expm(np.block([[A, B], [np.zeros((nr, n + nr))]]) * tr["ctrl_dt"])
    Ad, Bd = E[:n, :n], E[:n, n:]
    H = tr["cc_horizon"]
    x0 = np.r_[xi, xi_d, F_meas.ravel()]
    # x_i = Phi_i x0 + sum_j Gam_ij u_j; cost sum_i |C x_i - y_i|_W + |u_i - u_ref|_R
    C = np.zeros((nr + 3 * nf, n))
    C[:nr, :nr], C[nr:, 2 * nr:] = np.eye(nr), np.eye(3 * nf)
    w = np.r_[np.full(nr, np.sqrt(tr["cc_w_q"])), np.full(3 * nf, np.sqrt(tr["cc_w_f"]))]
    rows, rhs = [], []
    Phi, Gam = np.eye(n), np.zeros((n, H * nr))
    for i in range(H):
        Gam = Ad @ Gam
        Gam[:, i * nr:(i + 1) * nr] += Bd
        Phi = Ad @ Phi
        y = np.r_[xi_ref[min(i + 1, len(xi_ref) - 1)], F_ref.ravel()]
        rows.append(w[:, None] * (C @ Gam))
        rhs.append(w * (y - C @ Phi @ x0))
    R = np.sqrt(tr["cc_w_u"]) * np.eye(H * nr)
    rows.append(R)
    rhs.append(R @ np.tile(u_ref, H))
    U = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0]
    return U[:nr]


def _osc(S, cfg, geo, xi, v, xi_ref, v_ref, F_ref):
    """Operational-space control of each fingertip contact point (4 joints, 3-D
    task, 1-D null space): tau = J^T [Lambda (Kx e + Dx e_dot) + F_ff] + N^T tau_0."""
    plant, tr = S["plant"], S["tr"]
    Mfull = plant.CalcMassMatrix(S["pctx"])
    Mh = Mfull[np.ix_(S["v_hand"], S["v_hand"])]
    sc = S["scratch"]
    q_ref = plant.GetPositions(S["pctx"]).copy()
    q_ref[S["x_to_q"][:scene.NU]] = xi_ref
    plant.SetPositions(sc, q_ref)
    w = tr["osc_omega"]
    tau = np.zeros(scene.NU)
    for f, g in enumerate(geo):
        idx = slice(4 * f, 4 * f + 4)
        J, Mi = g["J"][:, idx], Mh[idx, idx]
        Minv = np.linalg.inv(Mi)
        Lam = np.linalg.inv(J @ Minv @ J.T + 1e-9 * np.eye(3))
        x_d = plant.CalcPointsPositions(sc, g["frame"], g["p_B"], plant.world_frame()).ravel()
        e, e_dot = x_d - g["p"], J @ (v_ref[idx] - v[idx])
        f_task = Lam @ (w * w * e + 2 * w * e_dot) + F_ref[f]
        Jbar = Minv @ J.T @ Lam
        Nt = np.eye(4) - J.T @ Jbar.T
        tau0 = tr["osc_k_null"] * (xi_ref[idx] - xi[idx]) - 2 * np.sqrt(
            tr["osc_k_null"] * tr["armature"]) * v[idx]
        tau[idx] = J.T @ f_task + Nt @ tau0
    return tau


def _plan_point(X_ref, s, nu):
    """Hand joints of the piecewise-linear plan X_ref at s MPC steps after X_ref[0]."""
    seg = min(int(np.floor(s)), len(X_ref) - 2)
    frac = min(s - seg, 1.0)
    return X_ref[seg, :nu] + frac * (X_ref[seg + 1, :nu] - X_ref[seg, :nu])


# ------------------------------ closed loop ----------------------------------
def run(P, controller="contact", steps=None, true=None, replan=True, plan=None, noise=None,
        delay=0.0, disturbance=None, seed=0, q_r_ref=None, fine=False, U0=None, solver=None,
        stop=None, v0_object=None):
    """Execute CI-MPC in the physics plant.

    replan=True: closed-loop MPC (solve at every h from the measured state).
    replan=False: open loop, track `plan` = dict(X, F) (states and per-finger
    planned forces per planner step) without replanning.
    noise = (sigma_hand [rad], sigma_object [rad or m]) added to the planner's
    state; delay [s]: the planner sees the state of `delay` seconds ago;
    disturbance = (t_start, t_end, torque [N m]) on the object hinge.
    fine=True also logs the applied joint torque at the plant rate (fine_t, fine_tau);
    the physics is unchanged (inputs are held over each controller period).
    U0: initial control guess for the first solve (default zeros).
    solver(P, x, U_init, cost, max_iter) -> (X, U, info): replaces box DDP (as lab.closed_loop).
    stop(t, x) -> True ends the run after the current MPC step (e.g. once the object is lost).
    v0_object: initial spatial velocity of a free object [w_x, w_y, w_z (rad/s), v_x, v_y, v_z (m/s)]
    in the world frame (default: at rest; the planner never sees velocities)."""
    cfg = P.cfg
    S = build(P, {**(true or {}), "pd": controller != "osc"})  # osc: explicit torques only
    plant, tr = S["plant"], S["tr"]
    h, nu, nf = cfg["h"], scene.NU, len(scene.FINGERS)
    steps = steps or cfg["mpc_steps"]
    n_sub = int(round(h / tr["ctrl_dt"]))
    n_dt = int(round(tr["ctrl_dt"] / tr["dt"]))
    rng = np.random.default_rng(seed)
    set_x(S, P.x0)
    if v0_object is not None:  # free body only: set after set_x (which zeroes all velocities)
        plant.SetFreeBodySpatialVelocity(S["pctx"], plant.GetBodyByName("object", S["obj"]),
                                         SpatialVelocity(np.asarray(v0_object[:3], float),
                                                         np.asarray(v0_object[3:], float)))
    q_r_ref = P.x0[:nu] if q_r_ref is None else q_r_ref
    U = np.zeros((cfg["N"], nu)) if U0 is None else np.array(U0, float)
    xi_d = P.x0[:nu].copy()
    solve = solver or (lambda P_, x_, U_, cost_, it: mpc.mpc_solve(P_.m, x_, U_, cost_, P_.cfg, P_.q_lim, it))
    hist = []          # (t, x) for the observation delay
    fine_t, fine_tau = [], []
    net_port = plant.get_net_actuation_output_port()
    L = {k: [] for k in ["t", "x", "xi_d", "F", "tau_obj", "phi", "slip", "qdot", "tau_cmd", "tau_ff"]}
    M = {k: [] for k in ["x", "x_obs", "X_pred", "F_plan", "tau_plan", "phi_plan", "time", "iters",
                         "fail"]}
    act_port = plant.get_actuation_input_port()
    des_port = plant.get_desired_state_input_port(S["hand"]) if S["pd"] else None
    gen_port = plant.get_applied_generalized_force_input_port()
    obj_v = None
    if plant.HasJointNamed(scene.OBJECT_JOINT, S["obj"]):
        obj_v = plant.GetJointByName(scene.OBJECT_JOINT, S["obj"]).velocity_start()
    t = 0.0
    for k in range(steps):
        x = get_x(S)
        hist.append((t, x.copy()))
        x_obs = x.copy()
        if delay > 0:
            x_obs = next(xx for tt, xx in reversed(hist) if tt <= t - delay + 1e-9) \
                if hist[0][0] <= t - delay + 1e-9 else hist[0][1].copy()
        if noise is not None:
            x_obs[:nu] += rng.normal(0, noise[0], nu)
            x_obs[nu:] += rng.normal(0, noise[1], len(x_obs) - nu)
        if replan:
            cost = lab.make_cost(cfg, P.x0, k, q_r_ref)
            try:
                X, U, info = solve(P, x_obs, U, cost,
                                   cfg["max_iter_first"] if k == 0 else cfg["max_iter_mpc"])
                # planned contact forces Lambda*: contacts of the planned first step
                _, cl = ccp.step(P.m, X[0], U[0], contacts=True)
                phi_p, F_p, tau_p = lab.finger_contacts(cfg, X[0], cl)
                info["fail"] = 0
            except RuntimeError:
                # The CQDC solver cannot start from the measured state (typically a
                # penetration deeper than its barrier allows): keep executing the
                # previous plan, shifted by one step.
                if k == 0:
                    raise
                X = np.vstack([X[1:], X[-1:]])
                info = dict(time=np.nan, iters=0, fail=1)
            X_ref = X
            U = mpc.shift(U)
        else:
            X_ref = plan["X"][k:k + (3 if tr["cc_preview"] else 2)]
            F_p = plan["F"][k]
            phi_p, tau_p, info = np.full(nf, np.nan), np.zeros(nf), dict(time=0.0, iters=0, fail=0)
            X = X_ref
        for key, val in (("x", x), ("x_obs", x_obs), ("X_pred", X if replan else np.full(
                (cfg["N"] + 1, len(x)), np.nan)), ("F_plan", F_p), ("tau_plan", tau_p),
                         ("phi_plan", phi_p), ("time", info["time"]), ("iters", info["iters"]),
                         ("fail", info["fail"])):
            M[key].append(val)
        v_plan = (X_ref[1, :nu] - X_ref[0, :nu]) / h
        if k == 0:
            xi_d = X_ref[0, :nu].copy()
        for j in range(n_sub):
            s = (j + 1) / n_sub
            xi_ref_now = X_ref[0, :nu] + s * (X_ref[1, :nu] - X_ref[0, :nu])
            xn = get_x(S)
            xi = xn[:nu]
            v = plant.GetVelocities(S["pctx"])[S["v_hand"]]
            F_meas, tau_obj, slip = contacts(S, cfg, xn)
            geo = tip_geometry(S, cfg, xn)
            tau_ff = sum(g["J"].T @ F_p[f] for f, g in enumerate(geo))
            gc = gravity_comp(S)
            if controller == "pd":
                xd, vd, ff = xi_ref_now, v_plan, gc
            elif controller == "ff_torque":
                xd, vd, ff = xi_ref_now, v_plan, gc + tau_ff
            elif controller == "ff_pos":
                xd, vd, ff = xi_ref_now + tau_ff / S["kp"], v_plan, gc
            elif controller == "contact":
                if tr["cc_preview"]:  # follow the plan into the next step(s)
                    refs = [_plan_point(X_ref, (j + 1 + i) / n_sub, nu) for i in range(tr["cc_horizon"])]
                else:                 # held at the end of the current step (paper setting here)
                    refs = [X_ref[0, :nu] + min((j + 1 + i) / n_sub, 1.0) * (X_ref[1, :nu] - X_ref[0, :nu])
                            for i in range(tr["cc_horizon"])]
                u_ll = _contact_lq(S, cfg, geo, xi, xi_d, F_meas, refs, F_p, v_plan)
                xi_d = xi_d + u_ll * tr["ctrl_dt"]
                xd, vd, ff = xi_d, u_ll, gc + tau_ff
            gen = np.zeros(plant.num_velocities())
            if disturbance is not None and obj_v is not None and disturbance[0] <= t < disturbance[1]:
                gen[obj_v] = disturbance[2]
            gen_port.FixValue(S["pctx"], gen)
            if controller != "osc":  # implicit joint PD (Eq. 19) inside the plant
                xd = np.clip(xd, *P.q_lim)
                des_port.FixValue(S["pctx"], np.r_[xd, vd])
                act_port.FixValue(S["pctx"], np.clip(ff, -S["effort"], S["effort"]))
                if fine:
                    for i in range(n_dt):
                        S["sim"].AdvanceTo(t + (i + 1) * tr["dt"])
                        fine_t.append(t + (i + 1) * tr["dt"])
                        fine_tau.append(net_port.Eval(S["pctx"]).copy())
                else:
                    S["sim"].AdvanceTo(t + tr["ctrl_dt"])
            else:  # explicit operational-space torques at the plant rate
                for i in range(n_dt):
                    xo = get_x(S)
                    vo = plant.GetVelocities(S["pctx"])[S["v_hand"]]
                    xr = X_ref[0, :nu] + min((j + (i + 1) / n_dt) / n_sub, 1.0) * (
                        X_ref[1, :nu] - X_ref[0, :nu])
                    ff = gravity_comp(S) + _osc(S, cfg, tip_geometry(S, cfg, xo), xo[:nu], vo, xr,
                                                v_plan, F_p)
                    act_port.FixValue(S["pctx"], np.clip(ff, -S["effort"], S["effort"]))
                    S["sim"].AdvanceTo(t + (i + 1) * tr["dt"])
                    if fine:
                        fine_t.append(t + (i + 1) * tr["dt"])
                        fine_tau.append(net_port.Eval(S["pctx"]).copy())
                xd = xi_ref_now
            t += tr["ctrl_dt"]
            xa = get_x(S)
            hist.append((t, xa.copy()))  # 100 Hz history, so delays resolve to ctrl_dt, not h
            ff = plant.get_net_actuation_output_port().Eval(S["pctx"]).copy()  # applied torque (actuator = HAND_JOINTS order)
            for key, val in (("t", t), ("x", xa), ("xi_d", xd),
                             ("F", F_meas), ("tau_obj", tau_obj), ("phi", [g["phi"] for g in geo]),
                             ("slip", slip.mean() if len(slip) else np.nan),
                             ("qdot", np.abs(v).mean()), ("tau_cmd", ff), ("tau_ff", tau_ff)):
                L[key].append(val)
        if stop is not None and stop(t, get_x(S)):
            steps = k + 1
            break
    M["x"].append(get_x(S))
    out = {f"ll_{k}": np.array(v) for k, v in L.items()}
    out.update({k: np.array(v) for k, v in M.items()})
    if fine:
        out["fine_t"], out["fine_tau"] = np.array(fine_t), np.array(fine_tau)
    out["t"] = h * np.arange(steps + 1)
    out["yaw"] = lab.yaw(cfg, out["x"])
    out["yaw_ref"] = lab.yaw_ref(cfg, P.x0, out["t"])
    return out


def metrics(cfg, out):
    """Table I metrics + tracking: average slippage (mean slip speed of
    penetrating contacts [m/s]), rotation speed, joint speed, final error."""
    th, t = out["yaw"], out["t"]
    return dict(rotation_deg=float(np.degrees(th[-1] - th[0])),
                rot_speed=float((th[-1] - th[0]) / t[-1]),
                slip_mm_s=1e3 * float(np.nanmean(out["ll_slip"])) if np.isfinite(out["ll_slip"]).any()
                else np.nan,
                joint_speed=float(np.mean(out["ll_qdot"])),
                final_err_deg=float(np.degrees(th[-1] - out["yaw_ref"][-1])),
                ratio=float((th[-1] - th[0]) / (out["yaw_ref"][-1] - out["yaw_ref"][0])),
                max_tau=float(np.abs(out["ll_tau_cmd"]).max()),
                plan_fail=int(np.sum(out["fail"])),
                contact_frac=float((np.linalg.norm(out["ll_F"], axis=2) > 0.05).mean()))
