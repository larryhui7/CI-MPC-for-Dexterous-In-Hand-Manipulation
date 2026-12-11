"""Second-order physics plant + low-level controllers (paper Sec. III-B, IV-B).

The planner (core/mpc.py on the smoothed quasi-dynamic CQDC model, core/ccp.py)
is unchanged. Here its plans are executed in a separate, physically different
simulator, as in the paper (Drake): a discrete MultibodyPlant with inertia,
gravity, compliant point contact (Hunt-Crossley) with Coulomb friction, a damped
object hinge, torque-limited joint actuators with reflected rotor inertia.
Deviation from the paper: point contact instead of hydroelastic contact.

Layout of this file
  build()                         the Drake plant (actuators, implicit joint PD gains, contact)
  contacts(), tip_geometry(),
  gravity_comp()                  measurements used by the controllers
  Low-level controllers           one function each (CONTROLLERS):
    ctrl_pd         pd         joint PD to the planned joints              ("Ours w/o ctrl")
    ctrl_ff_torque  ff_torque  pd + tau_ff = sum_f J_f^T F_plan_f          ("FF+torque", Kurtz et al.)
    ctrl_ff_pos     ff_pos     pd to q_plan + tau_ff / k_p                  ("FF+pos", Kim et al.)
    ctrl_contact    contact    compliance-based contact controller, Eqs. (6)-(19): LQ
                               tracking of planned joints and forces with measured
                               (tactile) contact forces
    ctrl_osc        osc        operational-space control of each fingertip contact point
                               with force feed-forward and null-space posture, explicit
                               torques at 1 kHz
  run()                           the closed loop, metrics()

Control loop (per MPC step of length h): read the state, solve CI-MPC (taking no
simulated time), then run the low-level controller at ctrl_dt (100 Hz, paper) on the
interpolated first plan step; the plant integrates at dt (1 kHz). pd, ff_torque,
ff_pos and contact output a joint target + feed-forward torque for Drake's implicit
PD on the actuators (Eq. 19; stable at 1 kHz for stiff gains): the PD itself lives in
the plant (build: PdControllerGains). osc applies explicit torques and has no actuator PD.
"""
import numpy as np
from scipy.linalg import expm
from pydrake.all import (
    AbstractValue, AddMultibodyPlant, CoulombFriction,
    DiagramBuilder, ExternallyAppliedSpatialForce,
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


# =============================================================================
# Plant
# =============================================================================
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
    # Joint PD (Eq. 19) used by pd, ff_torque, ff_pos and contact: Drake's implicit PD on
    # each actuator, tau = kp (q_d - q) + kd (v_d - v) + u_ff, with (q_d, v_d) and u_ff set
    # every controller tick in run(). kp: the planner's joint stiffness Kp (x kp_scale);
    # kd: critical damping with the rotor inertia. osc (pd=False): no PD, explicit torques.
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


# =============================================================================
# Low-level controllers
# =============================================================================

class PlanRef:
    """The plan at controller tick j of n_sub inside one MPC step."""

    def __init__(self, X, F, j, n_sub, h):
        nu = scene.NU
        self.X, self.F, self.j, self.n_sub = X, F, j, n_sub
        self.v = (X[1, :nu] - X[0, :nu]) / h
        self.q = X[0, :nu] + (j + 1) / n_sub * (X[1, :nu] - X[0, :nu])


class Measurement:
    """What the low-level controller measures at a tick (state, tactile forces, kinematics)."""

    def __init__(self, S, cfg, F_plan):
        x = get_x(S)
        self.q = x[:scene.NU]
        self.v = S["plant"].GetVelocities(S["pctx"])[S["v_hand"]]
        self.F, self.tau_obj, self.slip = contacts(S, cfg, x)
        self.geo = tip_geometry(S, cfg, x)
        self.tau_ff = sum(g["J"].T @ F_plan[f] for f, g in enumerate(self.geo))  # planned force as torque
        self.gc = gravity_comp(S)


# pd, ff_torque, ff_pos return (q_d, v_d, u_ff); Drake's PD then applies tau = kp (q_d - q) + kd (v_d - v) + u_ff.

def ctrl_pd(S, cfg, ref, meas, state):
    # target = planned joints and velocity; u_ff = gravity comp only, so the PD spring alone sets the grip
    return ref.q, ref.v, meas.gc


def ctrl_ff_torque(S, cfg, ref, meas, state):
    # torques add up: PD + gravity comp + the planned contact force as joint torque (tau_ff = sum J^T F_plan)
    return ref.q, ref.v, meas.gc + meas.tau_ff


def ctrl_ff_pos(S, cfg, ref, meas, state):
    # same force via the spring: dividing by kp turns tau_ff into an angle offset, kp (q_ref + tau_ff/kp - q)
    # = kp (q_ref - q) + tau_ff; differs from ff_torque only because q_d is clipped to the joint limits in run()
    # and Drake treats the spring implicitly (u_ff is held constant over the 1 ms step)
    return ref.q + meas.tau_ff / S["kp"], ref.v, meas.gc


def ctrl_contact(S, cfg, ref, meas, state):
    """contact (paper Eqs. 6-19): LQ tracking of the planned joints and planned contact
    forces using the measured (tactile) forces. One LQ solve over cc_horizon ticks
    (batch least squares, exact discretization of the linear model (17), K_o omitted),
    state [xi, xi_d, F], input u = d xi_d / dt. The first u is integrated into the PD
    target xi_d (state["xi_d"], kept across MPC steps); returns (xi_d, u, gc + tau_ff)."""
    tr, nr, nf = S["tr"], scene.NU, len(scene.FINGERS)
    kp, kd = S["kp"], S["kd"]
    X, j, n_sub = ref.X, ref.j, ref.n_sub
    geo, xi, xi_d, F_meas, F_ref, u_ref = meas.geo, meas.q, state["xi_d"], meas.F, ref.F, ref.v
    
    # ---- joint references over the LQ horizon -----------------------------------
    xi_ref = []
    for i in range(tr["cc_horizon"]):
        s = (j + 1 + i) / n_sub  # MPC steps after X[0]
        if tr["cc_preview"]:  # follow the piecewise-linear plan into the next step(s)
            seg = min(int(np.floor(s)), len(X) - 2)
            frac = min(s - seg, 1.0)
            xi_ref.append(X[seg, :nr] + frac * (X[seg + 1, :nr] - X[seg, :nr]))
        else:                 # held at the end of the current step (paper setting here)
            xi_ref.append(X[0, :nr] + min(s, 1.0) * (X[1, :nr] - X[0, :nr]))
    
    # ---- linear model of joints + PD target + contact forces, Eqs. (6), (15)-(17) ----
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

    # ---- LQ over the horizon as one least-squares problem, Eq. (18) ----------------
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
    u = U[:nr]  # first input of the horizon

    # ---- integrate into the PD target ------------------------------------------------
    state["xi_d"] = state["xi_d"] + u * tr["ctrl_dt"]
    return state["xi_d"], u, meas.gc + meas.tau_ff


def ctrl_osc(S, cfg, ref, i, n_dt):
    """osc: explicit torques every 1 ms plant step (no actuator PD), each fingertip contact point driven
    to the plan: tau = gc + J^T [Lambda (Kx e + Dx e_dot) + F_plan] + N^T tau_0."""
    plant, tr, nu, X = S["plant"], S["tr"], scene.NU, ref.X
    gc = gravity_comp(S)  # torque that holds the hand up against gravity
    x = get_x(S)  # measured state [hand joints, obj]
    xi, v = x[:nu], plant.GetVelocities(S["pctx"])[S["v_hand"]]  # measured hand joint angles and velocities

    # planned joints at this plant step: linear between X[0] and X[1] (osc runs every 1 ms, not every 10 ms)
    xi_ref = X[0, :nu] + min((ref.j + (i + 1) / n_dt) / ref.n_sub, 1.0) * (X[1, :nu] - X[0, :nu])
    v_ref, F_ref = ref.v, ref.F  # planned joint velocity and planned contact force per finger
    geo = tip_geometry(S, cfg, x)  # per finger: contact point p, its Jacobian J (3 x NU), phi, normal
    Mh = plant.CalcMassMatrix(S["pctx"])[np.ix_(S["v_hand"], S["v_hand"])]  # hand joint-space mass matrix

    # desired contact-point positions: put the hand at the planned joints in a scratch context
    sc = S["scratch"]
    q_full = plant.GetPositions(S["pctx"]).copy()  # full plant q (hand + obj), obj stays as measured
    q_full[S["x_to_q"][:nu]] = xi_ref  # replace the hand joints with the plan
    plant.SetPositions(sc, q_full)
    w = tr["osc_omega"]  # task-space bandwidth [rad/s]: stiffness w^2, damping 2w (critically damped)
    tau = np.zeros(nu)

    for f, g in enumerate(geo):  # each finger on its own: 4 joints, 3-D task (its contact point)
        idx = slice(4 * f, 4 * f + 4)  # this finger's joints
        J, Mi = g["J"][:, idx], Mh[idx, idx]  # 3x4 contact-point Jacobian, 4x4 finger mass matrix
        Minv = np.linalg.inv(Mi)
        Lam = np.linalg.inv(J @ Minv @ J.T + 1e-9 * np.eye(3))  # task-space inertia (how heavy the tip feels)
        x_d = plant.CalcPointsPositions(sc, g["frame"], g["p_B"], plant.world_frame()).ravel()  # planned point
        e, e_dot = x_d - g["p"], J @ (v_ref[idx] - v[idx])  # position and velocity error of the contact point
        f_task = Lam @ (w * w * e + 2 * w * e_dot) + F_ref[f]  # task-space PD (scaled by Lam) + planned force
        Jbar = Minv @ J.T @ Lam  # dynamically consistent pseudo-inverse of J
        Nt = np.eye(4) - J.T @ Jbar.T  # null-space projector: torques that don't move the contact point
        tau0 = tr["osc_k_null"] * (xi_ref[idx] - xi[idx]) - 2 * np.sqrt(
            tr["osc_k_null"] * tr["armature"]) * v[idx]  # null-space posture PD toward the planned joints
        tau[idx] = J.T @ f_task + Nt @ tau0  # task force as joint torques + posture in the leftover 1 DOF
    return gc + tau  # run() clips to the effort limits and applies it for this 1 ms plant step


# =============================================================================
# Closed loop: CI-MPC every h, low-level controller every ctrl_dt, plant every dt
# =============================================================================
def _observe(S, t, hist, delay, noise, rng):
    """The state the planner is given: measured positions, optionally delayed / noisy."""
    nu = scene.NU
    x_obs = get_x(S).copy()
    if delay > 0:
        x_obs = next(xx for tt, xx in reversed(hist) if tt <= t - delay + 1e-9) \
            if hist[0][0] <= t - delay + 1e-9 else hist[0][1].copy()
    if noise is not None:
        x_obs[:nu] += rng.normal(0, noise[0], nu)
        x_obs[nu:] += rng.normal(0, noise[1], len(x_obs) - nu)
    return x_obs


def run(P, controller="contact", steps=None, true=None, replan=True, plan=None, noise=None,
        delay=0.0, disturbance=None, seed=0, q_r_ref=None, fine=False, U0=None, solver=None,
        stop=None, v0_object=None):
    """Execute CI-MPC in the physics plant with low-level controller `controller`
    (CONTROLLERS). Per MPC step k (length h): observe the state, solve CI-MPC (or read
    the open-loop plan), then run n_sub = h / ctrl_dt controller ticks on the plan's
    first step X[0] -> X[1], each advancing the plant by ctrl_dt. The solve takes no
    simulated time."""
    assert controller in CONTROLLERS, controller
    # looked up at call time, so a wrapped ctrl_* (e.g. exp 09 profiling) is the one used
    ctrl = {"pd": ctrl_pd, "ff_torque": ctrl_ff_torque, "ff_pos": ctrl_ff_pos,
            "contact": ctrl_contact, "osc": ctrl_osc}[controller]
    cfg = P.cfg
    S = build(P, {**(true or {}), "pd": controller != "osc"})  # osc: explicit torques only
    plant, tr = S["plant"], S["tr"]
    h, nu, nf = cfg["h"], scene.NU, len(scene.FINGERS)
    steps = steps or cfg["mpc_steps"]
    n_sub = int(round(h / tr["ctrl_dt"]))   # controller ticks per MPC step
    n_dt = int(round(tr["ctrl_dt"] / tr["dt"]))  # plant steps per controller tick
    rng = np.random.default_rng(seed)
    set_x(S, P.x0)
    if v0_object is not None:  # free body only: set after set_x (which zeroes all velocities)
        plant.SetFreeBodySpatialVelocity(S["pctx"], plant.GetBodyByName("object", S["obj"]),
                                         SpatialVelocity(np.asarray(v0_object[:3], float),
                                                         np.asarray(v0_object[3:], float)))
    q_r_ref = P.x0[:nu] if q_r_ref is None else q_r_ref
    U = np.zeros((cfg["N"], nu)) if U0 is None else np.array(U0, float)
    state = dict(xi_d=P.x0[:nu].copy())  # controller memory (contact: its PD target xi_d)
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

    def advance(t_end, t0):
        """Advance the plant to t_end (plant steps of dt from t0 when logging fine torques)."""
        if fine:
            for i in range(n_dt):
                S["sim"].AdvanceTo(t0 + (i + 1) * tr["dt"])
                fine_t.append(t0 + (i + 1) * tr["dt"])
                fine_tau.append(net_port.Eval(S["pctx"]).copy())
        else:
            S["sim"].AdvanceTo(t_end)

    t = 0.0
    for k in range(steps):
        # ---- 1. observe -----------------------------------------------------
        x = get_x(S)
        hist.append((t, x.copy()))
        x_obs = _observe(S, t, hist, delay, noise, rng)
        # ---- 2. plan: CI-MPC from the observed state (or the given open-loop plan)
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
                # previous plan (and its planned forces), shifted by one step.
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
        if k == 0:
            state["xi_d"] = X_ref[0, :nu].copy()
        # ---- 3. execute the first plan step with the low-level controller ----
        for j in range(n_sub):
            ref = PlanRef(X_ref, F_p, j, n_sub, h)
            meas = Measurement(S, cfg, F_p)
            gen = np.zeros(plant.num_velocities())
            if disturbance is not None and obj_v is not None and disturbance[0] <= t < disturbance[1]:
                gen[obj_v] = disturbance[2]
            gen_port.FixValue(S["pctx"], gen)
            if controller == "osc":  # explicit torques, recomputed at every plant step
                for i in range(n_dt):
                    tau = ctrl(S, cfg, ref, i, n_dt)
                    act_port.FixValue(S["pctx"], np.clip(tau, -S["effort"], S["effort"]))
                    S["sim"].AdvanceTo(t + (i + 1) * tr["dt"])
                    if fine:
                        fine_t.append(t + (i + 1) * tr["dt"])
                        fine_tau.append(net_port.Eval(S["pctx"]).copy())
                xd = ref.q
            else:  # target + feed-forward for the implicit joint PD (Eq. 19) inside the plant
                xd, vd, tau = ctrl(S, cfg, ref, meas, state)
                xd = np.clip(xd, *P.q_lim)
                des_port.FixValue(S["pctx"], np.r_[xd, vd])
                act_port.FixValue(S["pctx"], np.clip(tau, -S["effort"], S["effort"]))
                advance(t + tr["ctrl_dt"], t)
            t += tr["ctrl_dt"]
            xa = get_x(S)
            hist.append((t, xa.copy()))  # 100 Hz history, so delays resolve to ctrl_dt, not h
            tau_applied = net_port.Eval(S["pctx"]).copy()  # applied torque (actuator = HAND_JOINTS order)
            for key, val in (("t", t), ("x", xa), ("xi_d", xd),
                             ("F", meas.F), ("tau_obj", meas.tau_obj), ("phi", [g["phi"] for g in meas.geo]),
                             ("slip", meas.slip.mean() if len(meas.slip) else np.nan),
                             ("qdot", np.abs(meas.v).mean()), ("tau_cmd", tau_applied), ("tau_ff", meas.tau_ff)):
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
