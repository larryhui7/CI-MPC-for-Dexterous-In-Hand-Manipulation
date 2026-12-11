import copy
from types import SimpleNamespace
import numpy as np
import qsim_cpp
import scene


def make_model(cfg, files):
    """Build qsim's quasi-dynamic simulator for the hand + object scene, for
    dynamics constraint in CI-MPC which is the CQDC"""
    p = qsim_cpp.QuasistaticSimParameters()
    p.h = cfg["h"]  # time step h of Eq. (2) (jiang uses 0.1s)
    p.gravity = np.array([0.0, 0.0, -9.81]) 
    p.contact_detection_tolerance = cfg["contact_detection_tolerance"]  # threshold which is 25mm but set in the run_rotz.py
    p.is_quasi_dynamic = True 
    p.unactuated_mass_scale = cfg["Kp"] * cfg["h"] / cfg["hinge_damping"]
    p.log_barrier_weight = cfg["kappa"]  # kappa (jiang uses 100; but smaller is smoother)
    p.forward_mode = qsim_cpp.ForwardDynamicsMode.kLogIcecream  # analytically smoothed Eq. (2): log barrier on the friction cones
    p.use_free_solvers = True  # SCS solver

    # Build qsim from urdf (hand = actuated body, obj = unactuated) 
    sim = qsim_cpp.QuasistaticSimulatorCpp.make_quasistatic_simulator(
        files["directives"],                     
        {"hand": cfg["Kp"] * np.ones(scene.NU)},  # joint stiffness Kp
        {"object": files["object"]},              
        p)
    # ia = where the hand (actuated) and iu = obj (unactuated) sit inside qsim's config vector q. 
    ia, iu = sim.get_q_a_indices_into_q(), sim.get_q_u_indices_into_q()
    n_v_o = scene.n_v_object(cfg)  # object dofs in terms of velo rotz=1, free v=6 (drake q has dof 7 quat + pos)
    assert (sim.num_actuated_dofs(), sim.num_unactuated_dofs()) == (scene.NU, n_v_o), \
        f"expected {scene.NU} actuated hand joints + {n_v_o} unactuated object dofs"
    x_to_q = np.concatenate([ia, iu])  # reorders qsim's q into our x = [hand joints, object]: x = q_qsim[x_to_q]
    return SimpleNamespace(sim=sim, params=p, x_to_q=x_to_q, h=cfg["h"])  # glorified dict for .notation

def to_qsim(m, x):
    """change x back to q before calling the sim"""
    q = np.empty_like(x)
    q[m.x_to_q] = x
    return q

def step(m, x, u, grad=False, contacts=False, kappa=None, exact=False):
    """1 CQDC step solved by qsim i.e. advance planning model by h=0.1s
    m         model handle from make_model
    x         state vector
    u         input vector (joint increments) applied over 1 step of h
    grad      also return the Jacobians f_x = dx+/dx and f_u = dx+/du (box-DDP backward pass)
    contacts  also return the hand-object contact list of this step (see `contact_list`)
    kappa     override the log-barrier weight for this call only (kappa sweeps)
    exact     use the unsmoothed SOCP (kSocpMp) instead, for comparison only

    Returns x+, or a tuple (x+, [f_x, f_u], [contacts]) with the requested extras."""
    p = copy.copy(m.params) # model params
    if kappa is not None:
        p.log_barrier_weight = kappa  # smoothing strength for this call only
    if exact:
        p.forward_mode = qsim_cpp.ForwardDynamicsMode.kSocpMp  # just to test no smoothing
    # tells qsim if should compute J_A= dq+/dq, J_B = dq+/dq_cmd. kAB only when DDP's backward pass asks (grad=True), else kNone to skip that cost.
    p.gradient_mode = qsim_cpp.GradientMode.kAB if grad else qsim_cpp.GradientMode.kNone
    p.calc_contact_forces = contacts  # get planned contact forces for ffpos,fftorque,osc,contact
    q = to_qsim(m, x)  # our state vector order -> qsim's order
    # u is a joint-angle increment; qsim wants the absolute joint target, so q_cmd = q_r + u.
    q_cmd = np.asarray(x[:scene.NU]) + np.asarray(u)
    # Solve Eq. (2) for the next configuration and convert it back to our x order.
    x_next = m.sim.calc_dynamics(q, q_cmd, p)[m.x_to_q]
    out = [x_next]  # return vals: next state first, if grad true append f_x, f_u, if contacts true appended
    if grad:
        # A: how next state moves when the current hand/object state is nudged
        A = m.sim.get_Dq_nextDq()[np.ix_(m.x_to_q, m.x_to_q)]  # dx+/dx with q_cmd held fixed
        # B: how next state moves when joint target is nudged; object rows = which fingers can drive the object.
        B = m.sim.get_Dq_nextDqa_cmd()[m.x_to_q, :]  # dx+/dq_cmd (columns already in hand-joint order)
        # Chain rule through q_cmd = q_r + u: f_x = A + B S_r (B added to the hand-joint columns), f_u = B.
        f_x = A.copy()
        f_x[:, :scene.NU] += B
        out += [f_x, B]
    if contacts:
        out.append(contact_list(m))  # read from the step just solved
    return out[0] if len(out) == 1 else tuple(out) # if we req. for more things, return tuple, o.w just the next state


def contact_list(m):
    """hand w obj contact pairs: list of dicts. w name of hand link, 
    signed distance phi [m] --> +ve =gap, force on the object f [N] 3x1
    and contact point p [m] 3x1 both w.r.t. world coords (0,0,0) where hand ism mounted"""
    # One entry per contact pair qsim kept in the last solve (within contact_detection_tolerance):
    # body names A and B, signed distance phi, force on body A (world frame) and contact point.
    # Forces are only filled in if that step ran with calc_contact_forces (step(..., contacts=True)).
    a, b, phi, f_A, p_WC = m.sim.get_contact_arrays()
    out = []
    for i in range(len(phi)):
        if "object" not in (a[i], b[i]):  # skip pairs that are finger finger contact
            continue
        # Drake's pair order is arbitrary, so flip the sign when needed to always get the force ON the object.
        f_obj = f_A[i] if a[i] == "object" else -f_A[i]
        hand_body = b[i] if a[i] == "object" else a[i]  # the other body: a hand link (or the pedestal in "supported")
        out.append(dict(body=hand_body, phi=phi[i], f=f_obj, p=p_WC[i]))
    return out


def per_body(contacts):
    """one entry per hand link instead of per collision sphere (a link can have several spheres, each its own pair).
    returns dict link name -> dict(phi = min over its spheres [m], f = sum of their forces on the obj [N] 3x1)"""
    out = {}
    for c in contacts:
        link = c["body"]
        if link not in out:  # first time we see this link: start with no contact, 0 force
            out[link] = dict(phi=np.inf, f=np.zeros(3))
        out[link]["phi"] = min(out[link]["phi"], c["phi"])  # keep the closest sphere's phi
        out[link]["f"] = out[link]["f"] + c["f"]  # add up the spheres' forces
    return out


def object_torque(c, center):
    """yaw torque (r x f)_z [N m] of contact c on the obj, + = with the rotation; logging only (exp 01, and 10)"""
    r = c["p"] - np.asarray(center)  # lever arm: obj center -> contact point (world coords)
    return r[0] * c["f"][1] - r[1] * c["f"][0]  # z part of r x f = r_x f_y - r_y f_x (only x, y of r and f matter)
