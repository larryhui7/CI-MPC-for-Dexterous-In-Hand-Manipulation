"""Shared setup for momentum_aware_cimpc: problems (RotZ sphere / rod, Free sphere / rod), physical parameters,
Drake matched-state rollouts (command replay with joint PD, gravity compensated, like the CR executor of
multifidelity_cimpc/execution.py), and small quaternion helpers.

Conventions (repository, checked in cqdc_audit.py):
  x_pos = [q_r (16 Allegro joints), q_o]       q_o = yaw (RotZ) or [quaternion wxyz, position] (Free)
  nu_o  = omega_z (RotZ) or [omega_W (world frame), v_W] (Free; Drake / qsim floating-body velocity order)
  augmented planning state x = [x_pos, nu_o]
Drake is the physical reference: 1 ms discrete MultibodyPlant, compliant point contact (3e4 N/m, Hunt-Crossley
5 s/m), joint PD kp = planner Kp = 100 with critical kd and rotor inertia 1e-3 (core/sim.py, unchanged).
"""
import functools
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(ROOT, "core"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import pydrake.all  # noqa: E402,F401  (registers Drake types before qsim_cpp)
from pydrake.all import SpatialVelocity  # noqa: E402

import lab  # noqa: E402
import scene  # noqa: E402
import sim  # noqa: E402

RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")
TRAJ = os.path.join(HERE, "trajectories")
for d in (RESULTS, FIGURES, TRAJ):
    os.makedirs(d, exist_ok=True)

scene.use_hand("allegro")
NU = scene.NU

# Non-spherical objects. The rod is a row of spheres in qsim (Drake has no AutoDiff sphere-cylinder distance);
# here the Drake plant uses the SAME row of spheres (rod_shape="spheres"), so collision geometry, mass and
# inertia match exactly between planner and physics.
ROD_ROTZ = dict(object="rod", rod_radius=0.02, obj_mass=0.1, rod_axis="y", rod_length=0.14,
                rod_grasp_s=[0.04, 0.0, -0.04, 0.0], finger_azimuth=np.radians([180.0, 180.0, 180.0, 0.0]))
ROD_FREE = dict(object="rod", rod_radius=0.02, obj_mass=0.2, rod_axis="y", rod_length=0.12,
                rod_grasp_s=[0.03, 0.0, -0.03, 0.0], finger_azimuth=np.radians([180.0, 180.0, 180.0, 0.0]))

SYSTEMS = ("rotz", "rotz_rod", "free", "free_rod", "supported")


def cfg_of(system, **over):
    if system == "rotz":
        return lab.make_cfg("rotz", "allegro", **over)
    if system == "rotz_rod":
        return lab.make_cfg("rotz", "allegro", **{**ROD_ROTZ, **over})
    if system == "free":
        return lab.make_cfg("free", "allegro", **over)
    if system == "supported":       # Jiang et al.'s "Free" system: sphere resting on a support (pedestal)
        # Allegro: the repo's 30 mm pedestal intersects link_5 (middle proximal) by 1.7 mm, so the support is a
        # static 20 x 20 x 10 mm pad under the ball (top touching the ball's bottom), in qsim and Drake alike.
        return lab.make_cfg("supported", "allegro", **{"support_half_width": 0.010, "support_bottom": 0.035, **over})
    if system == "free_rod":
        return lab.make_cfg("free", "allegro", **{**ROD_FREE, **over})
    raise ValueError(system)


@functools.lru_cache(maxsize=None)
def _problem(system, key):
    over = json.loads(key)
    return lab.setup(cfg_of(system, **over))


def problem(system, **over):
    """lab problem P (cfg, files, pydrake plant s, qsim CQDC model m, q_lim, x0 = touching grasp)."""
    return _problem(system, json.dumps(over, sort_keys=True, default=lambda a: np.asarray(a).tolist()))


def is_free(system):
    return system.startswith("free") or system == "supported"


def n_vo(system):
    return 6 if is_free(system) else 1


def object_inertia(P):
    """Physical object mass and body-frame rotational inertia (as written by scene._write_object_sdf)."""
    cfg = P.cfg
    m = cfg["obj_mass"]
    if scene.is_rod(cfg):
        rr, L = cfg["rod_radius"], cfg["rod_length"]
        I = np.full(3, m * (3 * rr * rr + L * L) / 12)
        I["xyz".index(cfg["rod_axis"])] = 0.5 * m * rr * rr
    else:
        I = np.full(3, 0.4 * m * cfg["obj_radius"] ** 2)
    return m, I


def grasp_state(P, gap):
    """Hand joints with every fingertip at signed gap `gap` [m] from the object surface (negative = commanded
    penetration = squeeze), object at its nominal pose (scene.initial_grasp IK)."""
    cfg = dict(P.cfg, grasp_gap=gap)
    return scene.initial_grasp(P.s, cfg)


def open_hand(x, fingers=(0, 1, 2, 3), amount=0.5):
    """Retract the listed fingers by `amount` rad on their squeeze joint (away from the object)."""
    x = np.array(x, float)
    for f in fingers:
        j = scene.joint_index(f, scene.HAND["squeeze"][f])
        x[j] -= amount
    return x


# ----------------------------------------------------------------------------- quaternions
def quat_rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_mul(a, b):
    w1, v1, w2, v2 = a[0], np.asarray(a[1:]), b[0], np.asarray(b[1:])
    return np.r_[w1 * w2 - v1 @ v2, w1 * v2 + w2 * v1 + np.cross(v1, v2)]


def quat_err(q_a, q_b):
    """World-frame rotation vector of q_a q_b^-1."""
    d = quat_mul(q_a, np.r_[q_b[0], -np.asarray(q_b[1:])])
    if d[0] < 0:
        d = -d
    s = np.linalg.norm(d[1:])
    return np.zeros(3) if s < 1e-12 else 2 * np.arctan2(s, d[0]) * d[1:] / s


def obj_disp(system, x_a, x_b):
    """Object configuration difference a - b: (rotation vector [rad] (3,) or yaw (1,), translation [m] (3,))."""
    if is_free(system):
        return quat_err(x_a[NU:NU + 4], x_b[NU:NU + 4]), np.asarray(x_a[NU + 4:NU + 7]) - x_b[NU + 4:NU + 7]
    return np.array([x_a[NU] - x_b[NU]]), np.zeros(3)


# ----------------------------------------------------------------------------- Drake rollouts
class DrakeRig:
    """A Drake plant of P's scene with true parameters `true` (sim.build keys: hinge_damping, object_damping,
    inertia_scale, obj_mass_scale, mu, contact_stiffness, kp_scale, ...), driven by joint PD to a commanded
    joint target (first-order hold) with gravity compensation, no force feed-forward."""

    def __init__(self, P, true=None):
        true = dict(true or {})
        if scene.is_rod(P.cfg):
            true.setdefault("rod_shape", "spheres")
        self.P, self.true = P, true
        self.S = sim.build(P, true)
        S = self.S
        self.plant, self.pctx = S["plant"], S["pctx"]
        self.body = self.plant.GetBodyByName("object", S["obj"])
        self.free = self.body.is_floating_base_body()
        if not self.free:
            self.obj_v = self.plant.GetJointByName(scene.OBJECT_JOINT, S["obj"]).velocity_start()
        self.des = self.plant.get_desired_state_input_port(S["hand"])
        self.act = self.plant.get_actuation_input_port()
        self.gen = self.plant.get_applied_generalized_force_input_port()
        self.spatial = None

    # state access ------------------------------------------------------------
    def set_state(self, x_pos, nu_o, v_hand=None):
        sim.set_x(self.S, x_pos)
        v = np.zeros(self.plant.num_velocities())
        v[self.S["v_hand"]] = 0.0 if v_hand is None else v_hand
        self.plant.SetVelocities(self.pctx, v)
        self.set_nu(nu_o)
        self.S["ctx"].SetTime(0.0)
        self.S["sim"].Initialize()

    def set_nu(self, nu_o):
        nu_o = np.atleast_1d(np.asarray(nu_o, float))
        if self.free:
            self.plant.SetFreeBodySpatialVelocity(self.pctx, self.body, SpatialVelocity(nu_o[:3], nu_o[3:6]))
        else:
            v = self.plant.GetVelocities(self.pctx).copy()
            v[self.obj_v] = nu_o[0]
            self.plant.SetVelocities(self.pctx, v)

    def x_pos(self):
        return sim.get_x(self.S)

    def nu(self):
        if self.free:
            V = self.plant.EvalBodySpatialVelocityInWorld(self.pctx, self.body)
            return np.r_[V.rotational(), V.translational()]
        return np.array([self.plant.GetVelocities(self.pctx)[self.obj_v]])

    def v_hand(self):
        return self.plant.GetVelocities(self.pctx)[self.S["v_hand"]]

    def kinetic_energy(self):
        m, I = object_inertia(self.P)
        m *= self.true.get("obj_mass_scale", 1.0)
        I = I * self.true.get("inertia_scale", 1.0)
        nu = self.nu()
        if self.free:
            R = self.plant.EvalBodyPoseInWorld(self.pctx, self.body).rotation().matrix()
            return 0.5 * nu[:3] @ (R @ np.diag(I) @ R.T) @ nu[:3] + 0.5 * m * nu[3:] @ nu[3:]
        return 0.5 * I[2] * nu[0] ** 2 if not scene.is_rod(self.P.cfg) else 0.5 * self._I_hinge() * nu[0] ** 2

    def _I_hinge(self):
        m, I = object_inertia(self.P)
        return I[2] * self.true.get("inertia_scale", 1.0)

    # driving -----------------------------------------------------------------
    def run(self, q_cmd_fn, T, log_dt=0.01, wrench_fn=None, contacts=True):
        """Advance T seconds. q_cmd_fn(t) -> commanded joints (PD target; v_d = finite-difference rate).
        wrench_fn(t) -> object generalized force (RotZ: torque (1,); Free: [torque_W, force_W]) or None.
        Logs every log_dt: t, x_pos, nu_o, hand velocity, finger forces / normal forces, kinetic energy."""
        S = self.S
        nlog = int(round(T / log_dt))
        sub = max(1, int(round(log_dt / S["tr"]["dt"])))
        dt = S["tr"]["dt"]
        L = dict(t=[0.0], x=[self.x_pos()], nu=[self.nu()], KE=[self.kinetic_energy()], F=[], Fn=[], slip=[])
        if contacts:
            F, _, slip = sim.contacts(S, self.P.cfg, self.x_pos())
            L["F"].append(F)
            L["slip"].append(np.nanmean(slip) if len(slip) else 0.0)
        t = 0.0
        for k in range(nlog):
            for i in range(sub):
                qd = q_cmd_fn(t)
                vd = (q_cmd_fn(t + dt) - qd) / dt
                self.des.FixValue(self.pctx, np.r_[qd, vd])
                self.act.FixValue(self.pctx, np.clip(sim.gravity_comp(S), -S["effort"], S["effort"]))
                g = np.zeros(self.plant.num_velocities())
                w = wrench_fn(t) if wrench_fn is not None else None
                if w is not None:
                    w = np.asarray(w, float).ravel()
                    if self.free:   # floating-joint generalized forces = [torque_W, force_W] at the body origin
                        v0 = self.body.floating_velocities_start_in_v()
                        g[v0:v0 + 6] = w
                    else:
                        g[self.obj_v] = w[0]
                self.gen.FixValue(self.pctx, g)
                t += dt
                S["sim"].AdvanceTo(t)
            L["t"].append(t)
            x = self.x_pos()
            L["x"].append(x)
            L["nu"].append(self.nu())
            L["KE"].append(self.kinetic_energy())
            if contacts:
                F, _, slip = sim.contacts(S, self.P.cfg, x)
                L["F"].append(F)
                L["slip"].append(np.nanmean(slip) if len(slip) else 0.0)
        out = {k: np.array(v) for k, v in L.items() if len(v)}
        return out


def settle(rig, x_pos, q_cmd, T=0.5):
    """Settle the grasp at constant command (object starts at rest); returns the settled positions and the
    largest residual object speed. The settled positions are the matched initial configuration."""
    rig.set_state(x_pos, np.zeros(n_vo("free" if rig.free else "rotz")))
    out = rig.run(lambda t: q_cmd, T, log_dt=0.05, contacts=False)
    return out["x"][-1], float(np.abs(out["nu"][-1]).max())


def hashed(d):
    return hashlib.md5(json.dumps(d, sort_keys=True, default=lambda a: np.asarray(a).tolist()).encode()).hexdigest()[:12]


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, default=lambda a: np.asarray(a).tolist())
    os.replace(tmp, path)
