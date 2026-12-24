"""Benchmark task instances (Phase 9), RotZ and Free, with the repo's own bounds, dynamics, costs and grasps.

An instance = (system, initial state x0, objective over one planning horizon N = 10, h = 0.1 s, success test).
  RotZ  sphere on a z-hinge (repo run_rotz settings for Allegro: u_max 0.05, omega 0.79 rad/s, kappa 100);
        objective = lab.make_cost (yaw reference from yaw(x0)); x0 = initial grasp and states reached by qsim
        closed-loop CI-MPC after 10 / 20 / 30 steps (same planner); both rotation directions.
  Free  free sphere, gravity (repo run_free settings: u_max 0.2, omega 0.29 rad/s, w_obj quat 400 / pos 1e4);
        rotation about z, x, y and the compound axis (1, 1, 1)/sqrt(3): object reference
        q_ref(t) = exp(omega t a) (x) q0, position held, posture reference = x0 hand;
        x0 = initial grasp and the start states of two oracle demos (other grasps).
  FreeA Task A: prescribed fingertip relocation (16 oracle demos, contact_discovery_diagnosis), objective =
        repo objective with the relocation posture reference and terminal posture weight x100 (V6).
Success (evaluated on any state sequence, model or Drake, at the end of the horizon + hold):
  rotation   not dropped (|dp| < 30 mm, Free) and progress = achieved / commanded rotation about the axis >= 0.5
             and (Free) off-axis rotation error <= 10 deg
  relocation held (pos <= 10 mm, rot <= 10 deg) and contact azimuth shift >= 50 % of the target
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_hierarchy as MH  # noqa: E402,F401  (sets sys.path)
import common as C  # noqa: E402
import lab  # noqa: E402
import mpc  # noqa: E402
import oracle_reconstruction as O  # noqa: E402
import scene  # noqa: E402

NU, N = MH.NU, 10
DEMOS_A = [f"demo_{f}_d{d}_t200_g10" for f in C.FINGERS for d in ("-25", "+15", "+25", "+35")]
AXES = {"z": (0, 0, 1), "x": (1, 0, 0), "y": (0, 1, 0), "c": tuple(np.ones(3) / np.sqrt(3))}
_P = {}
ROD = dict(object="rod", rod_radius=0.02, obj_mass=0.1, rod_axis="y", rod_length=0.14,
           rod_grasp_s=[0.04, 0.0, -0.04, 0.0], finger_azimuth=np.radians([180.0, 180.0, 180.0, 0.0]))


def problem(system, **over):
    key = (system, repr(sorted(over.items())))
    if key not in _P:
        if system == "free":
            _P[key] = C.problem(**over)
        elif system == "rotz_rod":     # Phase 9 non-spherical object: experiments/10 horizontal rod on the hinge
            _P[key] = lab.setup(lab.make_cfg("rotz", "allegro", **ROD, **over))
        else:
            _P[key] = lab.setup(lab.make_cfg("rotz", "allegro", **over))
    return _P[key]


def qmul(a, b):
    w1, v1, w2, v2 = a[0], np.asarray(a[1:]), b[0], np.asarray(b[1:])
    return np.r_[w1 * w2 - v1 @ v2, w1 * v2 + w2 * v1 + np.cross(v1, v2)]


def free_ref(x0, axis, omega, t):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    out = np.zeros((len(t), 7))
    for i, ti in enumerate(t):
        th = omega * ti
        out[i, :4] = qmul(np.r_[np.cos(th / 2), np.sin(th / 2) * a], x0[NU:NU + 4])
        out[i, 4:] = x0[NU + 4:NU + 7]
    return out


class Instance:
    def __init__(self, name, system, x0, kind, cfg, q_r_ref, ref, finger=None, target_deg=None, axis=None,
                 demo=None):
        self.name, self.system, self.x0, self.kind = name, system, np.asarray(x0, float), kind
        self.cfg, self.q_r_ref, self.ref = cfg, np.asarray(q_r_ref, float), np.asarray(ref, float)
        self.finger, self.target_deg, self.axis, self.demo = finger, target_deg, axis, demo

    @property
    def P(self):
        return problem(self.system, **({"kappa": self.cfg["kappa"]} if self.cfg["kappa"] != 100.0 else {}))

    def cost(self):
        return mpc.make_costs(self.cfg, self.q_r_ref, self.ref)

    # ---------------------------------------------------------------- task metrics on a state sequence
    def metrics(self, X):
        """X: states at t = 0, h, ..., (last = end of the evaluated window). Physical task metrics."""
        X = np.asarray(X)
        x0, xe = self.x0, X[-1]
        if not np.all(np.isfinite(xe)):
            return dict(success=False, failed=True)
        if self.system.startswith("rotz"):
            dy = float(xe[-1] - x0[-1])
            com = float(self.ref[-1] - self.ref[0]) if self.ref.ndim == 1 else float(self.ref[-1, -1] - self.ref[0, -1])
            prog = dy / com
            return dict(progress=prog, rot_deg=float(np.degrees(dy)), dropped=False, success=bool(prog >= 0.5))
        dp = 1e3 * np.linalg.norm(X[:, NU + 4:NU + 7] - x0[NU + 4:NU + 7], axis=1)
        dropped = bool(dp.max() > 30.0)
        if self.kind == "relocation":
            pe, re = C.obj_err(self.P, xe, x0)
            az0, az1 = C.contact_azimuth(self.P, x0, self.finger), C.contact_azimuth(self.P, xe, self.finger)
            sh = float(np.degrees((az1 - az0 + np.pi) % (2 * np.pi) - np.pi))
            held = (not dropped) and pe <= C.POS_OK and re <= C.ROT_OK
            return dict(dropped=dropped, pos_err_mm=1e3 * pe, rot_err_deg=float(np.degrees(re)), shift_deg=sh,
                        shift_frac=sh / self.target_deg, held=held,
                        success=bool(held and sh / self.target_deg >= 0.5), pos_dev_max_mm=float(dp.max()))
        # rotation about self.axis: world-frame rotation vector of q_end (x) q0^-1 (C.quat_err(q_a, q_b) = rotvec(q_a q_b^-1))
        rv = C.quat_err(xe[NU:NU + 4], x0[NU:NU + 4])
        a = np.asarray(self.axis, float)
        th_cmd = float(np.linalg.norm(C.quat_err(self.ref[-1, :4], x0[NU:NU + 4])))
        along = float(rv @ a)
        off = float(np.linalg.norm(rv - along * a))
        prog = along / th_cmd
        pe = 1e3 * float(np.linalg.norm(xe[NU + 4:] - x0[NU + 4:]))
        return dict(dropped=dropped, progress=prog, off_axis_deg=float(np.degrees(off)), pos_err_mm=pe,
                    pos_dev_max_mm=float(dp.max()),
                    success=bool((not dropped) and prog >= 0.5 and np.degrees(off) <= 10.0 and pe <= 10.0))


def _rotz_states(P, ks=(10, 20, 30), sign=1.0):
    """States reached by qsim closed-loop CI-MPC (repo planner, in the planning model) after k steps."""
    cfg = dict(P.cfg, omega_ref=sign * P.cfg["omega_ref"])
    x, U, out = P.x0.copy(), np.zeros((N, NU)), {}
    for k in range(max(ks) + 1):
        if k in ks:
            out[k] = x.copy()
        cost = lab.make_cost(cfg, P.x0, k)
        X, U, _ = mpc.mpc_solve(P.m, x, U, cost, cfg, P.q_lim, 100 if k == 0 else 20)
        x = MH._CCP_STEP(P.m, x, U[0])
        U = mpc.shift(U)
    return out


def rotz_instances():
    P = problem("rotz")
    out = []
    for sign, sg in ((1.0, "+"), (-1.0, "-")):
        cfg = dict(P.cfg, omega_ref=sign * P.cfg["omega_ref"])
        states = {0: P.x0, **_rotz_states(P, sign=sign)}
        for k, x0 in states.items():
            ref = lab.q_o_ref(cfg, x0, cfg["h"] * np.arange(N + 1))
            out.append(Instance(f"rotz_{sg}_k{k}", "rotz", x0, "rotation", cfg, x0[:NU], ref))
    return out


def free_instances():
    P = problem("free")
    starts = {"grasp": P.x0}
    for nm in ("demo_index_d+25_t200_g10", "demo_thumb_d+25_t200_g10"):
        d = C.load_demo(nm)
        starts[nm.split("_")[1]] = d["R_x"][O.demo_grid(d, 0.1)][0]
    out = []
    for sn, x0 in starts.items():
        for an, a in AXES.items():
            ref = free_ref(x0, a, P.cfg["omega_ref"], P.cfg["h"] * np.arange(N + 1))
            out.append(Instance(f"free_{an}_{sn}", "free", x0, "rotation", dict(P.cfg), x0[:NU], ref, axis=a))
    return out


def relocation_instances():
    P = problem("free")
    out = []
    for nm in DEMOS_A:
        d = C.load_demo(nm)
        f = d["meta"].item()["finger"]
        idx = O.demo_grid(d, 0.1)
        Xd = d["R_x"][idx]
        x0 = Xd[0]
        q_reloc = x0[:NU].copy()
        q_reloc[4 * f:4 * f + 4] = Xd[-1, 4 * f:4 * f + 4]
        cfg = C.hold_cfg(P, w_posture_terminal_scale=100.0)
        ref = lab.q_o_ref(cfg, x0, cfg["h"] * np.arange(N + 1))
        tgt = float(nm.split("_d")[1].split("_")[0])
        out.append(Instance(f"reloc_{nm[5:]}", "free", x0, "relocation", cfg, q_reloc, ref, finger=f,
                            target_deg=tgt, demo=nm))
    return out


def oracle_Q(inst):
    """Absolute command sequence of the oracle demo (relocation instances only)."""
    d = C.load_demo(inst.demo)
    idx = O.demo_grid(d, 0.1)
    return C.abs_targets(d, idx)[:N]


def _rotz_cached():
    """RotZ instances; the closed-loop start states are computed once and cached (results/rotz_states.npz)."""
    path = os.path.join(HERE, "results", "rotz_states.npz")
    if not os.path.exists(path):
        P = problem("rotz")
        st = {f"{sg}_{k}": x for sign, sg in ((1.0, "p"), (-1.0, "m")) for k, x in _rotz_states(P, sign=sign).items()}
        np.savez(path, **st)
    st = dict(np.load(path))
    P = problem("rotz")
    out = []
    for sign, sg, tag in ((1.0, "+", "p"), (-1.0, "-", "m")):
        cfg = dict(P.cfg, omega_ref=sign * P.cfg["omega_ref"])
        for k in (0, 10, 20, 30):
            x0 = P.x0 if k == 0 else st[f"{tag}_{k}"]
            ref = lab.q_o_ref(cfg, x0, cfg["h"] * np.arange(N + 1))
            out.append(Instance(f"rotz_{sg}_k{k}", "rotz", x0, "rotation", cfg, x0[:NU], ref))
    return out


def rod_instances():
    """Phase 9: horizontal rod (140 mm, 0.1 kg) on the yaw hinge; same RotZ cfg otherwise. Start states: grasp and
    closed-loop qsim states at k = 10, 20, 30, both directions (cached in results/rod_states.npz)."""
    path = os.path.join(HERE, "results", "rod_states.npz")
    P = problem("rotz_rod")
    if not os.path.exists(path):
        st = {f"{sg}_{k}": x for sign, sg in ((1.0, "p"), (-1.0, "m")) for k, x in _rotz_states(P, sign=sign).items()}
        np.savez(path, **st)
    st = dict(np.load(path))
    out = []
    for sign, sg, tag in ((1.0, "+", "p"), (-1.0, "-", "m")):
        cfg = dict(P.cfg, omega_ref=sign * P.cfg["omega_ref"])
        for k in (0, 10, 20, 30):
            x0 = P.x0 if k == 0 else st[f"{tag}_{k}"]
            ref = lab.q_o_ref(cfg, x0, cfg["h"] * np.arange(N + 1))
            out.append(Instance(f"rod_{sg}_k{k}", "rotz_rod", x0, "rotation", cfg, x0[:NU], ref))
    return out


def run_set():
    """Instance list used by the run scripts: MF_SET=rod selects the Phase 9 rod set (default: main 36)."""
    return rod_instances() if os.environ.get("MF_SET") == "rod" else all_instances()


def all_instances(which=("rotz", "free", "reloc")):
    out = []
    if "rod" in which:
        out += rod_instances()
    if "rotz" in which:
        out += _rotz_cached()
    if "free" in which:
        out += free_instances()
    if "reloc" in which:
        out += relocation_instances()
    return out
