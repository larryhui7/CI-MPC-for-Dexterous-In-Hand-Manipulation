"""Shared infrastructure for implicit_grasp_forces/ (module names prefixed / chosen to avoid clashes with the
earlier study folders, which are on sys.path: they own benchmarks.py, common.py, evaluate.py, execution.py).

Reused: multifidelity_cimpc (model hierarchy M_L = qsim CQDC kappa 100, M_H = De Saxce fixed point; benchmark
instances; ranking candidates), core/sim.py (Drake plant + controllers), anticipatory_force_redistribution
static_feasibility (friction-cone generators, LP allocation).
"""
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MF = os.path.join(ROOT, "multifidelity_cimpc")
sys.path.insert(0, MF)
import model_hierarchy as MH  # noqa: E402  (sets core / contact_* paths, use_hand("allegro"))
import benchmarks as MB  # noqa: E402
import ranking_experiment as RK  # noqa: E402
import execution as EX  # noqa: E402
import lab  # noqa: E402
import mpc  # noqa: E402
import scene  # noqa: E402
import sim  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "static_feasibility", os.path.join(ROOT, "anticipatory_force_redistribution", "static_feasibility.py"))
SF = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SF)

NU, N, NF = MH.NU, MB.N, 4
HOLD = EX.HOLD
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)


def group_of(name):
    return name.split("_")[0].replace("free", "free_rot")      # rotz / free_rot / reloc / rod


def instances(which="main"):
    """main: 36 (8 RotZ, 12 Free rotation, 16 relocation); rod: 8 RotZ rod."""
    return MB.rod_instances() if which == "rod" else MB.all_instances()


def candidates(inst):
    Q, meta = RK.load_cands(inst)
    return Q, meta


def lname(kappa):
    """qsim model name with log-barrier weight kappa (registered on demand)."""
    if float(kappa) == 100.0:
        return "L"
    n = f"Lk{float(kappa):g}"
    MH.SPECS.setdefault(n, dict(kind="qsim", kappa=float(kappa)))
    return n


def model_plan(inst, name, Q=None, U=None):
    """Rollout of model `name` with absolute commands Q (or increments U): X (N+1), U applied, F (N,4,3) per-finger
    force ON THE OBJECT (world frame, N; qsim impulse / h of the step x_k -> x_k+1), phi (N,4) start of step."""
    return MH.rollout(inst.P, name, inst.x0, Q=Q, U=U, cfg=inst.cfg)


def gains(inst):
    return EX._gains(inst.system, "contact")


def dump(path, obj):
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.bool_):
            return bool(o)
        return str(o)
    json.dump(obj, open(path, "w"), default=conv)


# ---------------------------------------------------------------- grasp matrix / decomposition
def skew(r):
    return np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])


def grasp_matrix(points, c):
    """6 x 3n, w = [f; tau about c] = sum_i [I; [r_i]x] f_i (world frame, point contacts)."""
    return np.hstack([np.vstack([np.eye(3), skew(p - c)]) for p in points])


def decompose(F, points, c, active=None, W=None):
    """F (n,3) forces on the object at `points`. Restricted to `active` contacts (others reported as 'unmatched').
    W: optional diagonal metric on the stacked forces (weighted pseudoinverse G_W^+ = W^-1 G' (G W^-1 G')^+).
    Returns dict(Fw, Fi (n,3) wrench-producing / internal parts, w net wrench, unmatched (n,3), rank)."""
    F = np.asarray(F, float)
    n = len(F)
    active = np.ones(n, bool) if active is None else np.asarray(active, bool)
    Fw, Fi, un = np.zeros_like(F), np.zeros_like(F), np.where(active[:, None], 0.0, F)
    idx = np.where(active)[0]
    if len(idx):
        G = grasp_matrix(points[idx], c)
        lam = F[idx].ravel()
        Wi = np.eye(3 * len(idx)) if W is None else np.diag(1.0 / np.repeat(np.asarray(W, float)[idx], 3))
        Gp = Wi @ G.T @ np.linalg.pinv(G @ Wi @ G.T)
        lw = Gp @ (G @ lam)
        Fw[idx] = lw.reshape(-1, 3)
        Fi[idx] = (lam - lw).reshape(-1, 3)
        rank = int(np.linalg.matrix_rank(G))
    else:
        rank = 0
    w = grasp_matrix(points, c) @ np.where(active[:, None], F, 0.0).ravel()
    return dict(Fw=Fw, Fi=Fi, w=w, unmatched=un, rank=rank)


def inward(points, c):
    d = c - points
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)


def cone_project(F, n_in, mu):
    """Project per-finger forces onto friction cones about the inward normals n_in (unilateral). Returns the
    projected forces and the per-finger projection error."""
    out = np.zeros_like(F)
    for i, (f, n) in enumerate(zip(F, n_in)):
        a = f @ n                       # normal (compressive > 0)
        ft = f - a * n
        b = np.linalg.norm(ft)
        if b <= mu * a:                 # inside the cone
            out[i] = f
        elif a + mu * b <= 0:           # in the polar cone: nearest point is 0
            out[i] = 0.0
        else:                           # onto the boundary ray (1, mu) in the (normal, |tangential|) plane
            s = (a + mu * b) / (1 + mu * mu)
            out[i] = s * n + mu * s * ft / max(b, 1e-12)
    return out, np.linalg.norm(out - F, axis=1)


# ---------------------------------------------------------------- problem variants (Phases 6, 9, 10)
import copy as _copy  # noqa: E402
import ccp as _ccp  # noqa: E402
import qsim_cpp as _qsim_cpp  # noqa: E402
_PV = {}


def make_model_g(cfg, files, gravity):
    """ccp.make_model with a gravity vector (identical otherwise)."""
    p = _qsim_cpp.QuasistaticSimParameters()
    p.h = cfg["h"]
    p.gravity = np.asarray(gravity, float)
    p.contact_detection_tolerance = cfg["contact_detection_tolerance"]
    p.is_quasi_dynamic = True
    p.unactuated_mass_scale = cfg["Kp"] * cfg["h"] / cfg["hinge_damping"]
    p.log_barrier_weight = cfg["kappa"]
    p.forward_mode = _qsim_cpp.ForwardDynamicsMode.kLogIcecream
    p.use_free_solvers = True
    s = _qsim_cpp.QuasistaticSimulatorCpp.make_quasistatic_simulator(
        files["directives"], {"hand": cfg["Kp"] * np.ones(scene.NU)}, {"object": files["object"]}, p)
    ia, iu = s.get_q_a_indices_into_q(), s.get_q_u_indices_into_q()
    from types import SimpleNamespace as _SN
    return _SN(sim=s, params=p, x_to_q=np.concatenate([ia, iu]), h=cfg["h"])


class VariantInstance(MB.Instance):
    """A benchmark instance re-posed on a problem variant (same x0, reference, success test)."""
    def __init__(self, base, P, gravity):
        super().__init__(base.name, base.system, base.x0, base.kind, {**base.cfg, **{k: P.cfg[k] for k in
                         ("kappa", "Kp", "mu", "obj_mass", "h")}}, base.q_r_ref, base.ref, base.finger,
                         base.target_deg, base.axis, base.demo)
        self._P, self.gravity = P, np.asarray(gravity, float)

    @property
    def P(self):
        return self._P


def variant(base, gravity=(0.0, 0.0, -9.81), **over):
    """Instance `base` on a problem with overrides (kappa, Kp, mu, obj_mass) and gravity (qsim + Drake)."""
    system = "rotz_rod" if base.name.startswith("rod") else base.system
    key = (system, repr(sorted(over.items())), tuple(gravity))
    if key not in _PV:
        P0 = MB.problem(system, **over)
        from types import SimpleNamespace as _SN
        m = make_model_g(P0.cfg, P0.files, gravity)
        s = scene.build_plant(P0.files)              # own pydrake plant (M_H replica reads gravity from it)
        s["plant"].mutable_gravity_field().set_gravity_vector(np.asarray(gravity, float))
        _PV[key] = _SN(**{**vars(P0), "m": m, "s": s})
    return VariantInstance(base, _PV[key], gravity)
