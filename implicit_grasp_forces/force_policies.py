"""Force-reference policies for executor.execute (each returns F (4,3) forces on the object, world frame, or a
dict(F_ff, F_lq, dq)). The motion reference is chosen separately (the X passed to execute).

  plan(Fsrc)                 the source model's planned per-finger force, raw world frame (= original PT)
  plan_local(Fsrc, nsrc)     same force expressed in the source model's per-finger contact frame (normal n_src,
                             tangents) and re-expressed in the MEASURED contact frame
  zero()                     no force reference (PD + LQ position tracking only)
  alloc(...)                 independent LP allocation on the MEASURED active contacts (min total normal force,
                             friction mu / safety, normal >= f_min, joint torque limits) for the wrench that drives
                             the object to the motion reference's object pose (impedance 20 rad/s, critically
                             damped) and supports it against gravity. RotZ: only the hinge-axis torque row.
  squeeze(s, mask)           constant inward force s [N] per finger (along -n, measured geometry)
  masked(base, mode, thr)    base policy with per-finger gating by MEASURED gap phi:
                               established: keep force only where phi <= thr (or |F_meas| > 0.2 N)
                               separated  : keep force only where phi > thr
                               smooth     : weight sigmoid((thr - phi) / (thr / 4))
  approach(base, thr, gain)  separated fingers (phi > thr): force replaced by a joint-reference offset that moves
                             the tip along -n by gain * phi (J^+ per finger); established fingers keep `base`
  combine(F_ff, F_lq)        split torque feed-forward vs LQ force reference
"""
import numpy as np
from scipy.optimize import linprog

import ig_core as IG
from ig_core import NU, SF, scene

NG = SF.NG
IMP_W = 20.0


def basis(n):
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = np.cross(n, a)
    t1 /= np.linalg.norm(t1)
    return np.array([n, t1, np.cross(n, t1)])


def plan(Fsrc):
    Fsrc = np.asarray(Fsrc, float)

    def pol(ctx):
        return Fsrc[min(ctx.k, len(Fsrc) - 1)]
    return pol


def plan_local(Fsrc, nsrc):
    Fsrc, nsrc = np.asarray(Fsrc, float), np.asarray(nsrc, float)

    def pol(ctx):
        k = min(ctx.k, len(Fsrc) - 1)
        out = np.zeros((4, 3))
        for f, g in enumerate(ctx.meas.geo):
            Bs, Bm = basis(nsrc[k, f]), basis(g["n"])
            out[f] = Bm.T @ (Bs @ Fsrc[k, f])
        return out
    return pol


def zero():
    return lambda ctx: np.zeros((4, 3))


# ---------------------------------------------------------------- allocation
def object_state(ctx):
    S, inst = ctx.S, ctx.inst
    pl = S["plant"]
    body = pl.GetBodyByName("object", S["obj"])
    x = IG.sim.get_x(S)
    V = pl.EvalBodySpatialVelocityInWorld(S["pctx"], body)
    M = body.CalcSpatialInertiaInBodyFrame(S["pctx"])
    Irot = M.CalcRotationalInertia().CopyToFullMatrix3()
    return x, V.rotational(), V.translational(), M.get_mass(), Irot


def gravity_vec(S):
    return np.asarray(S["plant"].gravity_field().gravity_vector())


def required_wrench(ctx):
    """Wrench the fingers must apply (world, about the object centre)."""
    inst = ctx.inst
    x, w, v, m, Ib = object_state(ctx)
    X = ctx.ref.X
    s = min((ctx.j + 1) / ctx.ref.n_sub, 1.0)
    if inst.system != "free":         # hinge: yaw only
        yaw_ref = X[0, -1] + s * (X[1, -1] - X[0, -1])
        Izz = Ib[2, 2] if Ib.ndim == 2 else Ib
        al = IMP_W ** 2 * (yaw_ref - x[-1]) - 2 * IMP_W * w[2]
        return np.r_[np.zeros(5), Izz * al], [5]
    c = scene.object_center(inst.cfg, x)
    c_ref = (1 - s) * X[0, NU + 4:NU + 7] + s * X[1, NU + 4:NU + 7]
    q_ref = (1 - s) * X[0, NU:NU + 4] + s * X[1, NU:NU + 4]
    q_ref /= np.linalg.norm(q_ref)
    import common as Cm      # contact_discovery_diagnosis.common (quat_err: rotvec of q_a q_b^-1)
    a = IMP_W ** 2 * (c_ref - c) - 2 * IMP_W * v
    al = IMP_W ** 2 * Cm.quat_err(q_ref, x[NU:NU + 4]) - 2 * IMP_W * w
    R = Cm.quat_rot(x[NU:NU + 4])
    Iw = R @ Ib @ R.T
    return np.r_[m * (a - gravity_vec(ctx.S)), Iw @ al + np.cross(w, Iw @ w)], list(range(6))


def lp_alloc(pts, n_in, c, w_req, rows, mu, safety=1.5, f_min=1.0, Js=None, tau_avail=None, f_cap=np.inf):
    nc = len(pts)
    A, gens = SF._blocks(pts, n_in, c, mu / safety)
    nv = nc * NG
    Aub, bub = [], []
    for ci in range(nc):
        row = np.zeros(nv)
        row[ci * NG:(ci + 1) * NG] = -1.0
        Aub.append(row)
        bub.append(-f_min)
        if np.isfinite(f_cap):
            Aub.append(-row)
            bub.append(f_cap)
    if Js is not None:
        r, b = SF._torque_rows(Js, gens, tau_avail, nv)
        Aub += r
        bub += b
    res = linprog(np.ones(nv), A_ub=np.array(Aub), b_ub=np.array(bub), A_eq=A[rows], b_eq=np.asarray(w_req)[rows],
                  bounds=[(0, None)] * nv, method="highs")
    if res.status != 0:
        return None
    return SF.forces(res.x, gens)


def alloc(safety=1.5, f_min=1.0, thr=2e-3, mode="min", f_cap=30.0, stats=None):
    """mode: 'min' minimum total normal force; 'margin' largest friction safety factor (bisection in [1, 6]) with
    per-finger normal <= f_cap."""
    def pol(ctx):
        geo, meas, S = ctx.meas.geo, ctx.meas, ctx.S
        act = [f for f, g in enumerate(geo) if g["phi"] <= thr or np.linalg.norm(meas.F[f]) > 0.2]
        F = np.zeros((4, 3))
        if not act:
            if stats is not None:
                stats["fail"] = stats.get("fail", 0) + 1
            return F
        x = IG.sim.get_x(S)
        c = scene.object_center(ctx.inst.cfg, x)
        w_req, rows = required_wrench(ctx)
        pts = np.array([geo[f]["p"] for f in act])
        n_in = np.array([-geo[f]["n"] for f in act])
        Js = [geo[f]["J"][:, 4 * f:4 * f + 4] for f in act]
        eff = S["effort"]
        tav = [eff[4 * f:4 * f + 4] - np.abs(meas.gc[4 * f:4 * f + 4]) for f in act]
        mu = ctx.cfg["mu"]
        sol = None
        if mode == "min":
            sol = lp_alloc(pts, n_in, c, w_req, rows, mu, safety, f_min, Js, tav)
            if sol is None:
                sol = lp_alloc(pts, n_in, c, w_req, rows, mu, 1.0, 0.2, Js, tav)
        else:
            lo, hi = 1.0, 6.0
            sol = lp_alloc(pts, n_in, c, w_req, rows, mu, lo, f_min, Js, tav, f_cap)
            if sol is not None:
                for _ in range(8):
                    mid = 0.5 * (lo + hi)
                    s2 = lp_alloc(pts, n_in, c, w_req, rows, mu, mid, f_min, Js, tav, f_cap)
                    if s2 is None:
                        hi = mid
                    else:
                        lo, sol = mid, s2
        if sol is None:
            if stats is not None:
                stats["fail"] = stats.get("fail", 0) + 1
            return F
        for i, f in enumerate(act):
            F[f] = sol[i]
        return F
    return pol


# ---------------------------------------------------------------- squeeze, masks, approach
def squeeze(s, base=None, only_contact=False, thr=2e-3):
    def pol(ctx):
        F = np.zeros((4, 3)) if base is None else np.asarray(base(ctx), float).copy()
        for f, g in enumerate(ctx.meas.geo):
            if only_contact and not (g["phi"] <= thr or np.linalg.norm(ctx.meas.F[f]) > 0.2):
                continue
            F[f] += -s * g["n"]
        return F
    return pol


def masked(base, mode, thr):
    def pol(ctx):
        F = np.asarray(base(ctx), float).copy()
        for f, g in enumerate(ctx.meas.geo):
            est = g["phi"] <= thr or np.linalg.norm(ctx.meas.F[f]) > 0.2
            if mode == "established":
                F[f] *= float(est)
            elif mode == "separated":
                F[f] *= float(not est)
            elif mode == "smooth":
                F[f] *= 1.0 / (1.0 + np.exp((g["phi"] - thr) / (thr / 4)))
        return F
    return pol


def approach(base, thr=1e-3, gain=1.0, then="base"):
    """Separated fingers: no force, joint-reference offset dq_f = J_f^+ (-n gain phi); established: base force."""
    def pol(ctx):
        F = np.asarray(base(ctx), float).copy()
        dq = np.zeros(NU)
        for f, g in enumerate(ctx.meas.geo):
            est = g["phi"] <= thr or np.linalg.norm(ctx.meas.F[f]) > 0.2
            if not est:
                F[f] = 0.0
                Jf = g["J"][:, 4 * f:4 * f + 4]
                dq[4 * f:4 * f + 4] = np.linalg.pinv(Jf) @ (-g["n"] * gain * max(g["phi"], 0.0))
        return dict(F_ff=F, F_lq=F, dq=dq)
    return pol


def combine(pol_ff, pol_lq):
    return lambda ctx: (pol_ff(ctx), pol_lq(ctx))


def source_normals(inst, X):
    """Per step k, per finger: contact normal (object -> tip) at the model's planned state X[k]."""
    S = IG.sim.build(inst.P)
    out = np.zeros((len(X) - 1, 4, 3))
    for k in range(len(X) - 1):
        IG.sim.set_x(S, X[k])
        for f, g in enumerate(IG.sim.tip_geometry(S, inst.cfg, X[k])):
            out[k, f] = g["n"]
    return out


def source_wrench(inst, X, F):
    """Net wrench of the planned forces about the planned object centre, on the source model's geometry (N, 6)."""
    S = IG.sim.build(inst.P)
    W = np.zeros((len(F), 6))
    for k in range(len(F)):
        IG.sim.set_x(S, X[k])
        geo = IG.sim.tip_geometry(S, inst.cfg, X[k])
        pts = np.array([g["p"] for g in geo])
        W[k] = IG.grasp_matrix(pts, scene.object_center(inst.cfg, X[k])) @ F[k].ravel()
    return W


def wrench_redistribute(W, safety=1.0, f_min=0.2, thr=2e-3, keep_internal=None):
    """Re-allocate the source's net wrench W[k] onto the MEASURED established contacts (min total normal force,
    friction cone mu / safety, f_min per contact, torque limits). keep_internal: optional (N, 4, 3) internal force
    added on established contacts after allocation (unused by default). Falls back to zero force if infeasible."""
    def pol(ctx):
        geo, meas, S = ctx.meas.geo, ctx.meas, ctx.S
        act = [f for f, g in enumerate(geo) if g["phi"] <= thr or np.linalg.norm(meas.F[f]) > 0.2]
        F = np.zeros((4, 3))
        if not act:
            return F
        c = scene.object_center(ctx.inst.cfg, IG.sim.get_x(S))
        pts = np.array([geo[f]["p"] for f in act])
        n_in = np.array([-geo[f]["n"] for f in act])
        Js = [geo[f]["J"][:, 4 * f:4 * f + 4] for f in act]
        tav = [S["effort"][4 * f:4 * f + 4] - np.abs(meas.gc[4 * f:4 * f + 4]) for f in act]
        rows = list(range(6)) if ctx.inst.system == "free" else [5]
        sol = lp_alloc(pts, n_in, c, W[min(ctx.k, len(W) - 1)], rows, ctx.cfg["mu"], safety, f_min, Js, tav)
        if sol is None:
            return F
        for i, f in enumerate(act):
            F[f] = sol[i]
        return F
    return pol
