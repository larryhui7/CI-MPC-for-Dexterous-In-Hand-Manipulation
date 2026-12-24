"""Python replica of qsim's CQDC step for the Allegro + free sphere scene, so the contact model can be changed.

Built on the repo's pydrake plant P.s (same generated model files as qsim's internal plant). Everything below
mirrors quasistatic_simulator.cc / contact_jacobian_calculator.cc (read 2026-12-23):
  * contacts: SceneGraph ComputeSignedDistancePairwiseClosestPoints(contact_detection_tolerance)
  * Jc = J_A(p_ACa) - J_B(p_BCb) (translational, world frame, w.r.t. v), n = nhat_BA_W,
    tangents = columns 0, 1 of RotationMatrix.MakeFromOneVector(n, 2)
  * G_i = [n'Jc/mu; t1'Jc; t2'Jc], e_i = phi/(mu h)
  * Q: hand Kp h^2 I; object M_u * b h / max(diag M_u)  (CalcScaledMassMatrix with ums = Kp h / b)
  * tau_h: hand Kp (q_cmd - q) h; object gravity h (gravity only on unactuated models: CalcTauExt)
  * update: hand q += h v; object quaternion += h E(Q) w (world-frame w), normalised; position += h v
validate_replica.py checks it against qsim.

model:  "cqdc"       qsim's smoothed CQDC (log barrier, kappa)
        "exact"      unsmoothed Anitescu SOCP
        "desaxce"    De Saxce / Acary et al. fixed point on every contact (with kappa unless exact=True)
        "selective"  fixed point only on contacts with phi > eps at the start of the step
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "core"))
from pydrake.math import RotationMatrix  # noqa: E402
from pydrake.multibody.tree import JacobianWrtVariable  # noqa: E402

import scene  # noqa: E402
import socp  # noqa: E402


class Replica:
    def __init__(self, P, eps_sel=1e-3):
        self.P, self.cfg = P, P.cfg
        s = P.s
        self.plant, self.sg, self.ctx, self.pctx = s["plant"], s["sg"], s["ctx"], s["pctx"]
        pl, hand = self.plant, s["hand"]
        self.h, self.Kp, self.b = P.cfg["h"], P.cfg["Kp"], P.cfg["hinge_damping"]
        self.tol = P.cfg["contact_detection_tolerance"]
        self.kappa = P.cfg["kappa"]
        self.eps_sel = eps_sel
        body = pl.GetBodyByName("object", s["obj"])
        self.floating = body.is_floating_base_body()
        if self.floating:     # free sphere / rod: v_o = [w_WB (world), v_WB], q_o = [quaternion wxyz, p]
            obj_v = list(range(body.floating_velocities_start_in_v(), body.floating_velocities_start_in_v() + 6))
        else:                 # hinge / planar systems: object joints in scene.OBJECT_JOINTS order
            names = [n for n in ("object_x", "object_y", scene.OBJECT_JOINT) if pl.HasJointNamed(n, s["obj"])]
            obj_v = [pl.GetJointByName(n, s["obj"]).velocity_start() for n in names]
        self.v_idx = np.array([pl.GetJointByName(j, hand).velocity_start() for j in scene.HAND_JOINTS] + obj_v)
        self.nv = len(self.v_idx)
        self.NU = scene.NU
        self.sgctx = self.sg.GetMyContextFromRoot(self.ctx)

    # ------------------------------------------------------------------ problem data
    def data(self, x, q_cmd):
        scene.set_x(self.P.s, x)
        pl, h = self.plant, self.h
        qo = self.sg.get_query_output_port().Eval(self.sgctx)
        insp = qo.inspector()
        sdps = qo.ComputeSignedDistancePairwiseClosestPoints(self.tol)
        G, phi, mu, info = [], [], [], []
        W = pl.world_frame()
        for sdp in sdps:
            bA = pl.GetBodyFromFrameId(insp.GetFrameId(sdp.id_A))
            bB = pl.GetBodyFromFrameId(insp.GetFrameId(sdp.id_B))
            pA = insp.GetPoseInFrame(sdp.id_A) @ sdp.p_ACa
            pB = insp.GetPoseInFrame(sdp.id_B) @ sdp.p_BCb
            Jc = (pl.CalcJacobianTranslationalVelocity(self.pctx, JacobianWrtVariable.kV, bA.body_frame(), pA, W, W)
                  - pl.CalcJacobianTranslationalVelocity(self.pctx, JacobianWrtVariable.kV, bB.body_frame(), pB, W, W))
            Jc = Jc[:, self.v_idx]
            n = np.asarray(sdp.nhat_BA_W).ravel()
            T = RotationMatrix.MakeFromOneVector(n, 2).matrix()[:, :2]
            m_i = self._mu(insp, sdp.id_A, sdp.id_B)
            G += [n @ Jc / m_i, T[:, 0] @ Jc, T[:, 1] @ Jc]
            phi.append(sdp.distance)
            mu.append(m_i)
            info.append(dict(A=bA.name(), B=bB.name(), n=n, T=T,
                             p=pl.CalcPointsPositions(self.pctx, bA.body_frame(), pA.reshape(3, 1), W).ravel()))
        G = np.array(G).reshape(-1, self.nv)
        M = pl.CalcMassMatrix(self.pctx)[np.ix_(self.v_idx, self.v_idx)]
        Mu = M[self.NU:, self.NU:]
        Q = np.zeros((self.nv, self.nv))
        Q[:self.NU, :self.NU] = self.Kp * h * h * np.eye(self.NU)
        Q[self.NU:, self.NU:] = Mu * self.b * h / Mu.diagonal().max()
        tau = np.zeros(self.nv)
        tau[:self.NU] = self.Kp * (q_cmd - x[:self.NU]) * h
        tau[self.NU:] = pl.CalcGravityGeneralizedForces(self.pctx)[self.v_idx[self.NU:]] * h
        return Q, tau, G, np.array(phi), np.array(mu), info

    _mu_cache = {}

    def _mu(self, insp, a, b):
        key = (a, b)
        if key not in self._mu_cache:
            from pydrake.multibody.plant import CalcContactFrictionFromSurfaceProperties
            fa = insp.GetProximityProperties(a).GetProperty("material", "coulomb_friction")
            fb = insp.GetProximityProperties(b).GetProperty("material", "coulomb_friction")
            self._mu_cache[key] = CalcContactFrictionFromSurfaceProperties(fa, fb).static_friction()
        return self._mu_cache[key]

    # ------------------------------------------------------------------ step
    def integrate(self, x, v):
        h, NU = self.h, self.NU
        xn = x.copy()
        xn[:NU] += h * v[:NU]
        if not self.floating:
            xn[NU:] += h * v[NU:]
            return xn
        Qt = x[NU:NU + 4]
        w = v[NU:NU + 3]
        E = np.zeros((4, 3))
        E[0] = -Qt[1:]
        E[1:] = Qt[0] * np.eye(3) - np.array([[0, -Qt[3], Qt[2]], [Qt[3], 0, -Qt[1]], [-Qt[2], Qt[1], 0]])
        Qn = Qt + h * 0.5 * E @ w
        xn[NU:NU + 4] = Qn / np.linalg.norm(Qn)
        xn[NU + 4:NU + 7] += h * v[NU + 3:NU + 6]
        return xn

    def step(self, x, u, model="cqdc", kappa=None, exact=False, iters=40, tol=1e-5, full=False):
        """One step; u = joint target relative to the current hand joints (as ccp.step). Returns x_next and,
        if full, a dict with per-contact phi, force on the hand body [N] (world), names, fixed-point iters."""
        kap = None if (exact or model == "exact") else (self.kappa if kappa is None else kappa)
        q_cmd = x[:self.NU] + u
        Q, tau, G, phi, mu, info = self.data(x, q_cmd)
        h = self.h
        if model in ("cqdc", "exact"):
            v, lam, _ = socp.solve(Q, tau, G, phi, mu, h, kap)
            fp = dict(iters=1, res=[], converged=True)
        elif model in ("desaxce", "selective"):
            mask = None if model == "desaxce" else (phi > self.eps_sel)
            v, lam, fp = socp.solve_desaxce(Q, tau, G, phi, mu, h, kap, iters=iters, tol=tol, mask=mask)
        else:
            raise ValueError(model)
        xn = self.integrate(x, v)
        if not full:
            return xn
        lam = np.atleast_2d(lam)
        F = np.array([(c["n"] * l[0] / m + c["T"] @ l[1:]) / h for c, l, m in zip(info, lam, mu)]) \
            if len(info) else np.zeros((0, 3))
        Fn = np.array([f @ c["n"] for f, c in zip(F, info)])
        return xn, dict(phi=phi, F=F, Fn=Fn, names=[(c["A"], c["B"]) for c in info], v=v,
                        points=[c["p"] for c in info],
                        iters=fp["iters"], res=fp["res"], converged=fp.get("converged", True), disp_t=socp.tangential_disp(G, mu, h, v) if len(mu) else [],
                        disp_n=socp.normal_disp(G, mu, h, v) if len(mu) else [])


def finger_of(body):
    """Allegro link name -> finger index (0 index, 1 middle, 2 ring, 3 thumb), None for non-finger bodies."""
    if not body.startswith("link_"):
        return None
    return int(body.split("_")[1]) // 4


def law(Q, tau, G, phi, mu, h, i, v_ref=None, dofs=None):
    """Boundary-layer law for contact i (derivation.md, Prop. 2):
        F_n = (mu |D_t| - phi - D_n)_+ / (w' C w),   w = (1, -mu s),  s = D_t/|D_t|
    D = h Ghat v_ref (free displacement of the contact; v_ref = Q^-1 tau if None, i.e. all contacts removed),
    C = h^2 Ghat Q^-1 Ghat' (3x3 relative compliance; with dofs, only those columns of Ghat in the contact frame, [m/N]), Ghat rows = [n'Jc, t1'Jc, t2'Jc]."""
    Gi = G.reshape(len(mu), 3, -1)[i].copy()
    Gi[0] *= mu[i]
    Qi = np.linalg.inv(Q)
    v = Qi @ tau if v_ref is None else v_ref
    D = h * Gi @ v
    Gc = Gi if dofs is None else Gi * np.isin(np.arange(Gi.shape[1]), dofs)[None, :]
    C = h * h * Gc @ Qi @ Gc.T        # dofs given: compliance of those dofs only (e.g. the finger, object held fixed)
    Dt = np.linalg.norm(D[1:])
    s = D[1:] / max(Dt, 1e-12)
    w = np.r_[1.0, -mu[i] * s]
    num = mu[i] * Dt - phi[i] - D[0]
    return max(num, 0.0) / (w @ C @ w), dict(D_n=D[0], D_t=Dt, c_eff=w @ C @ w, margin=phi[i] + D[0] - mu[i] * Dt)
