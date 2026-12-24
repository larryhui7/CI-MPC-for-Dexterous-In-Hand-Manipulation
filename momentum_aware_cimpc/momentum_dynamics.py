"""Planning dynamics on the augmented state x = [q_r, q_o, nu_o] (mathematical_formulation.md, Sec. 3-4).

All models are ONE qsim convex contact solve per step (C++, unchanged contact model: Anitescu relaxation,
log barrier kappa, 25 mm detection), through the additive binding `calc_dynamics_with_tau_u`
(qsim_momentum.patch): an extra generalized force tau_u on the object rows of tau_h.

    min_v  1/2 v'Qv - tau_h'v   s.t.  phi_i/h + n_i'J_i v >= mu_i |T_i'J_i v|     (v = [v_r, nu_{k+1}])
    Q   = blockdiag(K_r h^2,  Q_u),        tau_h = [K_r (q_cmd - q_r) h,  tau_h,u]

kind      Q_u                       tau_h,u                                       nu_{k+1} fed back?
"cqdc"    (b_cfg h / m_max) M_u      h g                                           no (original Jiang/Pang)
"mcqdc"   M_u + h D_o               M_u nu_k - h omega x I_W omega + h g           yes (Gamma = I, implicit damping)
"exp"     M_u                       M_u exp(-M_u^-1 D_o h) nu_k - h w x I w + h g  yes (exact free decay)
"gamma"   M_u + h D_o               M_u Gamma nu_k - ... + h g                     yes (Gamma scalar/matrix)
"qdphys"  M_u + h D_o               h g                                           no (Gamma = 0, physical mass)

M_u = blockdiag(R I_B R', m I_3) (Free, world-frame angular velocity first) or I_zz (RotZ hinge).
Damping D_o: RotZ hinge damping b [N m s/rad]; Free: beta * M_u (mass-proportional; Drake default 0).
Q_u is set through qsim's own unactuated_mass_scale: Q_u = (K h^2 / max diag M_u / ums) M_u.

Analytic derivatives (analytical_derivatives.md): qsim's A = dq+/dq, B = dq+/dq_cmd (AutoDiff geometry, held
tau_u fixed), plus  dv*/dtau_h = kappa H^-1  (from the barrier Hessian factorization qsim already holds), plus
the explicit q-dependence of M_u(q) and the gyroscopic term for non-spherical free objects.
"""
import copy

import numpy as np
import qsim_cpp

import common as C

NU = C.NU


def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def E_of(Q):
    """qsim CalcNW2Qdot: quaternion rate = E(Q) omega_W."""
    E = np.zeros((4, 3))
    E[0] = -Q[1:]
    E[1:] = Q[0] * np.eye(3) - skew(Q[1:])
    return 0.5 * E


def dR_dQ(Q):
    """d R(Q) / d Q_i, i = 0..3, for R = (w^2 - |v|^2) I + 2 v v' + 2 w [v]x (raw, unnormalised components)."""
    w, v = Q[0], np.asarray(Q[1:])
    out = [2 * w * np.eye(3) + 2 * skew(v)]
    for j in range(3):
        e = np.zeros(3)
        e[j] = 1.0
        out.append(-2 * v[j] * np.eye(3) + 2 * (np.outer(e, v) + np.outer(v, e)) + 2 * w * skew(e))
    return out


def R_of(Q):
    w, v = Q[0], np.asarray(Q[1:])
    return (w * w - v @ v) * np.eye(3) + 2 * np.outer(v, v) + 2 * w * skew(v)


class Model:
    def __init__(self, P, system, kind="mcqdc", damping=0.0, h=None, kappa=None, gyro=True, gamma=None,
                 exact=False, b_cfg=None, inertia_scale=1.0):
        self.P, self.system, self.kind = P, system, kind
        self.sim = P.m.sim
        self.free = C.is_free(system)
        self.h = P.cfg["h"] if h is None else h
        self.kappa = P.cfg["kappa"] if kappa is None else kappa
        self.Kp = P.cfg["Kp"]
        self.b_cfg = P.cfg["hinge_damping"] if b_cfg is None else b_cfg     # CQDC's numerical damper scale
        self.gyro, self.gamma, self.exact = gyro, gamma, exact
        self.m, self.I_B = C.object_inertia(P)
        if inertia_scale != 1.0:
            # hinge only: for 1-DOF Q_u = Kp h^2 / ums whatever qsim's own inertia is, so any I is consistent.
            # (Free objects: qsim scales its own mass matrix uniformly, so inertia-only changes are refused.)
            assert not C.is_free(system), "inertia-only scaling is supported for the hinge only"
            self.I_B = self.I_B * inertia_scale
        self.nq = NU + (7 if self.free else 1)
        self.nvo = 6 if self.free else 1
        self.nx = self.nq + self.nvo
        self.x_to_q = P.m.x_to_q
        ia, iu = np.asarray(self.sim.get_q_a_indices_into_q()), np.asarray(self.sim.get_q_u_indices_into_q())
        self.iu = iu
        if self.free:
            obj_first = iu[0] < ia.min()
            self.v_u = np.arange(6) + (0 if obj_first else NU)
            self.v_a = ia - (1 if obj_first else 0)
        else:
            self.v_u, self.v_a = iu.copy(), ia.copy()
        self.nv = NU + self.nvo
        # damping: RotZ scalar b; Free mass-proportional beta (D = beta M) given as ("beta", value) or 0
        if self.free:
            self.beta = float(damping[1]) if isinstance(damping, tuple) else float(damping)
        else:
            self.b = float(damping)
        self.params = copy.copy(P.m.params)
        self.params.h = self.h
        self.params.log_barrier_weight = self.kappa
        if exact:
            self.params.forward_mode = qsim_cpp.ForwardDynamicsMode.kSocpMp
        self.n_calls = 0
        self.w_ext = None          # known external generalized force on the object (nvo,), e.g. a planned load

    # ------------------------------------------------------------------ object mass and its derivatives
    def M_u(self, x):
        if not self.free:
            return np.array([[self.I_B[2]]])
        R = R_of(x[NU:NU + 4] / np.linalg.norm(x[NU:NU + 4]))
        M = np.zeros((6, 6))
        M[:3, :3] = R @ np.diag(self.I_B) @ R.T
        M[3:, 3:] = self.m * np.eye(3)
        return M

    def D_u(self, x):
        """Physical damping matrix in v_u coordinates."""
        if not self.free:
            return np.array([[self.b]])
        return self.beta * self.M_u(x)

    def _ums(self, x):
        """qsim unactuated_mass_scale such that Q_u = M_u + h D_u (or M_u for 'exp'); CQDC: Kp h / b_cfg.
        qsim: Q_u = (Kp h^2 / max diag M_qsim / ums) M_qsim."""
        h = self.h
        if self.kind == "cqdc":
            return self.Kp * h / self.b_cfg
        M = self.M_u(x)
        if not self.free:          # 1 DOF: Q_u = Kp h^2 / ums
            Qd = M[0, 0] + (0.0 if self.kind == "exp" else h * self.b)
            return self.Kp * h * h / Qd
        s = 1.0 if self.kind == "exp" else 1.0 + h * self.beta
        return self.Kp * h * h / M.diagonal().max() / s

    def _Gamma(self, x):
        if self.kind in ("cqdc", "qdphys"):
            return np.zeros((self.nvo, self.nvo))
        if self.kind == "mcqdc":
            return np.eye(self.nvo)
        if self.kind == "exp":
            M, D = self.M_u(x), self.D_u(x)
            w, V = np.linalg.eig(-np.linalg.solve(M, D) * self.h)
            return np.real(V @ np.diag(np.exp(w)) @ np.linalg.inv(V))
        if self.kind == "gamma":
            g = np.asarray(self.gamma, float)
            return g * np.eye(self.nvo) if g.ndim == 0 else g
        raise ValueError(self.kind)

    def _omega_hat(self, x, iters=30, tol=1e-13):
        """Implicit torque-free predictor (gyro="implicit"): solve  I_W(q+) w_hat = I_W(q) w_k  with
        q+ = normalize(Q + h E(Q) w_hat) (the same quaternion update qsim applies), by fixed-point iteration.
        Without contact the QP returns v_ang = w_hat, so world angular momentum is conserved exactly
        (discrete Moser-Veselov-type rigid body; not a new integrator)."""
        Q = x[NU:NU + 4] / np.linalg.norm(x[NU:NU + 4])
        w = x[self.nq:self.nq + 3]
        L = R_of(Q) @ np.diag(self.I_B) @ R_of(Q).T @ w
        wh = w.copy()
        for _ in range(iters):
            p = Q + self.h * E_of(Q) @ wh
            Rn = R_of(p / np.linalg.norm(p))
            wn = Rn @ np.diag(1 / self.I_B) @ Rn.T @ L
            if np.abs(wn - wh).max() < tol:
                wh = wn
                break
            wh = wn
        return wh

    def _gyro_mode(self):
        if not (self.free and self.kind not in ("cqdc", "qdphys")) or self.gyro in (False, None, "none"):
            return "none"
        if np.allclose(self.I_B, self.I_B[0]):
            return "none"           # sphere: omega x I omega = 0 and I_W constant
        return "implicit" if self.gyro in (True, "implicit") else "explicit"

    def _tau_u(self, x):
        """Extra generalized force (qsim multiplies by h): (M Gamma nu)/h [ - omega x I_W omega ]."""
        nu = x[self.nq:]
        g = self._gyro_mode()
        if g == "implicit":
            nu = nu.copy()
            nu[:3] = self._omega_hat(x)
        tau = self.M_u(x) @ self._Gamma(x) @ nu / self.h
        if g == "explicit":
            w = nu[:3]
            tau[:3] -= np.cross(w, self.M_u(x)[:3, :3] @ w)
        if self.w_ext is not None:
            tau = tau + np.asarray(self.w_ext, float)
        return tau

    def _omega_hat_jac(self, x):
        """d w_hat / d w_k (3x3) and d w_hat / d Q (3x4) by implicit differentiation of
        F(w_hat, w, Q) = I_W(q+(Q, w_hat)) w_hat - I_W(Q) w = 0."""
        Q = x[NU:NU + 4]
        w = x[self.nq:self.nq + 3]
        wh = self._omega_hat(x)
        IB = np.diag(self.I_B)
        p = Q + self.h * E_of(Q) @ wh
        npn = np.linalg.norm(p)
        qn = p / npn
        Dn = (np.eye(4) - np.outer(qn, qn)) / npn
        Rn, R0 = R_of(qn), R_of(Q)
        dI_n = [dR @ IB @ Rn.T + Rn @ IB @ dR.T for dR in dR_dQ(qn)]
        dI_0 = [dR @ IB @ R0.T + R0 @ IB @ dR.T for dR in dR_dQ(Q)]
        Gq = np.array([dI @ wh for dI in dI_n]).T                      # d(I(q+) w_hat)/d q+   (3x4)
        dqn_dwh = Dn @ (self.h * E_of(Q))
        dEw = 0.5 * np.block([[np.zeros((1, 1)), -wh[None, :]], [wh[:, None], skew(wh)]])
        dqn_dQ = Dn @ (np.eye(4) + self.h * dEw)
        Fw = Rn @ IB @ Rn.T + Gq @ dqn_dwh
        dwh_dw = np.linalg.solve(Fw, R0 @ IB @ R0.T)
        dF_dQ = Gq @ dqn_dQ - np.array([dI @ w for dI in dI_0]).T
        dwh_dQ = -np.linalg.solve(Fw, dF_dQ)
        return wh, dwh_dw, dwh_dQ

    # ------------------------------------------------------------------ integration map and its Jacobians
    def _integ_jac(self, xq, v):
        """Positions after the step as a function of (q, v) (qsim UpdateQdictFromV), in x order:
        returns Iq = d q+/d q (nq x nq) and Iv = d q+/d v (nq x nv, v in qsim order)."""
        h, nq = self.h, self.nq
        Iq, Iv = np.eye(nq), np.zeros((nq, self.nv))
        Iv[np.arange(NU), self.v_a] = h
        if not self.free:
            Iv[NU, self.v_u[0]] = h
            return Iq, Iv
        Q, w = xq[NU:NU + 4], v[self.v_u[:3]]
        p = Q + h * E_of(Q) @ w
        npn = np.linalg.norm(p)
        n = p / npn
        Dn = (np.eye(4) - np.outer(n, n)) / npn
        dEw = 0.5 * np.block([[np.zeros((1, 1)), -w[None, :]], [w[:, None], skew(w)]])
        Iq[NU:NU + 4, NU:NU + 4] = Dn @ (np.eye(4) + h * dEw)
        Iv[NU:NU + 4][:, self.v_u[:3]] = Dn @ (h * E_of(Q))
        Iv[NU + 4:NU + 7][:, self.v_u[3:]] = h * np.eye(3)
        return Iq, Iv

    # ------------------------------------------------------------------ the step
    def step(self, x, u, grad=False, contacts=False, q_cmd=None):
        """x augmented (nx,), u = joint increment (q_cmd = q_r + u) unless q_cmd is given.
        Returns x+ or (x+, f_x, f_u[, contact list]) like ccp.step."""
        x = np.asarray(x, float)
        xq = x[:self.nq]
        qc = x[:NU] + np.asarray(u, float) if q_cmd is None else np.asarray(q_cmd, float)
        p = copy.copy(self.params)
        p.unactuated_mass_scale = self._ums(xq if self.free else x)
        p.gradient_mode = qsim_cpp.GradientMode.kAB if grad else qsim_cpp.GradientMode.kNone
        p.calc_contact_forces = contacts
        q = np.empty(self.nq)
        q[self.x_to_q] = xq
        tau = self._tau_u(x)
        self.n_calls += 1
        qn = self.sim.calc_dynamics_with_tau_u(q, qc, tau, p)[self.x_to_q]
        v = np.asarray(self.sim.get_v_star(), float).copy()
        xn = np.r_[qn, v[self.v_u]]
        out = [xn]
        if grad:
            out += list(self._jacobians(x, v, p))
        if contacts:
            import ccp
            out.append(ccp.contact_list(self.P.m))
        return out[0] if len(out) == 1 else tuple(out)

    def _jacobians(self, x, v, p):
        sim, nq, nx = self.sim, self.nq, self.nx
        A = np.asarray(sim.get_Dq_nextDq())[np.ix_(self.x_to_q, self.x_to_q)]
        B = np.asarray(sim.get_Dq_nextDqa_cmd())[self.x_to_q, :]
        K = np.asarray(sim.get_Dv_nextDtau_h())                  # kappa H^-1 = dv*/dtau_h  (qsim v order)
        Ku = K[:, self.v_u]
        Iq, Iv = self._integ_jac(x[:nq], v)
        Ivp = np.linalg.pinv(Iv)
        dv_dq = Ivp @ (A - Iq)                                  # qsim's A = Iq + Iv dv/dq
        dv_dqc = Ivp @ B
        g = self._gyro_mode()
        nu = x[nq:]
        Gm = self._Gamma(x)
        # d tau_h,u / d nu_k  (tau_h,u = M Gamma nu~ [- h w x I w],  nu~ = nu with w -> w_hat if implicit)
        dtau = self.M_u(x) @ Gm
        nu_t = nu.copy()
        if g == "implicit":
            wh, dwh_dw, dwh_dQ = self._omega_hat_jac(x)
            nu_t[:3] = wh
            Jt = np.eye(self.nvo)
            Jt[:3, :3] = dwh_dw
            dtau = self.M_u(x) @ Gm @ Jt
        elif g == "explicit":
            w = nu[:3]
            Iw = self.M_u(x)[:3, :3]
            dtau[:3, :3] -= self.h * (skew(w) @ Iw - skew(Iw @ w))
        dv_dnu = Ku @ dtau
        # explicit q-dependence of Q_u(q) and tau_h,u(q) (non-spherical free objects; zero for spheres/hinge)
        if self.free and self.kind != "cqdc" and not np.allclose(self.I_B, self.I_B[0]):
            dv_dq_extra = np.zeros((self.nv, nq))
            Qn = x[NU:NU + 4]
            R = R_of(Qn)
            IB = np.diag(self.I_B)
            w_new = v[self.v_u[:3]]
            w_t = (Gm @ nu_t)[:3]
            s = self.Kp * self.h ** 2 / self.M_u(x).diagonal().max() / p.unactuated_mass_scale
            Iw = R @ IB @ R.T
            for i, dR in enumerate(dR_dQ(Qn)):
                dI = dR @ IB @ R.T + R @ IB @ dR.T                # d I_W / d Q_i
                dtau_dq = dI @ w_t                                # d tau_h,u / d Q_i (angular rows)
                if g == "implicit":
                    dtau_dq = dtau_dq + Iw @ Gm[:3, :3] @ dwh_dQ[:, i]
                elif g == "explicit":
                    dtau_dq = dtau_dq - self.h * np.cross(nu[:3], dI @ nu[:3])
                r = s * dI @ w_new - dtau_dq
                dv_dq_extra[:, NU + i] = -Ku[:, :3] @ r
            dv_dq = dv_dq + dv_dq_extra
            A = A + Iv @ dv_dq_extra
        f_x = np.zeros((nx, nx))
        f_x[:nq, :nq] = A
        f_x[:nq, nq:] = Iv @ dv_dnu
        f_x[nq:, :nq] = dv_dq[self.v_u]
        f_x[nq:, nq:] = dv_dnu[self.v_u]
        f_u = np.zeros((nx, NU))
        f_u[:nq] = B
        f_u[nq:] = dv_dqc[self.v_u]
        f_x[:, :NU] += f_u                                      # q_cmd = q_r + u
        return f_x, f_u

    # ------------------------------------------------------------------ helpers
    def rollout_cmd(self, x0, q_cmd_seq):
        """Predict with absolute joint commands q_cmd_seq (K, NU). Returns (K + 1, nx)."""
        X = [np.asarray(x0, float)]
        for qc in q_cmd_seq:
            X.append(self.step(X[-1], None, q_cmd=qc))
        return np.array(X)


def augment(P, system, x_pos, nu=None):
    nvo = C.n_vo(system)
    return np.r_[np.asarray(x_pos, float), np.zeros(nvo) if nu is None else np.asarray(nu, float)]
