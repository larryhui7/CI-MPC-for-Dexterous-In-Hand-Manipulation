"""Generic quasi-dynamic contact solve used by qsim's CQDC, re-implemented in numpy so that the contact
model can be changed (qsim's C++ is not modified).

qsim (quasistatic_simulator.cc, ForwardSocp / ForwardLogIcecream; contact_jacobian_calculator.cc):
    min_v  1/2 v'Qv - tau_h'v     s.t.  w_i = G_i v + [e_i, 0, 0] in L (Lorentz cone: w0 >= |w_t|)
    G_i = [n_i' Jc_i / mu_i ; t1_i' Jc_i ; t2_i' Jc_i],   e_i = phi_i / (mu_i h)
i.e.  phi_i + h n_i'Jc_i v  >=  mu_i h |T_i' Jc_i v|            (Anitescu's relaxation)
Log-barrier (kLogIcecream):  min_v kappa (1/2 v'Qv - tau_h'v) - sum_i log(w0_i^2 - |w_t,i|^2), solved by
Newton with kappa continuation 1, 2, 4, ..., kappa (SolveMultipleNewtonSteps), Newton decrement/2 < 1e-12,
Armijo back-tracking (alpha 0.4, beta 0.5).  Contact impulse (implicit dual): lambda_i = 2/(kappa d_i) (w0, -w1, -w2),
d_i = w0^2 - |w_t|^2; contact force on the hand body A: (n lambda0 / mu + T lambda_t) / h.

Corrections (all recompute the coupled solve; nothing is zeroed after the fact):
  shift s_i >= 0 added to the gap:  e_i = (phi_i + s_i) / (mu_i h).
  De Saxce / Acary-Cadoux-Lemarechal-Malick fixed point:  s_i = mu_i h |T_i'Jc_i v|  (v from the previous solve).
  At a fixed point the cone constraint reads  phi_i + h n_i'Jc_i v >= 0  plus Coulomb friction with maximal
  dissipation (the classical result; see derivation.md and literature_review.md).
"""
import numpy as np

ALPHA, BETA, TOL, LS_MAX, NEWTON_MAX = 0.4, 0.5, 1e-12, 50, 100


class SolveError(RuntimeError):
    pass


def _w(G, e, v):
    w = (G @ v).reshape(-1, 3)
    w[:, 0] += e
    return w


def _f(Q, b, G, e, kappa, v):
    w = _w(G, e, v)
    d = w[:, 0] ** 2 - (w[:, 1:] ** 2).sum(1)
    if np.any(w[:, 0] <= 0) or np.any(d <= 0):
        return np.inf
    return kappa * (0.5 * v @ Q @ v + b @ v) - np.log(d).sum()


def _grad_hess(Q, b, G, e, kappa, v):
    """Gradient / Hessian of kappa(1/2 v'Qv + b'v) - sum log d_i, d_i = w0^2 - |wt|^2 (qsim CalcGradientAndHessian)."""
    n_c = len(e)
    w = _w(G, e, v)
    d = w[:, 0] ** 2 - (w[:, 1:] ** 2).sum(1)
    wb = w.copy()
    wb[:, 1:] *= -1
    G3 = G.reshape(n_c, 3, -1)
    Df = kappa * (Q @ v + b) - np.einsum("ijk,ij->k", G3, (2 / d)[:, None] * wb)
    # f_i = -log d_i:  grad_w = -2 wb/d,  hess_w = 4 wb wb'/d^2 + 2 A/d,  A = diag(-1, 1, 1)
    # (qsim writes the same with d_qsim = -d)
    A = np.array([-1.0, 1.0, 1.0])
    GtW = np.einsum("ijk,ij->ik", G3, wb)                        # (n_c, n_v) = G_i' wb_i
    H = kappa * Q + np.einsum("ik,il->kl", GtW * (4 / d ** 2)[:, None], GtW) \
        + np.einsum("ijk,ijl->kl", G3 * (2 / d)[:, None, None] * A[None, :, None], G3)
    return Df, H


def phase_one(G, e):
    """A strictly feasible v (qsim solves an SOCP; here: maximise the cone margin with Clarabel)."""
    from pydrake.solvers import ClarabelSolver, MathematicalProgram
    n_c, n_v = len(e), G.shape[1]
    if n_c == 0:
        return np.zeros(n_v)
    v0 = np.zeros(n_v)
    if np.all(_w(G, e, v0)[:, 0] > np.linalg.norm(_w(G, e, v0)[:, 1:], axis=1) + 1e-12):
        return v0
    prog = MathematicalProgram()
    vs = prog.NewContinuousVariables(n_v + 1)
    prog.AddLinearCost(-vs[-1])
    G3 = G.reshape(n_c, 3, -1)
    for i in range(n_c):
        A = np.zeros((3, n_v + 1))
        A[:, :n_v] = G3[i]
        A[0, -1] = -1.0
        prog.AddLorentzConeConstraint(A, np.array([e[i], 0, 0]), vs)
    prog.AddBoundingBoxConstraint(-1, 1, vs[:n_v])
    prog.AddBoundingBoxConstraint(-1e3, 1.0, vs[-1])
    r = ClarabelSolver().Solve(prog)
    if not r.is_success() or r.GetSolution(vs)[-1] <= 0:
        raise SolveError("phase one: no strictly feasible point")
    return r.GetSolution(vs)[:n_v]


def newton(Q, b, G, e, kappa, v):
    for _ in range(NEWTON_MAX):
        Df, H = _grad_hess(Q, b, G, e, kappa, v)
        try:
            L = np.linalg.cholesky(H)
        except np.linalg.LinAlgError as ex:
            raise SolveError(f"Hessian not PD (kappa {kappa})") from ex
        dv = -np.linalg.solve(L.T, np.linalg.solve(L, Df))
        lam2 = -Df @ dv
        if lam2 / 2 < TOL:
            return v, H
        f0, t = _f(Q, b, G, e, kappa, v), 1.0
        for _ in range(LS_MAX):
            if _f(Q, b, G, e, kappa, v + t * dv) < f0 + ALPHA * t * Df @ dv:
                break
            t *= BETA
        else:
            raise SolveError(f"line search failed (kappa {kappa})")
        v = v + t * dv
    raise SolveError(f"Newton did not converge (kappa {kappa})")


def solve_logbarrier(Q, tau_h, G, e, kappa, v0=None):
    """qsim's kLogIcecream forward solve (same continuation, tolerances, line search). Returns v, lambdas, H."""
    b = -tau_h
    v = phase_one(G, e) if v0 is None else v0
    k = 1.0
    while True:
        v, H = newton(Q, b, G, e, k, v)
        if k >= kappa:
            break
        k = min(kappa, 2 * k)
    w = _w(G, e, v)
    d = w[:, 0] ** 2 - (w[:, 1:] ** 2).sum(1)
    lam = (2 / (kappa * d))[:, None] * np.c_[w[:, 0], -w[:, 1:]]
    return v, lam, H


def solve_exact(Q, tau_h, G, e):
    """Unsmoothed SOCP (qsim kSocpMp), Clarabel. Returns v and cone duals (impulses)."""
    from pydrake.solvers import ClarabelSolver, MathematicalProgram
    n_c, n_v = len(e), Q.shape[0]
    prog = MathematicalProgram()
    v = prog.NewContinuousVariables(n_v)
    prog.AddQuadraticCost(Q, -tau_h, v, True)
    G3 = G.reshape(n_c, 3, -1)
    cons = [prog.AddLorentzConeConstraint(G3[i], np.array([e[i], 0, 0]), v) for i in range(n_c)]
    r = ClarabelSolver().Solve(prog)
    if not r.is_success():
        raise SolveError("exact SOCP failed")
    lam = np.array([r.GetDualSolution(c) for c in cons]).reshape(n_c, 3) if n_c else np.zeros((0, 3))
    return r.GetSolution(v), lam


def solve(Q, tau_h, G, phi, mu, h, kappa=None, shift=None, v0=None):
    """One solve with optional gap shift s (per contact). kappa None -> exact SOCP."""
    s = np.zeros(len(phi)) if shift is None else shift
    e = (phi + s) / (mu * h)
    if kappa is None:
        v, lam = solve_exact(Q, tau_h, G, e)
        return v, lam, None
    return solve_logbarrier(Q, tau_h, G, e, kappa, v0)


def tangential_disp(G, mu, h, v):
    """|T_i' Jc_i v| h per contact (G rows 1, 2 are T' Jc)."""
    G3 = G.reshape(len(mu), 3, -1)
    return h * np.linalg.norm(np.einsum("ijk,k->ij", G3[:, 1:, :], v), axis=1)


def normal_disp(G, mu, h, v):
    G3 = G.reshape(len(mu), 3, -1)
    return h * mu * (G3[:, 0, :] @ v)


def solve_desaxce(Q, tau_h, G, phi, mu, h, kappa=None, iters=40, tol=1e-5, mask=None, v0=None, m=5):
    """Fixed point s = F(s), F(s) = mu h |T'Jc v(s)| (De Saxce correction; Acary et al. 2011, Sec. 3.3 and 6).
    Plain successive approximation s <- F(s) can cycle or converge slowly (Acary et al. say so); we use Anderson
    acceleration (memory m, iterates projected onto s >= 0). mask: contacts the shift is applied to (None = all).
    Every iterate is a full coupled convex solve. Returns v, lam, info(iters, residual history [m], s, converged)."""
    s = np.zeros(len(phi))
    S, Fh, hist = [], [], []
    v = lam = H = None
    for it in range(iters):
        v, lam, H = solve(Q, tau_h, G, phi, mu, h, kappa, s, v0 if it == 0 else None)
        g = mu * tangential_disp(G, mu, h, v) if len(s) else s
        if mask is not None:
            g = np.where(mask, g, 0.0)
        f = g - s
        r = float(np.max(np.abs(f))) if len(s) else 0.0
        hist.append(r)
        if r < tol:
            break
        S.append(s.copy())
        Fh.append(f.copy())
        S, Fh = S[-m:], Fh[-m:]
        if len(Fh) > 1:
            dF = np.array([Fh[i + 1] - Fh[i] for i in range(len(Fh) - 1)]).T
            dX = np.array([(S[i + 1] + Fh[i + 1]) - (S[i] + Fh[i]) for i in range(len(Fh) - 1)]).T
            gam = np.linalg.lstsq(dF, f, rcond=None)[0]
            s = s + f - dX @ gam
        else:
            s = s + f
        s = np.maximum(s, 0.0)
        if mask is not None:
            s = np.where(mask, s, 0.0)
    return v, lam, dict(iters=len(hist), res=hist, s=s, H=H, converged=bool(hist and hist[-1] < tol))
