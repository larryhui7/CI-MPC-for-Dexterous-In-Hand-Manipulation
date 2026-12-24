"""Model hierarchy M_L / M_M / M_H for the multi-fidelity study (Phase 1).

Every model maps (x, u) -> x_next with u = joint target relative to the current hand joints (qsim semantics),
inputs clipped into mpc.input_bounds exactly as mpc.rollout does.

  L     qsim CQDC, kappa 100 (C++, analytic derivatives)           = the repo planner (M_L)
  L3k   qsim CQDC, kappa 3000 (C++)                                 (M_M: alternative kappa)
  Lx    unsmoothed Anitescu SOCP (Python replica, Clarabel)         (M_L without the barrier)
  Msel  selective De Saxce fixed point, kappa 100 (replica)         (M_M: selective correction)
  M1    one-shot / lagged De Saxce shift, exact (replica, 2 solves) (M_M: single-iteration correction)
  Hk    De Saxce fixed point, kappa 100 (replica)                   (M_H with barrier)
  H     De Saxce fixed point, exact (replica, Anderson, tol 1e-5 m, <= 40 iterations)  = M_H
  A<a>  alpha-homotopy: shift s = a mu h |v_t| at the fixed point (physics_homotopy.py); A0 = Lx, A1 = H

M_H is a corrected quasi-dynamic model, not ground truth. Drake (evaluate.py) is the execution reference M_P.
The replica is the validated re-implementation of contact_boundary_layer/allegro.py (qsim error 1e-9).
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in ("core", "contact_discovery_diagnosis", "contact_boundary_layer"):
    if os.path.join(ROOT, p) not in sys.path:
        sys.path.insert(0, os.path.join(ROOT, p))
import ccp  # noqa: E402
import lab  # noqa: E402
import mpc  # noqa: E402
import scene  # noqa: E402

import allegro  # noqa: E402
import forward  # noqa: E402
import socp  # noqa: E402

scene.use_hand("allegro")
NU = scene.NU          # 16 (Allegro); all benchmarks here use the Allegro hand
_CCP_STEP = ccp.step          # the original C++ step, even if forward.use_forward is active elsewhere

SPECS = {
    "L": dict(kind="qsim", kappa=100.0),
    "L3k": dict(kind="qsim", kappa=3000.0),
    "Lx": dict(kind="rep", model="exact"),
    "Msel": dict(kind="rep", model="selective", kappa=100.0),
    "M1": dict(kind="rep", model="alpha", alpha=1.0, exact=True, iters=2, anderson=False),
    "Hk": dict(kind="rep", model="desaxce", kappa=100.0),
    "H": dict(kind="rep", model="desaxce", exact=True),
}


def spec(name):
    if name in SPECS:
        return SPECS[name]
    if name.startswith("Ak"):           # Ak0.5 -> alpha 0.5, kappa 100 (checked before "A")
        return dict(kind="rep", model="alpha", alpha=float(name[2:]), kappa=100.0)
    if name.startswith("A"):            # A0.5 -> alpha 0.5, exact fixed point
        return dict(kind="rep", model="alpha", alpha=float(name[1:]), exact=True)
    raise KeyError(name)


# ------------------------------------------------------------------ alpha homotopy solver
def solve_alpha(Q, tau_h, G, phi, mu, h, alpha, kappa=None, iters=40, tol=1e-5, anderson=True, m=5):
    """Fixed point s = alpha * mu h |T'Jc v(s)| (alpha = 1: De Saxce / Acary et al.; alpha = 0: Anitescu).
    anderson=False, iters=2: one-shot (lagged) shift from the s = 0 solution."""
    s = np.zeros(len(phi))
    S, Fh, hist = [], [], []
    v = lam = None
    for it in range(iters):
        v, lam, _ = socp.solve(Q, tau_h, G, phi, mu, h, kappa, s)
        g = alpha * mu * socp.tangential_disp(G, mu, h, v) if len(s) else s
        f = g - s
        r = float(np.max(np.abs(f))) if len(s) else 0.0
        hist.append(r)
        if r < tol or alpha == 0.0:
            break
        if not anderson:
            s = np.maximum(s + f, 0.0)
            continue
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
    return v, lam, dict(iters=len(hist), res=hist, s=s, converged=bool(hist and (hist[-1] < tol or alpha == 0.0)))


class Rep(allegro.Replica):
    """allegro.Replica + the alpha-homotopy model."""

    def step(self, x, u, model="cqdc", kappa=None, exact=False, iters=40, tol=1e-5, full=False, alpha=1.0,
             anderson=True):
        if model != "alpha":
            return super().step(x, u, model=model, kappa=kappa, exact=exact, iters=iters, tol=tol, full=full)
        kap = None if exact else (self.kappa if kappa is None else kappa)
        Q, tau, G, phi, mu, info = self.data(x, x[:self.NU] + u)
        v, lam, fp = solve_alpha(Q, tau, G, phi, mu, self.h, alpha, kap, iters=iters, tol=tol, anderson=anderson)
        xn = self.integrate(x, v)
        if not full:
            return xn
        h = self.h
        lam = np.atleast_2d(lam)
        F = np.array([(c["n"] * l[0] / mm + c["T"] @ l[1:]) / h for c, l, mm in zip(info, lam, mu)]) \
            if len(info) else np.zeros((0, 3))
        return xn, dict(phi=phi, F=F, Fn=np.array([f @ c["n"] for f, c in zip(F, info)]),
                        names=[(c["A"], c["B"]) for c in info], points=[c["p"] for c in info], v=v,
                        iters=fp["iters"], res=fp["res"], converged=fp["converged"])


_REP = {}


def rep(P):
    if id(P) not in _REP:
        _REP[id(P)] = Rep(P)
    return _REP[id(P)]


def step(P, name, x, u):
    """One step of model `name`; returns x_next, contact list (ccp format, force on the object), fp iters."""
    sp = spec(name)
    if sp["kind"] == "qsim":
        xn, cl = _CCP_STEP(P.m, x, u, contacts=True, kappa=sp["kappa"])
        return xn, cl, 1
    kw = {k: v for k, v in sp.items() if k not in ("kind",)}
    xn, info = rep(P).step(np.asarray(x, float), np.asarray(u, float), full=True, **kw)
    return xn, forward.contact_list(info), info["iters"]


def rollout(P, name, x0, U=None, Q=None, cfg=None):
    """Roll out model `name` from x0 with inputs U, or with ABSOLUTE joint commands Q (u_k = Q_k - q_k, the
    model-independent candidate representation used for cross-model ranking). Inputs clipped like mpc.rollout.
    Returns dict(X, U applied, F (N, 4, 3) per-finger force on the object, phi (N, 4) start-of-step, ok,
    time, fp_iters)."""
    cfg = cfg or P.cfg
    N = len(U if U is not None else Q)
    X = np.full((N + 1, len(x0)), np.nan)
    X[0] = x0
    Ua = np.zeros((N, NU))
    F = np.zeros((N, 4, 3))
    phi = np.full((N, 4), np.inf)
    t0, fp, ok = time.perf_counter(), 0, True
    for k in range(N):
        u = (U[k] if U is not None else Q[k] - X[k, :NU])
        Ua[k] = np.clip(u, *mpc.input_bounds(cfg, X[k], *P.q_lim))
        try:
            X[k + 1], cl, it = step(P, name, X[k], Ua[k])
        except Exception:      # noqa: BLE001  (solver failure: rollout invalid from here)
            ok = False
            break
        fp += it
        ph, Fk, _ = lab.finger_contacts(cfg, X[k], cl)
        phi[k], F[k] = ph, Fk
    return dict(X=X, U=Ua, F=F, phi=phi, ok=ok, time=time.perf_counter() - t0, fp_iters=fp)


def J_of(cost, X, U):
    """Objective of a trajectory (sum of stage costs + terminal), inf if the rollout failed."""
    if not np.all(np.isfinite(X)):
        return float("inf")
    return float(sum(cost(X[i], U[i], i)[0] for i in range(len(U))) + cost(X[-1], None, len(U), True)[0])


def commands(X, U):
    """Absolute joint command sequence Q_k = q_k + u_k of a rollout."""
    return X[:len(U), :NU] + U


# ------------------------------------------------------------------ planning with a model (forward) + qsim derivatives
import contextlib  # noqa: E402


@contextlib.contextmanager
def use_model(P, name, grad_kappa=100.0):
    """Inside the block, ccp.step (used by mpc.rollout / mpc.box_ddp / sim.run) = forward model `name`
    (replica, re-solved, never post-edited), derivatives f_x, f_u from qsim CQDC at kappa grad_kappa at the same
    (x, u) (contact_boundary_layer candidate D). For qsim models ("L", "L3k") nothing is patched: plan with a
    problem whose qsim model has that kappa."""
    sp = spec(name)
    if sp["kind"] == "qsim":
        yield dict(calls=0, fp=0)
        return
    stats = dict(calls=0, fp=0)

    def stepf(m, x, u, grad=False, contacts=False, kappa=None, exact=False):
        xn, cl, it = step(P, name, np.asarray(x, float), np.asarray(u, float))
        stats["calls"] += 1
        stats["fp"] += it
        out = [xn]
        if grad:
            _, A, Bm = _CCP_STEP(m, x, u, grad=True, kappa=grad_kappa)
            out += [A, Bm]
        if contacts:
            out.append(cl)
        return out[0] if len(out) == 1 else tuple(out)
    old = ccp.step
    ccp.step = stepf
    try:
        yield stats
    finally:
        ccp.step = old
