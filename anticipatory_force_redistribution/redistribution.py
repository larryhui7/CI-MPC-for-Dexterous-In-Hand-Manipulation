"""Redistribution schedules as planning-level functions (no simulator).

The closed-loop versions that were actually tested live in engine.Trial.run (sched = react / wait /
sense / ramp / opt / oracle); this module exposes the same schedule logic on plain arrays so it can be
reused (e.g. inside a CI-MPC step) and unit-tested without Drake.

  endpoints(...)        F_A (all fingers) and F_K (keep set) allocations, as engine does at t_p
  ramp(FA, FK, s)       schedule E: open-loop straight line, s in [0, 1]
  opt_step(...)         schedule F: one re-solve at phase s, released-finger normal capped at (1-s) N_i0
  min_prep_time(...)    T* from reachability.tstar (Prop. 2: one LP), for a given force-rate bound

Evidence (research_assessment.md): in Drake, ramp and opt never differ in success from reactive force
control on nominal transitions (0 / 230 rescues at every T_prep); under actuator lag/delay they save
3 / 540 condition-transition pairs that no reactive controller held. opt was never better than ramp.
"""
import numpy as np

import static_feasibility as sf


def endpoints(pts, normals, c0, m, I, mu, keep, Js=None, tau_avail=None, w_all=None, w_keep=None,
              safety=1.5, f_min=1.0, endpoint_w_prev=10.0):
    """F_A over all contacts and F_K over `keep` (zeros elsewhere), F_K pulled toward F_A[keep] (L1)."""
    n = len(pts)
    Fa, oka, _ = sf.allocate(pts, normals, c0, m, I, mu, Js=Js, tau_avail=tau_avail, w_req=w_all,
                             safety=safety, f_min=f_min)
    k = list(keep)
    Fk, okk, _ = sf.allocate([pts[i] for i in k], [normals[i] for i in k], c0, m, I, mu,
                             Js=None if Js is None else [Js[i] for i in k],
                             tau_avail=tau_avail, w_req=w_keep, safety=safety, f_min=f_min,
                             prev=np.asarray(Fa)[k], w_prev=endpoint_w_prev)
    FA = np.asarray(Fa, float).reshape(n, 3)
    FK = np.zeros((n, 3))
    FK[k] = np.asarray(Fk, float).reshape(len(k), 3)
    return FA, FK, bool(oka and okk)


def ramp(FA, FK, s):
    """Schedule E. By Prop. 1 (convexity) every point of the segment is statically feasible when both
    endpoints are, so the straight line is already optimal for the static constraints."""
    s = float(np.clip(s, 0.0, 1.0))
    return (1.0 - s) * FA + s * FK


def opt_step(pts, normals, c0, m, I, mu, FA, FK, release, s, Js=None, tau_avail=None, w_req=None,
             safety=1.5, f_min=1.0, w_plan=1.0):
    """Schedule F at phase s: re-solve the allocation with the released contacts' normal force capped at
    (1 - s) N_i0 and an L1 pull toward the straight-line plan."""
    plan = ramp(FA, FK, s)
    caps = np.full(len(pts), np.inf)
    for f in release:
        N0 = -FA[f] @ np.asarray(normals[f])
        caps[f] = max((1.0 - s) * max(N0, 0.0), 0.0)
    F, ok, info = sf.allocate(pts, normals, c0, m, I, mu, Js=Js, tau_avail=tau_avail, w_req=w_req,
                              safety=safety, f_min=f_min, caps=caps, prev=plan, w_prev=w_plan)
    return np.asarray(F, float).reshape(len(pts), 3), ok


def min_prep_time(p, n, mu, lam0_beta, release, w, fmax, rate):
    """T* = minimum time to unload `release` at force rate <= `rate` (N/s) — Prop. 2, one LP."""
    import reachability as R
    return R.tstar(p, n, mu, lam0_beta, release, w, fmax, rate)


if __name__ == "__main__":
    FA = np.array([[0, 0, 2.0], [0, 0, 1.0]])
    FK = np.array([[0, 0, 3.0], [0, 0, 0.0]])
    assert np.allclose(ramp(FA, FK, 0.5), [[0, 0, 2.5], [0, 0, 0.5]])
    print("redistribution.py: ramp self-test ok")
