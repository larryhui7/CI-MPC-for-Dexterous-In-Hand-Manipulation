"""Candidate D (and its variants): plan with a CORRECTED forward model while keeping qsim's CQDC derivatives.

`use_forward(P, spec)` replaces ccp.step (used by mpc.rollout, mpc.box_ddp, common.rollout_diag and sim.run's
planner) for the duration of a `with` block:
  * the next state (and the contact list, for plan forces) comes from the replica (allegro.Replica) with the
    chosen contact model — recomputed by the coupled solve, never edited after the fact;
  * if grad=True, f_x and f_u come from qsim's own CQDC (kappa = spec["grad_kappa"]) at the same (x, u).
spec: dict(model="selective"|"desaxce"|"cqdc"|"exact", kappa=..., exact=bool, grad_kappa=...)
spec None -> plain qsim (baseline).
"""
import contextlib

import numpy as np

import allegro
import ccp

_ORIG = ccp.step
_REPLICA = {}


def replica(P):
    key = id(P)
    if key not in _REPLICA:
        _REPLICA[key] = allegro.Replica(P)
    return _REPLICA[key]


def contact_list(info):
    """ccp.contact_list format from replica info: hand-object pairs, force on the OBJECT."""
    out = []
    for (a, b), F, phi, c in zip(info["names"], info["F"], info["phi"], info.get("points", [None] * len(info["phi"]))):
        if "object" not in (a, b):
            continue
        f_obj = F if a == "object" else -F          # info F = force on body A
        out.append(dict(body=b if a == "object" else a, phi=phi, f=f_obj, p=c))
    return out


@contextlib.contextmanager
def use_forward(P, spec):
    if spec is None:
        yield
        return
    R = replica(P)
    stats = dict(calls=0, fp_iters=0)

    def step(m, x, u, grad=False, contacts=False, kappa=None, exact=False):
        kw = dict(model=spec["model"], kappa=spec.get("kappa", kappa), exact=spec.get("exact", False) or exact)
        xn, info = R.step(np.asarray(x, float), np.asarray(u, float), full=True, **kw)
        stats["calls"] += 1
        stats["fp_iters"] += info["iters"]
        out = [xn]
        if grad:
            _, A, B = _ORIG(m, x, u, grad=True, kappa=spec.get("grad_kappa"))
            if spec.get("grad") == "fd_u":
                # consistent input derivative: central differences of the SAME corrected forward model;
                # object/state columns of f_x still from qsim (hand columns: A_hand + B, as ccp.step builds it)
                eps = 1e-4
                Bf = B.copy()            # a column whose perturbed solve fails keeps qsim's derivative
                for j in range(B.shape[1]):
                    d = np.zeros(B.shape[1])
                    d[j] = eps
                    try:
                        Bf[:, j] = (R.step(np.asarray(x, float), np.asarray(u, float) + d, **kw)
                                    - R.step(np.asarray(x, float), np.asarray(u, float) - d, **kw)) / (2 * eps)
                    except RuntimeError:
                        stats["fd_fallback"] = stats.get("fd_fallback", 0) + 1
                A = A.copy()
                A[:, :B.shape[1]] += Bf - B
                B = Bf
            out += [A, B]
        if contacts:
            out.append(contact_list(info))
        return out[0] if len(out) == 1 else tuple(out)

    ccp.step = step
    try:
        yield stats
    finally:
        ccp.step = _ORIG
