"""Box-DDP on the augmented state (Phase 9): the repository's solver (core/mpc.py box_ddp: control-limited iLQR,
Tassa box-QP, Levenberg-Marquardt schedule, line search, stopping rules, warm start by shift) is used UNCHANGED.
Only its forward model is swapped: inside `use_model(model)` ccp.step is the momentum_dynamics.Model step on
x = [q_r, q_o, nu_o]; control u = joint increment, bounds |u| <= u_max and joint limits exactly as before.

Costs: the repository's Eqs. (3)-(5) on the configuration part, padded with zeros on nu_o (matched costs), plus
optional momentum-aware terms (Phase 10):  w_v |nu - nu_ref|^2 per stage, and terminal kinetic energy
w_ke * 1/2 nu' M nu.
"""
import contextlib

import numpy as np

import ccp
import mpc

_ORIG = ccp.step


@contextlib.contextmanager
def use_model(model):
    def step(m, x, u, grad=False, contacts=False, kappa=None, exact=False):
        return model.step(x, u, grad=grad, contacts=contacts)
    ccp.step = step
    try:
        yield
    finally:
        ccp.step = _ORIG


def augment_cost(stage_pos, nq, nvo, w_v=0.0, nu_ref=None, w_ke=0.0, M=None):
    """stage_pos: mpc.make_costs-style stage cost on x[:nq]. nu_ref: (N+1, nvo) or None (= 0)."""
    def stage(x, u, i, terminal=False):
        r = stage_pos(x[:nq], u, i, terminal)
        l, lx, lxx = r[0], r[1], r[2]
        nu = x[nq:]
        e = nu - (0.0 if nu_ref is None else nu_ref[i])
        lx = np.r_[lx, 2 * w_v * e]
        lxx_a = np.zeros((nq + nvo, nq + nvo))
        lxx_a[:nq, :nq] = lxx
        lxx_a[nq:, nq:] = 2 * w_v * np.eye(nvo)
        l = l + w_v * e @ e
        if terminal and w_ke > 0:
            l = l + w_ke * 0.5 * nu @ M @ nu
            lx[nq:] += w_ke * M @ nu
            lxx_a[nq:, nq:] += w_ke * M
        if terminal:
            return l, lx, lxx_a
        return l, lx, lxx_a, r[3], r[4]
    return stage


def solve(model, x, U, cost, cfg, q_lim, iters):
    with use_model(model):
        return mpc.mpc_solve(None, x, U, cost, cfg, q_lim, iters)
