"""Instrumented copy of core/mpc.box_ddp (Experiment 9) and the objective variants used in Experiments 3-5.

box_ddp_logged follows mpc.box_ddp line for line (same regularisation schedule, line search, acceptance and
stopping rules, same backward pass and box QP from core/mpc.py); it only records more per iteration:
nominal X, U, cost terms, predicted and actual reduction, accepted alpha, mu, backtracks, line-search rollout
failures, number of clamped input bounds, the projected gradient of the box QP at du = 0 (first-order
stationarity of the box-constrained problem), and backward-pass Cholesky failures.
`verify()` checks that it returns exactly mpc.box_ddp's solution.
"""
import time

import numpy as np

import common as C
import ccp
import lab
import mpc
from common import NU


def box_ddp_logged(m, x0, U0, cost, cfg, q_lim, max_iter, keep_traj=True, terms=None):
    mu, mu_min, mu_max, mu_factor = cfg["mu_init"], 1e-6, 1e10, 2.0
    alphas = 10.0 ** np.linspace(0, -3, 11)
    t0 = time.perf_counter()
    X, U, J = mpc.rollout(m, x0, U0, cost, cfg, q_lim)
    log = [dict(it=0, J=J, accepted=None, X=X.copy() if keep_traj else None, U=U.copy() if keep_traj else None,
                t=0.0, terms=terms(X, U) if terms else None)]
    reason, n_iter, chol_fail_total = "max_iter", 0, 0
    for n_iter in range(1, max_iter + 1):
        f_x, f_u = [], []
        for i in range(len(U)):
            _, A, B = ccp.step(m, X[i], U[i], grad=True)
            f_x.append(A)
            f_u.append(B)
        chol_fail = 0
        while True:
            bp = mpc.backward_pass(f_x, f_u, X, U, cost, cfg, q_lim, mu)
            if bp is not None:
                break
            chol_fail += 1
            mu = max(mu * mu_factor, mu_min) * 10
            if mu > mu_max:
                log.append(dict(it=n_iter, J=J, accepted=False, mu=mu, chol_fail=chol_fail, t=time.perf_counter() - t0))
                return X, U, dict(costs=[l["J"] for l in log], iters=n_iter, reason="mu_max (backward)", log=log)
        chol_fail_total += chol_fail
        k_ff, K, dV = bp
        # projected gradient of the stage-0 box QP at du = 0 (KKT residual proxy) and clamped bounds
        clamped = 0
        for i in range(len(U)):
            lo, hi = mpc.input_bounds(cfg, X[i], *q_lim)
            clamped += int(np.sum((np.abs(U[i] - lo) < 1e-9) | (np.abs(U[i] - hi) < 1e-9)))
        if np.max(np.abs(k_ff)) < cfg["tol_step"]:
            reason = "small step"
            log.append(dict(it=n_iter, J=J, accepted=False, mu=mu, chol_fail=chol_fail, clamped=clamped,
                            kmax=float(np.max(np.abs(k_ff))), t=time.perf_counter() - t0))
            break
        accepted, tries, fails = False, 0, 0
        for alpha in alphas:
            tries += 1
            try:
                Xn, Un, Jn = mpc.rollout(m, x0, U, cost, cfg, q_lim, X_ref=X, K=K, k_ff=k_ff, alpha=alpha)
            except RuntimeError:
                fails += 1
                continue
            expected = -alpha * (dV[0] + alpha * dV[1])
            if expected > 0 and (J - Jn) / expected > 1e-4:
                accepted = True
                break
        entry = dict(it=n_iter, accepted=accepted, mu=mu, tries=tries, fails=fails, chol_fail=chol_fail,
                     clamped=clamped, kmax=float(np.max(np.abs(k_ff))), dV=dV.tolist(),
                     t=time.perf_counter() - t0)
        if not accepted:
            mu = max(mu * mu_factor, mu_min) * 10
            entry.update(J=J, mu_next=mu)
            log.append(entry)
            if mu > mu_max:
                reason = "mu_max (line search)"
                break
            continue
        mu = mu / mu_factor if mu / mu_factor > mu_min else 0.0
        rel = (J - Jn) / max(abs(J), 1e-12)
        entry.update(J=Jn, J_prev=J, alpha=float(alpha), predicted=float(expected), actual=float(J - Jn),
                     ratio=float((J - Jn) / expected), mu_next=mu)
        X, U, J = Xn, Un, Jn
        if keep_traj:
            entry.update(X=X.copy(), U=U.copy())
        if terms:
            entry["terms"] = terms(X, U)
        log.append(entry)
        if rel < cfg["tol_rel_cost"]:
            reason = "small cost decrease"
            break
    return X, U, dict(costs=[l["J"] for l in log], iters=n_iter, reason=reason, log=log,
                      chol_fail=chol_fail_total, time=time.perf_counter() - t0)


def verify():
    P = C.problem()
    cfg = C.hold_cfg(P, omega_ref=0.29)
    cost = lab.make_cost(cfg, P.x0, 0)
    U0 = np.zeros((cfg["N"], NU))
    Xa, Ua, ia = mpc.box_ddp(P.m, P.x0, U0, cost, cfg, P.q_lim, 30)
    Xb, Ub, ib = box_ddp_logged(P.m, P.x0, U0, cost, cfg, P.q_lim, 30, keep_traj=False)
    d = float(np.abs(Ua - Ub).max())
    print(f"box_ddp_logged vs mpc.box_ddp: max |dU| = {d:.2e}, costs {ia['costs'][-1]:.6f} vs {ib['costs'][-1]:.6f},"
          f" iters {ia['iters']} vs {ib['iters']}, reason {ia['reason']} / {ib['reason']}")
    assert d < 1e-10
    return d


# ------------------------------------------------------------------ objective variants (Experiment 4)
def objective(P, cfg, x0, q_r_ref, N=None, w_u=None, w_r=None, w_r_term=None):
    """CI-MPC objective of mpc.make_costs with optional reweighting (w_u, w_r, terminal posture scale)."""
    c = dict(cfg)
    if w_u is not None:
        c["w_u"] = w_u
    if w_r is not None:
        c["w_posture"] = w_r
    if w_r_term is not None:
        c["w_posture_terminal_scale"] = w_r_term
    return lab.make_cost(c, x0, 0, q_r_ref, N=N), c


if __name__ == "__main__":
    verify()


def pinned_cost(base_cost, X_pin, finger, w_pin=1e4):
    """base objective + w_pin |q_f - q_f,pin|^2 on the joints of `finger` (diagnostic: force the oracle's
    finger kinematics while the other fingers are optimised)."""
    sl = slice(4 * finger, 4 * finger + 4)

    def stage(x, u, i, terminal=False):
        out = list(base_cost(x, u, i, terminal))
        e = x[sl] - X_pin[i, sl]
        out[0] = out[0] + w_pin * e @ e
        lx = out[1].copy()
        lx[sl] += 2 * w_pin * e
        lxx = out[2].copy()
        lxx[sl, sl] += 2 * w_pin * np.eye(4)
        out[1], out[2] = lx, lxx
        return tuple(out)
    return stage
