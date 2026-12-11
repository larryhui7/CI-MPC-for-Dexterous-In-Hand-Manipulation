import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
import ccp
import scene


def make_costs(cfg, q_r_ref, q_o_ref):
    """q_o_ref: object reference per stage, shape (N + 1, n_o) or (N + 1,) for a
    scalar q_o, i.e. the reference trajectory q_o,ref(t_i) over the horizon
    (index N = terminal). q_o = x[scene.NU:]: yaw (RotZ) or quaternion + position (Free).
    W_o, W_r may be scalars or per-coordinate diagonals."""
    q_o_ref = np.asarray(q_o_ref, float)
    q_o_ref = q_o_ref.reshape(len(q_o_ref), -1)
    # weight matrices
    W_o, W_r, W_u = cfg["w_obj"], cfg["w_posture"], cfg["w_u"]
    W_r_f = W_r * cfg["w_posture_terminal_scale"]  # terminal weight

    def stage(x, u, i, terminal=False):
        W_r_i = W_r_f if terminal else W_r
        NR = scene.NU  # number of joints in the hand = first NR entries of x
        q_r, q_o = x[:NR], x[NR:]
        e_o = q_o - q_o_ref[i]
        e_r = q_r - q_r_ref
        C_o = e_o @ (W_o * e_o)  # Eq.(4)
        C_r = W_r_i * e_r @ e_r  # Eq.(4)
        # deriv. of l(x,u) w.r.t. to x
        l_x = np.concatenate([2 * W_r_i * e_r, 2 * W_o * e_o])
        # 2nd deriv. of l(x,u) w.r.t. to x
        l_xx = np.diag(np.concatenate([2 * W_r_i * np.ones(NR), 2 * W_o * np.ones(len(q_o))]))
        if terminal:
            l_f = C_o + C_r  # Eq.(3)
            return l_f, l_x, l_xx
        C_u = W_u * u @ u  # Eq.(5)
        l = C_o + C_r + C_u  # Eq.(3)
        l_u = 2 * W_u * u  # deriv. of l(x,u) w.r.t. to u
        l_uu = 2 * W_u * np.eye(len(u))  # 2nd deriv. of l(x,u) w.r.t. to u
        return l, l_x, l_xx, l_u, l_uu

    return stage


def input_bounds(cfg, x, q_lo, q_hi):
    """box [min_u, max_u] on the joint increments u at state x, per joint:
    |u| <= u_max (jiang's step limit) and q_r + u inside the joint limits [q_lo, q_hi] (ours).
    used by box-DDP's QP (backward pass) and to clip u in rollouts"""
    q_r = x[:scene.NU]  # current hand joint angles
    min_u = np.maximum(-cfg["u_max"], q_lo - q_r)  # can't step more than u_max down, or below q_lo
    max_u = np.minimum(cfg["u_max"], q_hi - q_r)  # can't step more than u_max up, or above q_hi
    return np.minimum(min_u, max_u), max_u  # cap min_u at max_u so the box is never empty (joint already far outside its limits)


def rollout(m, x0, U, cost, cfg=None, q_lim=None, X_ref=None, K=None,
            k_ff=None, alpha=1.0):
    """simulate the planning model forward over the horizon from x0 with inputs U and add up the cost.
    two uses: 1) first rollout (K=None): just apply U.
    2) forward pass (K given): DDP's line search Tassa Eq. (7b)
    if q_lim is given, each u_i is clipped into input_bounds (step limit + joint limits) before it's applied.

    inputs:
      m        model handle from ccp.make_model
      x0       start state [hand joints, obj]
      U        (N, NU) input sequence (joint increments)
      cost     stage cost
      cfg, q_lim     config (u_max) and joint limits (q_lo, q_hi); both needed for clipping
      X_ref    (N+1, n_x) previous trajectory the feedback K acts around
      K        (N, NU, n_x) feedback gains from the backward pass
      k_ff     (N, NU) feedforward update from the backward pass
      alpha    line-search step size in (0, 1]
    outputs:
      X        predicted traj.(N+1, n_x) states x_0 .. x_N
      U        (N, NU) inputs actually applied 
      total_cost  total cost: sum of stage costs + terminal cost, Jiang Eq. (1)"""

    N = len(U) #horizon length = 10 
    X = np.zeros((N + 1, len(x0)))
    X[0] = x0  # Tassa et. al. Eq.(7a)
    U = U.copy()
    total_cost = 0.0 
    for i in range(N):
        if K is not None: #i.e. forward pass only
            # Tassa et. al. Eq.(7b) line search 
            U[i] = U[i] + alpha * k_ff[i] + K[i] @ (X[i] - X_ref[i])
            # alpha * k_ff[i]: the change the backward pass suggested, scaled by the line-search step α;
            # K[i] @ (X[i] - X_ref[i]): feedback. If traj has drifted from the old one, adjust the input to compensate.
        if q_lim is not None:
            # Tassa Eq. (9) ONLY for feasibility; K and k come from box QP.
            U[i] = np.clip(U[i], *input_bounds(cfg, X[i], *q_lim))
        X[i + 1] = ccp.step(m, X[i], U[i])  # Tassa et. al. Eq.(7c). sim 0.1s of planning model cqdc solve to get next state
        total_cost += cost(X[i], U[i], i)[0]  # Jiang et. al. Eq.(3) stage cost
    total_cost += cost(X[N], None, N, terminal=True)[0]  # terminal cost
    return X, U, total_cost


def box_qp(H, g, min_du, max_du, du0, max_iter=100, min_grad=1e-10, armijo=0.1):
    """projected-Newton box QP (Tassa et. al. Appendix I, Alg. 1): min_du g'du + 1/2 du'H du s.t. min_du <= du <= max_du.
    best change du to one step's input that keeps u inside input_bounds; called by backward_pass with H = Q_uu, g = Q_u.
    returns (du -> k_ff[i], free = joints not stuck at a bound (only these get K), chol = Cholesky of H on free joints),
    or None if H on the free joints is not positive definite (backward_pass then raises mu)"""
    du = np.clip(du0, min_du, max_du)  # warm start (k from the next horizon step), moved inside the box
    free = np.ones(len(du), bool)  # start with every joint free
    chol = None #cholesky decomp faster than LU and we dont invert Q matrix 
    value = du @ g + 0.5 * du @ H @ du  # QP cost at the current du, Tassa Eq. (14a)
    for _ in range(max_iter):  # Tassa Alg. 1
        grad = g + H @ du  # grad of QP cost at du
        # clamped = at a bound with the gradient pushing further out. Tassa Alg. 1 step 1, Eq. (15)
        clamped = ((du <= min_du) & (grad > 0)) | ((du >= max_du) & (grad < 0))
        new_free = ~clamped  # the joints we still optimise
        if not new_free.any():  # every joint is stuck at a bound: nothing left to optimise, no feedback gains
            return du, new_free, None
        if chol is None or (new_free != free).any():  # factor H on the free joints, only when the free set changed
            try:
                chol = cho_factor(H[np.ix_(new_free, new_free)])  # Tassa Eq. (16)
            except np.linalg.LinAlgError:  # H not positive definite on the free joints
                return None
        free = new_free
        if np.linalg.norm(grad[free]) < min_grad:  # free gradient ~0: converged. Tassa Alg. 1 step 3
            break
        # Newton step on the free joints with the clamped ones held fixed. Tassa Alg. 1 step 2, Eqs. (16)-(17)
        g_free = g[free] + H[np.ix_(free, ~free)] @ du[~free]  # free gradient including the clamped joints' effect
        search = np.zeros_like(du)  # clamped joints don't move
        search[free] = -cho_solve(chol, g_free) - du[free]  # from current du to the Newton solution
        sdotg = search @ grad  # slope of the cost along the search direction (< 0 = downhill)
        if sdotg >= -1e-16:  # not a descent direction: can't improve, stop
            break
        step = 1.0  #backtracking line search, Tassa Alg. 1 step 4
        while True:
            du_c = np.clip(du + step * search, min_du, max_du)  # candidate, projected back into the box, Tassa Eq. (18)
            value_c = du_c @ g + 0.5 * du_c @ H @ du_c  # QP cost at the candidate, Tassa Eq. (14a)
            # accept if the actual decrease is at least armijo (10%) of the predicted step * sdotg, Tassa Eq. (19)
            if (value_c - value) / (step * sdotg) >= armijo:
                break
            step *= 0.6  # not enough decrease: shorter step
            if step < 1e-20:  # line search failed: keep the current du
                return du, free, chol
        du, value = du_c, value_c  # take the step
    return du, free, chol


def backward_pass(f_x, f_u, X, U, cost, cfg, q_lim, mu):
    """DDP backward pass, Tassa et. al. Sec. II-B and III-C (f_xx, f_ux, f_uu
    terms of Eq. (4) omitted, as in the CI-MPC paper).
    builds the quadratic model Q of the cost-to-go, solves box_qp for the
    feedforward change k_ff[i] inside input_bounds, then feedback gains K[i] for the free joints only.

    cholesky of Q_uu is computed inside box_qp on its first iteration and again only when
    the free set changes i.e. a joint pos cant be reached, and reused here for K_free = -Q_uu,free^-1 Q_ux,

    returns (k_ff, K, dV), or None if a cholesky fails (Q_uu not positive definite):
    box_ddp then increases the regularization mu and retries."""

    N, nx, nu = len(U), X.shape[1], U.shape[1]
    _, V_x, V_xx = cost(X[N], None, N, terminal=True)  # V_N = l_f(x_N)
    k_ff, K = np.zeros((N, nu)), np.zeros((N, nu, nx))
    # expected cost change [k'Q_u, 1/2 k'Q_uu k], for the line search
    dV = np.zeros(2)
    for i in reversed(range(N)):
        _, l_x, l_xx, l_u, l_uu = cost(X[i], U[i], i)
        Q_x = l_x + f_x[i].T @ V_x  # Eq. (4a)
        Q_u = l_u + f_u[i].T @ V_x  # Eq. (4b)
        Q_xx = l_xx + f_x[i].T @ V_xx @ f_x[i]  # Eq. (4c)
        Q_uu = l_uu + f_u[i].T @ V_xx @ f_u[i]  # Eq. (4e)
        Q_ux = f_u[i].T @ V_xx @ f_x[i]  # Eq. (4d), l_ux = 0
        # Sec. II-D, regularization (on V_xx, Tassa IROS 2012): the regularized
        # Q_uu, Q_ux are used only for the gains k, K; dV and the V update below
        # use the unregularized ones
        V_xx_reg = V_xx + mu * np.eye(nx)
        Q_uu_reg = l_uu + f_u[i].T @ V_xx_reg @ f_u[i]
        Q_ux_reg = f_u[i].T @ V_xx_reg @ f_x[i]
        min_u, max_u = input_bounds(cfg, X[i], *q_lim)
        # Eq. (11): k = argmin Q over du s.t. the box, warm-started from k_{i+1}
        res = box_qp(Q_uu_reg, Q_u, min_u - U[i], max_u - U[i],
                     k_ff[i + 1] if i + 1 < N else np.zeros(nu))
        if res is None:
            return None
        k_ff[i], free, chol = res
        if chol is not None:
            # Sec. III-C: K_f = -Q_uu,f^-1 Q_ux, K_c = 0
            K[i][free] = -cho_solve(chol, Q_ux_reg[free]) # computes feedback gain; clamped get 0
        dV += [k_ff[i] @ Q_u, 0.5 * k_ff[i] @ Q_uu @
               k_ff[i]]  # Eq. (6a), general form
        # Eqs. (6b)-(6c), in the general form valid for any k, K (the box-QP
        # k is not -Q_uu^-1 Q_u, so the simplified (6b)-(6c) do not apply)
        V_x = Q_x + K[i].T @ Q_uu @ k_ff[i] + K[i].T @ Q_u + Q_ux.T @ k_ff[i]
        V_xx = Q_xx + K[i].T @ Q_uu @ K[i] + K[i].T @ Q_ux + Q_ux.T @ K[i]
        V_xx = 0.5 * (V_xx + V_xx.T)  # symmetric part of V_xx
    return k_ff, K, dV


def box_ddp(m, x0, U0, cost, cfg, q_lim, max_iter):
    """control-limited DDP (Tassa 2014) without f_xx, f_xu, f_uu terms, i.e. box-constrained iLQR; solves CI-MPC Eq. (1).
    from x0 and initial guess U0, repeats: linearize along the plan -> backward_pass (k_ff, K) -> forward pass with
    line search over alpha; mu regularizes the backward pass (up on failure, down on success).
    stops on max_iter, a small step, a small relative cost decrease, or mu > mu_max.
    returns (X, U, info): planned states (N+1, n_x), inputs (N, NU), info = dict(costs, iters, reason, log)"""
    mu, mu_min, mu_max, mu_factor = cfg["mu_init"], 1e-6, 1e10, 2.0  # regularization schedule, Tassa Sec. II-D
    alphas = 10.0 ** np.linspace(0, -3, 11)  # line-search step sizes 1 .. 1e-3, tried largest first, Tassa Sec. II-C
    t0 = time.perf_counter() 
    X, U, J = rollout(m, x0, U0, cost, cfg, q_lim)  # nominal traj from the initial guess and its cost J
    costs, reason, n_iter = [J], "max_iter", 0  # cost history, stop reason (default if we run out of iterations)
    log = [dict(it=0, t=time.perf_counter() - t0, J=J, accepted=None, alpha=None, mu=mu, tries=0,
                fails=0)]
    for n_iter in range(1, max_iter + 1):
        f_x, f_u = [], []  # Jacobians of the dynamics along the current plan, Tassa Eq. (4)
        for i in range(len(U)):
            _, A, B = ccp.step(m, X[i], U[i], grad=True)  # jacobians A = f_x, B = f_u at step i (from qsim)
            f_x.append(A)
            f_u.append(B)
        while True:  # backward pass; if a Cholesky fails, raise mu and retry (Tassa Sec. II-B, III-C)
            bp = backward_pass(f_x, f_u, X, U, cost, cfg, q_lim, mu)
            if bp is not None:  # succeeded
                break
            mu = max(mu * mu_factor, mu_min) * 10  # more regularization
            if mu > mu_max:  # can't make Q_uu positive definite: give up, return the current plan
                log.append(dict(it=n_iter, t=time.perf_counter() - t0, J=J, accepted=False, alpha=None,
                                mu=mu, tries=0, fails=0))
                return X, U, dict(costs=costs, iters=n_iter, reason="mu_max (backward)", log=log)
        k_ff, K, dV = bp  # feedforward changes, feedback gains, expected cost change terms
        if np.max(np.abs(k_ff)) < cfg["tol_step"]:  # suggested change is tiny: converged
            reason = "small step"
            log.append(dict(it=n_iter, t=time.perf_counter() - t0, J=J, accepted=False, alpha=None,
                            mu=mu, tries=0, fails=0))
            break
        accepted = False
        tries = fails = 0  # line-search rollouts tried / failed (for the log)
        for alpha in alphas:  # forward pass with line search: biggest step first, Tassa Eq. (7)
            tries += 1
            try:
                Xn, Un, Jn = rollout(m, x0, U, cost, cfg, q_lim,
                                     X_ref=X, K=K, k_ff=k_ff, alpha=alpha)  # candidate plan with step alpha
            except RuntimeError:  # qsim couldn't solve a step of this candidate: try a smaller alpha
                fails += 1
                continue
            expected = -alpha * (dV[0] + alpha * dV[1])  # cost decrease the quadratic model predicts, Tassa Eq. (6a)
            if expected > 0 and (J - Jn) / expected > 1e-4:  # actual decrease is a real fraction of predicted: accept
                accepted = True
                break
        if not accepted:  # no alpha worked: more regularization, retry from the same plan
            mu = max(mu * mu_factor, mu_min) * 10
            log.append(dict(it=n_iter, t=time.perf_counter() - t0, J=J, accepted=False, alpha=None,
                            mu=mu, tries=tries, fails=fails))
            if mu > mu_max:  # regularization maxed out: stop with the current plan
                reason = "mu_max (line search)"
                break
            costs.append(J)  # cost unchanged this iteration
            continue
        mu = mu / mu_factor if mu / mu_factor > mu_min else 0.0  # step accepted: less regularization (0 below mu_min)
        rel = (J - Jn) / max(abs(J), 1e-12)  # relative cost decrease of this iteration
        X, U, J = Xn, Un, Jn  # the candidate becomes the new nominal plan
        costs.append(J)
        log.append(dict(it=n_iter, t=time.perf_counter() - t0, J=J, accepted=True, alpha=float(alpha),
                        mu=mu, tries=tries, fails=fails))
        if rel < cfg["tol_rel_cost"]:  # cost barely improved: converged
            reason = "small cost decrease"
            break
    return X, U, dict(costs=costs, iters=n_iter, reason=reason, log=log)


def mpc_solve(m, x, U_warm, cost, cfg, q_lim, max_iter):
    t = time.perf_counter()
    X, U, info = box_ddp(m, x, U_warm, cost, cfg, q_lim, max_iter)
    info["time"] = time.perf_counter() - t
    return X, U, info


def shift(U):
    """Warm start for the next MPC step: drop u_0, repeat the last input."""
    return np.vstack([U[1:], U[-1:]])
