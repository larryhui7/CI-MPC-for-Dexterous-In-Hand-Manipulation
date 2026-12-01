"""04 Trajectory initialization and warm starts.

Question  Does finger gaiting / contact discovery depend on the initial control
          guess, or does DDP find it from uninformative initializations?
Math      DDP converges to a local minimum of the rollout cost J(U) in the basin
          of the initial guess. With smoothing, J is smoother but non-convex
          (release vs push are different basins); the warm start picks the basin.
Hypothesis H1: from an existing grasp the result is insensitive to the guess
          (the smoothed landscape near contact is benign). H2: away from contact
          (gap 10 mm) or at a stroke end, informed guesses (homing / contact
          heuristic / multi-start) matter. H3: in closed loop, the shifted
          previous solution is what makes gait cycles coherent; re-initializing
          every step (zero) degrades gaiting.
Methods   zero; homing (rollout of u = clip(q_nom - q)); shifted previous
          solution (MPC only); random perturbation (sigma = 0.3 u_max, seeds);
          multi-start (zero + homing + 3 random, iteration budget split);
          contact heuristic (close fingers not in contact, push tangentially with
          those in contact). VLM warm starts: not implemented - a VLM has no
          access to the 12-D joint-increment space at 10 Hz and its output would
          be passed through the same DDP; the contact heuristic stands in for
          "semantic" contact-aware guesses (see README).
Controlled same initial states, costs, DDP iteration budget (open loop: 60; MPC:
          20 per step), RotZ sphere, DG-3F-M, planner = plant.

  .venv/bin/python experiments/04_trajectory_initialization/run.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "core"))
import numpy as np

import ccp
import lab
import mpc
import scene

# ============================ PARAMETERS =====================================
N_OPEN = 20                     # open-loop trajectory optimization horizon (2 s)
BUDGET_OPEN = 60                # DDP iterations per method (multi-start: split)
BUDGET_MPC = 20                 # per MPC step (= baseline max_iter_mpc)
STEPS = 80                      # closed loop, 8 s
SIGMA = 0.3                     # random perturbation, fraction of u_max
SEEDS = 5
STARTS = {"grasp": dict(), "gap10": dict(grasp_gap=0.010), "stroke30": "stroke"}
METHODS_OPEN = ["zero", "homing", "random", "multistart", "contact"]
METHODS_MPC = ["shift", "zero", "homing", "random", "multistart", "contact"]
# =============================================================================
OUT = lab.results_dir(__file__)


def start_cfg(name, N):
    spec = STARTS[name]
    if spec == "stroke":  # contacts shifted 30 deg along the rotation (exp. 02)
        base = lab.make_cfg("rotz")
        spec = dict(finger_azimuth=np.asarray(base["finger_azimuth"]) + np.radians(30),
                    grasp_fixed=[{0: f[0]} for f in base["grasp_fixed"]],
                    grasp_ik_guess=[[f[0], -np.radians(30), 1.2, 0.6] for f in base["grasp_fixed"]])
    return lab.make_cfg("rotz", N=N, **spec)


def nominal(cfg):
    """Nominal hand pose = the paper's 1 mm grasp (homing target)."""
    return lab.setup(lab.make_cfg("rotz")).x0[:scene.NU]


def init_controls(P, x, method, U_shift, q_nom, rng):
    """Initial control sequence for one solve."""
    cfg, N, um = P.cfg, P.cfg["N"], P.cfg["u_max"]
    if method == "shift":
        return U_shift
    if method == "zero":
        return np.zeros((N, scene.NU))
    if method == "random":
        return np.clip(U_shift + rng.normal(0, SIGMA * um, U_shift.shape), -um, um)
    U, xi = np.zeros((N, scene.NU)), x.copy()
    sq = [scene.joint_index(j, scene.HAND["squeeze"][j]) for j in scene.FINGERS]
    tg = [scene.joint_index(j, 1) for j in scene.FINGERS]   # joint 2: tangential stroke (exp. 01)
    for i in range(N):
        if method == "homing":
            u = q_nom - xi[:scene.NU]
        else:  # contact heuristic
            phi = scene.tip_contacts(P.s, cfg, xi)[0]
            u = np.zeros(scene.NU)
            for j in scene.FINGERS:
                if phi[j] > cfg["contact_phi"]:
                    u[sq[j]] = 0.5 * um                      # close onto the object
                else:
                    u[tg[j]] = -0.5 * um                     # push along the rotation
        U[i] = np.clip(u, *mpc.input_bounds(cfg, xi, *P.q_lim))
        xi = ccp.step(P.m, xi, U[i])
    return U


def solve(P, x, method, U_shift, cost, budget, q_nom, rng):
    """One solve with `budget` DDP iterations (multi-start: split over starts)."""
    if method != "multistart":
        U0 = init_controls(P, x, method, U_shift, q_nom, rng)
        return mpc.mpc_solve(P.m, x, U0, cost, P.cfg, P.q_lim, budget)
    starts = ["shift", "zero", "homing"] if U_shift is not None and np.any(U_shift) else ["zero", "homing"]
    starts += ["random"] * (5 - len(starts))
    best, total_t, total_it = None, 0.0, 0
    for m_ in starts:
        U0 = init_controls(P, x, m_, U_shift if U_shift is not None else np.zeros((P.cfg["N"], scene.NU)),
                           q_nom, rng)
        X, U, info = mpc.mpc_solve(P.m, x, U0, cost, P.cfg, P.q_lim, max(1, budget // len(starts)))
        total_t += info["time"]
        total_it += info["iters"]
        if best is None or info["costs"][-1] < best[2]["costs"][-1]:
            best = (X, U, info)
    best[2].update(time=total_t, iters=total_it)
    return best


def open_job(args):
    start, method, seed = args
    cfg = start_cfg(start, N_OPEN)
    P = lab.setup(cfg)
    q_nom = nominal(cfg)
    cost = lab.make_cost(cfg, P.x0, 0, q_r_ref=q_nom)
    rng = np.random.default_rng(seed)
    X, U, info = solve(P, P.x0, method, np.zeros((N_OPEN, scene.NU)), cost, BUDGET_OPEN, q_nom, rng)
    g = lab.gait_stats(lab.tip_phi(P, X), cfg["contact_phi"])
    return dict(start=start, method=method, seed=seed, final_cost=info["costs"][-1],
                initial_cost=info["costs"][0], iters=info["iters"], time_s=info["time"],
                converged=info["reason"].startswith("small"), reason=info["reason"],
                yaw_deg=float(np.degrees(X[-1, -1] - X[0, -1])),
                yaw_ref_deg=float(np.degrees(cfg["omega_ref"] * N_OPEN * cfg["h"])),
                fingers_touch=int((g["duty"] > 0).sum()), recontacts=int(g["recontacts"].sum()),
                contact_sequence="".join(
                    "".join(str(int(v)) for v in row) + "|" for row in g["modes"][::4]))


def mpc_job(args):
    start, method, seed = args
    cfg = start_cfg(start, 10)
    P = lab.setup(cfg)
    q_nom = nominal(cfg)
    rng = np.random.default_rng(seed)
    solver = lambda P_, x, U_shift, cost, it: solve(P_, x, method, U_shift, cost,
                                                    BUDGET_MPC if it == cfg["max_iter_mpc"] else it,
                                                    q_nom, rng)
    log = lab.closed_loop(P, STEPS, q_r_ref=q_nom, solver=solver, log_pred=False)
    s = lab.summary(cfg, log)
    s.update(start=start, method=method, seed=seed, final_plan_cost_mean=float(np.mean(log["cost"])))
    return s, dict(phi_tip=log["phi_tip"], t=log["t"], yaw=log["yaw"])


def main():
    thr = lab.make_cfg("rotz")["contact_phi"]
    jobs = [(s, m, sd) for s in STARTS for m in METHODS_OPEN
            for sd in (range(SEEDS) if m in ("random", "multistart") else [0])]
    rows = lab.pmap(open_job, jobs)
    lab.save_csv(os.path.join(OUT, "open_loop_metrics.csv"), rows)
    plt, fig, ax = lab._fig(1, 3, w=16, h=4.2)
    for i, s in enumerate(STARTS):
        for j, m in enumerate(METHODS_OPEN):
            rr = [r for r in rows if r["start"] == s and r["method"] == m]
            xs = np.full(len(rr), j + 0.25 * (i - 1))
            ax[0].scatter(xs, [r["final_cost"] for r in rr], color=lab.SERIES[i], s=16,
                          label=s if j == 0 else None)
            ax[1].scatter(xs, [r["yaw_deg"] / r["yaw_ref_deg"] for r in rr], color=lab.SERIES[i], s=16)
            ax[2].scatter(xs, [r["time_s"] for r in rr], color=lab.SERIES[i], s=16)
    for a, ttl in zip(ax, ("final cost (open-loop TO, N = 20)", "yaw / reference at t = N h",
                           "solve time [s] (same iteration budget)")):
        a.set_xticks(range(len(METHODS_OPEN)), METHODS_OPEN, fontsize=8)
        a.set_title(ttl, loc="left")
    ax[0].set_yscale("log")
    ax[0].legend(fontsize=7)
    lab.finish(fig, os.path.join(OUT, "open_loop_init.png"), plt)

    jobs = [(s, m, sd) for s in ("grasp", "gap10") for m in METHODS_MPC
            for sd in (range(3) if m == "random" else [0])]
    res = lab.pmap(mpc_job, jobs)
    rows = [r for r, _ in res]
    lab.save_csv(os.path.join(OUT, "mpc_metrics.csv"), rows)
    plt, fig, ax = lab._fig(len(res) // 2 + 1, 2, w=14, h=1.3 * (len(res) // 2 + 1))
    for a, (r, tr) in zip(ax, res):
        lab.plot_gait(a, tr["t"][:-1], tr["phi_tip"], thr, label=False)
        a.set_title(f"{r['start']}, {r['method']} (seed {r['seed']}): {r['rotation_deg']:.0f} deg, "
                    f"{r['mean_solve_ms']:.0f} ms", loc="left", fontsize=8)
    for a in ax[len(res):]:
        a.axis("off")
    lab.finish(fig, os.path.join(OUT, "mpc_init_gaits.png"), plt)
    plt, fig, ax = lab._fig(1, 3, w=15, h=4)
    for i, s in enumerate(("grasp", "gap10")):
        for j, m in enumerate(METHODS_MPC):
            rr = [r for r in rows if r["start"] == s and r["method"] == m]
            xs = np.full(len(rr), j + 0.2 * (2 * i - 1))
            ax[0].scatter(xs, [r["ratio"] for r in rr], color=lab.SERIES[i], s=18, label=s if j == 0 else None)
            ax[1].scatter(xs, [r["min_recontacts"] for r in rr], color=lab.SERIES[i], s=18)
            ax[2].scatter(xs, [r["mean_solve_ms"] for r in rr], color=lab.SERIES[i], s=18)
    for a, ttl in zip(ax, ("rotation / commanded (closed loop)", "min re-contacts per finger",
                           "mean solve time [ms]")):
        a.set_xticks(range(len(METHODS_MPC)), METHODS_MPC, fontsize=8)
        a.set_title(ttl, loc="left")
    ax[0].legend(fontsize=7)
    lab.finish(fig, os.path.join(OUT, "mpc_init.png"), plt)


if __name__ == "__main__":
    main()
