"""Experiment 14: optimization convergence and computational cost vs contact smoothing kappa.

Free 6-DOF sphere (1 kg, r = 40 mm, gravity, held only by the fingers), Allegro hand, the repo's
existing free-rotation setup (core/run_free.py CFG on top of core/run_rotz.py CFG; omega_ref
0.29 rad/s; initial grasp with tips 1 mm off the ball) and the contact controller with the gains
tuned on that task at kappa = 100 (05_planning_execution_gap/results/controller_tracking/
tuned_gains_free.json). Only the planner's kappa changes; nothing is retuned per kappa.

Commands (run in this order; each writes machine-readable results to results/):
  env       hardware, software versions, git commits, thread settings      -> results/env.json
  check     smoothing convention: force a finger exerts across a gap vs kappa -> results/check.json
  matched   A: cold initial solve from x0 with U = 0, 100-iteration budget, R_MATCHED timed
            repeats per kappa after one warm-up solve                          -> results/matched/
  closed    closed-loop free rotation in Drake (contact controller), R_CLOSED repeats per kappa,
            fresh planner + plant per trial, U = 0 then the shifted plan as warm start
                                                                               -> results/closed/
  matchedB  B: warm-started 20-iteration MPC solves from common mid-rotation states (taken from
            the kappa = 100 Drake run, with that run's shifted warm start), R_MATCHED repeats
                                                                               -> results/matchedB/
  model     closed loop executed in the planning model itself (1 run per kappa) -> results/model/
  report    tables (CSV/JSON/Markdown) and figures                             -> results/
  video     representative Drake videos (repeat 0 of every kappa)              -> results/videos/

  .venv/bin/python experiments/14_kappa_convergence/run.py env check matched closed matchedB model report video

Timing: "solve time" is the wall-clock (time.perf_counter) of one call of mpc.box_ddp: the initial
rollout, the qsim linearizations, every backward pass and every line-search rollout of that solve.
It excludes building the cost, extracting contact forces, the low-level controller and the physics.
CPU time (time.process_time) is recorded alongside. All runs are sequential in one process with
nothing else running; repeats are interleaved across kappa (repeat-major) so slow drifts in machine
state affect every kappa alike.
"""
import json
import os
import platform
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "core"))
import numpy as np

import ccp
import lab
import mpc
import scene
import sim

# ============================ PARAMETERS =====================================
KAPPAS = [50.0, 100.0, 500.0, 1000.0, 2000.0, 5000.0]
HAND, CTRL, STEPS = "allegro", "contact", 80          # 8 s, as every free-rotation run
R_MATCHED, R_CLOSED = 10, 3                           # timed repeats
B_STEPS = (20, 40, 60)                                # matched-B states: MPC steps of the kappa = 100 run
GAINS = json.load(open(os.path.join(ROOT, "experiments", "05_planning_execution_gap", "results",
                                    "controller_tracking", "tuned_gains_free.json")))[CTRL]["gains"]
OUT = os.path.join(HERE, "results")
DROP_SPEED, DROP_HOLD, DROP_SKIP = 100.0, 0.05, 0.1   # [mm/s], [s], [s]: the website's drop detector
FALL_MM = 30.0                                        # ball centre this far below its start = fallen
# =============================================================================


def problem(kappa):
    return lab.setup(lab.make_cfg("free", HAND, kappa=float(kappa)))


def kname(k):
    return f"kappa{k:g}"


def components(cfg, X, U, x0, k):
    """Objective of one plan split into its terms (Eqs. 3-5). The DDP objective contains only these:
    the log barrier is inside the dynamics (qsim's CQDC), not in the objective."""
    N, nu = len(U), scene.NU
    t = cfg["h"] * (k + np.arange(N + 1))
    C_o, C_r, C_u = lab.cost_terms(cfg, X, U, x0[:nu], lab.q_o_ref(cfg, x0, t))
    return dict(tracking=float(C_o[:N].sum()), homing=float(C_r[:N].sum()), effort=float(C_u.sum()),
                terminal=float(C_o[N] + C_r[N]))


def rollout_with(step, x, U, cost, cfg, q_lim):
    """mpc.rollout with a different one-step model (exact SOCP or another kappa); U is clipped to the
    same box. Returns (X, total) or (None, nan) if the model raises."""
    X = np.zeros((len(U) + 1, len(x)))
    X[0], tot = x, 0.0
    try:
        for i, u in enumerate(U):
            u = np.clip(u, *mpc.input_bounds(cfg, X[i], *q_lim))
            X[i + 1] = step(X[i], u)
            tot += cost(X[i], u, i)[0]
        tot += cost(X[-1], None, len(U), terminal=True)[0]
        return X, float(tot)
    except RuntimeError:
        return None, float("nan")


class Recorder:
    """solver hook for sim.run / lab.closed_loop: calls mpc.mpc_solve unchanged and records every
    solve. A qsim failure is recorded and re-raised, so the caller's fallback is unchanged."""

    def __init__(self, P):
        self.P, self.rec, self.U_warm, self.X_obs = P, [], [], []

    def __call__(self, P_, x, U_warm, cost, max_iter):
        k = len(self.rec)
        cfg = self.P.cfg
        self.U_warm.append(np.array(U_warm))
        self.X_obs.append(np.array(x))
        c0, w0 = time.process_time(), time.perf_counter()
        try:
            X, U, info = mpc.mpc_solve(P_.m, x, U_warm, cost, cfg, P_.q_lim, max_iter)
        except RuntimeError as e:
            self.rec.append(dict(k=k, budget=max_iter, time=time.perf_counter() - w0,
                                 cpu=time.process_time() - c0, iters=0, accepted=0, reason="qsim failure",
                                 error=str(e)[:120], J0=float("nan"), Jf=float("nan"), costs=[], log=[]))
            raise
        cpu = time.process_time() - c0
        acc = sum(1 for l in info["log"] if l["accepted"])
        comp = components(cfg, X, U, self.P.x0, k)
        assert abs(sum(comp.values()) - info["costs"][-1]) <= 1e-8 * max(1.0, abs(info["costs"][-1]))
        self.rec.append(dict(k=k, budget=max_iter, time=info["time"], cpu=cpu, iters=info["iters"],
                             accepted=acc, reason=info["reason"], J0=info["costs"][0], Jf=info["costs"][-1],
                             final=comp, costs=list(map(float, info["costs"])),
                             log=[dict(l, t=float(l["t"])) for l in info["log"]]))
        return X, U, info


def dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=None, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


# ------------------------------ env / check ----------------------------------
def env():
    def sh(c):
        try:
            return subprocess.check_output(c, shell=True, cwd=ROOT, text=True).strip()
        except Exception as e:
            return f"n/a ({e})"
    import scipy
    from importlib.metadata import version
    info = dict(
        cpu=sh("sysctl -n machdep.cpu.brand_string"), cores=sh("sysctl -n hw.ncpu"),
        memory_gb=round(int(sh("sysctl -n hw.memsize")) / 2 ** 30, 1), os=f"macOS {platform.mac_ver()[0]}",
        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, drake=version("drake"),
        repo_commit=sh("git rev-parse HEAD"), repo_dirty=sh("git status --porcelain core | tr '\\n' ';'"),
        qsim_commit=sh("git -C external/quasistatic_simulator rev-parse HEAD"),
        threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                                "VECLIB_MAXIMUM_THREADS")},
        seeds="none: the planner, the controller and the plant are deterministic (no noise, no random "
              "initialization; sim.run seed 0 unused)",
        repeats=dict(matched=R_MATCHED, matchedB=R_MATCHED, closed=R_CLOSED, model=1),
        kappas=KAPPAS, gains=GAINS, steps=STEPS)
    dump(os.path.join(OUT, "env.json"), info)
    print(json.dumps(info, indent=1))


def check():
    """Convention check: qsim solves  min_v kappa (1/2 v'Qv - tau_h'v) - sum log(w0^2 - |w_t|^2),
    i.e. barrier weight 1/kappa, lambda = 2 / (kappa d) [w0, -w_t]
    (external/quasistatic_simulator/.../quasistatic_simulator.cc). Numerically: one smoothed step with
    u = 0 from the initial grasp with the index finger opened by g; force on the object from it."""
    res = {}
    for kap in KAPPAS:
        P = problem(kap)
        row = {}
        for g in (1, 5, 10, 20):
            P2 = lab.setup(lab.make_cfg("free", HAND, kappa=kap, grasp_gap=[1e-3 * g, 1e-3, 1e-3, 1e-3]))
            _, cl = ccp.step(P2.m, P2.x0, np.zeros(scene.NU), contacts=True)
            phi, f, _ = lab.finger_contacts(P2.cfg, P2.x0, cl)
            row[g] = float(np.linalg.norm(f[0]))
        res[kap] = row
        print(f"kappa {kap:g}: force of finger 1 at gap 1/5/10/20 mm = "
              + " / ".join(f"{row[g]:.2f}" for g in (1, 5, 10, 20)) + " N", flush=True)
    dump(os.path.join(OUT, "check.json"), res)


# ------------------------------ matched A ------------------------------------
def matched_solve(P, x, U0, k, budget, P_eval):
    cfg = P.cfg
    cost = lab.make_cost(cfg, P.x0, k)
    c0 = time.process_time()
    try:
        X, U, info = mpc.mpc_solve(P.m, x, U0, cost, cfg, P.q_lim, budget)
    except RuntimeError as e:
        return dict(reason="qsim failure", error=str(e)[:120], time=float("nan"), iters=0, accepted=0)
    cpu = time.process_time() - c0
    Xi, Ui, _ = mpc.rollout(P.m, x, U0, cost, cfg, P.q_lim)
    out = dict(time=info["time"], cpu=cpu, iters=info["iters"],
               accepted=sum(1 for l in info["log"] if l["accepted"]), reason=info["reason"],
               J0=info["costs"][0], Jf=info["costs"][-1], initial=components(cfg, Xi, Ui, P.x0, k),
               final=components(cfg, X, U, P.x0, k), costs=list(map(float, info["costs"])),
               log=[dict(l, t=float(l["t"])) for l in info["log"]])
    # common task objective: the same plan (its controls) rolled out in kappa-independent dynamics
    for name, step in (("exact", lambda x_, u_: ccp.step(P.m, x_, u_, exact=True)),
                       ("kappa100", lambda x_, u_: ccp.step(P_eval.m, x_, u_))):
        _, out[f"J0_{name}"] = rollout_with(step, x, U0, cost, cfg, P.q_lim)
        _, out[f"Jf_{name}"] = rollout_with(step, x, U, cost, cfg, P.q_lim)
    out["U"] = U
    return out


def matched():
    Ps = {k: problem(k) for k in KAPPAS}
    P_eval = problem(100.0)
    x0 = Ps[KAPPAS[0]].x0
    assert all(np.array_equal(P.x0, x0) for P in Ps.values()), "initial state differs across kappa"
    U0 = np.zeros((Ps[KAPPAS[0]].cfg["N"], scene.NU))
    res = {kname(k): dict(warmup=None, repeats=[]) for k in KAPPAS}
    for k in KAPPAS:  # one warm-up solve per kappa (first solve after model construction), reported apart
        t = time.perf_counter()
        _ = problem(k)
        setup_s = time.perf_counter() - t
        w = matched_solve(Ps[k], x0, U0, 0, Ps[k].cfg["max_iter_first"], P_eval)
        res[kname(k)]["warmup"] = dict(setup_s=setup_s, time=w["time"])
        res[kname(k)]["result"] = {kk: v for kk, v in w.items() if kk != "U"}
        os.makedirs(os.path.join(OUT, "matched"), exist_ok=True)
        np.save(os.path.join(OUT, "matched", f"U_{kname(k)}.npy"), w["U"])
        print(f"[A] {kname(k)}: {w['iters']} it ({w['accepted']} accepted), {w['reason']}, "
              f"J {w['J0']:.3f} -> {w['Jf']:.4f}; exact {w['J0_exact']:.3f} -> {w['Jf_exact']:.4f}; "
              f"{w['time']:.2f} s (warm-up)", flush=True)
    for r in range(R_MATCHED):
        for k in KAPPAS:
            o = matched_solve(Ps[k], x0, U0, 0, Ps[k].cfg["max_iter_first"], P_eval)
            ref = res[kname(k)]["result"]
            res[kname(k)]["repeats"].append(dict(time=o["time"], cpu=o["cpu"], iters=o["iters"],
                                                 identical=bool(o["iters"] == ref["iters"] and o["Jf"] == ref["Jf"]),
                                                 iter_t=[l["t"] for l in o["log"]]))
        print(f"[A] repeat {r + 1}/{R_MATCHED}", flush=True)
    dump(os.path.join(OUT, "matched", "matched.json"), res)


# ------------------------------ closed loop ----------------------------------
def drop_time(cfg, t, X):
    c = np.array([scene.object_center(cfg, x) for x in X])
    v = 1e3 * np.linalg.norm(np.diff(c, axis=0), axis=1) / np.maximum(np.diff(t), 1e-9)
    n = max(1, int(round(DROP_HOLD / np.median(np.diff(t)))))
    fast = np.convolve(v > DROP_SPEED, np.ones(n), "valid") >= n
    fast[:int(np.searchsorted(t, DROP_SKIP))] = False
    ts = float(t[1 + int(np.argmax(fast))]) if fast.any() else None
    fell = 1e3 * (c[0, 2] - c[:, 2]) > FALL_MM
    return ts, (float(t[int(np.argmax(fell))]) if fell.any() else None), c


def closed_one(kappa, rep):
    t = time.perf_counter()
    P = problem(kappa)
    setup_s = time.perf_counter() - t
    R = Recorder(P)
    w = time.perf_counter()
    status = "ok"
    try:
        out = sim.run(P, CTRL, STEPS, true=GAINS, solver=R)
    except RuntimeError as e:  # k = 0 solver failure (sim.run re-raises it)
        out, status = None, f"solver failure at k = 0: {str(e)[:100]}"
    wall = time.perf_counter() - w
    row = dict(kappa=kappa, rep=rep, status=status, setup_s=setup_s, wall_s=wall, solves=R.rec)
    if out is not None:
        t_ll = np.r_[0.0, out["ll_t"]]
        X_ll = np.vstack([P.x0, out["ll_x"]])
        ts, tf, c = drop_time(P.cfg, t_ll, X_ll)
        err = np.degrees(out["yaw"] - out["yaw_ref"])
        pre = out["t"] <= (ts if ts is not None else np.inf)
        row.update(dropped_s=ts, fell_s=tf, fail=int(np.sum(out["fail"])),
                   rotation_pct=float(100 * (out["yaw"][-1] - out["yaw"][0]) / (out["yaw_ref"][-1] - out["yaw_ref"][0])),
                   rotation_pct_predrop=float(100 * (out["yaw"][pre][-1] - out["yaw"][0])
                                              / max(out["yaw_ref"][pre][-1] - out["yaw_ref"][0], 1e-9)),
                   mean_abs_yaw_err_deg=float(np.abs(err).mean()),
                   mean_abs_yaw_err_predrop_deg=float(np.abs(err[pre]).mean()),
                   max_drift_mm=float(1e3 * np.linalg.norm(c - c[0], axis=1).max()),
                   max_drift_predrop_mm=float(1e3 * np.linalg.norm(c[t_ll <= (ts or np.inf)] - c[0], axis=1).max()))
        if rep == 0:
            np.savez_compressed(os.path.join(OUT, "closed", f"{kname(kappa)}_rep0.npz"),
                                U_warm=np.array(R.U_warm), X_obs=np.array(R.X_obs),
                                **{kk: v for kk, v in out.items() if kk in ("t", "x", "yaw", "yaw_ref", "fail", "ll_t",
                                                                            "ll_x", "ll_phi", "ll_F", "time", "iters")})
    dump(os.path.join(OUT, "closed", f"{kname(kappa)}_rep{rep}.json"), row)
    sv = [s for s in R.rec]
    print(f"[closed] {kname(kappa)} rep {rep}: {status}, dropped {row.get('dropped_s')}, fell {row.get('fell_s')}, "
          f"rotation {row.get('rotation_pct', float('nan')):.0f}%, solves {len(sv)}, median solve "
          f"{1e3 * np.median([s['time'] for s in sv]):.0f} ms, wall {wall:.0f} s", flush=True)


def closed():
    os.makedirs(os.path.join(OUT, "closed"), exist_ok=True)
    for r in range(R_CLOSED):
        for k in KAPPAS:
            closed_one(k, r)


# ------------------------------ matched B ------------------------------------
def matchedB():
    src = np.load(os.path.join(OUT, "closed", "kappa100_rep0.npz"))
    Ps = {k: problem(k) for k in KAPPAS}
    P_eval = problem(100.0)
    res = {}
    for kk in B_STEPS:
        x, U0 = src["X_obs"][kk], src["U_warm"][kk]
        for k in KAPPAS:
            first = matched_solve(Ps[k], x, U0, kk, Ps[k].cfg["max_iter_mpc"], P_eval)
            first.pop("U", None)
            times = [matched_solve(Ps[k], x, U0, kk, Ps[k].cfg["max_iter_mpc"], P_eval)["time"]
                     for _ in range(R_MATCHED)]
            res[f"step{kk}_{kname(k)}"] = dict(step=kk, kappa=k, result=first, times=times)
            print(f"[B] step {kk} {kname(k)}: {first['iters']} it ({first.get('accepted')} acc), {first['reason']}, "
                  f"J {first.get('J0', np.nan):.4f} -> {first.get('Jf', np.nan):.4f}, median {1e3 * np.median(times):.0f} ms",
                  flush=True)
    dump(os.path.join(OUT, "matchedB", "matchedB.json"), res)


# ------------------------------ planning model -------------------------------
def model():
    os.makedirs(os.path.join(OUT, "model"), exist_ok=True)
    for k in KAPPAS:
        P = problem(k)
        R = Recorder(P)
        status = "ok"
        try:
            log = lab.closed_loop(P, STEPS, solver=R, log_pred=False)
        except RuntimeError as e:
            log, status = None, f"qsim failure: {str(e)[:100]}"
        row = dict(kappa=k, status=status, solves=R.rec)
        if log is not None:
            c = np.array([scene.object_center(P.cfg, x) for x in log["x"]])
            row.update(rotation_pct=float(100 * (log["yaw"][-1] - log["yaw"][0]) / (log["yaw_ref"][-1] - log["yaw_ref"][0])),
                       mean_abs_yaw_err_deg=float(np.degrees(np.abs(log["yaw"] - log["yaw_ref"])).mean()),
                       max_drift_mm=float(1e3 * np.linalg.norm(c - c[0], axis=1).max()),
                       min_z_mm=float(1e3 * (c[:, 2] - c[0, 2]).min()))
        dump(os.path.join(OUT, "model", f"{kname(k)}.json"), row)
        print(f"[model] {kname(k)}: {status}, rotation {row.get('rotation_pct', np.nan):.0f}%, drift "
              f"{row.get('max_drift_mm', np.nan):.1f} mm", flush=True)


if __name__ == "__main__":
    for cmd in sys.argv[1:]:
        if cmd in ("report", "video"):
            import report
            getattr(report, cmd)()
        else:
            globals()[cmd]()
