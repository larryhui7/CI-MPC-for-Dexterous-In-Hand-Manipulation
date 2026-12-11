"""09 Computational profiling of the CI-MPC pipeline.

Question  Where does the time of one MPC iteration go, and how does it scale
          with horizon, fingers / degrees of freedom and potential contacts?
Method    Components are timed by wrapping ccp.step, mpc.rollout and
          mpc.backward_pass at run time (box_ddp looks them up as module
          globals): the solver is not modified. Collision detection is timed
          separately with the same SceneGraph query on the same states (proxy:
          qsim's internal QueryObject is not exposed to Python).
          Runs are serial (no parallel workers) to avoid contention.
Components collision detection; contact dynamics (forward CQDC solve without
          gradients); contact optimization (= forward solve minus collision
          detection); linearization (step with gradients minus step without);
          DDP backward pass; forward pass + line search; warm start (shift);
          low-level control (contact LQ, OSC); physics plant step; total MPC
          iteration. Visualization / file I/O are timed separately.
Hypothesis H1: model evaluations (forward + gradients) dominate, the DDP algebra
          is small. H2: time grows ~linearly with N and with the number of
          contact pairs inside the detection tolerance.

  .venv/bin/python experiments/09_computational_profiling/run.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "core"))
import numpy as np

import ccp
import lab
import mpc
import scene
import sim

# ============================ PARAMETERS =====================================
STEPS = 30                                     # MPC steps per configuration
CONFIGS = ([dict(name=f"N={n}", N=n) for n in (5, 10, 20, 40)]
           + [dict(name=f"tol={t * 1e3:g}mm", contact_detection_tolerance=t) for t in (0.01, 0.05, 0.1)]
           + [dict(name="free (19 states)", system="free"),
              dict(name="allegro (4 fingers, 16 dof)", hand="allegro")])
LL_STEPS = 10                                  # MPC steps in the physics plant per controller
# =============================================================================
OUT = lab.results_dir(__file__)
T = {}                                         # component -> list of per-call times [s]
_step, _rollout, _backward = ccp.step, mpc.rollout, mpc.backward_pass


def _rec(name, dt):
    T.setdefault(name, []).append(dt)


def timed_step(m, x, u, grad=False, **kw):
    t = time.perf_counter()
    out = _step(m, x, u, grad=grad, **kw)
    _rec("step_grad" if grad else "step", time.perf_counter() - t)
    return out


def timed_rollout(*a, **kw):
    t = time.perf_counter()
    out = _rollout(*a, **kw)
    _rec("rollout_ls" if "K" in kw and kw["K"] is not None else "rollout_nominal", time.perf_counter() - t)
    return out


def timed_backward(*a, **kw):
    t = time.perf_counter()
    out = _backward(*a, **kw)
    _rec("backward", time.perf_counter() - t)
    return out


def collision_time(P, x, tol):
    """Signed-distance query of contact generation. qsim's own QueryObject is
    not exposed to Python, so the identical query (same generated geometry,
    same Drake proximity engine and version, same tolerance) is timed on the
    pydrake inspection plant of the scene: a proxy for qsim's internal call."""
    scene.set_x(P.s, x)
    qo = P.s["sg"].get_query_output_port().Eval(P.s["sg"].GetMyContextFromRoot(P.s["ctx"]))
    t = time.perf_counter()
    pairs = qo.ComputeSignedDistancePairwiseClosestPoints(tol)
    return time.perf_counter() - t, len(pairs)


def stats(v):
    v = 1e3 * np.asarray(v)
    return dict(n=len(v), mean_ms=v.mean(), median_ms=np.median(v), std_ms=v.std(),
                p95_ms=np.percentile(v, 95), max_ms=v.max())


def profile(spec):
    spec = dict(spec)
    name = spec.pop("name")
    system, hand = spec.pop("system", "rotz"), spec.pop("hand", "dg3fm")
    cfg = lab.make_cfg(system, hand, **spec)
    P = lab.setup(cfg)
    T.clear()
    ccp.step, mpc.rollout, mpc.backward_pass = timed_step, timed_rollout, timed_backward
    per_iter, coll, npairs, shift_t = [], [], [], []
    x, U = P.x0.copy(), np.zeros((cfg["N"], scene.NU))
    try:
        for k in range(STEPS):
            cost = lab.make_cost(cfg, P.x0, k)
            n0 = {key: len(v) for key, v in T.items()}
            t0 = time.perf_counter()
            X, U, info = mpc.box_ddp(P.m, x, U, cost, cfg, P.q_lim,
                                     cfg["max_iter_first"] if k == 0 else cfg["max_iter_mpc"])
            total = time.perf_counter() - t0
            per_iter.append(dict(total=total, iters=info["iters"],
                                 **{key: sum(T[key][n0.get(key, 0):]) for key in T}))
            for xi in X:
                dt, n = collision_time(P, xi, cfg["contact_detection_tolerance"])
                coll.append(dt)
                npairs.append(n)
            x = _step(P.m, x, U[0])
            t0 = time.perf_counter()
            U = mpc.shift(U)
            shift_t.append(time.perf_counter() - t0)
    finally:
        ccp.step, mpc.rollout, mpc.backward_pass = _step, _rollout, _backward
    calls = {k: list(v) for k, v in T.items()}
    step_mean = np.mean(calls["step"])
    grad_mean = np.mean(calls["step_grad"])
    coll_mean = np.mean(coll)
    rows = []
    comp = {"collision detection (per call)": coll,
            "contact dynamics: forward CQDC step (per call)": calls["step"],
            "contact optimization = forward - collision (per call)":
                list(np.maximum(np.array(calls["step"]) - coll_mean, 0)),
            "linearization: step w/ gradients - forward (per call)":
                list(np.maximum(np.array(calls["step_grad"]) - step_mean, 0)),
            "DDP backward pass (per call)": calls["backward"],
            "forward pass + line search rollout (per call)": calls.get("rollout_ls", [0.0]),
            "warm start: shift (per MPC step)": shift_t,
            "total MPC solve (per MPC step, after the first)": [p["total"] for p in per_iter[1:]]}
    for c, v in comp.items():
        rows.append(dict(config=name, component=c, **stats(v)))
    it = per_iter[1:]
    tot = sum(p["total"] for p in it)
    share = dict(config=name, nx=len(P.x0), N=cfg["N"], mean_pairs=float(np.mean(npairs)),
                 iters_per_step=float(np.mean([p["iters"] for p in it])),
                 total_ms=1e3 * tot / len(it),
                 linearize_share=sum(p.get("step_grad", 0) for p in it) / tot,
                 rollout_share=sum(p.get("rollout_ls", 0) + p.get("rollout_nominal", 0) for p in it) / tot,
                 backward_share=sum(p.get("backward", 0) for p in it) / tot,
                 step_ms=1e3 * step_mean, step_grad_ms=1e3 * grad_mean, collision_ms=1e3 * coll_mean)
    share["other_share"] = 1 - share["linearize_share"] - share["rollout_share"] - share["backward_share"]
    return rows, share


def lowlevel():
    """Per-call time of each low-level controller and of the physics plant."""
    cfg = lab.make_cfg("rotz")
    P = lab.setup(cfg)
    rows = []
    for c in sim.CONTROLLERS:
        calls = {"lq": [], "osc": [], "advance": []}
        f_lq, f_osc, f_adv = sim.ctrl_contact, sim.ctrl_osc, sim.Simulator.AdvanceTo

        def w(f, key):
            def g(*a, **kw):
                t = time.perf_counter()
                out = f(*a, **kw)
                calls[key].append(time.perf_counter() - t)
                return out
            return g
        sim.ctrl_contact, sim.ctrl_osc, sim.Simulator.AdvanceTo = w(f_lq, "lq"), w(f_osc, "osc"), w(f_adv, "advance")
        try:
            t0 = time.perf_counter()
            sim.run(P, c, steps=LL_STEPS)
            wall = time.perf_counter() - t0
        finally:
            sim.ctrl_contact, sim.ctrl_osc, sim.Simulator.AdvanceTo = f_lq, f_osc, f_adv
        for key, v in calls.items():
            if v:
                rows.append(dict(config=f"low-level {c}", component={"lq": "contact controller (LQ solve)",
                                                                     "osc": "OSC torque computation (incl. tip kinematics)",
                                                                     "advance": "physics plant AdvanceTo"}[key],
                                 **stats(v)))
        rows.append(dict(config=f"low-level {c}", component="wall time per simulated second", n=1,
                         mean_ms=1e3 * wall / (LL_STEPS * cfg["h"])))
    return rows


def main():
    rows, shares = [], []
    for spec in CONFIGS:
        print("profiling", spec["name"])
        r, s = profile(spec)
        rows += r
        shares.append(s)
    rows += lowlevel()
    t0 = time.perf_counter()
    lab.save_csv(os.path.join(OUT, "timings.csv"), rows)
    lab.save_csv(os.path.join(OUT, "scaling.csv"), shares)
    plt, fig, ax = lab._fig(1, 3, w=17, h=4.5)
    names = [s["config"] for s in shares]
    bottom = np.zeros(len(shares))
    for i, key in enumerate(("linearize_share", "rollout_share", "backward_share", "other_share")):
        v = np.array([s[key] * s["total_ms"] for s in shares])
        ax[0].barh(names, v, left=bottom, color=(lab.SERIES + [lab.MUTED])[i], label=key.replace("_share", ""))
        bottom += v
    ax[0].axvline(100, color=lab.INK, ls="--", lw=1)
    ax[0].set_xscale("log")
    ax[0].set_title("mean MPC solve per step [ms] by component (dashed: real time at h = 0.1 s)",
                    loc="left", fontsize=8)
    ax[0].legend(fontsize=7)
    hz = [s for s in shares if s["config"].startswith("N=")]
    ax[1].plot([s["N"] for s in hz], [s["total_ms"] for s in hz], "o-", color=lab.SERIES[0], label="total")
    ax[1].plot([s["N"] for s in hz], [s["total_ms"] / s["iters_per_step"] for s in hz], "s-",
               color=lab.SERIES[1], label="per DDP iteration")
    ax[1].set_xlabel("N")
    ax[1].set_ylabel("ms")
    ax[1].set_title("scaling with horizon", loc="left")
    ax[1].legend(fontsize=7)
    tl = [s for s in shares if s["config"].startswith("tol") or s["config"] == "N=10"]
    tl.sort(key=lambda s: s["mean_pairs"])
    ax[2].plot([s["mean_pairs"] for s in tl], [s["step_ms"] for s in tl], "o-", color=lab.SERIES[0],
               label="forward step")
    ax[2].plot([s["mean_pairs"] for s in tl], [s["step_grad_ms"] for s in tl], "s-", color=lab.SERIES[1],
               label="step + gradients")
    ax[2].plot([s["mean_pairs"] for s in tl], [s["collision_ms"] for s in tl], "^-", color=lab.SERIES[2],
               label="collision query")
    ax[2].set_xlabel("contact pairs within detection tolerance")
    ax[2].set_ylabel("ms per call")
    ax[2].set_title("scaling with potential contacts", loc="left")
    ax[2].legend(fontsize=7)
    lab.finish(fig, os.path.join(OUT, "profile.png"), plt)
    io = time.perf_counter() - t0
    with open(os.path.join(OUT, "io_time.txt"), "w") as fh:
        fh.write(f"file I/O + plotting (excluded from all timings above): {io:.3f} s\n")
    print(f"file I/O + plotting: {io:.3f} s")


if __name__ == "__main__":
    main()
