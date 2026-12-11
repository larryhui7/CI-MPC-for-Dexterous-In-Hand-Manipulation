"""Experiment 15: is there a sweet spot in (kappa, N) for holding the free sphere?

Allegro, free 6-DOF sphere (1 kg, r = 40 mm, gravity), the repo's free-rotation task (omega_ref
0.29 rad/s, 8 s = 80 MPC steps, initial grasp with tips 1 mm off the ball), Drake physics with the
contact controller and the gains tuned at kappa = 100, N = 10 (not retuned). Only the planner's
kappa and horizon N change.

Each (kappa, N) cell runs CONDITIONS: the nominal start plus initial ball velocities ("knocks")
in +-x and +-z (world frame, the planner never sees velocities). A run "holds" if the ball centre
never falls FALL_MM below its start and never moves LOST_MM from it; the run stops at the loss.

  .venv/bin/python experiments/15_kappa_horizon/run.py pilot    # 2 cells x all conditions
  .venv/bin/python experiments/15_kappa_horizon/run.py sweep    # full grid (parallel, resumable)
  .venv/bin/python experiments/15_kappa_horizon/run.py model    # same grid, executed in the planning model
  .venv/bin/python experiments/15_kappa_horizon/run.py plot     # results/kappa_horizon.png + summary*.csv
Planner only ("model"): the closed loop is executed in the smoothed planning model itself
(lab.closed_loop, plant = the planner's own CQDC at the same kappa), nominal start only: the
quasi-dynamic model has no velocity state, so the knocks cannot be applied.
Results: results/runs/<cell>_<condition>.json, results/model/<cell>.json. Solve times are measured with WORKERS runs in
parallel (one BLAS thread each), so they are comparable across cells but not absolute.
"""
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "core"))
import numpy as np

import lab
import sim

# ============================ PARAMETERS =====================================
KAPPAS = [30.0, 50.0, 100.0, 300.0, 1000.0, 3000.0]
HORIZONS = [1, 2, 4, 6, 10, 15]
KNOCK = 0.4                                             # [m/s] initial ball speed of the knocks
CONDITIONS = {"nominal": None,
              "vx+": [0, 0, 0, KNOCK, 0, 0], "vx-": [0, 0, 0, -KNOCK, 0, 0],
              "vz+": [0, 0, 0, 0, 0, KNOCK], "vz-": [0, 0, 0, 0, 0, -KNOCK]}
HAND, CTRL, STEPS = "allegro", "contact", 80
FALL_MM, LOST_MM = 30.0, 50.0
WORKERS = 12
GAINS = json.load(open(os.path.join(ROOT, "experiments", "05_planning_execution_gap", "results",
                                    "controller_tracking", "tuned_gains_free.json")))[CTRL]["gains"]
OUT = os.path.join(HERE, "results")
RUNS = os.path.join(OUT, "runs")
MODEL = os.path.join(OUT, "model")
TOUCH_MM = 3.0                                          # fingertip farther than this = not touching
# =============================================================================


def name(k, n, c):
    return f"kappa{k:g}_N{n}_{c}"


def lost(x, c0):
    c = np.asarray(x[-3:])
    return 1e3 * (c0[2] - c[2]) > FALL_MM or 1e3 * np.linalg.norm(c - c0) > LOST_MM


def run_one(job):
    k, n, cond = job
    path = os.path.join(RUNS, name(k, n, cond) + ".json")
    if os.path.exists(path):
        return json.load(open(path))
    P = lab.setup(lab.make_cfg("free", HAND, kappa=float(k), N=int(n)))
    c0 = np.asarray(P.x0[-3:]).copy()
    row = dict(kappa=k, N=n, condition=cond, v0=CONDITIONS[cond])
    w = time.time()
    try:
        out = sim.run(P, CTRL, STEPS, true=GAINS, v0_object=CONDITIONS[cond],
                      stop=lambda t, x: lost(x, c0))
        t, X = np.r_[0.0, out["ll_t"]], np.vstack([P.x0, out["ll_x"]])
        c = X[:, -3:]
        bad = (1e3 * (c0[2] - c[:, 2]) > FALL_MM) | (1e3 * np.linalg.norm(c - c0, axis=1) > LOST_MM)
        t_loss = float(t[np.argmax(bad)]) if bad.any() else None
        T = STEPS * P.cfg["h"]
        held = t_loss is None and t[-1] >= T - 0.02
        pre = out["t"] <= (t_loss if t_loss is not None else np.inf)
        err = np.degrees(out["yaw"] - out["yaw_ref"])
        row.update(status="ok", held=bool(held), hold_s=float(T if held else (t_loss if t_loss is not None else t[-1])),
                   mean_abs_yaw_err_deg=float(np.abs(err[pre]).mean()),
                   rotation_pct=float(100 * (out["yaw"][pre][-1] - out["yaw"][0])
                                      / max(out["yaw_ref"][pre][-1] - out["yaw_ref"][0], 1e-9)),
                   max_drift_mm=float(1e3 * np.linalg.norm(c[t <= (t_loss or np.inf)] - c0, axis=1).max()),
                   plan_failures=int(np.sum(out["fail"])),
                   solve_ms_median=float(1e3 * np.nanmedian(np.asarray(out["time"][1:], float))) if len(out["time"]) > 1 else None,
                   n_steps=len(out["time"]))
    except RuntimeError as e:  # solver failure at the first step
        row.update(status=f"solver failure: {str(e)[:120]}", held=False, hold_s=0.0)
    row["wall_s"] = time.time() - w
    json.dump(row, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    print(f"{name(k, n, cond)}: held={row['held']} hold {row['hold_s']:.2f} s, "
          f"err {row.get('mean_abs_yaw_err_deg', float('nan')):.2f} deg, "
          f"solve {row.get('solve_ms_median') or float('nan'):.0f} ms, wall {row['wall_s']:.0f} s", flush=True)
    return row


def execute(jobs):
    os.makedirs(RUNS, exist_ok=True)
    todo = [j for j in jobs if not os.path.exists(os.path.join(RUNS, name(*j) + ".json"))]
    # slowest first (large N, large kappa) for load balance
    todo.sort(key=lambda j: (-j[1], -j[0]))
    print(f"{len(jobs)} runs, {len(jobs) - len(todo)} done, {len(todo)} to run on {WORKERS} workers", flush=True)
    if todo:
        lab.pmap(run_one, todo, procs=WORKERS)


def run_model(job):
    """Closed loop in the planning model (planner only), nominal start."""
    k, n = job
    path = os.path.join(MODEL, f"kappa{k:g}_N{n}.json")
    if os.path.exists(path):
        return json.load(open(path))
    P = lab.setup(lab.make_cfg("free", HAND, kappa=float(k), N=int(n)))
    c0 = np.asarray(P.x0[-3:]).copy()
    row = dict(kappa=k, N=n, condition="nominal", plant="planning model")
    w = time.time()
    try:
        out = lab.closed_loop(P, STEPS, log_pred=False)
        t, c = out["t"], out["x"][:, -3:]
        bad = (1e3 * (c0[2] - c[:, 2]) > FALL_MM) | (1e3 * np.linalg.norm(c - c0, axis=1) > LOST_MM)
        t_loss = float(t[np.argmax(bad)]) if bad.any() else None
        pre = t <= (t_loss if t_loss is not None else np.inf)
        err = np.degrees(out["yaw"] - out["yaw_ref"])
        F = np.linalg.norm(out["f"], axis=-1)                       # planned force per finger, per step
        far = 1e3 * out["phi_tip"] > TOUCH_MM
        row.update(status="ok", held=t_loss is None, hold_s=float(STEPS * P.cfg["h"] if t_loss is None else t_loss),
                   mean_abs_yaw_err_deg=float(np.abs(err[pre]).mean()),
                   rotation_pct=float(100 * (out["yaw"][pre][-1] - out["yaw"][0])
                                      / max(out["yaw_ref"][pre][-1] - out["yaw_ref"][0], 1e-9)),
                   max_drift_mm=float(1e3 * np.linalg.norm(c[pre] - c0, axis=1).max()),
                   far_force_pct=float(100 * (F * far).sum() / max(F.sum(), 1e-12)),
                   solve_ms_median=float(1e3 * np.nanmedian(np.asarray(out["time"][1:], float))))
    except RuntimeError as e:
        row.update(status=f"solver failure: {str(e)[:120]}", held=False, hold_s=0.0)
    row["wall_s"] = time.time() - w
    json.dump(row, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    print(f"model kappa{k:g}_N{n}: held={row['held']} drift {row.get('max_drift_mm', float('nan')):.1f} mm, "
          f"err {row.get('mean_abs_yaw_err_deg', float('nan')):.2f} deg, far force "
          f"{row.get('far_force_pct', float('nan')):.0f}%, wall {row['wall_s']:.0f} s", flush=True)
    return row


def load():
    return [json.load(open(os.path.join(RUNS, f))) for f in sorted(os.listdir(RUNS)) if f.endswith(".json")]


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = load()
    nk, nn, nc = len(KAPPAS), len(HORIZONS), len(CONDITIONS)
    held = np.full((nn, nk), np.nan)
    hold = np.full((nn, nk), np.nan)
    err = np.full((nn, nk), np.nan)
    solve = np.full((nn, nk), np.nan)
    table = []
    for i, n in enumerate(HORIZONS):
        for j, k in enumerate(KAPPAS):
            rr = [r for r in rows if r["kappa"] == k and r["N"] == n]
            if len(rr) < nc:
                continue
            held[i, j] = sum(r["held"] for r in rr)
            hold[i, j] = np.mean([r["hold_s"] for r in rr]) / (STEPS * 0.1)
            e = [r["mean_abs_yaw_err_deg"] for r in rr if r["held"]]
            err[i, j] = np.mean(e) if e else np.nan
            s = [r["solve_ms_median"] for r in rr if r.get("solve_ms_median")]
            solve[i, j] = np.median(s) if s else np.nan
            table.append(dict(kappa=k, N=n, held=int(held[i, j]), of=nc, mean_hold_frac=hold[i, j],
                              mean_abs_yaw_err_held_deg=err[i, j], solve_ms_median=solve[i, j],
                              **{f"hold_s_{r['condition']}": r["hold_s"] for r in rr}))
    lab.save_csv(os.path.join(OUT, "summary.csv"), table)
    # sweet spot: every condition held, then lowest tracking error
    best = [(err[i, j], i, j) for i in range(nn) for j in range(nk) if held[i, j] == nc and np.isfinite(err[i, j])]
    best = min(best) if best else None

    fig, axs = plt.subplots(2, 3, figsize=(17, 11.4), constrained_layout=True)
    ax = axs[0]
    xt = [f"{k:g}" for k in KAPPAS]
    yt = [str(n) for n in HORIZONS]

    def frame(a, title):
        a.set_xticks(range(nk), xt)
        a.set_yticks(range(nn), yt)
        a.set_xlabel("κ (larger = less smoothing)")
        a.set_ylabel("horizon N (steps of 0.1 s)")
        a.set_title(title, fontsize=11)
        if best is not None:
            a.add_patch(plt.Rectangle((best[2] - 0.5, best[1] - 0.5), 1, 1, fill=False, lw=3, ec="k"))

    im = ax[0].imshow(hold, origin="lower", cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    for i in range(nn):
        for j in range(nk):
            if np.isfinite(held[i, j]):
                ax[0].text(j, i, f"{int(held[i, j])}/{nc}", ha="center", va="center", fontsize=11,
                           fontweight="bold" if held[i, j] == nc else "normal")
    fig.colorbar(im, ax=ax[0], label="mean time held / 8 s")
    frame(ax[0], f"(a) Physics. Runs held 8 s (nominal + 4 knocks, {KNOCK:g} m/s)")

    im = ax[1].imshow(err, origin="lower", cmap="viridis_r", aspect="auto",
                      vmin=np.nanmin(err) if np.isfinite(err).any() else 0,
                      vmax=np.nanpercentile(err, 95) if np.isfinite(err).any() else 1)
    for i in range(nn):
        for j in range(nk):
            if np.isfinite(err[i, j]):
                ax[1].text(j, i, f"{err[i, j]:.1f}°", ha="center", va="center", fontsize=9,
                           color="w" if err[i, j] > np.nanmedian(err) else "k")
    fig.colorbar(im, ax=ax[1], label="mean |yaw error| [deg]")
    frame(ax[1], "(b) Physics. Tracking while held (mean over held runs; blank = none held)")

    im = ax[2].imshow(solve, origin="lower", cmap="magma_r", aspect="auto",
                      norm=matplotlib.colors.LogNorm(vmin=np.nanmin(solve), vmax=np.nanmax(solve)))
    for i in range(nn):
        for j in range(nk):
            if np.isfinite(solve[i, j]):
                ax[2].text(j, i, f"{solve[i, j]:.0f}", ha="center", va="center", fontsize=9,
                           color="w" if solve[i, j] > np.nanmedian(solve) * 1.5 else "k")
    fig.colorbar(im, ax=ax[2], label="median solve time per MPC step [ms]")
    frame(ax[2], "(c) Physics. Compute (ms per step; real time = 100 ms)")
    sweet = "" if best is None else (f"κ = {KAPPAS[best[2]]:g}, N = {HORIZONS[best[1]]}")

    # ---------------- planner only: closed loop executed in the planning model ----------------
    mrows = [json.load(open(os.path.join(MODEL, f))) for f in sorted(os.listdir(MODEL)) if f.endswith(".json")] \
        if os.path.isdir(MODEL) else []
    mh, md, me, mf, ms = (np.full((nn, nk), np.nan) for _ in range(5))
    mtable = []
    for r in mrows:
        if r["kappa"] not in KAPPAS or r["N"] not in HORIZONS:
            continue
        i, j = HORIZONS.index(r["N"]), KAPPAS.index(r["kappa"])
        mh[i, j] = r["hold_s"] / (STEPS * 0.1)
        md[i, j] = r.get("max_drift_mm", np.nan)
        me[i, j] = r.get("mean_abs_yaw_err_deg", np.nan)
        mf[i, j] = r.get("far_force_pct", np.nan)
        ms[i, j] = r.get("solve_ms_median") or np.nan
        mtable.append({k_: r.get(k_) for k_ in ("kappa", "N", "held", "hold_s", "mean_abs_yaw_err_deg", "rotation_pct",
                                                "max_drift_mm", "far_force_pct", "solve_ms_median", "status")})
    if mtable:
        lab.save_csv(os.path.join(OUT, "summary_model.csv"), sorted(mtable, key=lambda r: (r["N"], r["kappa"])))
    mbest = [(me[i, j], i, j) for i in range(nn) for j in range(nk) if mh[i, j] >= 1 - 1e-9 and np.isfinite(me[i, j])]
    mbest = min(mbest) if mbest else None

    def mframe(a, title):
        a.set_xticks(range(nk), xt)
        a.set_yticks(range(nn), yt)
        a.set_xlabel("κ (larger = less smoothing)")
        a.set_ylabel("horizon N (steps of 0.1 s)")
        a.set_title(title, fontsize=11)

    b = axs[1]
    im = b[0].imshow(mh, origin="lower", cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    for i in range(nn):
        for j in range(nk):
            if np.isfinite(mh[i, j]):
                b[0].text(j, i, ("held\n" if mh[i, j] >= 1 - 1e-9 else f"lost {mh[i, j] * 8:.1f} s\n")
                          + f"{md[i, j]:.1f} mm", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=b[0], label="time held / 8 s")
    mframe(b[0], "(d) Planner only. Holding (nominal start) and max ball drift")
    if np.isfinite(me).any():
        im = b[1].imshow(me, origin="lower", cmap="viridis_r", aspect="auto", vmin=np.nanmin(me),
                         vmax=np.nanpercentile(me, 95))
        for i in range(nn):
            for j in range(nk):
                if np.isfinite(me[i, j]):
                    b[1].text(j, i, f"{me[i, j]:.2f}°", ha="center", va="center", fontsize=9,
                              color="w" if me[i, j] > np.nanmedian(me) else "k")
        fig.colorbar(im, ax=b[1], label="mean |yaw error| [deg]")
    mframe(b[1], "(e) Planner only. Tracking (mean |yaw error|; note the 5× smaller scale)")
    if np.isfinite(mf).any():
        im = b[2].imshow(mf, origin="lower", cmap="Purples", aspect="auto", vmin=0, vmax=max(10, np.nanmax(mf)))
        for i in range(nn):
            for j in range(nk):
                if np.isfinite(mf[i, j]):
                    b[2].text(j, i, f"{mf[i, j]:.0f}%", ha="center", va="center", fontsize=9,
                              color="w" if mf[i, j] > 0.6 * np.nanmax(mf) else "k")
        fig.colorbar(im, ax=b[2], label="planned force from fingertips > 3 mm away [%]")
    mframe(b[2], "(f) Planner only. Force at a distance (share of planned contact force)")
    fig.suptitle("Free 1 kg sphere, Allegro, free rotation 0.29 rad/s for 8 s, κ × horizon N\n"
                 f"Top: Drake physics, contact controller, gains tuned at κ = 100, N = 10 (box: all {nc} held, lowest "
                 f"tracking error: {sweet}).\n"
                 "Bottom: the same closed loop executed in the planner's own smoothed model "
                 "(nominal start only: it has no velocity state, so no knocks).", fontsize=12)
    lab.finish(fig, os.path.join(OUT, "kappa_horizon.png"), plt)
    return table, best


if __name__ == "__main__":
    os.makedirs(RUNS, exist_ok=True)
    for cmd in sys.argv[1:] or ["sweep", "plot"]:
        if cmd == "pilot":
            execute([(k, 10, c) for k in (100.0, 1000.0) for c in CONDITIONS])
        elif cmd == "sweep":
            execute([(k, n, c) for k in KAPPAS for n in HORIZONS for c in CONDITIONS])
        elif cmd == "model":
            os.makedirs(MODEL, exist_ok=True)
            todo = [(k, n) for k in KAPPAS for n in HORIZONS
                    if not os.path.exists(os.path.join(MODEL, f"kappa{k:g}_N{n}.json"))]
            todo.sort(key=lambda j: (-j[1], -j[0]))
            print(f"{len(todo)} planning-model runs on {WORKERS} workers", flush=True)
            if todo:
                lab.pmap(run_model, todo, procs=WORKERS)
        elif cmd == "plot":
            plot()
