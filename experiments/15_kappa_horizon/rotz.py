"""Experiment 15, hinge case: does CI-MPC discover contact from an open hand, per (kappa, N)?

Allegro, sphere on the vertical hinge (rotz, the repo's hinge task: omega_ref 0.79 rad/s, u_max
0.05 rad), 5 s (50 MPC steps), as experiment 02 section B. Every fingertip starts GAPS_MM away
from the ball (grasp IK at the nominal azimuths) and the posture reference is that open start pose
("start" in experiment 02), so the homing cost does not pull the fingers onto the ball: any contact
has to be discovered by the planner through the object cost.

Plants
  physics  Drake + the paper's contact controller, Allegro hinge gains tuned in experiment 06
           (06_low_level_controller/results/tuned_gains.json), not retuned
  model    the closed loop executed in the planner's own smoothed model (lab.closed_loop)
Success   the hand MAKES CONTACT with the object: at least one finger touches it during the run.
  physics  touch = measured fingertip gap <= TOUCH_MM and measured contact force >= F_TOUCH
  model    touch = fingertip gap <= TOUCH_MM (as experiment 02; the planner's smoothed force acts
           from a distance, so force alone cannot define contact there)
Also recorded: fingers that touch (of 4), time to first contact, rotation achieved / commanded.

  .venv/bin/python experiments/15_kappa_horizon/rotz.py run       # both plants (parallel, resumable)
  .venv/bin/python experiments/15_kappa_horizon/rotz.py plot      # results/kappa_horizon_rotz.png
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
GAPS_MM = [5.0, 10.0, 20.0]                             # all inside the 25 mm detection tolerance
PLANTS = ["physics", "model"]
HAND, CTRL, STEPS = "allegro", "contact", 50
TOUCH_MM, F_TOUCH = 3.0, 0.5
WORKERS = 12
GAINS = json.load(open(os.path.join(ROOT, "experiments", "06_low_level_controller", "results",
                                    "tuned_gains.json")))[HAND][CTRL]
OUT = os.path.join(HERE, "results")
RUNS = os.path.join(OUT, "rotz")
# =============================================================================


def name(k, n, g, plant):
    return f"kappa{k:g}_N{n}_gap{g:g}_{plant}"


def run_one(job):
    k, n, g, plant = job
    path = os.path.join(RUNS, name(*job) + ".json")
    if os.path.exists(path):
        return json.load(open(path))
    row = dict(kappa=k, N=n, gap_mm=g, plant=plant, steps=STEPS)
    w = time.time()
    try:
        P = lab.setup(lab.make_cfg("rotz", HAND, kappa=float(k), N=int(n), grasp_gap=1e-3 * g))
    except AssertionError:
        row.update(status="start unreachable (IK)", success=False)
        json.dump(row, open(path, "w"))
        return row
    try:
        if plant == "physics":
            out = sim.run(P, CTRL, STEPS, true=GAINS)  # posture reference = P.x0 = the open start
            t = np.asarray(out["ll_t"])
            phi = 1e3 * np.asarray(out["ll_phi"])
            F = np.linalg.norm(np.asarray(out["ll_F"]), axis=-1)
            touch = (phi <= TOUCH_MM) & (F >= F_TOUCH)
            solve = np.asarray(out["time"][1:], float)
            row["plan_failures"] = int(np.sum(out["fail"]))
        else:
            out = lab.closed_loop(P, STEPS, log_pred=False)
            t = np.asarray(out["t"][:-1])
            phi = 1e3 * np.asarray(out["phi_tip"])
            touch = phi <= TOUCH_MM
            solve = np.asarray(out["time"][1:], float)
        yaw, ref = np.asarray(out["yaw"]), np.asarray(out["yaw_ref"])
        first = [float(t[np.argmax(touch[:, f])]) if touch[:, f].any() else None for f in range(touch.shape[1])]
        row.update(status="ok", success=bool(touch.any()), fingers_touched=int(touch.any(0).sum()),
                   first_contact_s=min([f for f in first if f is not None], default=None),
                   first_contact_per_finger_s=first, min_gap_mm=float(phi.min()),
                   rotation_ratio=float((yaw[-1] - yaw[0]) / (ref[-1] - ref[0])),
                   solve_ms_median=float(1e3 * np.nanmedian(solve)) if len(solve) else None)
    except RuntimeError as e:
        row.update(status=f"solver failure: {str(e)[:120]}", success=False)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError) as e:  # simulation blew up
        row.update(status=f"numerical failure: {type(e).__name__}: {str(e)[:100]}", success=False)
    row["wall_s"] = time.time() - w
    json.dump(row, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    print(f"{name(*job)}: contact={row['success']} fingers {row.get('fingers_touched')} first "
          f"{row.get('first_contact_s')} rot {row.get('rotation_ratio', float('nan')):.2f} "
          f"({row['status'][:30]}), wall {row['wall_s']:.0f} s", flush=True)
    return row


def run():
    os.makedirs(RUNS, exist_ok=True)
    jobs = [(k, n, g, p) for p in PLANTS for k in KAPPAS for n in HORIZONS for g in GAPS_MM]
    todo = [j for j in jobs if not os.path.exists(os.path.join(RUNS, name(*j) + ".json"))]
    todo.sort(key=lambda j: (-j[1], -j[0]))            # slowest first
    print(f"{len(jobs)} runs, {len(jobs) - len(todo)} done, {len(todo)} to run on {WORKERS} workers", flush=True)
    if todo:
        lab.pmap(run_one, todo, procs=WORKERS)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [json.load(open(os.path.join(RUNS, f))) for f in sorted(os.listdir(RUNS)) if f.endswith(".json")]
    nk, nn, ng = len(KAPPAS), len(HORIZONS), len(GAPS_MM)
    xt, yt = [f"{k:g}" for k in KAPPAS], [str(n) for n in HORIZONS]
    fig, axs = plt.subplots(2, 3, figsize=(17, 11.4), constrained_layout=True)
    table = []
    for r_i, plant in enumerate(PLANTS):
        succ, fing, rot, first, nfail = (np.full((nn, nk), np.nan) for _ in range(5))
        for i, n in enumerate(HORIZONS):
            for j, k in enumerate(KAPPAS):
                rr = [r for r in rows if r["plant"] == plant and r["kappa"] == k and r["N"] == n]
                if len(rr) < ng:
                    continue
                succ[i, j] = sum(r["success"] for r in rr)
                nfail[i, j] = sum(r["status"] != "ok" for r in rr)
                fing[i, j] = np.mean([r.get("fingers_touched", 0) for r in rr])
                rot[i, j] = np.mean([r.get("rotation_ratio", 0.0) for r in rr])
                fc = [r["first_contact_s"] for r in rr if r.get("first_contact_s") is not None]
                first[i, j] = np.mean(fc) if fc else np.nan
                table.append(dict(plant=plant, kappa=k, N=n, contact_runs=int(succ[i, j]), of=ng,
                                  mean_fingers_touched=fing[i, j], mean_rotation_ratio=rot[i, j],
                                  mean_first_contact_s=first[i, j],
                                  **{f"fingers_gap{r['gap_mm']:g}": r.get("fingers_touched") for r in rr},
                                  **{f"status_gap{r['gap_mm']:g}": r["status"] for r in rr}))
        ax = axs[r_i]
        tag = "Physics" if plant == "physics" else "Planner only"

        def frame(a, title):
            a.set_xticks(range(nk), xt)
            a.set_yticks(range(nn), yt)
            a.set_xlabel("κ (larger = less smoothing)")
            a.set_ylabel("horizon N (steps of 0.1 s)")
            a.set_title(title, fontsize=11)

        im = ax[0].imshow(fing / 4, origin="lower", cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        for i in range(nn):
            for j in range(nk):
                if np.isfinite(succ[i, j]):
                    ax[0].text(j, i, f"{int(succ[i, j])}/{ng}" + ("*" if nfail[i, j] else "") + f"\n{fing[i, j]:.1f} f", ha="center", va="center",
                               fontsize=9, fontweight="bold" if succ[i, j] == ng else "normal")
        fig.colorbar(im, ax=ax[0], label="mean fingers that touch / 4")
        frame(ax[0], f"({'ad'[r_i]}) {tag}. Runs that make contact (of {ng} gaps); mean fingers")
        im = ax[1].imshow(rot, origin="lower", cmap="viridis", vmin=0, vmax=1.05, aspect="auto")
        for i in range(nn):
            for j in range(nk):
                if np.isfinite(rot[i, j]):
                    ax[1].text(j, i, f"{100 * rot[i, j]:.0f}%", ha="center", va="center", fontsize=9,
                               color="k" if rot[i, j] > 0.6 else "w")
        fig.colorbar(im, ax=ax[1], label="rotation / commanded (mean over gaps)")
        frame(ax[1], f"({'be'[r_i]}) {tag}. Rotation achieved")
        im = ax[2].imshow(first, origin="lower", cmap="magma_r", vmin=0, vmax=STEPS * 0.1, aspect="auto")
        for i in range(nn):
            for j in range(nk):
                ax[2].text(j, i, "none" if not np.isfinite(first[i, j]) else f"{first[i, j]:.2f} s",
                           ha="center", va="center", fontsize=9,
                           color="w" if np.isfinite(first[i, j]) and first[i, j] > 2.5 else "k")
        fig.colorbar(im, ax=ax[2], label="time to first contact [s] (mean over runs with contact)")
        frame(ax[2], f"({'cf'[r_i]}) {tag}. Time to first contact")
    lab.save_csv(os.path.join(OUT, "summary_rotz.csv"), table)
    fig.suptitle(f"Hinge (rotz), Allegro, 0.79 rad/s for {STEPS * 0.1:g} s: contact discovery from an open hand, "
                 f"κ × horizon N\nEvery fingertip starts {', '.join(f'{g:g}' for g in GAPS_MM)} mm from the ball; "
                 "homing toward that open pose. Success = at least one finger touches the ball (physics: gap ≤ 3 mm "
                 "and force ≥ 0.5 N; planner: gap ≤ 3 mm).\nTop: Drake physics, contact controller, Allegro hinge gains "
                 "(experiment 06), not retuned (* = one run ended in a numerical failure of the contact controller).\n"
                 "Bottom: closed loop executed in the planner's own smoothed model.",
                 fontsize=12)
    lab.finish(fig, os.path.join(OUT, "kappa_horizon_rotz.png"), plt)


if __name__ == "__main__":
    for cmd in sys.argv[1:] or ["run", "plot"]:
        {"run": run, "plot": plot}[cmd]()
