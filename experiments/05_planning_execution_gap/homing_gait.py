"""Does a stronger homing cost W_r make CI-MPC really release fingers on the free sphere?

With the default W_r = 0.1 (w_posture) the planner never plans a true release on the free
Allegro sphere: every finger keeps >= ~5 N of planned force, even at 3-7 mm gaps (force at a
distance through the smoothed contact), so in Drake the fingers stay on and roll/slide instead
of gaiting. This sweeps W_r and counts real releases.

  planning model  CI-MPC executed in its own smoothed model (lab.closed_loop)
  physics         Drake + low-level controller (free-rotation-tuned gains,
                  results/controller_tracking/tuned_gains_free.json)

A release = finger gap > 3 mm AND force < 0.5 N, both for >= 0.1 s (planned force for the
planning model, measured force for physics). A "gap-only lift-off" = gap > 3 mm for >= 0.1 s,
whatever the force (what the old re-grasp metric counted).

  .venv/bin/python experiments/05_planning_execution_gap/homing_gait.py model     # planning-model sweep
  .venv/bin/python experiments/05_planning_execution_gap/homing_gait.py physics   # Drake, selected W_r
  .venv/bin/python experiments/05_planning_execution_gap/homing_gait.py plot
  add --kappa to any of these to sweep the contact smoothing kappa instead (W_r at its default 0.1;
  larger kappa = less smoothing = shorter-range force at a distance)
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "core"))
import numpy as np

import lab
import scene
import sim

HAND = "allegro"
STEPS = 80
PARAM = "kappa" if "--kappa" in sys.argv else "w_posture"
SWEEP = {"w_posture": [0.1, 0.3, 1.0, 3.0, 10.0, 30.0], "kappa": [100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0]}
W_R = SWEEP[PARAM]
KEY = {"w_posture": "wr", "kappa": "kappa"}[PARAM]
LABEL = {"w_posture": "homing weight W_r (w_posture)", "kappa": "contact smoothing kappa (larger = less smoothing)"}[PARAM]
SHORT = {"w_posture": "W_r", "kappa": "kappa"}[PARAM]
PHYS_CTRL = ["pd", "ff_torque", "ff_pos", "contact", "osc"]  # all five low-level controllers
GAP, F_OFF, MIN_S = 0.003, 0.5, 0.1
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "homing_gait")
os.makedirs(OUT, exist_ok=True)
GAINS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results",
                                    "controller_tracking", "tuned_gains_free.json")))


def problem(w_r):
    return lab.setup(lab.make_cfg("free", HAND, **{PARAM: float(w_r)}))


def runs(mask, dt, min_s=MIN_S):
    """Number and total duration of True-runs lasting >= min_s."""
    n, tot, run = 0, 0.0, 0
    for v in list(np.asarray(mask, bool)) + [False]:
        if v:
            run += 1
        else:
            if run * dt >= min_s - 1e-9:
                n, tot = n + 1, tot + run * dt
            run = 0
    return n, tot


def gait_stats(P, phi, F, dt, X_obj=None):
    nf = phi.shape[1]
    rel = [runs((phi[:, f] > GAP) & (F[:, f] < F_OFF), dt) for f in range(nf)]
    lift = [runs(phi[:, f] > GAP, dt) for f in range(nf)]
    return dict(releases=[r[0] for r in rel], release_s=[round(r[1], 2) for r in rel],
                gap_liftoffs=[r[0] for r in lift], max_gap_mm=list(np.round(1e3 * phi.max(0), 1)),
                min_force_N=list(np.round(F.min(0), 1)),
                force_when_gap_N=[round(float(np.median(F[phi[:, f] > GAP, f])), 1) if (phi[:, f] > GAP).any()
                                  else None for f in range(nf)])


def path(kind, w_r, ctrl=None):
    return os.path.join(OUT, f"{kind}_{KEY}{w_r:g}" + (f"_{ctrl}" if ctrl else "") + ".npz")


# ------------------------------ planning model -------------------------------
def model_one(w_r):
    P = problem(w_r)
    log = lab.closed_loop(P, STEPS, log_pred=False)
    np.savez(path("model", w_r), x=np.asarray(log["x"]), f=np.asarray(log["f"]),
             yaw=np.asarray(log["yaw"]), yaw_ref=np.asarray(log["yaw_ref"]), t=np.asarray(log["t"]))
    print("done model", w_r, flush=True)


def model_rows():
    rows = []
    for w in W_R:
        if not os.path.exists(path("model", w)):
            continue
        P = problem(w)
        o = np.load(path("model", w))
        X = o["x"][:STEPS]
        F = np.linalg.norm(o["f"], axis=-1)[:STEPS]
        phi = lab.tip_phi(P, X)
        c = np.array([scene.object_center(P.cfg, x) for x in o["x"]])
        rot = (o["yaw"][-1] - o["yaw"][0]) / (o["yaw_ref"][-1] - o["yaw_ref"][0])
        rows.append(dict(kind="model", w_r=w, ctrl="-", rotation_pct=100 * float(rot),
                         max_drift_mm=1e3 * float(np.linalg.norm(c - c[0], axis=1).max()),
                         **gait_stats(P, phi, F, P.cfg["h"])))
    return rows


# ------------------------------ physics --------------------------------------
def phys_one(job):
    w_r, ctrl = job
    P = problem(w_r)
    out = sim.run(P, ctrl, STEPS, true=GAINS[ctrl]["gains"])
    np.savez(path("phys", w_r, ctrl), **out)
    print("done physics", w_r, ctrl, flush=True)


def phys_rows():
    rows = []
    for w in W_R:
        for ctrl in PHYS_CTRL:
            if not os.path.exists(path("phys", w, ctrl)):
                continue
            P = problem(w)
            o = dict(np.load(path("phys", w, ctrl)))
            phi = np.asarray(o["ll_phi"])
            F = np.linalg.norm(o["ll_F"], axis=-1)
            c = np.array([scene.object_center(P.cfg, x) for x in o["ll_x"]])
            v = 1e3 * np.linalg.norm(np.diff(c, axis=0), axis=1) / 0.01
            fast = np.convolve(v > 100.0, np.ones(5), "valid") >= 5
            fast[:int(0.1 / 0.01)] = False  # skip settling into the grasp (as slip_analysis / make_videos)
            ts = float(o["ll_t"][1 + int(np.argmax(fast))]) if fast.any() else None
            m = o["ll_t"] <= (ts if ts else np.inf)
            k = o["t"] <= (ts if ts else np.inf)
            rot = (o["yaw"][k][-1] - o["yaw"][0]) / (o["yaw_ref"][k][-1] - o["yaw_ref"][0])
            Fp = np.linalg.norm(o["F_plan"], axis=-1)
            phi_p = np.array([lab.tip_phi(P, Xp[1:2])[0] for Xp in o["X_pred"]])
            kp = np.arange(len(Fp)) * P.cfg["h"] < (ts if ts else np.inf)  # plans made before the drop
            ps = gait_stats(P, phi_p[kp], Fp[kp], P.cfg["h"])
            Fm = F[m][int(0.2 / 0.01):]  # skip the initial 1 mm approach
            rows.append(dict(kind="physics", w_r=w, ctrl=ctrl, dropped_s=ts, rotation_pct=100 * float(rot),
                             min_F_after_grasp_N=list(np.round(Fm.min(0), 1)) if len(Fm) else None,
                             max_drift_mm=1e3 * float(np.linalg.norm(c[m] - c[0], axis=1).max()),
                             planned_releases=ps["releases"], planned_min_force_N=ps["min_force_N"],
                             **gait_stats(P, phi[m], F[m], 0.01)))
    return rows


def report(rows):
    for r in rows:
        tag = f"{r['kind']:8s} {SHORT}={r['w_r']:<6g} {r['ctrl']:>9s}"
        extra = ""
        if r["kind"] == "physics":
            extra = (f" | {'held 8 s' if r['dropped_s'] is None else 'dropped %.2f s' % r['dropped_s']}"
                     f" | planned releases before drop {r['planned_releases']} (min planned F {r['planned_min_force_N']})"
                     f" | measured min F after 0.2 s {r['min_F_after_grasp_N']}")
        print(f"{tag} rot {r['rotation_pct']:5.0f}% drift {r['max_drift_mm']:7.0f} mm | releases {r['releases']} "
              f"({r['release_s']} s) | gap-only lift-offs {r['gap_liftoffs']} | min F {r['min_force_N']} N | "
              f"median F at gap>3mm {r['force_when_gap_N']} | max gap {r['max_gap_mm']} mm{extra}", flush=True)


def model():
    lab.pmap(model_one, [w for w in W_R if not os.path.exists(path("model", w))])
    rows = model_rows()
    lab.save_csv(os.path.join(OUT, "model.csv" if PARAM == "w_posture" else f"model_{KEY}.csv"), [{k: str(v) for k, v in r.items()} for r in rows])
    report(rows)


def physics():
    ws = [float(a) for a in sys.argv[2:] if not a.startswith("--")] or W_R
    todo = [(w, c) for w in ws for c in PHYS_CTRL if not os.path.exists(path("phys", w, c))]
    if todo:
        lab.pmap(phys_one, todo)
    rows = phys_rows()
    lab.save_csv(os.path.join(OUT, "physics.csv" if PARAM == "w_posture" else f"physics_{KEY}.csv"), [{k: str(v) for k, v in r.items()} for r in rows])
    report(rows)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mr, pr = model_rows(), phys_rows()
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    ws = [r["w_r"] for r in mr]
    ax[0].plot(ws, [np.mean(r["releases"]) for r in mr], "o-k", label="planning model: real releases")
    ax[0].plot(ws, [np.mean(r["gap_liftoffs"]) for r in mr], "o--", color="#9aa0a6",
               label="planning model: gap-only lift-offs")
    col = {"contact": "#e8613c", "osc": "#8e44ad", "ff_torque": "#2a78d4", "ff_pos": "#1aa37a", "pd": "#7f8c8d"}
    for c in PHYS_CTRL:
        rr = [r for r in pr if r["ctrl"] == c]
        if rr:
            ax[0].plot([r["w_r"] for r in rr], [np.mean(r["releases"]) for r in rr], "s-", color=col[c],
                       label=f"physics {c}: real releases")
            ax[2].plot([r["w_r"] for r in rr], [8.0 if r["dropped_s"] is None else r["dropped_s"] for r in rr],
                       "s-", color=col[c], label=c)
    ax[1].plot(ws, [np.min(r["min_force_N"]) for r in mr], "o-k", label="lowest planned force (any finger)")
    ax[1].plot(ws, [np.mean([v for v in r["force_when_gap_N"] if v is not None] or [np.nan]) for r in mr],
               "o--", color="#9aa0a6", label="median planned force at gap > 3 mm")
    ax[1].axhline(F_OFF, color="#c0392b", lw=0.8, ls=":")
    ax[0].set_ylabel("events per finger (8 s)")
    ax[1].set_ylabel("planned force [N]")
    ax[2].set_ylabel("ball held for [s]")
    ax[2].set_ylim(0, 8.5)
    for a in ax:
        a.set_xscale("log")
        a.set_xlabel(LABEL)
        a.legend(fontsize=7)
    fig.suptitle(f"Free Allegro sphere: does changing {SHORT} produce real finger releases? "
                 "(release = gap > 3 mm and force < 0.5 N for >= 0.1 s)", fontsize=10)
    fig.tight_layout()
    name = "homing_gait.png" if PARAM == "w_posture" else f"{KEY}_gait.png"
    fig.savefig(os.path.join(OUT, name), dpi=130)
    print("saved", os.path.join(OUT, name))


if __name__ == "__main__":
    {"model": model, "physics": physics, "plot": plot}[sys.argv[1]]()
