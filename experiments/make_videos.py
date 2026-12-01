"""3-D videos of representative runs of every experiment, for both hands.

Each case re-runs one condition of an experiment (same settings as that
experiment's run.py) with the DG-3F-M and with the Allegro hand, then renders
it offscreen (core/render.py: Drake VTK, oblique + top views, timeline panels)
to experiments/<nn>/results/videos/<hand>_<case>.mp4. The result line in each
video is computed from that run, so the two hands are reported independently.
A summary of all cases goes to experiments/videos_summary.csv.

  .venv/bin/python experiments/make_videos.py            # all cases
  .venv/bin/python experiments/make_videos.py 05 07      # only these experiments
  .venv/bin/python experiments/make_videos.py --system free   # every case (except 07,
        which already sweeps object levels) with the free 6-DOF object instead of the
        hinge: <hand>_free_<case>.mp4, summary in videos_summary_free.csv
  --physics   only the physics-plant cases
  --hand H    only hand H (dg3fm or allegro)
  --tuned     apply the per-hand gains of experiment 06's tuning
              (06_low_level_controller/results/tuned_gains.json) to physics cases
"""
import os
import sys
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core"))
import numpy as np

import lab

# ============================ PARAMETERS =====================================
HANDS = ["dg3fm", "allegro"]
FPS = 25
LOOK = {  # what to look for, per case (shown under the views)
    "gait": "One finger pushes at a time; released fingers lift off, return toward their start pose "
            "(homing cost) and re-contact further back.",
}
CASES = [  # (experiment dir, case, kind, system, cfg overrides, extra, steps, title, look-for)
    ("01_finger_gaiting", "baseline", "model", "rotz", {}, {}, 80,
     "Baseline CI-MPC (planning model)", LOOK["gait"]),
    ("01_finger_gaiting", "no_homing", "model", "rotz", dict(w_posture=0.0), {}, 80,
     "Homing cost removed (W_r = 0)",
     "Without the posture/homing cost the fingers keep pushing and never re-grasp; rotation "
     "stalls when the joints reach their limits."),
    ("02_contact_mode_discovery", "gap15mm", "model", "rotz", dict(grasp_gap=0.015),
     dict(posture="start"), 50, "Fingers start 15 mm away (inside the 25 mm detection tolerance)",
     "Homing reference = this open start pose, so only the contact model can pull the fingers in. "
     "Inside the tolerance the smoothed contact gives a gradient and the planner closes the gap."),
    ("02_contact_mode_discovery", "gap30mm", "model", "rotz", dict(grasp_gap=0.030),
     dict(posture="start"), 50, "Fingers start 30 mm away (beyond the 25 mm detection tolerance)",
     "Beyond qsim's contact_detection_tolerance the contact pairs are dropped: zero gradient, "
     "so DDP has no reason to move the fingers and the object never turns."),
    ("03_prediction_horizon", "N2", "model", "rotz", dict(N=2), {}, 80,
     "Short horizon N = 2 (0.2 s)",
     "With a short horizon the fingers touch down again before they finish the return stroke "
     "(premature re-contact); gait is less regular."),
    ("03_prediction_horizon", "N20", "model", "rotz", dict(N=20), {}, 80,
     "Long horizon N = 20 (2 s)",
     "With a long horizon each finger completes (and overshoots) its return stroke before "
     "re-contacting; transitions are planned further ahead."),
    ("04_trajectory_initialization", "zero_init", "model", "rotz", dict(grasp_gap=0.01),
     dict(warm="zero"), 80, "Zero warm start at every MPC step (fingers start 10 mm away)",
     "Re-initialising every solve from zero controls instead of the shifted previous plan. "
     "Compare with random_init: in the smoothed model both find the same gait."),
    ("04_trajectory_initialization", "random_init", "model", "rotz", dict(grasp_gap=0.01),
     dict(warm="random"), 80, "Random warm start at every MPC step (fingers start 10 mm away)",
     "Random initial controls (sigma 0.01 rad) at every solve. Gait still emerges: "
     "initialisation affects efficiency, not discovery."),
    ("05_planning_execution_gap", "physics_pd", "physics", "rotz", {}, dict(controller="pd"), 80,
     "Physics plant, plain PD tracking of the planned joints",
     "The plan's joint motion assumes force at a distance, so tracking it in second-order "
     "physics leaves the fingertips hovering: no contact, no rotation."),
    ("05_planning_execution_gap", "physics_contact", "physics", "rotz", {},
     dict(controller="contact"), 80, "Physics plant, paper's contact controller",
     "Feeding the planned contact forces forward closes the gap: real contact, real gait."),
    ("06_low_level_controller", "physics_osc", "physics", "rotz", {}, dict(controller="osc"), 80,
     "Physics plant, operational-space control (OSC) + force feed-forward",
     "Same planner, conventional OSC at 1 kHz: tracks as well as the contact controller."),
    ("06_low_level_controller", "physics_ff_pos", "physics", "rotz", {}, dict(controller="ff_pos"),
     80, "Physics plant, FF+pos (joint PD with force feed-forward in the position target)",
     "The simplest feed-forward controller; identical to FF+torque while unsaturated."),
    ("06_low_level_controller", "physics_contact_wf1", "physics", "rotz", {},
     dict(controller="contact", true=dict(cc_w_f=1.0)), 80,
     "Physics plant, contact controller with a high force weight (W_F = 1)",
     "Over-weighting force tracking makes the contact controller chatter and slip."),
    ("08_model_mismatch", "mu0.2_contact", "physics", "rotz", {},
     dict(controller="contact", true=dict(mu=0.2)), 80,
     "True friction mu = 0.2 (planner assumes 1.0), contact controller",
     "Measured-force feedback compensates for the friction error."),
    ("08_model_mismatch", "mu0.2_ff_pos", "physics", "rotz", {},
     dict(controller="ff_pos", true=dict(mu=0.2)), 80,
     "True friction mu = 0.2 (planner assumes 1.0), FF+pos",
     "Without force feedback the fingers slip and the object falls behind the reference."),
    ("08_model_mismatch", "soft_contact_contact", "physics", "rotz", {},
     dict(controller="contact", true=dict(contact_stiffness=1e4)), 80,
     "Softer true contact (1e4 N/m, planner-side 3e4), contact controller",
     "Force tracking pushes the tips into the softer object; the planner cannot start from a "
     "penetrating state (CQDC infeasible), falls back to stale plans and the object stalls."),
    ("09_computational_profiling", "baseline_timing", "model", "rotz", {}, dict(timing=True), 80,
     "Baseline with solve time per MPC step",
     "Right panel: wall-clock DDP solve time per 0.1 s control step (dashed: real time)."),
    ("09_computational_profiling", "tol100mm_timing", "model", "rotz",
     dict(contact_detection_tolerance=0.1, grasp_gap=0.03), dict(posture="start", timing=True), 40,
     "Detection tolerance 100 mm, fingers 30 mm away",
     "A wider tolerance lets the planner discover contact from 30 mm, at ~20x the solve time "
     "(more contact pairs per CQDC solve)."),
]
for lvl in ("rotz", "slide", "planar", "supported", "free"):
    for plant in ("model", "exact"):
        if lvl in ("rotz", "slide") and plant == "exact":
            continue
        CASES.append(("07_unconstrained_object", f"{lvl}_{plant}", plant, lvl, {}, {}, 100,
                      f"Object level '{lvl}', executed in the {'planning model' if plant == 'model' else 'exact (unsmoothed) plant'}",
                      {"rotz": "Object on a hinge (1 DOF).",
                       "slide": "Hinge + one sliding DOF: the grasp must also hold position.",
                       "planar": "Planar object (x, y, yaw): translation must be held by the grasp.",
                       "supported": "Free object resting on a pedestal (gravity + support).",
                       "free": "Free 6-DOF object held only by the fingers against gravity."}[lvl]
                      + (" Planning model: watch for the object held by force at a distance."
                         if plant == "model" else " Exact plant: only real contact can hold it.")))
# =============================================================================
COLORS = ["#2a78d4", "#e8613c", "#1aa37a", "#f2a516"]
TUNED_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "06_low_level_controller", "results",
                          "tuned_gains.json")
TUNED = {}  # set by --tuned (copied into each worker through the job)


def run_case(job):
    import render
    import scene
    import sim
    global TUNED
    if len(job) == 3:
        job, TUNED = job[:2], job[2]
    (exp, case, kind, system, over, extra, steps, title, look), hand = job
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), exp, "results", "videos",
                            f"{hand}_{case}.mp4")
    row = dict(experiment=exp, case=case, hand=hand, kind=kind, video=os.path.relpath(out_path))
    try:
        cfg = lab.make_cfg(system, hand, **over)
        P = lab.setup(cfg)
        nu, thr, h = scene.NU, cfg["contact_phi"], cfg["h"]
        q_ref = P.x0[:nu] if extra.get("posture") == "start" else None
        gains = {}
        if kind == "physics":
            if TUNED:  # per-hand gains from experiment 06's tuning (case-specific settings win)
                gains = {k: v for k, v in TUNED.get(hand, {}).get(extra["controller"], {}).items()
                         if k not in (extra.get("true") or {})}
            out = sim.run(P, extra["controller"], steps, true={**gains, **(extra.get("true") or {})},
                          q_r_ref=q_ref)
            m = sim.metrics(cfg, out)
            t, X = np.r_[0.0, out["ll_t"]], np.vstack([P.x0, out["ll_x"]])
            phi, tp = 1e3 * np.asarray(out["ll_phi"]), out["ll_t"]
            F = np.asarray(out["ll_F"])
            F = np.linalg.norm(F, axis=-1) if F.ndim == 3 else np.abs(F)
            third = dict(title="measured contact force per finger [N]", t=tp,
                         series=[(f"finger {f + 1}", F[:, f], COLORS[f % 4], "-") for f in range(F.shape[1])])
            res = (f"rotation {100 * m['ratio']:.0f}% of commanded, slip {m['slip_mm_s']:.1f} mm/s, "
                   f"planner failures {m['plan_fail']}/{steps}")
            if scene.is_free(cfg):
                c0 = np.asarray(scene.object_center(cfg, X[0]))
                d = 1e3 * np.array([np.linalg.norm(np.asarray(scene.object_center(cfg, x)) - c0) for x in X])
                third = dict(title="object position drift [mm]", t=t, series=[("drift", d, COLORS[1], "-")])
                res += f", max object drift {d.max():.0f} mm"
                row.update(max_drift_mm=float(d.max()))
            row.update(ratio=m["ratio"], slip_mm_s=m["slip_mm_s"], plan_fail=m["plan_fail"])
            yaw_t, yaw, yaw_ref = out["t"], out["yaw"], out["yaw_ref"]
        else:
            warm = None
            if extra.get("warm") == "zero":
                warm = lambda k, x, U: np.zeros_like(U)
            elif extra.get("warm") == "random":
                rng = np.random.default_rng(0)
                warm = lambda k, x, U: rng.normal(0, 0.01, U.shape)
            log = lab.closed_loop(P, steps, q_r_ref=q_ref, plant=None if kind == "model" else "exact",
                                  warm=warm, log_pred=False)
            s = lab.summary(cfg, log)
            t, X = log["t"], log["x"]
            phi = 1e3 * np.asarray(log["phi_tip"])
            tp = t[:len(phi)]
            if extra.get("timing"):
                st = 1e3 * np.asarray(log["time"])
                third = dict(title="DDP solve time per MPC step [ms]", t=t[:len(st)],
                             series=[("solve time", st, COLORS[0], "-")], hlines=[(1e3 * h, "real time")])
            elif scene.is_free(cfg) or system in ("slide", "planar"):
                c0 = np.asarray(scene.object_center(cfg, X[0]))
                d = 1e3 * np.array([np.linalg.norm(np.asarray(scene.object_center(cfg, x)) - c0) for x in X])
                third = dict(title="object position drift [mm]", t=t, series=[("drift", d, COLORS[1], "-")])
            else:
                st = 1e3 * np.asarray(log["time"])
                third = dict(title="DDP solve time per MPC step [ms]", t=t[:len(st)],
                             series=[("solve time", st, COLORS[0], "-")], hlines=[(1e3 * h, "real time")])
            res = (f"rotation {100 * s['ratio']:.0f}% of commanded, re-grasps per finger (min) "
                   f"{s['min_recontacts']}, torque from fingers > {1e3 * thr:.0f} mm away "
                   f"{100 * s['torque_far_frac']:.0f}%, mean solve {s['mean_solve_ms']:.0f} ms")
            if scene.is_free(cfg):
                c0 = np.asarray(scene.object_center(cfg, X[0]))
                dmax = 1e3 * max(np.linalg.norm(np.asarray(scene.object_center(cfg, x)) - c0) for x in X)
                res += f", max object drift {dmax:.0f} mm"
                row.update(max_drift_mm=float(dmax))
            row.update(ratio=s["ratio"], min_recontacts=s["min_recontacts"],
                       torque_far_frac=s["torque_far_frac"], mean_solve_ms=s["mean_solve_ms"])
            yaw_t, yaw, yaw_ref = log["t"], log["yaw"], log["yaw_ref"]
        tol = 1e3 * cfg["contact_detection_tolerance"]
        panels = [
            dict(title="object yaw [deg]", t=yaw_t,
                 series=[("object", np.degrees(yaw), COLORS[0], "-"),
                         ("reference", np.degrees(yaw_ref), "#9aa0a6", "--")]),
            dict(title="fingertip gap to object [mm]", t=tp, ylim=(-1, max(30, tol + 5)),
                 series=[(f"finger {f + 1}", phi[:, f], COLORS[f % 4], "-") for f in range(phi.shape[1])],
                 hlines=[(1e3 * thr, "contact"), (tol, "detection tolerance")]),
            third]
        if kind == "physics" and gains:
            res += f" [tuned gains for this hand: {gains}]"
        hand_name = {"dg3fm": "DG-3F-M (3 fingers, 12 DOF)", "allegro": "Allegro (4 fingers, 16 DOF)"}[hand]
        obj_name = {"rotz": "sphere on a hinge", "slide": "hinge + slide", "planar": "planar object",
                    "supported": "free sphere on a pedestal", "free": "free 6-DOF sphere (gravity)"}[system]
        caption = (f"{exp[:2]}  |  {hand_name}  |  {obj_name}  |  {'second-order physics plant (Drake)' if kind == 'physics' else ('planning model (smoothed CQDC)' if kind == 'model' else 'exact CQDC plant (no smoothing)')}\n"
                   f"{look}\n\nResult of this run: {res}.")
        render.write_video(out_path, P, t, X, f"Exp {exp[:2]}: {title}", caption, panels, thr, fps=FPS)
        row.update(ok=True, result=res)
        print("done", hand, exp, case, res, flush=True)
    except Exception as e:
        row.update(ok=False, error=f"{type(e).__name__}: {str(e).strip()[:160]}")
        print("FAILED", hand, exp, case, row["error"], flush=True)
        traceback.print_exc()
    return row


def as_free(c):
    exp, case, kind, system, over, extra, steps, title, look = c
    return (exp, f"free_{case}", kind, "free", over, extra, steps, f"[free object] {title}",
            "Free 6-DOF sphere held only by the fingers against gravity (no hinge). " + look)


def main():
    args = sys.argv[1:]
    free = "--system" in args and args[args.index("--system") + 1] == "free"
    only = [a for a in args if a[:2].isdigit()]
    cases = [as_free(c) for c in CASES if not c[0].startswith("07")] if free else CASES
    if "--physics" in args:
        cases = [c for c in cases if c[2] == "physics"]
    tuned = {}
    if "--tuned" in args:
        import json
        tuned = json.load(open(TUNED_FILE))
    hands = [args[args.index("--hand") + 1]] if "--hand" in args else HANDS
    if tuned:  # PD has no gains to tune
        cases = [c for c in cases if c[2] != "physics" or c[5].get("controller") != "pd"]
    jobs = [(c, hand, tuned) for c in cases for hand in hands if not only or c[0][:2] in only]
    jobs.sort(key=lambda j: -j[0][6] * (3 if j[0][2] == "physics" or j[0][3] in ("planar", "free") else 1))
    rows = lab.pmap(run_case, jobs)
    name = "videos_summary" + ("_free" if free else "") + ("_tuned" if tuned else "") + ".csv"
    lab.save_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), name), rows)
    print(f"{sum(r['ok'] for r in rows)}/{len(rows)} videos written")


if __name__ == "__main__":
    main()
