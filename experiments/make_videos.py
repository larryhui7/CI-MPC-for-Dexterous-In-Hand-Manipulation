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
  --free-tuned  Allegro, free sphere, every low-level controller with the gains tuned on the
              free-rotation task (05_planning_execution_gap/results/controller_tracking/
              tuned_gains_free.json): 06_low_level_controller/results/videos/allegro_free_physics_<ctrl>_no_finger_gaiting.mp4
  --free-tuned 3000 10000   the same at planner smoothing kappa = 3000 / 10000 with the gains retuned there
              (tuned_gains_free_kappa<K>.json): allegro_free_physics_<ctrl>_kappa<K>.mp4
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
FREE_TUNED_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "05_planning_execution_gap", "results",
                               "controller_tracking", "tuned_gains_free.json")
FREE_LOOK = {  # controller -> (title, what to look for)
    "pd": ("plain PD tracking of the planned joints",
           "No force feed-forward: the planned joints stop 1-3 mm short of the sphere, so PD alone "
           "cannot squeeze it."),
    "ff_torque": ("FF+torque (joint PD + gravity + J^T F_plan)",
                  "Planned contact force added as joint torque; a soft joint PD lets the fingers push "
                  "past the planned positions to deliver it."),
    "ff_pos": ("FF+pos (force feed-forward folded into the PD target)",
               "Planned contact force added as a joint-target offset tau_ff/kp; soft joints."),
    "contact": ("paper's contact controller (LQ admittance)",
                "Tracks the plan and the planned contact force with measured-force feedback; "
                "force weight W_F = 0.1 (100x exp. 06's hinge value)."),
    "osc": ("operational-space control (OSC) + force feed-forward",
            "Fingertip task-space impedance at 1 kHz plus the planned force; bandwidth 100 rad/s."),
}


def free_tuned_cases(kappa=None):
    """(case, gains) for every low-level controller on the free sphere (Allegro).
    kappa: planner contact smoothing; uses tuned_gains_free_kappa<K>.json (controller_tracking.py tune --kappa K)."""
    import json
    if kappa:
        return free_kappa_cases(kappa)
    best = json.load(open(FREE_TUNED_FILE))
    out = []
    for c in ("pd", "ff_torque", "ff_pos", "contact", "osc"):
        g = best[c]["gains"]
        title, look = FREE_LOOK[c]
        out.append((("06_low_level_controller", f"free_physics_{c}_no_finger_gaiting", "physics", "free", {},
                     dict(controller=c, true=g), 80,
                     f"[free object] Physics plant, {title}, free-rotation-tuned gains",
                     "Free 6-DOF sphere held only by the fingers against gravity (no hinge). " + look
                     + f" Gains tuned on this task: {g}."), "allegro"))
    return out


EXTRA_KAPPA = {3000.0: [("osc", dict(osc_omega=100.0, osc_k_null=3.0), "gait")]}  # gaiting runs not selected


def free_kappa_cases(kappa):
    import json
    best = json.load(open(FREE_TUNED_FILE.replace(".json", f"_kappa{kappa:g}.json")))
    sel = [(c, best[c]["gains"], "") for c in ("ff_torque", "ff_pos", "contact", "osc") if c in best]
    out = []
    for c, g, tag in sel + EXTRA_KAPPA.get(float(kappa), []):
        title, look = FREE_LOOK[c]
        out.append((("06_low_level_controller", f"free_physics_{c}_kappa{kappa:g}" + (f"_{tag}" if tag else ""),
                     "physics", "free", dict(kappa=float(kappa)), dict(controller=c, true=g), 80,
                     f"[free object, kappa = {kappa:g}] Physics plant, {title}",
                     f"Less contact smoothing in the planner (kappa = {kappa:g}, default 100): less force at a "
                     "distance, so the plan can really release fingers. " + look.split(";")[0].split(" force weight")[0].rstrip(". ")
                     + f". Gains retuned at this kappa: {g}."), "allegro"))
    return out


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
    row = dict(experiment=exp, case=case, hand=hand, kind=kind, video=os.path.relpath(out_path, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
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
        ts = None
        if kind == "physics" and scene.is_free(cfg):  # hold time: first sustained ball speed > 100 mm/s
            c = np.array([np.asarray(scene.object_center(cfg, x)) for x in X])
            v = 1e3 * np.linalg.norm(np.diff(c, axis=0), axis=1) / np.maximum(np.diff(t), 1e-9)
            n_hold = max(1, int(round(0.05 / np.median(np.diff(t)))))
            fast = np.convolve(v > 100.0, np.ones(n_hold), "valid") >= n_hold
            fast[:int(np.searchsorted(t, 0.1))] = False  # skip settling into the grasp (as slip_analysis.slip_time)
            ts = t[1 + int(np.argmax(fast))] if fast.any() else None
            if ts is not None:  # rotation / drift up to the drop (after it they only describe the fall)
                k = out["t"] <= ts
                rot = (out["yaw"][k][-1] - out["yaw"][0]) / (out["yaw_ref"][k][-1] - out["yaw_ref"][0])
                dd = 1e3 * np.linalg.norm(c[t <= ts] - c[0], axis=1).max()
                res = (f"dropped at {ts:.2f} s; before the drop: rotation {100 * rot:.0f}% of commanded, "
                       f"max object drift {dd:.0f} mm; planner failures {m['plan_fail']}/{steps}")
            res = res if ts is not None else "held for the whole run, " + res
            row.update(dropped_s=ts)
            # real releases before the drop: gap > 3 mm and force < 0.5 N for >= 0.1 s
            ph, Fm = np.asarray(out["ll_phi"]), np.linalg.norm(np.asarray(out["ll_F"]), axis=-1)
            keep = out["ll_t"] <= (ts if ts is not None else np.inf)
            off = (ph[keep] > 0.003) & (Fm[keep] < 0.5)
            rel = []
            for f in range(off.shape[1]):
                e = np.flatnonzero(np.diff(np.r_[0, off[:, f].astype(int), 0]))
                rel += [f"f{f + 1} {out['ll_t'][a]:.1f} s" for a, b in zip(e[::2], e[1::2]) if (b - a) * 0.01 >= 0.1]
            res += f", real finger releases before any drop: {len(rel)}" + (f" ({', '.join(rel)})" if rel else "")
            row.update(releases=len(rel))
        if kind == "physics" and exp[:2] in ZOOM_GAP:  # measured gaps are mm-scale: zoom so re-grasps show
            g = phi[np.asarray(tp) <= (ts if ts is not None else np.inf)]
            gmax = float(np.nanmax(g)) if g.size else 0.0
            top = min(GAP_CAP_MM, max(5.0, 1.15 * gmax))
            panels[1]["ylim"] = (-0.5, top)
            panels[1]["title"] = ("fingertip gap to object [mm], zoomed" + (" to pre-drop gaps" if ts is not None else "")
                                  + (f", > {GAP_CAP_MM:.0f} clipped" if 1.15 * gmax > GAP_CAP_MM else ""))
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


ZOOM_GAP = ("06",)  # experiments whose physics videos use a data-scaled gap axis instead of 0-30 mm
GAP_CAP_MM = 20.0   # zoomed gap axis never exceeds this (re-grasps are mm-scale; larger excursions are clipped)


def merge_csv(path, rows):
    """Update rows of an existing summary (same experiment, case, hand) instead of overwriting the file."""
    key = lambda r: (r.get("experiment"), r.get("case"), r.get("hand"))
    old = []
    if os.path.exists(path):
        import csv
        old = list(csv.DictReader(open(path)))
    new = {key(r): r for r in rows}
    merged = [new.pop(key(r), r) for r in old] + list(new.values())
    lab.save_csv(path, merged)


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
    kap = []
    if "--free-tuned" in args:
        kap = [float(a) for a in args[args.index("--free-tuned") + 1:] if a.replace(".", "").isdigit()]
        jobs = [j for k in (kap or [None]) for j in free_tuned_cases(k)]
        if "--case" in args:  # only cases whose name contains one of these strings
            want = args[args.index("--case") + 1].split(",")
            jobs = [j for j in jobs if any(w == j[0][1] for w in want)]
    rows = lab.pmap(run_case, jobs)
    name = (("videos_summary_free_tuned_06" + ("_kappa" if kap else "") + ".csv") if "--free-tuned" in args else
            "videos_summary" + ("_free" if free else "") + ("_tuned" if tuned else "") + ".csv")
    merge_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), name), rows)
    print(f"{sum(r['ok'] for r in rows)}/{len(rows)} videos written")


if __name__ == "__main__":
    main()
