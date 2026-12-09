"""10 Rod rotation: a cylindrical rod in the Allegro hand, on a hinge (rotz) and free.

Question  Does CI-MPC rotate a rod, and does it finger-gait? Unlike the sphere, a horizontal
          rod spun about the vertical axis sweeps its ends away from the fingers, so a finger
          that stays put loses the rod: turning it far needs releases and re-contacts.
Cases     rod_axis
            horizontal  rod along y lying across index / middle / ring (from -x), thumb
                        opposite (+x); spun about the vertical axis through its centre
            vertical    rod along z pinched by all four fingertips; rolled about its own axis
                        (close to the sphere task)
          system  rotz (vertical hinge through the rod centre, as the sphere) or free (6-DOF,
                  gravity, held only by the fingers; run_free settings)
Plants    model    CI-MPC executed in its own smoothed model (lab.closed_loop)
          exact    the unsmoothed CQDC SOCP (still quasi-dynamic)
          physics  Drake second-order plant + low-level controller (contact, osc); untuned:
                   rotz uses the Allegro hinge gains (06 tuned_gains.json), free the
                   free-sphere gains (05 .../tuned_gains_free.json, 1 kg sphere)
Geometry  rod radius 20 mm, mass 0.1 kg; length 140 mm (horizontal) / 100 mm (vertical).
          Planner: a row of spheres along the axis (scene.py rod_shape "spheres"; Drake has no
          AutoDiff sphere-cylinder distance, so qsim cannot differentiate a true cylinder),
          ridges 0.16 mm deep; physics: the true cylinder.
A real release = gap > 3 mm and force < 0.5 N, both for >= 0.1 s (planned force in model /
exact, measured force in physics), as in 05 homing_gait.py / gait_sweep.py.

  .venv/bin/python experiments/10_rod_rotation/run.py run      # all runs (skips existing)
  .venv/bin/python experiments/10_rod_rotation/run.py report
  .venv/bin/python experiments/10_rod_rotation/run.py video    # one video per run
"""
import itertools
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "core"))
import numpy as np

import lab
import scene
import sim

# ============================ PARAMETERS =====================================
HAND = "allegro"
STEPS = 80
ROD = dict(object="rod", rod_radius=0.02, obj_mass=0.1)
AXES = {
    "horizontal": dict(rod_axis="y", rod_length=0.14, rod_grasp_s=[0.04, 0.0, -0.04, 0.0],
                       finger_azimuth=np.radians([180.0, 180.0, 180.0, 0.0])),
    "vertical": dict(rod_axis="z", rod_length=0.10, rod_grasp_s=[0.0] * 4),  # sphere azimuths
}
SYSTEMS = ["rotz", "free"]
PLANTS = ["model", "exact", "contact", "osc"]
GAP, F_OFF, MIN_S = 0.003, 0.5, 0.1
LOST_MM = 20.0   # free: the rod is lost once its centre is > 20 mm from where it started. (The
                 # sphere studies used centre speed > 100 mm/s, but the light rod chatters in the
                 # grasp at that speed long before it falls.)
ROOT = os.path.join(HERE, "..")
GAINS = {"rotz": json.load(open(os.path.join(ROOT, "06_low_level_controller", "results", "tuned_gains.json")))[HAND],
         "free": {c: v["gains"] for c, v in json.load(open(os.path.join(
             ROOT, "05_planning_execution_gap", "results", "controller_tracking", "tuned_gains_free.json"))).items()}}
# =============================================================================
OUT = lab.results_dir(__file__)
CASES = list(itertools.product(SYSTEMS, AXES, PLANTS))


def problem(system, axis):
    return lab.setup(lab.make_cfg(system, HAND, **ROD, **AXES[axis]))


def path(system, axis, plant):
    return os.path.join(OUT, f"{system}_{axis}_{plant}.npz")


def job(spec):
    system, axis, plant = spec
    P = problem(system, axis)
    try:
        if plant in ("model", "exact"):
            log = lab.closed_loop(P, STEPS, plant=None if plant == "model" else "exact", log_pred=False)
            np.savez(path(*spec), **{k: log[k] for k in ("x", "f", "phi_tip", "tau", "phi", "time", "iters",
                                                         "yaw", "yaw_ref", "t")})
        else:
            g = GAINS[system][plant]
            np.savez(path(*spec), gains=json.dumps(g), **sim.run(P, plant, STEPS, true=g))
    except Exception as e:
        np.savez(path(*spec), error=f"{type(e).__name__}: {str(e)[:200]}")
    print("done", spec, flush=True)


def run():
    jobs = [c for c in CASES if not os.path.exists(path(*c))]
    print(f"{len(jobs)} runs to do", flush=True)
    if jobs:
        lab.pmap(job, jobs)
    report()


# ------------------------------ analysis -------------------------------------
def release_runs(mask, dt):
    out, start = [], None
    for i, v in enumerate(list(np.asarray(mask, bool)) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if (i - start) * dt >= MIN_S - 1e-9:
                out.append((round(start * dt, 2), round(i * dt, 2)))
            start = None
    return out


def releases(phi, F, dt):
    """[(finger, start, end)] of real releases."""
    return [(f, s, e) for f in range(phi.shape[1]) for s, e in release_runs((phi[:, f] > GAP) & (F[:, f] < F_OFF), dt)]


def drop_time(cfg, t, X):
    if not scene.is_free(cfg):
        return None
    c = np.array([scene.object_center(cfg, x) for x in X])
    lost = 1e3 * np.linalg.norm(c - c[0], axis=1) > LOST_MM
    return float(t[int(np.argmax(lost))]) if lost.any() else None


def row(system, axis, plant):
    o = dict(np.load(path(system, axis, plant), allow_pickle=False))
    r = dict(system=system, axis=axis, plant=plant)
    if "error" in o:
        return dict(r, error=str(o["error"]))
    P = problem(system, axis)
    cfg = P.cfg
    if plant in ("model", "exact"):
        t, X = o["t"], o["x"]
        phi, F, dt = o["phi_tip"], np.linalg.norm(o["f"], axis=-1), cfg["h"]
        tp = t[:len(phi)]
    else:
        t, X = np.r_[0.0, o["ll_t"]], np.vstack([P.x0, o["ll_x"]])
        phi, F, dt, tp = np.asarray(o["ll_phi"]), np.linalg.norm(o["ll_F"], axis=-1), 0.01, o["ll_t"]
        r.update(gains=str(o["gains"]), plan_failures=int(np.sum(o["fail"])))
    ts = drop_time(cfg, t, X)
    k = o["t"] <= (ts if ts is not None else np.inf)
    rot = (o["yaw"][k][-1] - o["yaw"][0]) / (o["yaw_ref"][k][-1] - o["yaw_ref"][0])
    keep = tp <= (ts if ts is not None else np.inf)
    rel = releases(phi[keep], F[keep], dt)
    c = np.array([scene.object_center(cfg, x) for x in X])
    r.update(held_s=ts, rotation_deg=round(float(np.degrees(o["yaw"][k][-1] - o["yaw"][0])), 1),
             commanded_deg=round(float(np.degrees(o["yaw_ref"][-1] - o["yaw_ref"][0])), 1),
             ratio=round(float(rot), 3), mean_abs_err_deg=round(float(np.degrees(np.abs(o["yaw"][k] - o["yaw_ref"][k]).mean())), 2),
             max_drift_mm=round(1e3 * float(np.linalg.norm(c[t <= (ts or np.inf)] - c[0], axis=1).max()), 1),
             releases_per_finger=[sum(f == j for f, _, _ in rel) for j in range(phi.shape[1])],
             releases=[f"f{f + 1} {s:.1f}-{e:.1f} s" for f, s, e in sorted(rel, key=lambda z: z[1])],
             gap_liftoffs=[len(release_runs(phi[keep][:, j] > GAP, dt)) for j in range(phi.shape[1])],
             min_force_N=round(float(F[keep].min()), 2))
    if plant in ("model", "exact"):
        far = o["phi"] > cfg["contact_phi"]
        tot = np.abs(o["tau"]).sum()
        r["torque_far_frac"] = round(float(np.abs(o["tau"])[far].sum() / tot), 3) if tot > 0 else None
        r["mean_solve_ms"] = round(1e3 * float(np.mean(o["time"][1:])))
    return r


def rows():
    return [row(*c) for c in CASES if os.path.exists(path(*c))]


def report():
    rr = rows()
    lab.save_csv(os.path.join(OUT, "rod.csv"), [{k: str(v) for k, v in r.items()} for r in rr])
    for r in rr:
        tag = f"{r['system']:4s} {r['axis']:10s} {r['plant']:7s}"
        if "error" in r:
            print(tag, "ERROR", r["error"][:120], flush=True)
            continue
        held = "" if r["system"] == "rotz" else ("held 8 s    " if r["held_s"] is None else f"lost {r['held_s']:5.2f} s  ")
        extra = f" far torque {r['torque_far_frac']}" if "torque_far_frac" in r else f" planner fails {r['plan_failures']}"
        print(f"{tag} {held}rot {r['rotation_deg']:7.1f}/{r['commanded_deg']:.0f} deg ({100 * r['ratio']:.0f}%) "
              f"err {r['mean_abs_err_deg']:5.1f} deg drift {r['max_drift_mm']:5.1f} mm | real releases "
              f"{r['releases_per_finger']} | gap lift-offs {r['gap_liftoffs']} | min F {r['min_force_N']} N |{extra}",
              flush=True)


# ------------------------------ videos ---------------------------------------
COLORS = ["#2a78d4", "#e8613c", "#1aa37a", "#f2a516"]
PLANT_NAME = {"model": "planning model (smoothed CQDC)", "exact": "exact CQDC plant (no smoothing)",
              "contact": "Drake physics, paper's contact controller", "osc": "Drake physics, OSC + force feed-forward"}
AXIS_NAME = {"horizontal": "horizontal rod (140 mm) across the fingers, spun about the vertical axis",
             "vertical": "vertical rod (100 mm) pinched by four fingertips, rolled about its own axis"}


def video_one(spec):
    import render
    system, axis, plant = spec
    r = row(system, axis, plant)
    if "error" in r:
        return
    o = dict(np.load(path(*spec)))
    P = problem(system, axis)
    cfg = P.cfg
    if plant in ("model", "exact"):
        t, X = o["t"], o["x"]
        phi, F = 1e3 * o["phi_tip"], np.linalg.norm(o["f"], axis=-1)
        tp = t[:len(phi)]
        ftitle = "planned contact force [N]" if plant == "model" else "contact force (exact plant) [N]"
    else:
        t, X = np.r_[0.0, o["ll_t"]], np.vstack([P.x0, o["ll_x"]])
        phi, F, tp = 1e3 * np.asarray(o["ll_phi"]), np.linalg.norm(o["ll_F"], axis=-1), o["ll_t"]
        ftitle = "measured contact force [N]"
    nf = phi.shape[1]
    ts = r["held_s"]
    panels = [
        dict(title="rod yaw [deg]", t=o["t"], series=[("rod", np.degrees(o["yaw"]), COLORS[0], "-"),
                                                      ("reference", np.degrees(o["yaw_ref"]), "#9aa0a6", "--")]),
        dict(title="fingertip gap to rod [mm]", t=tp,
             ylim=(-1, max(20.0, float(np.nanmax(phi[tp <= (ts or np.inf)])) + 2)),
             series=[(f"finger {f + 1}", phi[:, f], COLORS[f % 4], "-") for f in range(nf)],
             hlines=[(1e3 * GAP, "3 mm")]),
        dict(title=ftitle, t=tp, series=[(f"finger {f + 1}", F[:, f], COLORS[f % 4], "-") for f in range(nf)],
             hlines=[(F_OFF, "0.5 N")])]
    if system == "free":
        c = np.array([scene.object_center(cfg, x) for x in X])
        d = 1e3 * np.linalg.norm(c - c[0], axis=1)
        panels.append(dict(title="rod position drift [mm]" + (" (axis capped after the drop)" if ts else ""), t=t,
                           series=[("drift", d, COLORS[1], "-")],
                           ylim=(0, max(10.0, 2 * float(d[t <= (ts or np.inf)].max())))))
    held = ("" if system == "rotz" else
            ("held for the whole run; " if ts is None else f"LOST at {ts:.2f} s (centre > 20 mm from its start); before that: "))
    res = (f"{held}rotation {r['rotation_deg']:.0f} of {r['commanded_deg']:.0f} deg commanded ({100 * r['ratio']:.0f}%), "
           f"mean |yaw error| {r['mean_abs_err_deg']:.1f} deg"
           + (f", max drift {r['max_drift_mm']:.0f} mm" if system == "free" else "")
           + f"; {sum(r['releases_per_finger'])} real finger releases"
           + (f" ({', '.join(r['releases'])})" if r["releases"] else "")
           + (f"; torque from fingers > 3 mm away {100 * r['torque_far_frac']:.0f}%" if r.get("torque_far_frac") is not None else "")
           + (f"; planner failures {r['plan_failures']}/{STEPS}; gains {r['gains']} (not tuned for the rod)" if "gains" in r else ""))
    sysname = "on a vertical hinge through its centre" if system == "rotz" else "free 6-DOF, gravity, held only by the fingers"
    caption = (f"10  |  Allegro (4 fingers, 16 DOF)  |  {AXIS_NAME[axis]}, {sysname}  |  {PLANT_NAME[plant]}\n"
               f"Rod radius 20 mm, 0.1 kg. Planner contact smoothing kappa = {cfg['kappa']:g}, reference "
               f"{cfg['omega_ref']:g} rad/s. A real release = gap > 3 mm and force < 0.5 N for >= 0.1 s.\n\n"
               f"Result of this run: {res}.")
    out = os.path.join(OUT, "videos", f"allegro_rod_{system}_{axis}_{plant}.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    render.write_video(out, P, t, X, f"Rod rotation: {axis} rod, {system}, {plant}", caption, panels,
                       cfg["contact_phi"], fps=25)
    print("video", out, "|", res, flush=True)


def videos():
    sel = [c for c in CASES if os.path.exists(path(*c))]
    lab.pmap(video_one, sel)


if __name__ == "__main__":
    {"run": run, "report": report, "video": videos}[sys.argv[1]]()
