"""Experiment 16: hydroelastic vs point contact in the physics plant (free sphere).

The paper executes its plans in Drake with hydroelastic contact; core/sim.py uses
Hunt-Crossley point contact (k = 3e4 N/m) by default. This experiment re-runs the
free-sphere task (1 kg sphere held only by the fingers against gravity, rotate about
z at 0.29 rad/s for 8 s) with every proximity geometry compliant-hydroelastic, at
three moduli, and compares holding and rotation with point contact. The planner
(smoothed CQDC, kappa 100, N 10) is unchanged; only the physics contact model changes.

Cases     hand x controller x contact model
          hands       dg3fm, allegro
          controllers contact (paper; its LQ model assumes point stiffness k = 3e4 N/m,
                      left unchanged), ff_torque (no contact model inside)
          contact     point (k 3e4 N/m); hydroelastic E = 1e6, 1e7, 1e8 Pa
                      (both geometries compliant, mesh resolution hint r / 8)
Gains     Allegro: tuned on the free sphere with point contact (exp. 05,
          tuned_gains_free.json); DG-3F-M: exp. 06 hinge gains for contact, defaults for
          ff_torque. Not retuned for hydroelastic contact.
Metrics   held: object centre stays within 20 mm of its start for the whole run
          (dropped_s otherwise; runs stop at 50 mm); rotation ratio and mean |yaw error|
          up to the drop; real finger releases (gap > 3 mm and force < 0.5 N for >= 0.1 s);
          mean penetration and mean total grip force while touching; slip; planner failures.

  .venv/bin/python experiments/16_hydroelastic_contact/run.py check    # force vs depth per modulus
  .venv/bin/python experiments/16_hydroelastic_contact/run.py run      # all runs (skips existing)
  .venv/bin/python experiments/16_hydroelastic_contact/run.py report   # summary.csv + figure
  .venv/bin/python experiments/16_hydroelastic_contact/run.py video    # one video per run
"""
import itertools
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "core"))
import numpy as np

import lab
import scene
import sim

# ============================ PARAMETERS =====================================
HANDS = ["dg3fm", "allegro"]
CONTROLLERS = ["contact", "ff_torque"]
MODELS = {  # name -> sim `true` overrides
    "point": dict(contact_model="point"),
    "hydro_1e6": dict(contact_model="hydroelastic", hydro_modulus=1e6),
    "hydro_1e7": dict(contact_model="hydroelastic", hydro_modulus=1e7),
    "hydro_1e8": dict(contact_model="hydroelastic", hydro_modulus=1e8),
}
STEPS = 80                 # 8 s
DROP_MM, LOST_MM = 20.0, 50.0
GAP, F_OFF, MIN_S = 0.003, 0.5, 0.1
EXP = os.path.join(HERE, "..")
GAINS = {
    "allegro": {c: g["gains"] for c, g in json.load(open(os.path.join(
        EXP, "05_planning_execution_gap", "results", "controller_tracking", "tuned_gains_free.json"))).items()},
    "dg3fm": {**json.load(open(os.path.join(EXP, "06_low_level_controller", "results", "tuned_gains.json")))["dg3fm"],
              "ff_torque": {}},
}
COLORS = {"point": "#6b7280", "hydro_1e6": "#93c5fd", "hydro_1e7": "#3b82f6", "hydro_1e8": "#1e3a8a"}
FCOL = ["#2a78d4", "#e8613c", "#1aa37a", "#f2a516"]
# =============================================================================
OUT = lab.results_dir(__file__)
RUNS = os.path.join(OUT, "runs")
CASES = list(itertools.product(HANDS, CONTROLLERS, MODELS))


def problem(hand):
    return lab.setup(lab.make_cfg("free", hand))


def path(hand, ctrl, model):
    return os.path.join(RUNS, f"{hand}_{ctrl}_{model}.npz")


def job(spec):
    hand, ctrl, model = spec
    P = problem(hand)
    c0 = np.asarray(scene.object_center(P.cfg, P.x0))

    def lost(t, x):  # stop once the sphere is > LOST_MM from its start
        return 1e3 * np.linalg.norm(np.asarray(scene.object_center(P.cfg, x)) - c0) > LOST_MM
    true = {**GAINS[hand][ctrl], **MODELS[model]}
    t0 = time.perf_counter()
    try:
        o = sim.run(P, ctrl, STEPS, true=true, stop=lost)
        o["wall_s"] = time.perf_counter() - t0
        np.savez(path(*spec), true=json.dumps(true), **o)
    except Exception as e:
        np.savez(path(*spec), true=json.dumps(true), error=f"{type(e).__name__}: {str(e)[:200]}")
    print("done", spec, f"{time.perf_counter() - t0:.0f} s", flush=True)


def run():
    os.makedirs(RUNS, exist_ok=True)
    jobs = [c for c in CASES if not os.path.exists(path(*c))]
    lab.pmap(job, jobs)


# ------------------------------ analysis -------------------------------------
def releases(t, phi, F):
    off = (phi > GAP) & (F < F_OFF)
    dt = float(np.median(np.diff(t)))
    n = []
    for f in range(off.shape[1]):
        e = np.flatnonzero(np.diff(np.r_[0, off[:, f].astype(int), 0]))
        n.append(int(sum((b - a) * dt >= MIN_S for a, b in zip(e[::2], e[1::2]))))
    return n


def row(hand, ctrl, model, P=None):
    o = dict(np.load(path(hand, ctrl, model), allow_pickle=True))
    r = dict(hand=hand, controller=ctrl, contact=model, gains=str(o["true"]))
    if "error" in o:
        r.update(error=str(o["error"]))
        return r
    cfg = (P or problem(hand)).cfg
    x0 = o["x"][0]
    t = np.r_[0.0, o["ll_t"]]
    X = np.vstack([x0, o["ll_x"]])
    c = np.array([np.asarray(scene.object_center(cfg, x)) for x in X])
    d = 1e3 * np.linalg.norm(c - c[0], axis=1)
    lost = np.flatnonzero(d > DROP_MM)
    ts = float(t[lost[0]]) if lost.size else None
    t_end = ts if ts is not None else t[-1]
    keep = o["ll_t"] <= t_end
    phi, F = np.asarray(o["ll_phi"])[keep], np.linalg.norm(o["ll_F"], axis=-1)[keep]
    touch = (phi < 0.0005) & (F > F_OFF)  # within 0.5 mm of nominal contact and loaded
    k = o["t"] <= t_end + 1e-9
    yaw, ref = o["yaw"][k], o["yaw_ref"][k]
    ratio = float((yaw[-1] - yaw[0]) / (ref[-1] - ref[0])) if ref[-1] != ref[0] else np.nan
    rel = releases(o["ll_t"][keep], phi, F)
    slip = np.asarray(o["ll_slip"])[keep]
    r.update(held=ts is None, dropped_s=ts, t_run_s=float(t[-1]),
             rotation_deg=float(np.degrees(yaw[-1] - yaw[0])), ratio=ratio,
             mean_abs_yaw_err_deg=float(np.degrees(np.mean(np.abs(yaw - ref)))),
             max_drift_mm=float(d[t <= t_end].max()),
             releases=int(sum(rel)), releases_per_finger=rel,
             mean_penetration_mm=float(-1e3 * phi[touch & (phi < 0)].mean()) if (touch & (phi < 0)).any() else 0.0,
             max_penetration_mm=float(-1e3 * phi.min()) if phi.size else np.nan,
             mean_grip_N=float(F.sum(axis=1).mean()) if F.size else np.nan,
             touching_frac=float(touch.mean()) if touch.size else np.nan,
             slip_mm_s=float(1e3 * np.nanmean(slip)) if np.isfinite(slip).any() else np.nan,
             plan_fail=int(np.sum(o["fail"])), wall_s=float(o["wall_s"]),
             realtime_factor=float(o["wall_s"] / t[-1]))
    return r


def rows():
    out = []
    for hand in HANDS:  # scene.py holds the active hand globally: analyse one hand at a time
        P = problem(hand)
        out += [row(*c, P=P) for c in CASES if c[0] == hand and os.path.exists(path(*c))]
    return out


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R = rows()
    lab.save_csv(os.path.join(OUT, "summary.csv"), R)
    json.dump(R, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=str)
    metrics = [("time held [s] (8 s = whole run)", lambda r: r["dropped_s"] if r.get("dropped_s") is not None
                else r.get("t_run_s", np.nan)),
               ("rotation up to the drop [% of commanded]", lambda r: 100 * r.get("ratio", np.nan)),
               ("mean penetration while touching [mm]", lambda r: r.get("mean_penetration_mm", np.nan)),
               ("mean total grip force [N]", lambda r: r.get("mean_grip_N", np.nan))]
    fig, axes = plt.subplots(len(HANDS), len(metrics), figsize=(4.2 * len(metrics), 3.4 * len(HANDS)))
    w = 0.8 / len(MODELS)
    for i, hand in enumerate(HANDS):
        for jm, (title, fn) in enumerate(metrics):
            ax = axes[i, jm]
            for km, model in enumerate(MODELS):
                ys = []
                for c in CONTROLLERS:
                    r = next((r for r in R if (r["hand"], r["controller"], r["contact"]) == (hand, c, model)), None)
                    ys.append(np.nan if r is None or "error" in r else fn(r))
                xs = np.arange(len(CONTROLLERS)) + (km - (len(MODELS) - 1) / 2) * w
                ax.bar(xs, ys, w * 0.95, color=COLORS[model], label=model.replace("hydro_", "hydro E="))
                for xx, yy in zip(xs, ys):
                    if np.isfinite(yy):
                        ax.text(xx, yy, f"{yy:.0f}" if abs(yy) >= 10 else f"{yy:.1f}", ha="center", va="bottom",
                                fontsize=7)
            ax.set_xticks(range(len(CONTROLLERS)), CONTROLLERS)
            ax.set_title(f"{hand}: {title}", fontsize=9)
            ax.grid(axis="y", alpha=0.3)
            if jm == 0:
                ax.axhline(STEPS * 0.1, color="k", lw=0.8, ls="--")
            if i == 0 and jm == 0:
                ax.legend(fontsize=7, loc="upper right")
    fig.suptitle("Free sphere in Drake: point contact (k 3e4 N/m) vs compliant hydroelastic contact", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "hydroelastic_vs_point.png"), dpi=150)
    print("saved", os.path.join(OUT, "hydroelastic_vs_point.png"))
    for r in R:
        print(r["hand"], r["controller"], r["contact"],
              {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()
               if k in ("held", "dropped_s", "ratio", "releases", "mean_penetration_mm", "mean_grip_N",
                        "slip_mm_s", "plan_fail", "realtime_factor", "error")})


# ------------------------------ checks / videos ------------------------------
def check():
    """Static normal force of a fingertip sphere pressed into the object sphere, per contact model
    (both geometries compliant-hydroelastic: integral of the pressure field over the contact surface)."""
    from pydrake.all import (AddCompliantHydroelasticProperties, AddMultibodyPlantSceneGraph, DiagramBuilder,
                             HydroelasticContactRepresentation, ProximityProperties, RigidTransform, Sphere,
                             SpatialInertia)
    rows_ = []
    for hand in HANDS:
        cfg = problem(hand).cfg
        r_tip, R = cfg["hand_spheres"]["tip"][0][-1], cfg["obj_radius"]
        for model, mo in MODELS.items():
            for d in (0.0005, 0.001, 0.002, 0.003, 0.005):
                if mo["contact_model"] == "point":
                    F = sim.SIM["contact_stiffness"] * d
                else:
                    b = DiagramBuilder()
                    plant, sg = AddMultibodyPlantSceneGraph(b, 1e-3)
                    bodies = []
                    for name, r in (("obj", R), ("tip", r_tip)):
                        body = plant.AddRigidBody(name, SpatialInertia.SolidSphereWithMass(0.1, r))
                        props = ProximityProperties()
                        AddCompliantHydroelasticProperties(sim.SIM["hydro_hint_frac"] * r, mo["hydro_modulus"], props)
                        plant.RegisterCollisionGeometry(body, RigidTransform(), Sphere(r), name, props)
                        bodies.append(body)
                    plant.Finalize()
                    dg = b.Build()
                    ctx = dg.CreateDefaultContext()
                    plant.SetFreeBodyPose(plant.GetMyMutableContextFromRoot(ctx), bodies[1],
                                          RigidTransform([R + r_tip - d, 0, 0]))
                    qo = sg.get_query_output_port().Eval(sg.GetMyContextFromRoot(ctx))
                    F = 0.0
                    for s in qo.ComputeContactSurfaces(HydroelasticContactRepresentation.kPolygon):
                        e = s.poly_e_MN()
                        F += sum(s.area(f) * e.EvaluateCartesian(f, s.centroid(f)) for f in range(s.num_faces()))
                rows_.append(dict(hand=hand, contact=model, depth_mm=1e3 * d, force_N=float(F)))
    lab.save_csv(os.path.join(OUT, "force_vs_depth.csv"), rows_)
    for hand in HANDS:
        print(hand, f"(tip r {1e3 * problem(hand).cfg['hand_spheres']['tip'][0][-1]:.0f} mm, sphere r 40 mm)")
        for model in MODELS:
            print(f"  {model:10s}", "  ".join(f"{r['depth_mm']:.1f} mm: {r['force_N']:6.2f} N" for r in rows_
                                             if r["hand"] == hand and r["contact"] == model))


def video_one(spec):
    import render
    hand, ctrl, model = spec
    P = problem(hand)
    r = row(hand, ctrl, model, P)
    if "error" in r:
        return
    o = dict(np.load(path(*spec), allow_pickle=True))
    cfg = P.cfg
    t, X = np.r_[0.0, o["ll_t"]], np.vstack([o["x"][0], o["ll_x"]])
    tp, phi, F = o["ll_t"], 1e3 * np.asarray(o["ll_phi"]), np.linalg.norm(o["ll_F"], axis=-1)
    c = np.array([np.asarray(scene.object_center(cfg, x)) for x in X])
    d = 1e3 * np.linalg.norm(c - c[0], axis=1)
    nf = phi.shape[1]
    panels = [
        dict(title="object yaw [deg]", t=o["t"], series=[("sphere", np.degrees(o["yaw"]), FCOL[0], "-"),
                                                          ("reference", np.degrees(o["yaw_ref"]), "#9aa0a6", "--")]),
        dict(title="fingertip gap to sphere [mm] (< 0: penetration)", t=tp,
             ylim=(min(-1.0, 1.1 * float(np.nanmin(phi))), max(10.0, float(np.nanmax(phi[tp <= (r["dropped_s"] or 99)])) + 2)),
             series=[(f"finger {f + 1}", phi[:, f], FCOL[f % 4], "-") for f in range(nf)], hlines=[(0.0, "contact")]),
        dict(title="measured contact force per finger [N]", t=tp,
             series=[(f"finger {f + 1}", F[:, f], FCOL[f % 4], "-") for f in range(nf)]),
        dict(title="sphere position drift [mm]", t=t, series=[("drift", d, FCOL[1], "-")],
             ylim=(0, max(10.0, 1.2 * float(d.max()))))]
    cname = {"point": "point contact (Hunt-Crossley, k 3e4 N/m)"}.get(
        model, f"compliant hydroelastic contact, E = {MODELS[model].get('hydro_modulus', 0):.0e} Pa")
    held = (f"held for the whole {r['t_run_s']:.0f} s" if r["held"] else f"DROPPED at {r['dropped_s']:.2f} s")
    res = (f"{held}; rotation {r['rotation_deg']:.0f} deg ({100 * r['ratio']:.0f}% of commanded up to the drop), "
           f"{r['releases']} real finger releases, mean penetration {r['mean_penetration_mm']:.1f} mm, "
           f"mean grip {r['mean_grip_N']:.0f} N, planner failures {r['plan_fail']}/{STEPS}")
    hand_name = {"dg3fm": "DG-3F-M (3 fingers)", "allegro": "Allegro (4 fingers)"}[hand]
    caption = (f"16  |  {hand_name}  |  free 6-DOF sphere (1 kg, gravity)  |  {cname}\n"
               f"Controller {ctrl}, gains {GAINS[hand][ctrl]} (tuned with point contact). Planner unchanged "
               f"(kappa {cfg['kappa']:g}, N {cfg['N']}).\n\nResult of this run: {res}.")
    out = os.path.join(OUT, "videos", f"{hand}_{ctrl}_{model}.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    render.write_video(out, P, t, X, f"Hydroelastic vs point contact: {hand}, {ctrl}, {model}", caption, panels,
                       cfg["contact_phi"], fps=25)
    print("video", out, "|", res, flush=True)


def videos():
    lab.pmap(video_one, [c for c in CASES if os.path.exists(path(*c))])


if __name__ == "__main__":
    for cmd in sys.argv[1:]:
        {"check": check, "run": run, "report": report, "video": videos}[cmd]()
