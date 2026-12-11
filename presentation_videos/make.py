"""Presentation videos: CI-MPC in the planning model (smoothed CQDC), both hands, and
with --physics in the Drake second-order physics plant through the paper's contact
controller (tuned gains: exp 06 per hand; free-object gains of exp 05 for the Allegro
on free / supported objects). Output: rotz_planner/, free_planner/, physics_rotz/, physics_free/
(hinged and pedestal cases under rotz), each with a summary.csv.

Cases (each for the DG-3F-M and the Allegro hand):
  sphere_rotz      sphere on a vertical hinge (paper Fig. 4a)
  valve_rotz       spoked valve on a vertical hinge (core/run_valve.py settings)
  sphere_supported free sphere resting on a pedestal (paper Fig. 4b)
  rod_rotz_vertical    rod on a vertical hinge along its own axis (exp 10 settings)
  rod_rotz_horizontal  horizontal rod on a vertical hinge through its centre (exp 10 settings)
  sphere_free, valve_free, rod_free_vertical, rod_free_horizontal
                   the same objects free in 6-DOF (no hinge / base), held against gravity

  .venv/bin/python presentation_videos/make.py            # all cases
  .venv/bin/python presentation_videos/make.py valve_rotz allegro  # only these cases / hands
  .venv/bin/python presentation_videos/make.py --physics           # physics plant + contact controller
  .venv/bin/python presentation_videos/make.py --free [--physics]  # only the free-object cases
"""
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "core"))
import numpy as np

import lab
import run_valve
import scene

HANDS = ["dg3fm", "allegro"]
COLORS = ["#2a78d4", "#e8613c", "#1aa37a", "#f2a516"]
ROD = dict(object="rod", rod_radius=0.02, obj_mass=0.1)
EXP = os.path.join(HERE, "..", "experiments")


def out_dir(name, physics):
    """rotz_planner/, free_planner/, physics_rotz/, physics_free/ (hinged and supported cases: rotz)."""
    kind = "free" if "free" in name else "rotz"
    return os.path.join(HERE, f"physics_{kind}" if physics else f"{kind}_planner")
GAP, F_OFF, MIN_S = 0.003, 0.5, 0.1   # a real release: gap > 3 mm and force < 0.5 N for >= 0.1 s


def gains(hand, system):
    import json
    if system in ("supported", "free") and hand == "allegro":  # gains tuned on the free sphere
        return json.load(open(os.path.join(EXP, "05_planning_execution_gap", "results", "controller_tracking",
                                           "tuned_gains_free.json")))["contact"]["gains"]
    return json.load(open(os.path.join(EXP, "06_low_level_controller", "results", "tuned_gains.json")))[hand]["contact"]


def valve_over(hand):
    over = {**run_valve.VALVE_CFG, **run_valve.VALVE_HAND_CFG[hand]}
    for k in ("build_dir", "result_prefix", "mpc_steps"):
        over.pop(k, None)
    return over, run_valve.VALVE_HAND_CFG[hand].get("mpc_steps", run_valve.VALVE_CFG["mpc_steps"])


def rod_over(hand, axis):
    nf = 3 if hand == "dg3fm" else 4
    if axis == "vertical":
        return dict(ROD, rod_axis="z", rod_length=0.10, rod_grasp_s=[0.0] * nf)
    if hand == "allegro":
        return dict(ROD, rod_axis="y", rod_length=0.14, rod_grasp_s=[0.04, 0.0, -0.04, 0.0],
                    finger_azimuth=np.radians([180.0, 180.0, 180.0, 0.0]))
    # DG-3F-M: each finger starts in its fixed vertical plane (0, +-120 deg), so fingers 2, 3 grasp
    # the far side of the rod where those planes cross it: s = +-r_target * tan(60 deg), r_target = 32 mm
    s = 0.032 * np.sqrt(3)
    return dict(ROD, rod_axis="y", rod_length=0.14, rod_grasp_s=[0.0, s, -s],
                finger_azimuth=np.radians([0.0, 180.0, 180.0]))


def case(name, hand):
    """(system, cfg overrides, steps, title, object description)"""
    if name == "sphere_rotz":
        return "rotz", {}, 80, "Sphere on a hinge", "sphere on a vertical hinge (yaw only)"
    if name == "valve_rotz":
        over, steps = valve_over(hand)
        return "rotz", over, steps, "Valve on a hinge", "3-spoke valve on a vertical hinge (yaw only)"
    if name == "sphere_supported":
        # Allegro: the default 30 mm pedestal cuts into the middle finger's proximal link at the
        # start (phase-1 infeasible); a 10 mm pedestal (bottom z = 35 mm) clears it
        return "supported", (dict(support_bottom=0.035) if hand == "allegro" else {}), 100, "Sphere on a pedestal", "free 6-DOF sphere resting on a pedestal (gravity)"
    if name == "rod_rotz_vertical":
        return "rotz", rod_over(hand, "vertical"), 80, "Vertical rod on a hinge", \
            "vertical rod (r 20 mm, 100 mm) on a hinge along its axis"
    if name == "rod_rotz_horizontal":
        return "rotz", rod_over(hand, "horizontal"), 80, "Horizontal rod on a hinge", \
            "horizontal rod (r 20 mm, 140 mm) on a vertical hinge through its centre"
    # Free 6-DOF objects (no hinge, no support): held by the fingers against gravity
    if name == "sphere_free":
        return "free", {}, FREE_STEPS, "Free sphere", "free 6-DOF sphere (1 kg, gravity), held only by the fingers"
    if name == "valve_free":
        over, _ = valve_over(hand)
        over.update(valve_base_radius=None, obj_mass=0.1)  # no fixed valve body; light wheel
        return "free", over, FREE_STEPS, "Free valve", "free 6-DOF 3-spoke valve (0.1 kg, gravity), held only by the fingers"
    if name == "rod_free_vertical":
        return "free", rod_over(hand, "vertical"), FREE_STEPS, "Free vertical rod", \
            "free 6-DOF vertical rod (r 20 mm, 100 mm, 0.1 kg, gravity)"
    if name == "rod_free_horizontal":
        return "free", rod_over(hand, "horizontal"), FREE_STEPS, "Free horizontal rod", \
            "free 6-DOF horizontal rod (r 20 mm, 140 mm, 0.1 kg, gravity)"
    raise KeyError(name)


FREE_STEPS = 80
LOST_MM = 50.0   # free objects: lost once the centre is > 50 mm from its start (physics runs stop there)
CASES = ["sphere_rotz", "valve_rotz", "sphere_supported", "rod_rotz_vertical", "rod_rotz_horizontal",
         "sphere_free", "valve_free", "rod_free_vertical", "rod_free_horizontal"]


def drift(cfg, t, X):
    """Object-centre drift [mm] and the time it first exceeds 20 mm (None: never)."""
    c = np.array([np.asarray(scene.object_center(cfg, x)) for x in X])
    d = 1e3 * np.linalg.norm(c - c[0], axis=1)
    lost = np.flatnonzero(d > 20.0)
    return d, (float(t[lost[0]]) if lost.size else None)


def run(job):
    import render
    name, hand = job
    out = os.path.join(out_dir(name, False), f"{hand}_{name}.mp4")
    try:
        system, over, steps, title, obj = case(name, hand)
        cfg = lab.make_cfg(system, hand, **over)
        P = lab.setup(cfg)
        log = lab.closed_loop(P, steps, log_pred=False)
        s = lab.summary(cfg, log)
        t, X = log["t"], log["x"]
        phi = 1e3 * np.asarray(log["phi_tip"])
        tp = t[:len(phi)]
        thr, tol = cfg["contact_phi"], 1e3 * cfg["contact_detection_tolerance"]
        panels = [
            dict(title="object yaw [deg]", t=log["t"],
                 series=[("object", np.degrees(log["yaw"]), COLORS[0], "-"),
                         ("reference", np.degrees(log["yaw_ref"]), "#9aa0a6", "--")]),
            dict(title="fingertip gap to object [mm]", t=tp, ylim=(-1, max(30, tol + 5)),
                 series=[(f"finger {f + 1}", phi[:, f], COLORS[f % 4], "-") for f in range(phi.shape[1])],
                 hlines=[(1e3 * thr, "contact"), (tol, "detection tolerance")])]
        if scene.is_free(cfg):
            d, ts = drift(cfg, t, X)
            panels.append(dict(title="object position drift [mm]", t=t, series=[("drift", d, COLORS[1], "-")]))
        else:
            st = 1e3 * np.asarray(log["time"])
            panels.append(dict(title="DDP solve time per MPC step [ms]", t=t[:len(st)],
                               series=[("solve time", st, COLORS[0], "-")], hlines=[(1e3 * cfg["h"], "real time")]))
        rot = np.degrees(log["yaw"][-1] - log["yaw"][0])
        res = (f"rotation {rot:.0f} deg ({100 * s['ratio']:.0f}% of commanded), re-grasps per finger (min) "
               f"{s['min_recontacts']}, mean solve {s['mean_solve_ms']:.0f} ms")
        if scene.is_free(cfg):
            res += (f"; DROPPED at {ts:.2f} s (centre > 20 mm from its start)" if ts is not None
                    else f", max object drift {d.max():.0f} mm")
        hand_name = {"dg3fm": "DG-3F-M (3 fingers, 12 DOF)", "allegro": "Allegro (4 fingers, 16 DOF)"}[hand]
        caption = (f"{hand_name}  |  {obj}  |  planning model (smoothed CQDC, kappa = {cfg['kappa']:g})\n"
                   f"CI-MPC, horizon N = {cfg['N']}, commanded {cfg['omega_ref']:g} rad/s.\n\n"
                   f"Result of this run: {res}.")
        render.write_video(out, P, t, X, f"CI-MPC: {title}", caption, panels, thr, fps=25)
        print("done", hand, name, res, flush=True)
        return dict(case=name, hand=hand, ok=True, result=res)
    except Exception as e:
        traceback.print_exc()
        print("FAILED", hand, name, f"{type(e).__name__}: {e}", flush=True)
        return dict(case=name, hand=hand, ok=False, result=f"{type(e).__name__}: {str(e)[:200]}")


def releases(t, phi, F):
    """Real finger releases per finger (gap > 3 mm and force < 0.5 N for >= 0.1 s)."""
    off = (phi > GAP) & (F < F_OFF)
    dt = float(np.median(np.diff(t)))
    n = []
    for f in range(off.shape[1]):
        e = np.flatnonzero(np.diff(np.r_[0, off[:, f].astype(int), 0]))
        n.append(int(sum((b - a) * dt >= MIN_S for a, b in zip(e[::2], e[1::2]))))
    return n


def run_physics(job):
    import render
    import sim
    name, hand = job
    out = os.path.join(out_dir(name, True), f"{hand}_{name}_physics.mp4")
    try:
        system, over, steps, title, obj = case(name, hand)
        cfg = lab.make_cfg(system, hand, **over)
        P = lab.setup(cfg)
        g = gains(hand, system)
        stop = None
        if scene.is_free(cfg):
            c0 = np.asarray(scene.object_center(cfg, P.x0))
            stop = lambda t_, x_: 1e3 * np.linalg.norm(np.asarray(scene.object_center(cfg, x_)) - c0) > LOST_MM
        o = sim.run(P, "contact", steps, true=g, stop=stop)
        m = sim.metrics(cfg, o)
        t, X = np.r_[0.0, o["ll_t"]], np.vstack([P.x0, o["ll_x"]])
        tp = o["ll_t"]
        phi = np.asarray(o["ll_phi"])
        F = np.asarray(o["ll_F"])
        F = np.linalg.norm(F, axis=-1) if F.ndim == 3 else np.abs(F)
        thr = cfg["contact_phi"]
        rel = releases(tp, phi, F)
        panels = [
            dict(title="object yaw [deg]", t=o["t"],
                 series=[("object", np.degrees(o["yaw"]), COLORS[0], "-"),
                         ("reference", np.degrees(o["yaw_ref"]), "#9aa0a6", "--")]),
            dict(title="fingertip gap to object [mm]", t=tp, ylim=(-1, max(20.0, 1.1 * float(np.nanmax(1e3 * phi)))),
                 series=[(f"finger {f + 1}", 1e3 * phi[:, f], COLORS[f % 4], "-") for f in range(phi.shape[1])],
                 hlines=[(1e3 * GAP, "3 mm")]),
            dict(title="measured contact force per finger [N]", t=tp,
                 series=[(f"finger {f + 1}", F[:, f], COLORS[f % 4], "-") for f in range(F.shape[1])],
                 hlines=[(F_OFF, "0.5 N")])]
        rot = np.degrees(o["yaw"][-1] - o["yaw"][0])
        res = (f"rotation {rot:.0f} deg ({100 * m['ratio']:.0f}% of commanded), real finger releases "
               f"{sum(rel)} (per finger {rel}), slip {m['slip_mm_s']:.1f} mm/s, planner failures {m['plan_fail']}/{steps}")
        row = dict(case=name, hand=hand, ok=True, ratio=m["ratio"], releases=sum(rel))
        if scene.is_free(cfg):
            d, ts = drift(cfg, t, X)
            panels.append(dict(title="object position drift [mm]", t=t, series=[("drift", d, COLORS[1], "-")]))
            if ts is not None:
                panels[-1]["ylim"] = (0, 60)
                panels[-1]["title"] = "object position drift [mm] (axis capped)"
                res += f"; DROPPED at {ts:.2f} s (centre > 20 mm from its start)"
            else:
                res += f", max object drift {d.max():.0f} mm"
            row.update(max_drift_mm=float(d.max()), dropped_s=ts)
        hand_name = {"dg3fm": "DG-3F-M (3 fingers, 12 DOF)", "allegro": "Allegro (4 fingers, 16 DOF)"}[hand]
        caption = (f"{hand_name}  |  {obj}  |  Drake second-order physics (1 kHz), paper's contact controller (100 Hz)\n"
                   f"CI-MPC plans in the smoothed model (kappa = {cfg['kappa']:g}, N = {cfg['N']}), commanded "
                   f"{cfg['omega_ref']:g} rad/s. Gains {g} (tuned on the sphere).\n\n"
                   f"Result of this run: {res}.")
        render.write_video(out, P, t, X, f"CI-MPC + contact controller (physics): {title}", caption, panels, thr, fps=25)
        print("done", hand, name, res, flush=True)
        row.update(result=res)
        return row
    except Exception as e:
        traceback.print_exc()
        print("FAILED", hand, name, f"{type(e).__name__}: {e}", flush=True)
        return dict(case=name, hand=hand, ok=False, result=f"{type(e).__name__}: {str(e)[:200]}")


def main():
    physics = "--physics" in sys.argv
    sel = [c for c in CASES if c in sys.argv[1:]] or CASES
    if "--free" in sys.argv:
        sel = [c for c in sel if "free" in c]
    hands = [h for h in HANDS if h in sys.argv[1:]] or HANDS
    for c in sel:
        os.makedirs(out_dir(c, physics), exist_ok=True)
    rows = lab.pmap(run_physics if physics else run, [(c, h) for c in sel for h in hands])
    import csv
    for d in sorted({out_dir(c, physics) for c in sel}):  # one summary.csv per folder
        mine = [r for r in rows if out_dir(r["case"], physics) == d]
        path = os.path.join(d, "summary.csv")
        if os.path.exists(path):  # keep rows of cases not re-run
            new = {(r["case"], r["hand"]) for r in mine}
            mine = [r for r in csv.DictReader(open(path)) if (r["case"], r["hand"]) not in new] + mine
        lab.save_csv(path, mine)


if __name__ == "__main__":
    main()
