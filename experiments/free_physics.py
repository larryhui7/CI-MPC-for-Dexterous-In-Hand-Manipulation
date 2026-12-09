"""Experiments 01-04 re-run on the free sphere in Drake physics (Allegro).

Every closed-loop condition of experiments 01-04 is re-run with the free 6-DOF sphere
(1 kg, gravity, held only by the fingers; run_free settings: omega_ref 0.29 rad/s,
u_max 0.2 rad) executed in the Drake second-order plant through a low-level controller,
instead of on the hinge in the planning model. Planner-only analyses (gradient probes,
single long plans, counterfactuals, open-loop warm-start comparisons, exact-plant runs)
have no physics counterpart and are not repeated.

Controllers  contact (paper), osc, ff_pos; gains tuned on the free-rotation task at the
             baseline (05 .../controller_tracking/tuned_gains_free.json), not retuned per
             condition.
Conditions   01: W_r, kappa, omega_ref, N, terminal W_r scale, u_max, joint limits (8 s)
             02: initial gap x kappa / posture reference / detection tolerance, far finger 3,
                 stroke-end azimuth shift, grasp offset, random initial controls (5 s)
             03: horizon N, (T, h) grid with u_max scaled by h / 0.1, discovery gaps (8 s)
             04: MPC warm starts (shift, zero, homing, random x3, multistart, contact
                 heuristic) from the grasp and from a 10 mm gap (8 s)
             Free-sphere values differ from the hinge where the baseline differs: u_max
             ablation {0.05, 0.1, 0.4} around the free 0.2; omega_ref list as in 01 (free
             baseline 0.29).
Metrics      drop = ball-centre speed > 100 mm/s for 5 ticks (50 ms), ignoring the first
             0.1 s; a run is stopped once the ball is 60 mm from its start (lost).
             Real release = measured gap > 3 mm and measured force < 0.5 N for >= 0.1 s,
             before the drop and after that finger first touched (> 0.5 N). Rotation / errors are computed up to the drop.

  .venv/bin/python experiments/free_physics.py run [01 02 03 04]   # skips existing runs
  .venv/bin/python experiments/free_physics.py report
  .venv/bin/python experiments/free_physics.py video [01 ...]      # renders the saved runs
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "core"))
import numpy as np

import lab
import scene
import sim

# ============================ PARAMETERS =====================================
HAND = "allegro"
CTRLS = ["contact", "osc", "ff_pos"]
EXPS = {"01": "01_finger_gaiting", "02": "02_contact_mode_discovery", "03": "03_prediction_horizon",
        "04": "04_trajectory_initialization"}
GAINS = {c: v["gains"] for c, v in json.load(open(os.path.join(
    HERE, "05_planning_execution_gap", "results", "controller_tracking", "tuned_gains_free.json"))).items()}
GAP, F_OFF, MIN_S = 0.003, 0.5, 0.1       # real release
DROP_V, DROP_N, SKIP_S = 100.0, 5, 0.1    # drop detector (as slip_analysis / make_videos)
STOP_MM = 60.0                            # stop the run once the ball is this far from its start
F_TOUCH = 0.5                             # [N] a finger "touches" above this measured force
# =============================================================================


def _mod(exp):
    spec = importlib.util.spec_from_file_location(f"exp{exp}", os.path.join(HERE, EXPS[exp], "run.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def out_dir(exp, kind="runs"):
    d = os.path.join(HERE, EXPS[exp], "results", "free_physics" if kind == "runs" else "videos/free_physics")
    os.makedirs(d, exist_ok=True)
    return d


def fmt(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return "-".join(fmt(x) for x in np.ravel(v))
    return f"{v:g}" if isinstance(v, (float, int, np.floating)) else str(v)


# ------------------------------ conditions -----------------------------------
def conditions():
    """[(exp, case, spec)]; spec: cfg overrides plus driver keys (posture, U0_sigma, seed,
    joint_limits, warm, steps, label)."""
    base = lab.make_cfg("free", HAND)
    out = []
    # 01 -----------------------------------------------------------------------
    m1 = _mod("01")
    abl = dict(m1.ABLATIONS)
    abl["u_max"] = [0.05, 0.1, 0.4]
    out.append(("01", "baseline", dict(steps=m1.STEPS, label="Baseline (W_r 0.1, kappa 100, N 10)")))
    for k, vals in abl.items():
        for v in vals:
            if k == "joint_limits":
                if v != "urdf":
                    out.append(("01", f"joint_limits_{v}", dict(joint_limits=v, steps=m1.STEPS,
                                                               label=f"Joint limits {v}")))
                continue
            if np.isclose(v, base[k]):
                continue
            out.append(("01", f"{k}{fmt(v)}", {k: v, "steps": m1.STEPS, "label": f"{k} = {fmt(v)}"}))
    out.append(("01", "joint_limits_relaxed_w_posture0", dict(joint_limits="relaxed", w_posture=0.0,
                                                               steps=m1.STEPS,
                                                               label="Relaxed joint limits, W_r = 0")))
    # 02 -----------------------------------------------------------------------
    m2 = _mod("02")
    S2 = m2.STEPS
    for d in m2.GAPS_MM:
        for k in m2.KAPPAS:
            out.append(("02", f"B_gap{fmt(d)}_kappa{fmt(k)}", dict(grasp_gap=1e-3 * d, kappa=k, posture="start",
                                                                  steps=S2, label=f"gap {fmt(d)} mm, kappa {fmt(k)}, posture ref = start")))
        for p in ("grasp", "none"):
            out.append(("02", f"B_gap{fmt(d)}_posture_{p}", dict(grasp_gap=1e-3 * d, posture=p, steps=S2,
                                                                label=f"gap {fmt(d)} mm, posture ref = {p}")))
        for tol in m2.TOLERANCES:
            if tol != 0.025:
                out.append(("02", f"B_gap{fmt(d)}_tol{fmt(1e3 * tol)}mm",
                            dict(grasp_gap=1e-3 * d, contact_detection_tolerance=tol, posture="start", steps=S2,
                                 label=f"gap {fmt(d)} mm, detection tolerance {fmt(1e3 * tol)} mm")))
    for g in m2.FAR_FINGER_GAPS_MM:
        for p in ("grasp", "start"):
            out.append(("02", f"C_finger3_gap{fmt(g)}_posture_{p}",
                        dict(grasp_gap=[1e-3, 1e-3, 1e-3 * g, 1e-3], posture=p, steps=S2,
                             label=f"finger 3 at {fmt(g)} mm (others 1 mm), posture ref = {p}")))
    for a in m2.AZIMUTH_SHIFTS_DEG:
        for p in ("grasp", "start"):
            out.append(("02", f"D_azimuth{fmt(a)}_posture_{p}",
                        dict(finger_azimuth=np.asarray(base["finger_azimuth"]) + np.radians(a), posture=p,
                             steps=S2, label=f"contacts shifted {fmt(a)} deg along the rotation, posture ref = {p}")))
    for g in m2.BASIN_GAPS_MM:
        for o in m2.BASIN_OFFSETS_MM:
            out.append(("02", f"E_gap{fmt(g)}_offset{fmt(o)}",
                        dict(grasp_gap=1e-3 * g, grasp_center_offset=np.array([1e-3 * o, 0, 0]), posture="start",
                             steps=S2, label=f"gap {fmt(g)} mm, grasp offset {fmt(o)} mm, posture ref = start")))
    for g in m2.INIT_GAPS_MM:
        for s in m2.INIT_SIGMAS:
            for sd in range(m2.INIT_SEEDS if s > 0 else 1):
                out.append(("02", f"I_gap{fmt(g)}_sigma{fmt(s)}_seed{sd}",
                            dict(grasp_gap=1e-3 * g, posture="start", U0_sigma=s, seed=sd, steps=S2,
                                 label=f"gap {fmt(g)} mm, random initial controls sigma {fmt(s)} rad (seed {sd})")))
    # 03 -----------------------------------------------------------------------
    m3 = _mod("03")
    um = base["u_max"]
    for n in m3.HORIZONS:
        out.append(("03", f"N{n}", dict(N=n, steps=int(round(m3.T_SIM / 0.1)), label=f"horizon N = {n} (h = 0.1 s)")))
    for T in m3.DURATIONS:
        for h in m3.STEP_SIZES:
            n = int(round(T / h))
            if h == 0.1 and n in m3.HORIZONS:
                continue
            out.append(("03", f"T{fmt(T)}_h{fmt(h)}", dict(N=n, h=h, u_max=um * h / 0.1,
                                                          steps=int(round(m3.T_SIM / h)),
                                                          label=f"T = {fmt(T)} s, h = {fmt(h)} s (N = {n})")))
    for g in m3.DISCOVERY_GAPS_MM:
        for n in m3.DISCOVERY_N:
            out.append(("03", f"gap{fmt(g)}_N{n}", dict(N=n, grasp_gap=1e-3 * g, steps=int(round(m3.T_SIM / 0.1)),
                                                       label=f"fingers start {fmt(g)} mm away, N = {n}")))
    # 04 -----------------------------------------------------------------------
    m4 = _mod("04")
    for st, over in (("grasp", {}), ("gap10", dict(grasp_gap=0.010))):
        for meth in m4.METHODS_MPC:
            for sd in (range(3) if meth == "random" else [0]):
                out.append(("04", f"{st}_{meth}" + (f"_seed{sd}" if meth == "random" else ""),
                            dict(over, warm=meth, seed=sd, steps=m4.STEPS,
                                 label=f"start {st}, warm start {meth}" + (f" (seed {sd})" if meth == "random" else ""))))
    return out


def path(exp, case, ctrl):
    return os.path.join(out_dir(exp), f"{HAND}_{ctrl}_{case}.npz")


# ------------------------------ one run --------------------------------------
def nominal_grasp(spec):
    keep = {k: v for k, v in spec.items() if k in ("kappa", "N", "h", "contact_detection_tolerance")}
    return lab.setup(lab.make_cfg("free", HAND, **keep)).x0[:scene.NU]


def drop_time(cfg, t, X):
    c = np.array([scene.object_center(cfg, x) for x in X])
    v = 1e3 * np.linalg.norm(np.diff(c, axis=0), axis=1) / np.maximum(np.diff(t), 1e-9)
    fast = np.convolve(v > DROP_V, np.ones(DROP_N), "valid") >= DROP_N
    fast[:int(np.searchsorted(t, SKIP_S))] = False
    return round(float(t[1 + int(np.argmax(fast))]), 2) if fast.any() else None, c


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


def summarize(cfg, o, steps):
    t, X = np.r_[0.0, o["ll_t"]], np.vstack([o["x"][0], o["ll_x"]])
    ts, c = drop_time(cfg, t, X)
    lost_early = len(o["ll_t"]) < int(round(steps * cfg["h"] / 0.01)) - 1
    end = ts if ts is not None else np.inf
    m = o["ll_t"] <= end
    phi, F = o["ll_phi"][m], o["ll_Fn"][m]
    k = o["t"] <= end
    yaw, yr = o["yaw"][k], o["yaw_ref"][k]
    touch = F > F_TOUCH
    rel = []
    for f in range(phi.shape[1]):  # only after the finger has touched (a finger that starts away is not released)
        off = (phi[:, f] > GAP) & (F[:, f] < F_OFF)
        off[:int(np.argmax(touch[:, f])) if touch[:, f].any() else len(off)] = False
        rel += [(f, s, e) for s, e in release_runs(off, 0.01)]
    first = [float(o["ll_t"][m][np.argmax(touch[:, f])]) if touch[:, f].any() else None for f in range(phi.shape[1])]
    dyaw = yr[-1] - yr[0] if len(yr) > 1 else 0.0
    return dict(held=ts is None and not lost_early, dropped_s=ts,
                rotation_deg=round(float(np.degrees(yaw[-1] - yaw[0])), 1) if len(yaw) else 0.0,
                ratio=round(float((yaw[-1] - yaw[0]) / dyaw), 3) if abs(dyaw) > 1e-9 else None,
                mean_abs_err_deg=round(float(np.degrees(np.abs(yaw - yr).mean())), 2) if len(yaw) else None,
                max_drift_mm=round(1e3 * float(np.linalg.norm(c[t <= end] - c[0], axis=1).max()), 1),
                releases=len(rel), releases_per_finger=[sum(f == j for f, _, _ in rel) for j in range(phi.shape[1])],
                release_list=[f"f{f + 1} {s:.1f}-{e:.1f} s" for f, s, e in sorted(rel, key=lambda z: z[1])],
                gap_liftoffs=sum(len(release_runs(phi[:, f] > GAP, 0.01)) for f in range(phi.shape[1])),
                fingers_touched=int(sum(x is not None for x in first)),
                first_touch_s=min([x for x in first if x is not None], default=None),
                plan_failures=int(np.sum(o["fail"])),
                mean_solve_ms=round(1e3 * float(np.nanmean(o["time"])), 0) if np.isfinite(o["time"]).any() else None)


def job(args):
    exp, case, spec, ctrl = args
    spec = dict(spec)
    steps, label = spec.pop("steps"), spec.pop("label")
    posture, sigma, seed = spec.pop("posture", "default"), spec.pop("U0_sigma", 0.0), spec.pop("seed", 0)
    limits, warm = spec.pop("joint_limits", "urdf"), spec.pop("warm", None)
    row = dict(experiment=exp, case=case, controller=ctrl, label=label)
    try:
        cfg = lab.make_cfg("free", HAND, **spec)
        P = lab.setup(cfg)
    except AssertionError as e:
        np.savez(path(exp, case, ctrl), row=json.dumps(dict(row, error=f"unreachable start: {str(e)[:80]}")))
        return
    if limits == "relaxed":
        P.q_lim = (np.full(scene.NU, -10.0), np.full(scene.NU, 10.0))
    q_ref = None
    if posture == "grasp" or (exp == "04"):
        q_ref = nominal_grasp(spec)
    elif posture == "none":
        cfg["w_posture"] = 0.0
    U0 = np.random.default_rng(seed).normal(0, sigma, (cfg["N"], scene.NU)) if sigma else None
    solver = None
    if warm is not None:
        m4 = _mod("04")
        rng = np.random.default_rng(seed)
        solver = lambda P_, x, U_shift, cost, it: m4.solve(P_, x, warm, U_shift, cost,
                                                           m4.BUDGET_MPC if it == cfg["max_iter_mpc"] else it,
                                                           q_ref, rng)
    c0 = np.asarray(scene.object_center(cfg, P.x0))
    stop = lambda t, x: 1e3 * np.linalg.norm(np.asarray(scene.object_center(cfg, x)) - c0) > STOP_MM
    try:
        o = sim.run(P, ctrl, steps, true=GAINS[ctrl], q_r_ref=q_ref, U0=U0, solver=solver, stop=stop)
    except RuntimeError as e:
        np.savez(path(exp, case, ctrl), row=json.dumps(dict(row, error=f"planner: {str(e)[:100]}")))
        return
    o["ll_Fn"] = np.linalg.norm(o["ll_F"], axis=-1)
    keep = {k: o[k] for k in ("ll_t", "ll_x", "ll_phi", "ll_Fn", "x", "t", "yaw", "yaw_ref", "fail", "time")}
    keep["F_plan_n"] = np.linalg.norm(np.asarray(o["F_plan"]), axis=-1)
    row.update(summarize(cfg, keep, steps), gains=GAINS[ctrl])
    np.savez(path(exp, case, ctrl), row=json.dumps(row, default=float), spec=json.dumps(
        dict(spec, posture=posture, U0_sigma=sigma, seed=seed, joint_limits=limits, warm=warm, steps=steps),
        default=lambda v: np.asarray(v).tolist()), **keep)
    print("done", exp, case, ctrl, "held" if row["held"] else f"dropped {row['dropped_s']}", flush=True)


def jobs(only=None):
    cs = [c for c in conditions() if not only or c[0] in only]
    js = [(e, k, s, c) for e, k, s in cs for c in CTRLS if not os.path.exists(path(e, k, c))]
    cost = lambda j: j[2].get("steps", 80) * j[2].get("N", 10) * (3 if j[2].get("warm") == "multistart" else 1)
    return sorted(js, key=lambda j: -cost(j))


def run():
    only = [a for a in sys.argv[2:] if a in EXPS]
    js = jobs(only)
    print(f"{len(js)} runs to do", flush=True)
    if js:
        lab.pmap(job, js)
    report()


# ------------------------------ report ---------------------------------------
def rows(exp):
    out = []
    for e, k, s in conditions():
        if e != exp:
            continue
        for c in CTRLS:
            p = path(e, k, c)
            if os.path.exists(p):
                out.append(json.loads(str(np.load(p)["row"])))
    return out


def report():
    for exp in EXPS:
        rr = rows(exp)
        if not rr:
            continue
        lab.save_csv(os.path.join(out_dir(exp), "summary.csv"), [{k: str(v) for k, v in r.items()} for r in rr])
        held = [r for r in rr if r.get("held")]
        print(f"== {exp}: {len(rr)} runs, {len(held)} held the whole run, "
              f"{sum(r.get('releases', 0) > 0 for r in rr)} with a real release, "
              f"{sum('error' in r for r in rr)} errors", flush=True)


# ------------------------------ videos ---------------------------------------
COLORS = ["#2a78d4", "#e8613c", "#1aa37a", "#f2a516"]
CNAME = {"contact": "paper's contact controller", "osc": "OSC + force feed-forward",
         "ff_pos": "FF+pos (force as joint offset)"}
ENAME = {"01": "01 Finger gaiting", "02": "02 Contact-mode discovery", "03": "03 Prediction horizon",
         "04": "04 Trajectory initialization"}


def video_path(exp, case, ctrl):
    return os.path.join(out_dir(exp, "videos"), f"{HAND}_{ctrl}_{case}.mp4")


def video_one(args):
    import render
    exp, case, ctrl = args
    o = dict(np.load(path(exp, case, ctrl)))
    r = json.loads(str(o["row"]))
    if "error" in r:
        return
    spec = json.loads(str(o["spec"]))
    over = {k: (np.array(v) if isinstance(v, list) else v) for k, v in spec.items()
            if k not in ("posture", "U0_sigma", "seed", "joint_limits", "warm", "steps")}
    P = lab.setup(lab.make_cfg("free", HAND, **over))
    cfg = P.cfg
    t, X = np.r_[0.0, o["ll_t"]], np.vstack([o["x"][0], o["ll_x"]])
    ts = r["dropped_s"]
    c = np.array([scene.object_center(cfg, x) for x in X])
    d = 1e3 * np.linalg.norm(c - c[0], axis=1)
    phi = 1e3 * o["ll_phi"]
    panels = [
        dict(title="object yaw [deg]", t=o["t"][:len(o["yaw"])],
             series=[("object", np.degrees(o["yaw"]), COLORS[0], "-"),
                     ("reference", np.degrees(o["yaw_ref"]), "#9aa0a6", "--")]),
        dict(title="fingertip gap to object [mm] (measured)", t=o["ll_t"], ylim=(-1, 30),
             series=[(f"finger {f + 1}", phi[:, f], COLORS[f % 4], "-") for f in range(phi.shape[1])],
             hlines=[(1e3 * GAP, "3 mm")]),
        dict(title="measured contact force [N]", t=o["ll_t"],
             series=[(f"finger {f + 1}", o["ll_Fn"][:, f], COLORS[f % 4], "-") for f in range(phi.shape[1])],
             hlines=[(F_OFF, "0.5 N")]),
        dict(title="object position drift [mm]" + (" (axis capped after the drop)" if ts else ""), t=t,
             series=[("drift", d, COLORS[1], "-")],
             ylim=(0, max(10.0, 2 * float(d[t <= (ts or np.inf)].max()))))]
    res = (("held for the whole run; " if r["held"] else
            (f"DROPPED at {ts:.2f} s; before the drop: " if ts else "lost; "))
           + (f"rotation {r['rotation_deg']:.0f} deg ({100 * r['ratio']:.0f}% of commanded), " if r["ratio"] is not None else "")
           + f"max drift {r['max_drift_mm']:.0f} mm; {r['releases']} real finger releases"
           + (f" ({', '.join(r['release_list'])})" if r["release_list"] else "")
           + f"; fingers that touched {r['fingers_touched']}/4; planner failures {r['plan_failures']}")
    caption = (f"{ENAME[exp]}  |  Allegro (4 fingers, 16 DOF)  |  free 6-DOF sphere, 1 kg, gravity  |  Drake physics, "
               f"{CNAME[ctrl]}\nCondition: {r['label']}. Gains tuned on the free-rotation task at the baseline: {r['gains']}. "
               f"Real release = measured gap > 3 mm and force < 0.5 N for >= 0.1 s.\n\nResult of this run: {res}.")
    render.write_video(video_path(exp, case, ctrl), P, t, X, f"Exp {exp} on the free sphere, physics ({ctrl}): {r['label']}",
                       caption, panels, cfg["contact_phi"], fps=25)
    print("video", exp, case, ctrl, flush=True)


def videos():
    only = [a for a in sys.argv[2:] if a in EXPS]
    js = [(e, k, c) for e, k, _ in conditions() if not only or e in only for c in CTRLS
          if os.path.exists(path(e, k, c)) and not os.path.exists(video_path(e, k, c))]
    print(f"{len(js)} videos to render", flush=True)
    if js:
        lab.pmap(video_one, js)


def plot():
    """Summary figure: 01 hold time per condition, 02 hold rate vs start gap, 03 hold time vs horizon."""
    import re
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def hold(r, T):
        if "error" in r:
            return np.nan
        return T if r.get("held") else (r["dropped_s"] if r.get("dropped_s") is not None else np.nan)

    fig = plt.figure(figsize=(12, 7.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15])
    # (a) 01: hold time per condition x controller
    r1 = rows("01")
    cases = list(dict.fromkeys(r["case"] for r in r1))
    H = np.full((len(cases), len(CTRLS)), np.nan)
    for r in r1:
        H[cases.index(r["case"]), CTRLS.index(r["controller"])] = hold(r, 8.0)
    a = fig.add_subplot(gs[:, 0])
    im = a.imshow(H, aspect="auto", cmap="RdYlGn", vmin=0, vmax=8)
    a.set_yticks(range(len(cases)), [k.replace("w_posture_terminal_scale", "terminal W_r ×").replace("w_posture", "W_r = ").replace("kappa", "κ = ").replace("omega_ref", "ω_ref = ").replace("u_max", "u_max = ").replace("_", " ") for k in cases], fontsize=7)
    a.set_xticks(range(len(CTRLS)), ["contact", "OSC", "FF+pos"])
    for i in range(len(cases)):
        for j in range(len(CTRLS)):
            if not np.isnan(H[i, j]):
                a.text(j, i, "held" if H[i, j] >= 8 else f"{H[i, j]:.1f}", ha="center", va="center", fontsize=6.5)
    fig.colorbar(im, ax=a, fraction=0.05, label="ball held for [s] (8 s = whole run)")
    a.set_title("(a) 01 ablations: hold time", fontsize=10)
    # (b) 02 section B: fraction held for 5 s vs start gap
    b = fig.add_subplot(gs[0, 1])
    r2 = [r for r in rows("02") if r["case"].startswith("B_") and "error" not in r]
    for j, c in enumerate(CTRLS):
        g = {}
        for r in r2:
            if r["controller"] == c:
                d = float(re.search(r"gap([\d.]+)", r["case"]).group(1))
                g.setdefault(d, []).append(bool(r.get("held")))
        ds = sorted(g)
        b.plot(ds, [np.mean(g[d]) for d in ds], "o-", color=COLORS[j], label=c)
    b.axvline(25, color="#9aa0a6", ls=":", lw=1)
    b.text(24.5, 0.55, "detection\ntolerance", ha="right", fontsize=7, color="#6b7280")
    b.set_xlabel("start gap, all four fingers [mm]")
    b.set_ylabel("fraction held for 5 s")
    b.set_title("(b) 02 discovery: 9 variants per gap (κ, posture, tolerance)", fontsize=10)
    b.legend(fontsize=8)
    # (c) 03: hold time vs horizon N
    cax = fig.add_subplot(gs[1, 1])
    r3 = [r for r in rows("03") if re.fullmatch(r"N\d+", r["case"])]
    for j, c in enumerate(CTRLS):
        x = sorted((int(r["case"][1:]), hold(r, 8.0)) for r in r3 if r["controller"] == c)
        cax.plot([p[0] for p in x], [p[1] for p in x], "o-", color=COLORS[j], label=c, alpha=0.85)
    cax.set_xscale("log")
    cax.set_xticks([1, 2, 3, 4, 6, 8, 10, 15, 20, 30], ["1", "2", "3", "4", "6", "8", "10", "15", "20", "30"])
    cax.set_ylim(0, 8.5)
    cax.set_xlabel("horizon N (h = 0.1 s)")
    cax.set_ylabel("ball held for [s]")
    cax.set_title("(c) 03 horizon: start at the grasp", fontsize=10)
    cax.legend(fontsize=8)
    fig.suptitle("Experiments 01-04 on the free sphere in Drake physics (Allegro, 1 kg, single runs)", fontsize=11)
    fig.tight_layout()
    p = os.path.join(HERE, "free_physics_summary.png")
    fig.savefig(p, dpi=130)
    print("saved", p)


if __name__ == "__main__":
    {"run": run, "report": report, "video": videos, "plot": plot}[sys.argv[1]]()
