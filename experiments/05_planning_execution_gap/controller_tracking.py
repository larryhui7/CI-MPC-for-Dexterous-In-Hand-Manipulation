"""How well does each low-level controller track the CI-MPC plan? (controller vs planner)

Allegro hand, free 6-DOF sphere, second-order Drake plant (core/sim.py), the same
CI-MPC planner for every low-level controller in sim.CONTROLLERS (pd, ff_torque,
ff_pos, contact, osc). Gains: the per-hand tuned gains of experiment 06 where they
exist (06_low_level_controller/results/tuned_gains.json), else the defaults;
--default uses the defaults for every controller.

Every MPC step hands the low-level controller a reference: the planned joint path
xi_ref(t) (linear from X_pred[k][0] = measured state to X_pred[k][1] over h) and
the planned contact force per finger F_plan[k]. At 100 Hz we compare:

  controller side (did it deliver what it was asked?)
    joint error        |q - xi_ref| per finger; |xi_d - xi_ref|: how far the
                       controller's own joint target departs from the plan on purpose
    fingertip error    actual - planned tip-sphere centre along the ball normal
                       (+ = tip further out than planned) and tangential
    force tracking     measured - planned normal force; delivered share of the
                       planned load; planned load on fingers without real contact
    torque saturation  max_j |tau_j| / effort limit per finger
  planner side (was the reference realizable?)
    planned friction-cone use  |F_t| / (mu F_n) of the planned force
    force at a distance        planned normal force on fingers the plan itself puts
                               more than contact_phi (3 mm) from the ball

summarised over a "hold" window (0.1 s .. slip - 0.3 s, or the whole run if the
ball is never dropped) and the "pre-slip" window (slip - 0.3 s .. slip).

  .venv/bin/python experiments/05_planning_execution_gap/controller_tracking.py run   [--default]
  .venv/bin/python experiments/05_planning_execution_gap/controller_tracking.py plot  [--default]
  .venv/bin/python experiments/05_planning_execution_gap/controller_tracking.py torque [--default]
  .venv/bin/python experiments/05_planning_execution_gap/controller_tracking.py sweep [plot]   # gain sweep
  .venv/bin/python experiments/05_planning_execution_gap/controller_tracking.py tune [plot]    # tune on free rotation
  ... run/plot/torque --free-tuned   use the gains selected by `tune` (tuned_gains_free.json)
  .venv/bin/python experiments/05_planning_execution_gap/controller_tracking.py tune --kappa 3000   # retune at kappa
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import slip_analysis as sa  # problem(), slip_time, window, split, normals; puts core/ on sys.path
import lab
import scene
import sim

# ============================ PARAMETERS =====================================
HAND, STEPS = sa.HAND, sa.STEPS
CONTROLLERS = sim.CONTROLLERS                 # pd, ff_torque, ff_pos, contact, osc
DEFAULT = "--default" in sys.argv
FREE_TUNED = "--free-tuned" in sys.argv
GAINSET = "default" if DEFAULT else ("freetuned" if FREE_TUNED else "tuned")
PRE = 0.3                                     # [s] pre-slip window length
F_ON = 1.0                                    # [N] a finger counts as loaded above this
OUT = os.path.join(sa.RES, "controller_tracking")
CCOL = {"pd": "#7f8c8d", "ff_torque": "#2a78d6", "ff_pos": "#1baf7a", "contact": "#eb6834",
        "osc": "#8e44ad"}
NAME = {"pd": "PD (no feed-forward)", "ff_torque": "FF+torque", "ff_pos": "FF+pos",
        "contact": "contact ctrl (paper)", "osc": "OSC"}
# =============================================================================


def gains(ctrl):
    if DEFAULT:
        return {}
    if FREE_TUNED:
        return json.load(open(os.path.join(OUT, "tuned_gains_free.json")))[ctrl]["gains"]
    tuned = json.load(open(os.path.join(sa.RES, "..", "..", "06_low_level_controller", "results",
                                        "tuned_gains.json")))
    return tuned.get(HAND, {}).get(ctrl, {})


def path(ctrl, kind="run"):
    os.makedirs(OUT, exist_ok=True)
    return os.path.join(OUT, f"{HAND}_free_{ctrl}_{GAINSET}{'' if kind == 'run' else '_' + kind}.npz")


def run_one(ctrl):
    P = sa.problem()
    out = sim.run(P, ctrl, STEPS, true=gains(ctrl), fine=True)  # fine: 1 kHz applied torque
    np.savez(path(ctrl), **out)
    m = sim.metrics(P.cfg, out)
    print("done", ctrl, gains(ctrl), m, flush=True)
    return dict(controller=ctrl, gains=str(gains(ctrl)), **m)


def run():
    rows = lab.pmap(run_one, list(CONTROLLERS))
    lab.save_csv(os.path.join(OUT, f"runs_{GAINSET}.csv"), rows)


# ------------------------------ analysis -------------------------------------
def analyse(P, o, ctrl):
    """Reference, command and response of the low-level controller at 100 Hz."""
    cfg, nu, nf, h = P.cfg, scene.NU, len(scene.FINGERS), P.cfg["h"]
    K = len(o["F_plan"])
    sub = len(o["ll_t"]) // K
    tl = o["ll_t"]
    T = dict(tl=tl, t=o["t"], yaw=o["yaw"], yaw_ref=o["yaw_ref"])
    s = (np.arange(sub) + 1) / sub
    Xp = o["X_pred"]
    xi_ref = (Xp[:, 0, None, :nu] + s[None, :, None] * (Xp[:, 1, None, :nu] - Xp[:, 0, None, :nu])
              ).reshape(K * sub, nu)
    q, xi_d = o["ll_x"][:, :nu], o["ll_xi_d"]
    fing = [np.arange(4 * f, 4 * f + 4) for f in range(nf)]          # joints per finger
    T["e_joint"] = np.degrees(np.stack([np.linalg.norm(q[:, j] - xi_ref[:, j], axis=1) for j in fing], 1))
    T["e_target"] = np.degrees(np.stack([np.linalg.norm(xi_d[:, j] - xi_ref[:, j], axis=1) for j in fing], 1))
    # fingertip-sphere centres, actual vs planned (welded hand base: object pose irrelevant)
    tip_a, tip_p = np.zeros((len(tl), nf, 3)), np.zeros((len(tl), nf, 3))
    for i in range(len(tl)):
        for X, dst in ((o["ll_x"][i], tip_a), (np.r_[xi_ref[i], o["ll_x"][i, nu:]], tip_p)):
            scene.set_x(P.s, X)
            for f in range(nf):
                dst[i, f] = scene.tip_sphere_center(P.s, f, cfg)
    n = sa.normals(P, o["ll_x"])
    d = tip_a - tip_p
    dn = np.einsum("ifk,ifk->if", d, n)
    T["e_tip_n"] = 1e3 * dn
    T["e_tip_t"] = 1e3 * np.linalg.norm(d - dn[..., None] * n, axis=-1)
    # forces: measured (Drake) vs reference (planned), decomposed with the measured geometry
    T["fn_meas"], T["ft_meas"] = sa.split(o["ll_F"], n)
    T["fn_ref"], T["ft_ref"] = sa.split(np.repeat(o["F_plan"], sub, axis=0), n)
    T["e_fn"] = T["fn_meas"] - T["fn_ref"]
    n_k = sa.normals(P, o["x"][:K])
    T["fn_plan"], T["ft_plan"] = sa.split(o["F_plan"], n_k)
    # torque saturation
    lim = sim.build(P, {**gains(ctrl), "pd": ctrl != "osc"})["effort"]
    T["sat"] = np.stack([np.abs(o["ll_tau_cmd"][:, j]).max(1) / lim[j].min() for j in fing], 1)
    T["effort"] = float(lim.min())
    # planner side
    with np.errstate(invalid="ignore", divide="ignore"):
        T["cone_plan"] = np.where(T["fn_plan"] > F_ON, T["ft_plan"] / (cfg["mu"] * T["fn_plan"]), np.nan)
    T["gap_plan"] = 1e3 * np.array([lab.tip_phi(P, X[:2])[1] for X in Xp])   # plan's gap at t_k+1
    T["fn_far"] = np.where(T["gap_plan"] > 1e3 * cfg["contact_phi"], np.clip(T["fn_plan"], 0, None), 0.0)
    # outcome: object vs plan at the end of each step, drift, slip / drop time
    c_p = np.array([scene.object_center(cfg, X[1]) for X in Xp])
    c_a = np.array([scene.object_center(cfg, x) for x in o["x"][1:K + 1]])
    T["e_obj"] = 1e3 * np.linalg.norm(c_a - c_p, axis=1)
    T["e_yaw"] = np.degrees(lab.yaw(cfg, o["x"][1:K + 1]) - lab.yaw(cfg, Xp[:, 1]))
    c = np.array([scene.object_center(cfg, x) for x in o["ll_x"]])
    T["drift"] = 1e3 * np.linalg.norm(c - scene.object_center(cfg, P.x0), axis=1)
    T["v_obj"] = 1e3 * np.r_[0, np.linalg.norm(np.diff(c, axis=0), axis=1) / np.diff(tl)]
    T["fail"] = o["fail"]
    T["ts"] = sa.slip_time(T)
    return T


def summarise(P, T, ctrl):
    tl, tk = T["tl"], T["t"][:-1]
    ts = T["ts"]
    end = tl[-1]
    wins = {"until slip": (0.0, ts if np.isfinite(ts) else end)}
    if not np.isfinite(ts):
        wins["hold"] = (0.1, end)
    elif ts - PRE > 0.2:
        wins["hold"] = (0.1, ts - PRE)
    if np.isfinite(ts):
        wins["pre-slip"] = (max(0.0, ts - PRE), ts)
    rows = []
    for wname, (a, b) in wins.items():
        m = (tl > a) & (tl <= b)
        mk = (tk >= a - 1e-9) & (tk < b - 1e-9)
        loaded = m[:, None] & (T["fn_ref"] > F_ON)
        rows.append(dict(
            controller=ctrl, window=wname, t0=round(a, 2), t1=round(b, 2),
            slip_onset_s=round(ts, 2) if np.isfinite(ts) else "none",
            joint_err_deg=float(np.mean(T["e_joint"][m])),
            target_dev_deg=float(np.mean(T["e_target"][m])),
            tip_err_normal_mm=float(np.mean(T["e_tip_n"][m])),
            tip_err_abs_mm=float(np.mean(np.hypot(T["e_tip_n"][m], T["e_tip_t"][m]))),
            fn_err_rms_N=float(np.sqrt(np.mean(T["e_fn"][m] ** 2))),
            load_delivered=float(np.clip(T["fn_meas"][m], 0, None).sum() / np.clip(T["fn_ref"][m], 0, None).sum()),
            planned_load_without_contact=float(np.mean(T["fn_meas"][loaded] < 0.05)) if loaded.any() else np.nan,
            sat_frac=float(np.mean(T["sat"][m].max(1) > 0.99)),
            max_tau_frac=float(T["sat"][m].max()),
            plan_cone_use_max=float(np.nanmax(T["cone_plan"][mk])) if np.isfinite(T["cone_plan"][mk]).any()
            else np.nan,
            plan_fn_far_N=float(T["fn_far"][mk].sum(1).mean()),
            plan_gap_loaded_mm=float(np.mean(T["gap_plan"][mk][T["fn_plan"][mk] > F_ON]))
            if (T["fn_plan"][mk] > F_ON).any() else np.nan,
            obj_err_mm=float(np.mean(T["e_obj"][mk])),
            yaw_err_deg=float(np.mean(np.abs(T["e_yaw"][mk]))),
            planner_failures=int(np.sum(T["fail"][mk])), steps=int(mk.sum())))
    return rows


# ------------------------------ plots ----------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def step_mean(T, key, red):
    """0.1 s (MPC step) means of a 100 Hz per-finger series, reduced over fingers."""
    v = red(T[key], axis=1) if T[key].ndim == 2 else T[key]
    K = len(T["t"]) - 1
    return v.reshape(K, -1).mean(1)


def plot_comparison(P, R, rows):
    plt = _plt()
    fig, ax = plt.subplots(7, 1, figsize=(10, 16), sharex=True)
    for ctrl, T in R.items():
        c, tk, h = CCOL[ctrl], T["t"][:-1], P.cfg["h"]
        ts = T["ts"]
        good = tk + h <= (ts + sa.Y_AFTER if np.isfinite(ts) else np.inf)   # y-scaling: until just after a drop
        lbl = NAME[ctrl] + (f" (slip {ts:.2f} s)" if np.isfinite(ts) else " (held)")
        ax[0].plot(T["t"], np.degrees(T["yaw"] - T["yaw"][0]), color=c, lw=1.3, label=lbl)
        ax[1].plot(T["tl"], T["drift"], color=c, lw=1.2)
        series = [
            (ax[2], step_mean(T, "e_joint", np.mean)),
            (ax[3], step_mean(T, "e_tip_n", np.mean)),
            (ax[4], np.sqrt(step_mean({**T, "e2": T["e_fn"] ** 2}, "e2", np.mean))),
            (ax[5], np.clip(step_mean(T, "fn_meas", lambda x, axis: np.clip(x, 0, None).sum(axis)), 0, None)
             / np.maximum(step_mean(T, "fn_ref", lambda x, axis: np.clip(x, 0, None).sum(axis)), 1e-6)),
            (ax[6], step_mean(T, "sat", np.max)),
        ]
        for a, y in series:  # faint after the drop (errors there are meaningless)
            a.step(tk, y, where="post", color=c, lw=1.0, alpha=0.25)
            a.step(tk, np.where(good, y, np.nan), where="post", color=c, lw=1.4)
            yy = y[good & np.isfinite(y)]
            a._ylim = getattr(a, "_ylim", []) + [yy.min(), yy.max()] if len(yy) else getattr(a, "_ylim", [])
        if np.isfinite(ts):
            for a in ax:
                a.axvline(ts, color=c, lw=0.8, ls=":")
    T0 = next(iter(R.values()))
    ax[0].plot(T0["t"], np.degrees(T0["yaw_ref"] - T0["yaw_ref"][0]), color="k", lw=1, ls="--", label="reference")
    ax[0].set_ylabel("object yaw [deg]")
    ax[0].set_ylim(-30, np.degrees(T0["yaw_ref"][-1] - T0["yaw_ref"][0]) * 1.3)
    ax[0].legend(fontsize=7, ncol=2, loc="upper left")
    ax[1].set_ylabel("object drift [mm]")
    ax[1].set_yscale("symlog", linthresh=10)
    ax[2].set_ylabel("joint error |q − ξ_ref|\n[deg / finger]")
    ax[3].set_ylabel("fingertip error along\nnormal [mm] (+ = out)")
    ax[4].set_ylabel("normal force error\nRMS over fingers [N]")
    ax[5].set_ylabel("load delivered\nΣ f_n measured / planned")
    ax[5].axhline(1, color="k", lw=0.8, ls="--")
    ax[6].set_ylabel("max |τ| / limit")
    ax[6].axhline(1, color="#c0392b", lw=0.8, ls="--")
    for a in ax[2:]:
        lo, hi = min(a._ylim), max(a._ylim)
        pad = 0.08 * (hi - lo + 1e-6)
        a.set_ylim(min(0, lo) - pad, hi + pad)
    ax[5].set_ylim(0, max(1.5, ax[5].get_ylim()[1]))
    ax[6].set_ylim(0, 1.1)
    ax[-1].set_xlabel("time [s]")
    ax[-1].set_xlim(0, T0["t"][-1])
    ax[0].set_title(f"How well each low-level controller tracks the CI-MPC plan — Allegro, free sphere, "
                    f"Drake plant ({GAINSET} gains)\n0.1 s step means; dotted: each controller's slip onset; "
                    f"after a drop the errors are meaningless", fontsize=9)
    fig.tight_layout()
    lab.finish(fig, os.path.join(OUT, f"comparison_{GAINSET}.png"), plt)

    # bar summary over the hold window
    keys = [("joint_err_deg", "joint error [deg]"), ("tip_err_normal_mm", "tip error along normal [mm]"),
            ("fn_err_rms_N", "normal force error RMS [N]"), ("load_delivered", "load delivered (meas./plan)"),
            ("planned_load_without_contact", "planned load w/o contact\n(share of samples)"),
            ("max_tau_frac", "max |τ| / limit (1 = saturated)"), ("obj_err_mm", "object vs plan per step [mm]"),
            ("plan_gap_loaded_mm", "plan: own fingertip gap where\nit requests force [mm]")]
    hold = [r for r in rows if r["window"] == "until slip"]
    fig, ax = plt.subplots(2, 4, figsize=(14, 6))
    for a, (k, title) in zip(ax.ravel(), keys):
        vals = [r[k] for r in hold]
        a.bar(range(len(hold)), vals, color=[CCOL[r["controller"]] for r in hold])
        a.set_xticks(range(len(hold)))
        a.set_xticklabels([r["controller"] for r in hold], rotation=30, fontsize=8)
        a.set_title(title, fontsize=9)
        if k == "load_delivered":
            a.axhline(1, color="k", lw=0.8, ls="--")
    fig.suptitle(f"Tracking from t = 0 until each controller's slip (whole run if held), "
                 f"{GAINSET} gains. Window: " + ", ".join(f"{r['controller']} {r['t1'] - r['t0']:.1f} s"
                                                         for r in hold), fontsize=9)
    fig.tight_layout()
    lab.finish(fig, os.path.join(OUT, f"summary_{GAINSET}.png"), plt)


def plot_detail(P, T, ctrl):
    """Seven rows for one controller: rows 1-5 controller vs reference, rows 6-7 the reference."""
    plt = _plt()
    nf, tl, tk, h = len(scene.FINGERS), T["tl"], T["t"][:-1], P.cfg["h"]
    COL = lab.SERIES
    ts = T["ts"]
    win = sa.window(ts, tl[-1]) if np.isfinite(ts) else (0.0, tl[-1])
    y_end = min(win[1], ts + sa.Y_AFTER) if np.isfinite(ts) else win[1]
    ym = (tl >= win[0]) & (tl <= y_end)
    kym = (tk >= win[0] - h) & (tk <= y_end)
    fig, ax = plt.subplots(7, 1, figsize=(9, 15), sharex=True)
    for a, key, ylab in ((ax[0], "e_joint", "joint tracking error\n|q − ξ_ref| [deg]"),
                         (ax[1], "e_tip_n", "fingertip error along\nnormal [mm] (+ = out)"),
                         (ax[3], "e_fn", "normal force error\nmeasured − planned [N]"),
                         (ax[4], "sat", "max |τ| / limit")):
        for f in range(nf):
            a.plot(tl, T[key][:, f], color=COL[f], lw=1, label=f"finger {f + 1}")
        v = T[key][ym]
        v = v[np.isfinite(v)]
        pad = 0.08 * (v.max() - v.min() + 1e-6)
        a.set_ylim(min(0, v.min()) - pad, v.max() + pad)
        a.set_ylabel(ylab)
        a.axhline(0, color="#9aa0a6", lw=0.7)
    for f in range(nf):
        ax[0].plot(tl, T["e_target"][:, f], color=COL[f], lw=0.8, ls=":")
    ax[0].plot([], [], "k:", lw=0.8, label="|ξ_d − ξ_ref| (controller's target)")
    ax[0].legend(fontsize=7, ncol=5, loc="upper left")
    ax[4].axhline(1, color="#c0392b", lw=0.8, ls="--")
    ax[4].set_ylim(0, 1.1)
    a = ax[2]
    for f in range(nf):
        a.plot(tl, T["fn_meas"][:, f], color=COL[f], lw=1)
        a.step(tk, T["fn_plan"][:, f], where="post", color=COL[f], lw=1, ls="--")
    a.plot([], [], "k-", lw=1, label="measured")
    a.plot([], [], "k--", lw=1, label="planned (reference)")
    a.legend(fontsize=7, loc="upper left")
    a.set_ylabel("normal force [N]")
    a.set_ylim(-5, np.nanmax(np.r_[T["fn_meas"][ym].ravel(), T["fn_plan"][kym].ravel(), 10]) * 1.1)
    a = ax[5]
    for f in range(nf):
        a.step(tk, T["cone_plan"][:, f], where="post", color=COL[f], lw=1.2)
    a.axhline(1, color="#c0392b", lw=0.8, ls="--")
    a.set_ylim(0, 1.2)
    a.set_ylabel("planned |F_t|/(μ F_n)\n(plan's friction use)")
    a = ax[6]
    for f in range(nf):
        a.step(tk, T["gap_plan"][:, f], where="post", color=COL[f], lw=1.2)
        far = T["fn_far"][:, f] > 0
        a.scatter(tk[far] + h / 2, T["gap_plan"][far, f], s=8 + T["fn_far"][far, f], color=COL[f],
                  edgecolor="k", lw=0.5, zorder=3)
    a.axhline(1e3 * P.cfg["contact_phi"], color="#9aa0a6", lw=0.8, ls="--")
    a.set_ylim(0, 20)
    a.set_ylabel("plan's own gap at t_k+1 [mm]\n(dots: force requested >3 mm)")
    a.set_xlabel("time [s]")
    for a in ax:
        a.set_xlim(*win)
        if np.isfinite(ts):
            a.axvline(ts, color="#c0392b", lw=1, ls=":")
            a.axvspan(ts - PRE, ts, color="#f6ddd9", alpha=0.5, lw=0, zorder=0)
    ax[0].set_title(f"{NAME[ctrl]} tracking the CI-MPC plan — Allegro, free sphere ({GAINSET} gains "
                    f"{gains(ctrl) or ''})\nrows 1–5: controller vs its reference; rows 6–7: the reference "
                    f"itself (planner)" + (f"; shaded: {PRE:.1f} s before slip at {ts:.2f} s"
                                           if np.isfinite(ts) else "; ball held"), fontsize=9)
    fig.tight_layout()
    lab.finish(fig, os.path.join(OUT, f"detail_{ctrl}_{GAINSET}.png"), plt)


def plot():
    P = sa.problem()
    R, rows = {}, []
    for ctrl in CONTROLLERS:
        if not os.path.exists(path(ctrl)):
            print("missing run", path(ctrl))
            continue
        cache = path(ctrl, "tracking")
        if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(path(ctrl)):
            T = {k: v[()] if v.ndim == 0 else v for k, v in np.load(cache).items()}
        else:
            T = analyse(P, dict(np.load(path(ctrl))), ctrl)
            np.savez(cache, **T)
        R[ctrl] = T
        rows += summarise(P, T, ctrl)
        plot_detail(P, T, ctrl)
    lab.save_csv(os.path.join(OUT, f"summary_{GAINSET}.csv"), rows)
    plot_comparison(P, R, rows)
    hdr = ["controller", "window", "t0", "t1", "joint_err_deg", "target_dev_deg", "tip_err_normal_mm",
           "fn_err_rms_N", "load_delivered", "planned_load_without_contact", "sat_frac", "plan_cone_use_max",
           "plan_fn_far_N", "plan_gap_loaded_mm", "obj_err_mm", "planner_failures"]
    print(" ".join(f"{k[:12]:>12}" for k in hdr))
    for r in rows:
        print(" ".join(f"{r[k]:>12.2f}" if isinstance(r[k], float) else f"{str(r[k]):>12}" for k in hdr))


# ------------------------------ joint torques --------------------------------
def torque_analysis(P, o, ctrl):
    """Planned vs applied joint torque, and the torque that reaches the ball, at 100 Hz.
    planned  = gravity + J^T F_plan (the plan's contact force; link inertia omitted, ~5 mN m)
    applied  = Drake net actuation incl. the joint PD, averaged over each 10 ms period
    contact  = J^T F_measured (the torque the ball actually takes)"""
    S = sim.build(P, {**gains(ctrl), "pd": ctrl != "osc"})
    nu = scene.NU
    n = len(o["ll_t"])
    g = np.zeros((n, nu))
    tau_c = np.zeros((n, nu))
    for i, x in enumerate(o["ll_x"]):
        sim.set_x(S, x)
        g[i] = sim.gravity_comp(S)
        geo = sim.tip_geometry(S, P.cfg, x)
        tau_c[i] = sum(gg["J"].T @ o["ll_F"][i, f] for f, gg in enumerate(geo))
    T = dict(tl=o["ll_t"], tau_g=g, tau_ff=o["ll_tau_ff"], tau_contact=tau_c,
             tau_plan=g + o["ll_tau_ff"], tau_sampled=o["ll_tau_cmd"],
             tau=o["fine_tau"].reshape(n, -1, nu).mean(1))
    c = np.array([scene.object_center(P.cfg, x) for x in o["ll_x"]])
    T["v_obj"] = 1e3 * np.r_[0, np.linalg.norm(np.diff(c, axis=0), axis=1) / np.diff(o["ll_t"])]
    T["ts"] = sa.slip_time(T)
    return T


def torque():
    plt = _plt()
    P = sa.problem()
    rows, R = [], {}
    nf = len(scene.FINGERS)
    for ctrl in CONTROLLERS:
        o = dict(np.load(path(ctrl)))
        if "fine_tau" not in o:
            print("re-run needed (no 1 kHz torque log):", ctrl)
            continue
        T = torque_analysis(P, o, ctrl)
        R[ctrl] = T
        ts = T["ts"] if np.isfinite(T["ts"]) else T["tl"][-1]
        m = T["tl"] <= ts
        rel = lambda a, b, j=slice(None): 100 * np.sqrt(np.mean((a[m][:, j] - b[m][:, j]) ** 2)) / np.sqrt(
            np.mean(b[m][:, j] ** 2))
        row = dict(controller=ctrl, window_s=round(float(ts), 2),
                   planned_rms_Nm=float(np.sqrt(np.mean(T["tau_plan"][m] ** 2))),
                   applied_rms_Nm=float(np.sqrt(np.mean(T["tau"][m] ** 2))),
                   applied_vs_planned_pct=float(rel(T["tau"], T["tau_plan"])),
                   contact_rms_Nm=float(np.sqrt(np.mean(T["tau_contact"][m] ** 2))),
                   contact_vs_planned_contact_pct=float(rel(T["tau_contact"], T["tau_ff"])),
                   applied_vs_planned_pct_end_of_period_sample=float(rel(T["tau_sampled"], T["tau_plan"])))
        for f in range(nf):
            row[f"applied_vs_planned_pct_f{f + 1}"] = float(rel(T["tau"], T["tau_plan"], slice(4 * f, 4 * f + 4)))
        rows.append(row)
    lab.save_csv(os.path.join(OUT, f"torque_error_ball_{GAINSET}.csv"), rows)
    print("ball task, t = 0 .. slip: planned_rms applied_rms  applied-vs-planned %  (f1..f4)  "
          "contact_rms  contact-vs-planned-contact %")
    for r in rows:
        print(f"  {r['controller']:>9} [0-{r['window_s']:.2f} s] {r['planned_rms_Nm']:.3f} {r['applied_rms_Nm']:.3f}"
              f"  {r['applied_vs_planned_pct']:6.1f}%  ("
              + " ".join(f"{r[f'applied_vs_planned_pct_f{f + 1}']:.0f}" for f in range(nf))
              + f")  {r['contact_rms_Nm']:.3f}  {r['contact_vs_planned_contact_pct']:6.1f}%")
    # figure: one row per controller, three joints of the most loaded finger, planned vs applied vs contact
    fig, ax = plt.subplots(len(R), 1, figsize=(11, 2.6 * len(R)), squeeze=False)
    for a, (ctrl, T) in zip(ax[:, 0], R.items()):
        ts = T["ts"] if np.isfinite(T["ts"]) else T["tl"][-1]
        end = min(T["tl"][-1], max(ts + 0.3, 1.0))
        m = T["tl"] <= ts
        j = int(np.argmax(np.sqrt(np.mean(T["tau_plan"][m] ** 2, axis=0))))   # most loaded joint
        a.plot(T["tl"], T["tau_plan"][:, j], color="k", lw=1.6, label="planned (gravity + $J^T F_{plan}$)")
        a.plot(T["tl"], T["tau"][:, j], color=CCOL[ctrl], lw=1.2, label="applied (10 ms avg)")
        a.plot(T["tl"], T["tau_contact"][:, j], color=CCOL[ctrl], lw=1.0, ls="--",
               label="reaches the ball ($J^T F_{meas}$)")
        a.axhline(0, color="#9aa0a6", lw=0.6)
        if np.isfinite(T["ts"]):
            a.axvline(T["ts"], color="#c0392b", lw=1, ls=":")
        a.set_xlim(0, end)
        r = next(rr for rr in rows if rr["controller"] == ctrl)
        a.set_title(f"{NAME[ctrl]}: {scene.HAND_JOINTS[j]} (most loaded joint); until slip at {r['window_s']:.2f} s "
                    f"applied vs planned {r['applied_vs_planned_pct']:.0f}%, ball torque vs planned "
                    f"{r['contact_vs_planned_contact_pct']:.0f}%", fontsize=9)
        a.set_ylabel("torque [N m]")
        a.legend(fontsize=7, loc="upper right", ncol=3)
    ax[-1, 0].set_xlabel("time [s]")
    fig.suptitle(f"Ball task (Allegro, free sphere, Drake): planned vs applied joint torque, {GAINSET} gains",
                 fontsize=10)
    fig.tight_layout()
    lab.finish(fig, os.path.join(OUT, f"torque_ball_{GAINSET}.png"), plt)


# ------------------------------ gain sweep (ball task) -----------------------
SWEEP = (  # (label, controller, gains); "pure FF": tau = gravity + J^T F_plan, no position feedback
    [("osc pure FF", "osc", dict(osc_omega=1e-6, osc_k_null=0.0))]
    + [(f"osc w={w:g}", "osc", dict(osc_omega=float(w), osc_k_null=3.0)) for w in (25, 50, 100, 150, 250, 400)]
    + [(f"contact W_F={wf:g}", "contact", dict(cc_w_f=wf, cc_w_u=30.0, kp_scale=0.5)) for wf in (0.001, 0.01, 0.1, 1.0)]
    + [(f"contact kp x{k:g}", "contact", dict(cc_w_f=0.001, cc_w_u=30.0, kp_scale=k)) for k in (0.25, 1.0)]
    + [(f"ff_torque kp x{k:g}", "ff_torque", dict(kp_scale=k)) for k in (0.1, 0.25, 0.5)]
)


def sweep_path(label):
    d = os.path.join(OUT, "sweep")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, label.replace(" ", "_").replace("=", "") + ".npz")


def sweep_one(job):
    label, ctrl, g = job
    P = sa.problem()
    out = sim.run(P, ctrl, STEPS, true=g, fine=True)
    np.savez(sweep_path(label), **out)
    print("done", label, flush=True)
    return label


def sweep():
    """Ball task: torque error vs holding time over controller gains."""
    if "plot" not in sys.argv:
        lab.pmap(sweep_one, list(SWEEP))
    plt = _plt()
    P = sa.problem()
    rows = []
    for label, ctrl, g in SWEEP:
        if not os.path.exists(sweep_path(label)):
            continue
        o = dict(np.load(sweep_path(label)))
        T = torque_analysis(P, o, ctrl)
        ts = T["ts"] if np.isfinite(T["ts"]) else T["tl"][-1]
        m = T["tl"] <= ts
        e = lambda a, b: 100 * np.sqrt(np.mean((a[m] - b[m]) ** 2)) / np.sqrt(np.mean(b[m] ** 2))
        k = o["t"] <= ts
        rows.append(dict(label=label, controller=ctrl, gains=str(g), held_s=round(float(ts), 2),
                         dropped=bool(np.isfinite(T["ts"])),
                         torque_err_pct=float(e(T["tau"], T["tau_plan"])),
                         ball_torque_err_pct=float(e(T["tau_contact"], T["tau_ff"])),
                         applied_over_planned=float(np.sqrt(np.mean(T["tau"][m] ** 2)) / np.sqrt(np.mean(T["tau_plan"][m] ** 2))),
                         yaw_err_deg=float(np.degrees(np.abs(o["yaw"][k] - o["yaw_ref"][k]).mean())),
                         planner_failures=int(np.sum(o["fail"]))))
    lab.save_csv(os.path.join(OUT, f"sweep_ball.csv"), rows)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for r in rows:
        c = CCOL[r["controller"]]
        for a, key in zip(ax, ("torque_err_pct", "ball_torque_err_pct")):
            a.scatter(r[key], r["held_s"], color=c, s=40, edgecolor="k", lw=0.5,
                      marker="o" if r["dropped"] else "*")
            a.annotate(r["label"], (r[key], r["held_s"]), fontsize=7, xytext=(4, 2), textcoords="offset points")
    ax[0].set_xlabel("applied vs planned joint torque, RMS error until slip [%]")
    ax[1].set_xlabel("torque reaching the ball vs planned contact torque [%]")
    for a in ax:
        a.set_ylabel("ball held for [s] (8 s = whole run)")
        a.set_ylim(0, 8.5)
        a.axhline(8, color="#9aa0a6", lw=0.8, ls="--")
    fig.suptitle("Ball task (Allegro, free sphere): does lower torque error hold the ball longer? "
                 "Gain sweep; 'osc pure FF' applies exactly gravity + J^T F_plan", fontsize=10)
    fig.tight_layout()
    lab.finish(fig, os.path.join(OUT, "sweep_ball.png"), plt)
    print(f"{'label':>22} {'held_s':>7} {'torque_err%':>11} {'ball_err%':>9} {'applied/planned':>15} "
          f"{'yaw_err_deg':>11} {'plan_fail':>9}")
    for r in rows:
        print(f"{r['label']:>22} {r['held_s']:>7.2f} {r['torque_err_pct']:>11.1f} {r['ball_torque_err_pct']:>9.1f} "
              f"{r['applied_over_planned']:>15.2f} {r['yaw_err_deg']:>11.1f} {r['planner_failures']:>9d}")


# ------------------------------ tuning on the free-rotation task -------------
TUNE_GRID = {
    "pd": [dict(kp_scale=k) for k in (0.5, 2.0, 4.0)],
    "ff_torque": [dict(kp_scale=k) for k in (0.1, 0.25, 0.5, 1.0, 2.0)],
    "ff_pos": [dict(kp_scale=k) for k in (0.25, 0.5, 1.0, 2.0, 4.0)],
    "contact": [dict(cc_w_f=wf, cc_w_u=wu, kp_scale=k) for wf in (0.001, 0.01, 0.1)
                for k in (0.25, 0.5, 1.0) for wu in (3.0, 30.0)],
    "osc": [dict(osc_omega=1e-6, osc_k_null=0.0)] + [dict(osc_omega=float(w), osc_k_null=kn)
                                                     for w in (25, 50, 100, 150, 250) for kn in (1.0, 3.0, 10.0, 30.0)],
}
HOLD_TOL = 0.25   # [s] "as good as the best" holding time
# --kappa K: tune with the planner's contact smoothing kappa = K (default 100). Selection then prefers,
# among settings within HOLD_TOL of the longest hold, the most real finger releases (gait), then yaw.
KAPPA = float(sys.argv[sys.argv.index("--kappa") + 1]) if "--kappa" in sys.argv else None
KSUF = f"_kappa{KAPPA:g}" if KAPPA else ""


def problem(kappa=None):
    return sa.problem() if not kappa else lab.setup(lab.make_cfg("free", sa.HAND, kappa=float(kappa)))


def releases(o, ts, gap=0.003, f_off=0.5, min_s=0.1, dt=0.01):
    """Real releases per finger before ts: gap > 3 mm and measured force < 0.5 N for >= 0.1 s."""
    m = o["ll_t"] <= ts
    off = (np.asarray(o["ll_phi"])[m] > gap) & (np.linalg.norm(o["ll_F"], axis=-1)[m] < f_off)
    out = []
    for f in range(off.shape[1]):
        n, run = 0, 0
        for v in list(off[:, f]) + [False]:
            if v:
                run += 1
            else:
                n += run * dt >= min_s - 1e-9
                run = 0
        out.append(int(n))
    return out


def tune_path(ctrl, g, kappa=None):
    """Reuse a sweep run with identical settings, else a canonical file name."""
    kappa = kappa if kappa is not None else KAPPA
    if kappa:
        d = os.path.join(OUT, f"tune_kappa{kappa:g}")
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, ctrl + "_" + "_".join(f"{k}{v:g}" for k, v in sorted(g.items())) + ".npz")
    for label, c, gg in SWEEP:
        if c == ctrl and gg == g:
            return sweep_path(label)
    d = os.path.join(OUT, "tune")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, ctrl + "_" + "_".join(f"{k}{v:g}" for k, v in sorted(g.items())) + ".npz")


def tune_one(job):
    ctrl, g, kappa = job
    P = problem(kappa)
    out = sim.run(P, ctrl, STEPS, true=g, fine=True)
    np.savez(tune_path(ctrl, g, kappa), **out)
    print("done", ctrl, g, kappa, flush=True)


def task_metrics(P, o, ctrl):
    T = torque_analysis(P, o, ctrl)
    ts = T["ts"] if np.isfinite(T["ts"]) else T["tl"][-1]
    m, k = T["tl"] <= ts, o["t"] <= ts
    e = lambda a, b: 100 * np.sqrt(np.mean((a[m] - b[m]) ** 2)) / np.sqrt(np.mean(b[m] ** 2))
    slip = o["ll_slip"][m]
    return dict(held_s=round(float(ts), 2), dropped=bool(np.isfinite(T["ts"])),
                yaw_err_deg=float(np.degrees(np.abs(o["yaw"][k] - o["yaw_ref"][k]).mean())),
                slip_mm_s=1e3 * float(np.nanmean(slip)) if np.isfinite(slip).any() else np.nan,
                torque_err_pct=float(e(T["tau"], T["tau_plan"])),
                ball_torque_err_pct=float(e(T["tau_contact"], T["tau_ff"])),
                planner_failures=int(np.sum(o["fail"])),
                releases=releases(o, ts))


def tune():
    """Grid per controller on the free-rotation ball task; pick the longest hold, then the best
    rotation tracking (then torque error) among settings within HOLD_TOL of it."""
    grid_all = {c: g for c, g in TUNE_GRID.items() if not (KAPPA and c == "pd")}
    jobs = [(c, g, KAPPA) for c, grid in grid_all.items() for g in grid if not os.path.exists(tune_path(c, g))]
    if jobs and "plot" not in sys.argv:
        print(f"{len(jobs)} runs to do", flush=True)
        lab.pmap(tune_one, jobs)
    P = problem(KAPPA)
    rows, best = [], {}
    for c, grid in grid_all.items():
        cand = []
        for g in grid:
            if not os.path.exists(tune_path(c, g)):
                continue
            r = dict(controller=c, gains=g, **task_metrics(P, dict(np.load(tune_path(c, g))), c))
            cand.append(r)
            rows.append({**r, "gains": str(g)})
        if not cand:
            continue
        top = max(r["held_s"] for r in cand)
        pick = min((r for r in cand if r["held_s"] >= top - HOLD_TOL),
                   key=(lambda r: (-sum(r["releases"]), r["yaw_err_deg"], r["torque_err_pct"])) if KAPPA
                   else (lambda r: (r["yaw_err_deg"], r["torque_err_pct"])))
        best[c] = {**pick, "gains": pick["gains"]}
    lab.save_csv(os.path.join(OUT, f"tuning_free{KSUF}.csv"), rows)
    with open(os.path.join(OUT, f"tuned_gains_free{KSUF}.json"), "w") as fh:
        json.dump(best, fh, indent=2, default=float)
    print("saved", os.path.join(OUT, f"tuned_gains_free{KSUF}.json"))
    for c, r in best.items():
        print(f"  {c:>9}: {r['gains']}  held {r['held_s']:.2f} s{' (whole run)' if not r['dropped'] else ''}, "
              f"|yaw err| {r['yaw_err_deg']:.1f} deg, slip {r['slip_mm_s']:.1f} mm/s, "
              f"torque err {r['torque_err_pct']:.0f}%, planner failures {r['planner_failures']}, "
              f"real releases per finger {r['releases']}")
    # overview figure: holding time and yaw error of every setting
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for i, c in enumerate(grid_all):
        rr = [r for r in rows if r["controller"] == c]
        x = i + np.linspace(-0.3, 0.3, max(len(rr), 1))
        for xx, r in zip(x, rr):
            is_best = c in best and r["gains"] == str(best[c]["gains"])
            ax[0].scatter(xx, r["held_s"], color=CCOL[c], s=80 if is_best else 18,
                          edgecolor="k" if is_best else "none", marker="*" if is_best else "o")
            ax[1].scatter(xx, r["yaw_err_deg"], color=CCOL[c], s=80 if is_best else 18,
                          edgecolor="k" if is_best else "none", marker="*" if is_best else "o")
    for a, yl in zip(ax, ("ball held for [s] (8 = whole run)", "mean |yaw error| until slip [deg]")):
        a.set_xticks(range(len(grid_all)))
        a.set_xticklabels(list(grid_all))
        a.set_ylabel(yl)
    ax[0].axhline(8, color="#9aa0a6", lw=0.8, ls="--")
    fig.suptitle(f"Gain tuning on the free-rotation task (Allegro, free sphere, Drake{', kappa = %g' % KAPPA if KAPPA else ''}): "
                 "every grid point; star = selected (longest hold, then "
                 f"{'most finger releases, then ' if KAPPA else ''}best yaw tracking)", fontsize=10)
    fig.tight_layout()
    lab.finish(fig, os.path.join(OUT, f"tuning_free{KSUF}.png"), plt)


if __name__ == "__main__":
    {"run": run, "plot": plot, "torque": torque, "sweep": sweep, "tune": tune}[sys.argv[1]]()
