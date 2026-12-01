"""07 Unconstrained object manipulation.

Question  Does CI-MPC still work as the object's constraints are removed:
          (1) fixed-axis rotation, (2) constrained planar (x + yaw), (3) planar
          (x, y, yaw), (4) 3-D with environmental support (pedestal), (5) free
          6-dof held only by the fingers?
Math      With fewer constraints the fingers must also balance the object's
          non-task wrenches (gravity, the reaction of the pushing finger). With
          three fingers at 120 deg, any two-finger grasp of a sphere at the
          equator has contact normals 120 deg apart; the chord between the
          contacts makes 30 deg with each normal, so a two-finger (gaiting)
          grasp is in planar force closure only if mu >= tan 30 deg = 0.577.
          Holding a 1 kg sphere at the equator is purely frictional:
          mu * sum(normal forces) >= m g.
Hypothesis H1: success degrades monotonically with removed constraints. H2: the
          free object fails during gaiting (2 contacts) for mu < 0.58 regardless
          of the planner. H3: part of the apparent success of floating levels in
          the planning model comes from force at a distance (it vanishes with
          the exact plant).
Independent constraint level; plant (planning model / exact SOCP); mu (free);
          object push disturbance.
Dependent  rotation ratio, object drift [mm], tilt [deg], steps with >= 2 /
          >= 1 fingers in contact, re-contacts, recovery after a disturbance.
Controlled DG-3F-M, sphere r = 4 cm, kappa 100, h 0.1, N 10. Two task settings:
          "paper" (level-specific values of run_rotz / run_free) and "common"
          (omega_ref 0.29 rad/s, u_max 0.05 for all levels).

  .venv/bin/python experiments/07_unconstrained_object/run.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "core"))
import numpy as np

import lab
import scene

# ============================ PARAMETERS =====================================
LEVELS = ["rotz", "slide", "planar", "supported", "free"]
STEPS = 100                                   # 10 s
SETTINGS = {"paper": {}, "common": dict(omega_ref=0.29, u_max=0.05)}
PLANTS = ["model", "exact"]
FREE_MUS = [0.4, 0.58, 0.7, 1.0]
PUSH_STEP, PUSH_MM = 40, 5.0                  # object pushed 5 mm along +x at t = 4 s
# =============================================================================
OUT = lab.results_dir(__file__)


def tilt_deg(cfg, X):
    if not scene.is_free(cfg):
        return np.zeros(len(X))
    q = X[:, scene.NU:scene.NU + 4]
    return np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1, 1)))


def push(cfg):
    """Disturbance: translate the object 5 mm along x (or, on the hinge, rotate
    it by the same arc length) before step PUSH_STEP."""
    def f(k, x):
        if k != PUSH_STEP:
            return x
        x = x.copy()
        sysn = cfg["system"]
        if scene.is_free(cfg):
            x[scene.NU + 4] += 1e-3 * PUSH_MM
        elif sysn in ("slide", "planar"):
            x[scene.NU] += 1e-3 * PUSH_MM
        else:
            x[-1] += 1e-3 * PUSH_MM / cfg["obj_radius"]
        return x
    return f


def job(spec):
    level, setting, plant, mu, disturb = spec
    cfg = lab.make_cfg(level, **SETTINGS[setting], **({"mu": mu} if mu else {}))
    P = lab.setup(cfg)
    row = dict(level=level, setting=setting, plant=plant, mu=cfg["mu"], disturb=disturb,
               omega_ref=cfg["omega_ref"], u_max=cfg["u_max"])
    try:
        log = lab.closed_loop(P, STEPS, plant=None if plant == "model" else "exact",
                              perturb=push(cfg) if disturb else None, log_pred=False)
    except RuntimeError as e:
        row.update(error=str(e)[:80])
        return row, None
    s = lab.summary(cfg, log)
    c = log["phi_tip"] < cfg["contact_phi"]
    n_c = c.sum(1)
    tl = tilt_deg(cfg, log["x"])
    drift = np.array([np.linalg.norm(scene.object_center(cfg, x) - scene.object_center(cfg, log["x"][0]))
                      for x in log["x"]])
    row.update(s, frac_ge2=float((n_c >= 2).mean()), frac_ge1=float((n_c >= 1).mean()),
               contact_loss_steps=int((n_c == 0).sum()), max_drift_mm=1e3 * drift.max(),
               final_drift_mm=1e3 * drift[-1], max_tilt_deg=float(tl.max()),
               dropped=bool(drift.max() > cfg["obj_radius"]))
    if disturb:
        th, ref = log["yaw"], log["yaw_ref"]
        err = np.abs(np.degrees(th - ref))
        row.update(err_before_deg=float(err[PUSH_STEP - 5:PUSH_STEP].mean()),
                   err_end_deg=float(err[-10:].mean()),
                   drift_end_mm=1e3 * drift[-10:].mean())
    return row, dict(t=log["t"], yaw=log["yaw"], yaw_ref=log["yaw_ref"], phi_tip=log["phi_tip"],
                     drift=drift, tilt=tl)


def zero_input(level):
    """Does the object stay put with the hand frozen (no planner)?"""
    import ccp
    cfg = lab.make_cfg(level)
    P = lab.setup(cfg)
    x = P.x0
    for _ in range(30):
        x = ccp.step(P.m, x, np.zeros(scene.NU))
    return dict(level=level, drift_3s_mm=1e3 * float(np.linalg.norm(
        scene.object_center(cfg, x) - scene.object_center(cfg, P.x0))))


def main():
    thr = lab.make_cfg("rotz")["contact_phi"]
    jobs = [(l, s, p, None, False) for l in LEVELS for s in SETTINGS for p in PLANTS]
    jobs += [("free", "paper", "model", mu, False) for mu in FREE_MUS if mu != 1.0]
    jobs += [(l, "paper", "model", None, True) for l in LEVELS]
    res = lab.pmap(job, jobs)
    rows = [r for r, _ in res]
    rows += [dict(zero_input=True, **z) for z in lab.pmap(zero_input, LEVELS)]
    lab.save_csv(os.path.join(OUT, "metrics.csv"), rows)

    main_runs = [(r, tr) for r, tr in res if not r["disturb"] and (r["level"] != "free" or r["mu"] == 1.0)]
    plt, fig, ax = lab._fig(2, 3, w=16, h=8)
    x = np.arange(len(LEVELS))
    for i, (s, p) in enumerate([(s, p) for s in SETTINGS for p in PLANTS]):
        rr = {r["level"]: r for r, _ in main_runs if r["setting"] == s and r["plant"] == p}
        for a, key in zip(ax, ("ratio", "max_drift_mm", "frac_ge2", "min_recontacts", "max_tilt_deg")):
            a.bar(x + 0.2 * (i - 1.5), [rr.get(l, {}).get(key, np.nan) for l in LEVELS], 0.2,
                  color=lab.SERIES[i], label=f"{s}, {p}")
    for a, ttl in zip(ax, ("rotation / commanded", "max object drift [mm]",
                           "fraction of steps with >= 2 fingers in contact",
                           "min re-contacts per finger", "max tilt [deg]")):
        a.set_xticks(x, LEVELS, fontsize=8)
        a.set_title(ttl, loc="left")
    ax[1].set_yscale("log")
    ax[0].legend(fontsize=7)
    mus = sorted([(r["mu"], r) for r, _ in res if r["level"] == "free" and r["setting"] == "paper"
                  and r["plant"] == "model" and not r["disturb"]], key=lambda p: p[0])
    ax[5].plot([m for m, _ in mus], [r.get("ratio", np.nan) for _, r in mus], "o-", color=lab.SERIES[0],
               label="rotation / commanded")
    ax[5].plot([m for m, _ in mus], [min(1, r.get("max_drift_mm", np.nan) / 40) for _, r in mus], "s-",
               color=lab.SERIES[1], label="max drift / radius")
    ax[5].axvline(np.tan(np.radians(30)), color=lab.MUTED, ls="--", lw=1)
    ax[5].set_title("free object vs friction (dashed: tan 30 deg)", loc="left")
    ax[5].set_xlabel("mu")
    ax[5].legend(fontsize=7)
    lab.finish(fig, os.path.join(OUT, "levels.png"), plt)

    plt, fig, ax = lab._fig(len(LEVELS), 3, w=16, h=2.3 * len(LEVELS))
    for i, l in enumerate(LEVELS):
        sel = [(r, tr) for r, tr in main_runs if r["level"] == l and r["setting"] == "paper" and tr]
        for r, tr in sel:
            ls = "-" if r["plant"] == "model" else ":"
            ax[3 * i].plot(tr["t"], np.degrees(tr["yaw"]), ls, color=lab.SERIES[0], label=r["plant"])
            ax[3 * i + 1].plot(tr["t"], 1e3 * tr["drift"], ls, color=lab.SERIES[1])
        if sel:
            ax[3 * i].plot(sel[0][1]["t"], np.degrees(sel[0][1]["yaw_ref"]), color=lab.MUTED, lw=1, ls="--")
            lab.plot_gait(ax[3 * i + 2], sel[0][1]["t"][:-1], sel[0][1]["phi_tip"], thr, label=False)
        ax[3 * i].set_title(f"{l}: yaw [deg] (solid model, dotted exact)", loc="left", fontsize=8)
        ax[3 * i + 1].set_title(f"{l}: object drift [mm]", loc="left", fontsize=8)
        ax[3 * i + 2].set_title(f"{l}: contact modes (planning model)", loc="left", fontsize=8)
    lab.finish(fig, os.path.join(OUT, "level_timelines.png"), plt)

    dist = [(r, tr) for r, tr in res if r["disturb"]]
    plt, fig, ax = lab._fig(1, 2, w=13, h=4)
    for i, (r, tr) in enumerate(dist):
        if tr is None:
            continue
        ax[0].plot(tr["t"], np.degrees(tr["yaw"] - tr["yaw_ref"]), color=lab.SERIES[i % 4],
                   ls="-" if i < 4 else ":", label=r["level"])
        ax[1].plot(tr["t"], 1e3 * tr["drift"], color=lab.SERIES[i % 4], ls="-" if i < 4 else ":")
    for a in ax:
        a.axvline(PUSH_STEP * 0.1, color=lab.MUTED, ls="--", lw=1)
        a.set_xlabel("time [s]")
    ax[0].set_title(f"yaw error [deg], object pushed {PUSH_MM} mm at t = 4 s", loc="left")
    ax[1].set_title("object drift [mm]", loc="left")
    ax[0].legend(fontsize=7)
    lab.finish(fig, os.path.join(OUT, "disturbance_recovery.png"), plt)


if __name__ == "__main__":
    main()
