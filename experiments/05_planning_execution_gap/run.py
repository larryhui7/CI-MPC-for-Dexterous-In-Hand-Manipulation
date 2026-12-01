"""05 Planning-execution discrepancy.

Question  How well do CI-MPC plans (smoothed quasi-dynamic CQDC) match what a
          second-order physics simulator executes, does the planner exploit
          non-physical contact (force at a distance), and how much does closed-
          loop replanning compensate?
Math      Planned contact impulses satisfy the barrier stationarity lambda =
          1 / (kappa s) > 0 for every pair within the detection tolerance, so a
          plan can produce object motion with phi > 0 everywhere. A physical
          plant produces force only for phi <= 0. The quasi-dynamic model also
          drops inertia and assumes the joint "spring" K_p (q_cmd - q) is
          unlimited by actuator torque.
Hypothesis H1: planned forces are largely at a distance (phi > 1 mm), so pure
          joint tracking of the plan fails in physics. H2: open-loop replay of a
          plan that succeeds in the planning model fails in physics; closed-loop
          replanning + a force-aware low-level controller recovers most of it.
          H3: prediction error grows with prediction depth; contact timing is
          the least accurate quantity.
Independent plant (planning model, exact SOCP, Drake physics); execution
          (closed loop / open-loop replay); low-level controller (pd, contact).
Dependent  prediction errors (joints, yaw) vs depth, planned vs measured finger
          forces, planned-vs-realized contact modes, planned joint torques vs
          effort limit, rotation achieved.
Controlled RotZ sphere, DG-3F-M, baseline planner (kappa 100, N 10, h 0.1),
          8 s, nominal physics parameters (core/sim.py SIM).

  .venv/bin/python experiments/05_planning_execution_gap/run.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "core"))
import numpy as np

import ccp
import lab
import scene
import sim

# ============================ PARAMETERS =====================================
STEPS = 80
CONTROLLERS = ["pd", "contact"]
PHI_FAR = 1e-3                  # [m] planned pairs farther than this = "force at a distance"
F_CONTACT = 0.05                # [N] measured force threshold for "in contact" (physics)
# =============================================================================
OUT = lab.results_dir(__file__)


def problem():
    return lab.setup(lab.make_cfg("rotz"))


def planner_only(_):
    """Closed loop in the planning model (and in the exact SOCP); the model run
    also provides the reference for open-loop replay (states + planned forces)."""
    P = problem()
    out = {}
    for plant in (None, "exact"):
        try:
            log = lab.closed_loop(P, STEPS, plant=plant)
        except RuntimeError as e:
            out["exact" if plant else "model"] = dict(error=str(e))
            continue
        out["exact" if plant else "model"] = {k: log[k] for k in ("x", "yaw", "yaw_ref", "t", "f",
                                                                 "phi", "phi_tip", "X_pred")}
    return out


def physics(spec):
    controller, replan, ref = spec
    P = problem()
    plan = None
    if not replan:
        plan = dict(X=ref["x"], F=ref["f"])
    return dict(controller=controller, replan=replan, out=sim.run(P, controller, STEPS, replan=replan,
                                                                  plan=plan))


def main():
    P = problem()
    cfg, thr, nu, N = P.cfg, P.cfg["contact_phi"], scene.NU, P.cfg["N"]
    base = lab.pmap(planner_only, [0], procs=1)[0]
    ref = base["model"]
    jobs = [(c, True, None) for c in CONTROLLERS] + [(c, False, ref) for c in CONTROLLERS]
    phys = lab.pmap(physics, jobs)
    runs = {(r["controller"], r["replan"]): r["out"] for r in phys}
    rows = []
    for (c, rp), out in runs.items():
        m = sim.metrics(cfg, out)
        rows.append(dict(plant="physics", controller=c, execution="closed loop" if rp else "open-loop replay",
                         **m))
    for name in ("model", "exact"):
        if "error" in base[name]:
            rows.append(dict(plant=name, controller="-", execution="closed loop", error=base[name]["error"]))
            continue
        th = base[name]["yaw"]
        rows.append(dict(plant=name, controller="-", execution="closed loop",
                         rotation_deg=float(np.degrees(th[-1] - th[0])),
                         ratio=float((th[-1] - th[0]) / (base[name]["yaw_ref"][-1] - base[name]["yaw_ref"][0]))))

    # --- prediction error vs depth (closed loop, physics, contact controller) -----
    out = runs[("contact", True)]
    X_meas = out["x"]
    err_q, err_th = np.zeros(N), np.zeros(N)
    for i in range(1, N + 1):
        eq, et = [], []
        for k in range(STEPS - i):
            Xp = out["X_pred"][k]
            eq.append(np.abs(Xp[i, :nu] - X_meas[k + i, :nu]).mean())
            et.append(abs(Xp[i, -1] - X_meas[k + i, -1]))
        err_q[i - 1], err_th[i - 1] = np.mean(eq), np.mean(et)
    model_err = np.zeros(N)  # same statistic for the planning model itself (replanning only)
    for i in range(1, N + 1):
        model_err[i - 1] = np.mean([abs(ref["X_pred"][k][i, -1] - ref["x"][k + i, -1])
                                    for k in range(STEPS - i)])
    # --- planned vs measured forces and contact timing ------------------------------
    ll_F = out["ll_F"].reshape(STEPS, -1, len(scene.FINGERS), 3).mean(1)       # per MPC step
    F_plan = out["F_plan"]
    phi_plan = out["phi_plan"]
    far = phi_plan > PHI_FAR
    F_plan_n = np.linalg.norm(F_plan, axis=2)
    F_meas_n = np.linalg.norm(ll_F, axis=2)
    frac_far = float(F_plan_n[far].sum() / F_plan_n.sum())
    c_plan = phi_plan < thr
    c_real = F_meas_n > F_CONTACT
    agree = float((c_plan == c_real).mean())
    # planned joint torques J^T F (physical feasibility)
    S = sim.build(P)
    tau_plan = []
    for k in range(STEPS):
        sim.set_x(S, out["x"][k])
        geo = sim.tip_geometry(S, cfg, out["x"][k])
        tau_plan.append(np.abs(sum(g["J"].T @ F_plan[k, f] for f, g in enumerate(geo))).max())
    tau_plan = np.array(tau_plan)
    # planned force vs planned distance, over the planning-model run
    phi_m, f_m = ref["phi"].ravel(), np.linalg.norm(ref["f"], axis=2).ravel()
    summary = dict(frac_planned_force_at_distance=frac_far, contact_mode_agreement=agree,
                   planned_force_median_N=float(np.median(F_plan_n[c_plan])) if c_plan.any() else np.nan,
                   measured_force_median_N=float(np.median(F_meas_n[c_real])) if c_real.any() else np.nan,
                   planned_joint_torque_max=float(tau_plan.max()),
                   planned_torque_over_2Nm=float((tau_plan > 2.0).mean()),
                   one_step_yaw_err_deg=float(np.degrees(err_th[0])),
                   one_step_joint_err_mrad=1e3 * float(err_q[0]),
                   planner_failures=int(out["fail"].sum()),
                   min_planned_tip_phi_mm=1e3 * float(np.nanmin(ref["phi_tip"])))
    rows.append(dict(plant="summary", **summary))
    lab.save_csv(os.path.join(OUT, "metrics.csv"), rows)
    print(summary)

    plt, fig, ax = lab._fig(3, 3, w=16, h=12)
    t = cfg["h"] * np.arange(STEPS + 1)
    for (c, rp), o in runs.items():
        ax[0].plot(t, np.degrees(o["yaw"]), ("-" if rp else ":"), color=lab.SERIES[CONTROLLERS.index(c)],
                   label=f"physics, {c}, {'closed loop' if rp else 'open-loop replay'}")
    for name, col in (("model", lab.INK), ("exact", lab.MUTED)):
        if "yaw" in base[name]:
            ax[0].plot(t, np.degrees(base[name]["yaw"]), color=col, lw=1.2, label=f"{name} plant (closed loop)")
    ax[0].plot(t, np.degrees(ref["yaw_ref"]), color=lab.MUTED, ls="--", lw=1)
    ax[0].set_title("object yaw [deg]", loc="left")
    ax[0].legend(fontsize=6)
    for k in range(0, STEPS, 2):
        ax[1].plot(t[k] + cfg["h"] * np.arange(N + 1), np.degrees(out["X_pred"][k][:, -1]),
                   color=lab.SERIES[1], lw=0.6, alpha=0.5)
    ax[1].plot(t, np.degrees(out["yaw"]), color=lab.INK, lw=1.4)
    ax[1].set_title("physics closed loop (contact ctrl): planned yaw fans vs realized", loc="left")
    d = np.arange(1, N + 1)
    ax[2].plot(d, np.degrees(err_th), "o-", color=lab.SERIES[0], label="yaw, physics")
    ax[2].plot(d, np.degrees(model_err), "s-", color=lab.MUTED, label="yaw, planning model")
    ax[2].plot(d, np.degrees(err_q), "^-", color=lab.SERIES[1], label="mean |joint| [deg], physics")
    ax[2].set_xlabel("prediction depth [steps]")
    ax[2].set_title("mean |predicted - realized| [deg]", loc="left")
    ax[2].legend(fontsize=7)
    ax[3].scatter(1e3 * np.clip(phi_m, 1e-5, None), f_m, s=6, color=lab.SERIES[0], alpha=0.5)
    ax[3].set_xscale("log")
    ax[3].set_yscale("log")
    ax[3].axvline(1e3 * PHI_FAR, color=lab.MUTED, ls="--", lw=1)
    ax[3].set_xlabel("planned finger phi [mm]")
    ax[3].set_title(f"planned finger force vs distance ({100 * frac_far:.0f}% of force at phi > 1 mm)",
                    loc="left")
    for j in scene.FINGERS:
        ax[4].plot(t[:-1], F_plan_n[:, j], color=lab.SERIES[j], lw=1, ls="--")
        ax[4].plot(t[:-1], F_meas_n[:, j], color=lab.SERIES[j], lw=1.4)
    ax[4].set_title("finger force [N]: planned (dashed) vs measured (solid)", loc="left")
    lab.plot_gait(ax[5], t[:-1], np.where(c_plan, 0.0, 1.0), 0.5, label=True)
    ax[5].set_title("planned contact modes (phi_plan < 3 mm)", loc="left")
    lab.plot_gait(ax[6], t[:-1], np.where(c_real, 0.0, 1.0), 0.5, label=True)
    ax[6].set_title(f"realized contact (|F| > {F_CONTACT} N); agreement {100 * agree:.0f}%", loc="left")
    ax[7].plot(t[:-1], tau_plan, color=lab.SERIES[0])
    ax[7].axhline(2.0, color=lab.MUTED, ls="--", lw=1)
    ax[7].set_title("max planned joint torque |J^T F_plan| [N m] (dashed: URDF limit)", loc="left")
    ax[8].plot(t[:-1], 1e3 * np.nanmin(out["phi_plan"], axis=1), color=lab.SERIES[0], label="planned min phi")
    ax[8].plot(out["ll_t"], 1e3 * np.min(out["ll_phi"], axis=1), color=lab.SERIES[1], lw=0.8,
               label="realized min tip phi")
    ax[8].axhline(0, color=lab.MUTED, lw=1)
    ax[8].set_title("contact distance [mm]", loc="left")
    ax[8].legend(fontsize=7)
    lab.finish(fig, os.path.join(OUT, "plan_vs_execution.png"), plt)
    np.savez(os.path.join(OUT, "physics_closed_loop_contact.npz"), **out)


if __name__ == "__main__":
    main()
