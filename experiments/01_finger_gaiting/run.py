"""01 Finger gaiting: why does DDP + smoothed CQDC produce release / re-grasp
cycles without a prescribed contact sequence?

Question  Which ingredients (homing cost C_r, joint limits, smoothing kappa,
          object objective, horizon N, input bound) are necessary for gaiting,
          and is a gait cycle planned inside one horizon or assembled by
          receding-horizon replanning?
Hypothesis H1: C_r is necessary (paper Sec. III-A3). H2: a finger lifts off to
          return toward its nominal pose because sliding back in (smoothed)
          contact would drag the object backward (raising C_o); it re-contacts
          once C_r no longer pays for staying away. H3: with N h = 1 s shorter
          than a release phase, re-contacts are not anticipated by a single plan
          (replanning assembles the cycle).
Independent W_r, joint limits, kappa, omega_ref, N, w_posture_terminal_scale, u_max.
Dependent  rotation ratio, success, release / re-contact counts, duty cycle,
          anticipation lead times, counterfactual costs.
Controlled RotZ sphere, DG-3F-M, initial grasp (1 mm gap), zero warm start,
          plant = planning model (planner verification), 8 s.
Baseline  core/run_rotz.py configuration (paper values).

  .venv/bin/python experiments/01_finger_gaiting/run.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "core"))
import numpy as np

import lab
import mpc
import scene

# ============================ PARAMETERS =====================================
STEPS = 80                                   # 8 s closed loop (~360 deg at 0.79 rad/s)
ABLATIONS = {                                # parameter -> values (baseline marked in plots)
    "w_posture": [0.0, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0],
    "kappa": [10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0],
    "omega_ref": [0.2, 0.4, 0.79, 1.2, 1.6],
    "N": [1, 2, 4, 6, 10, 15],
    "w_posture_terminal_scale": [0.0, 1.0, 10.0, 30.0],
    "u_max": [0.02, 0.05, 0.1],
    "joint_limits": ["urdf", "relaxed"],
}
LIMIT_COMBOS = [dict(joint_limits="relaxed", w_posture=0.0), dict(joint_limits="urdf", w_posture=0.0)]
EXACT_KAPPAS = [10.0, 30.0, 100.0, 300.0, 1000.0]  # planner kappa, executed in the exact SOCP
LONG_PLANS = [40, 80]                        # single open-loop DDP plans (N steps), from x0
LONG_ITERS = 300
COUNTERFACTUAL_DELAY = 2                     # MPC steps after a release to probe
# =============================================================================
BASE = lab.make_cfg("rotz")
OUT = lab.results_dir(__file__)


def job(over):
    """One closed-loop run with configuration overrides."""
    over = dict(over)
    limits = over.pop("joint_limits", "urdf")
    plant = over.pop("plant", None)
    cfg = lab.make_cfg("rotz", **over)
    P = lab.setup(cfg)
    if limits == "relaxed":
        P.q_lim = (np.full(scene.NU, -10.0), np.full(scene.NU, 10.0))
    try:
        log = lab.closed_loop(P, STEPS, plant=plant, log_pred=False)
    except RuntimeError as e:  # exact SOCP from a penetrating state
        return dict(over, joint_limits=limits, plant=plant or "model", error=str(e)[:60], ratio=0.0,
                    min_recontacts=0, rotation_deg=0.0), dict(phi_tip=np.zeros((1, 3)), t=np.zeros(2),
                                                              yaw=np.zeros(2))
    s = lab.summary(cfg, log)
    s.update(over, joint_limits=limits, plant=plant or "model")
    return s, dict(phi_tip=log["phi_tip"], yaw=log["yaw"], t=log["t"])


def long_plan(N):
    """One DDP solve over N steps from the initial grasp (no replanning)."""
    cfg = lab.make_cfg("rotz", N=N)
    P = lab.setup(cfg)
    cost = lab.make_cost(cfg, P.x0, 0)
    X, U, info = mpc.mpc_solve(P.m, P.x0, np.zeros((N, scene.NU)), cost, cfg, P.q_lim, LONG_ITERS)
    return dict(N=N, X=X, U=U, phi=lab.tip_phi(P, X), costs=info["costs"], iters=info["iters"],
                time=info["time"])


def counterfactual(args):
    """At a state shortly after finger j released, compare the MPC solution
    with a solution warm-started from 'resume pushing now' (finger j driven
    back toward its configuration at release, then repeating its pre-release
    increments)."""
    x, U_warm, j, q_break, U_push_hist, k = args
    cfg = BASE
    P = lab.setup(cfg)
    cost = lab.make_cost(cfg, P.x0, k)
    idx = slice(4 * j, 4 * j + 4)
    X1, U1, i1 = mpc.mpc_solve(P.m, x, U_warm, cost, cfg, P.q_lim, 100)
    U_push = U_warm.copy()
    back = np.clip(q_break - x[idx], -2 * cfg["u_max"], 2 * cfg["u_max"]) / 2
    U_push[:2, idx] = np.clip(back, -cfg["u_max"], cfg["u_max"])
    U_push[2:, idx] = U_push_hist[:cfg["N"] - 2]
    _, _, J_push0 = mpc.rollout(P.m, x, U_push, cost, cfg, P.q_lim)
    X2, U2, i2 = mpc.mpc_solve(P.m, x, U_push, cost, cfg, P.q_lim, 100)
    t = cfg["h"] * (k + np.arange(cfg["N"] + 1))
    terms = lambda X, U: [v.sum() for v in lab.cost_terms(cfg, X, U, P.x0[:scene.NU],
                                                          lab.q_o_ref(cfg, P.x0, t))]
    ph1, ph2 = lab.tip_phi(P, X1)[:, j], lab.tip_phi(P, X2)[:, j]
    return dict(step=k, finger=j + 1, J_mpc=i1["costs"][-1], J_push_init=J_push0,
                J_push_opt=i2["costs"][-1], **{f"mpc_{n}": v for n, v in zip(("C_o", "C_r", "C_u"),
                                                                                 terms(X1, U1))},
                **{f"push_{n}": v for n, v in zip(("C_o", "C_r", "C_u"), terms(X2, U2))},
                push_recontacts_in_plan=bool((ph2[1:] < cfg["contact_phi"]).any()),
                mpc_recontacts_in_plan=bool((ph1[1:] < cfg["contact_phi"]).any()),
                push_converged_to_release=bool(ph2[-1] > cfg["contact_phi"]))


def plot_baseline(P, log):
    cfg, t = P.cfg, log["t"]
    thr = cfg["contact_phi"]
    plt, fig, ax = lab._fig(4, 2, w=13, h=11)
    ax[0].plot(t, np.degrees(log["yaw"]), color=lab.SERIES[0], label="realized")
    ax[0].plot(t, np.degrees(log["yaw_ref"]), color=lab.MUTED, ls="--", lw=1, label="reference")
    ax[0].set_title("object yaw [deg]", loc="left")
    ax[0].legend()
    lab.plot_gait(ax[1], t[:-1], log["phi_tip"], thr)
    ax[1].set_title(f"contact modes (tip phi < {1e3 * thr:.0f} mm)", loc="left")
    for j in scene.FINGERS:
        ax[2].plot(t[:-1], 1e3 * log["phi_tip"][:, j], color=lab.SERIES[j], label=f"finger {j + 1}")
        ax[3].plot(t[:-1], np.linalg.norm(log["f"][:, j], axis=1), color=lab.SERIES[j])
        ax[4].plot(t[:-1], log["tau"][:, j], color=lab.SERIES[j])
        ax[5].plot(t, log["x"][:, scene.joint_index(j, 1)], color=lab.SERIES[j])
    ax[2].axhline(1e3 * thr, color=lab.MUTED, ls="--", lw=1)
    ax[2].set_title("tip signed distance [mm]", loc="left")
    ax[2].legend()
    ax[3].set_title("finger force on object |f| [N] (smoothed model)", loc="left")
    ax[4].axhline(0, color=lab.MUTED, lw=1)
    ax[4].set_title("finger torque on object about z [N m]", loc="left")
    ax[5].set_title("joint 2 (tangential stroke) [rad]", loc="left")
    for i, (name, c) in enumerate((("C_o", 0), ("C_r", 1), ("C_u", 2))):
        ax[6].plot(t[:-1], log[name][:, 0] if name != "C_u" else log[name][:, 0], color=lab.SERIES[c],
                   label=name)
        ax[7].plot(t[:-1], log[name].sum(1), color=lab.SERIES[c], label=name)
    ax[6].set_title("cost terms at the current stage", loc="left")
    ax[7].set_title("cost terms summed over each plan", loc="left")
    ax[6].set_yscale("log")
    ax[7].set_yscale("log")
    ax[7].legend()
    for a in ax:
        a.set_xlabel("time [s]")
    lab.finish(fig, os.path.join(OUT, "baseline_timeline.png"), plt)


def plot_predictions(P, log, ant):
    """Predicted tip phi of every plan (fan) vs realized, per finger."""
    cfg = P.cfg
    t, N, thr = log["t"], cfg["N"], cfg["contact_phi"]
    plt, fig, ax = lab._fig(len(scene.FINGERS), 1, w=12, h=8)
    for j, a in enumerate(ax):
        for k in range(0, len(log["phi_pred"])):
            a.plot(t[k] + cfg["h"] * np.arange(N + 1), 1e3 * log["phi_pred"][k][:, j],
                   color=lab.SERIES[j], lw=0.6, alpha=0.35)
        a.plot(t[:-1], 1e3 * log["phi_tip"][:, j], color=lab.INK, lw=1.5, label="realized")
        a.axhline(1e3 * thr, color=lab.MUTED, ls="--", lw=1)
        for e in ant:
            if e["finger"] == j:
                a.axvline(t[e["step"]], color=lab.MUTED if e["lead"] < 0 else lab.SERIES[j], lw=0.8,
                          ls=":" if e["lead"] < 0 else "-")
        a.set_title(f"finger {j + 1}: predicted tip phi of every plan (thin) vs realized (black); "
                    f"vertical lines = realized transitions (dotted: never predicted)", loc="left")
        a.set_ylabel("phi [mm]")
    ax[0].legend()
    ax[-1].set_xlabel("time [s]")
    lab.finish(fig, os.path.join(OUT, "predicted_vs_realized.png"), plt)


def main():
    P = lab.setup(BASE)
    cfg, thr = BASE, BASE["contact_phi"]
    print("== baseline closed loop (full logging) ==")
    log = lab.closed_loop(P, STEPS)
    s = lab.summary(cfg, log)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
    plot_baseline(P, log)
    lab.animate_topdown(P, log["x"], os.path.join(OUT, "simulation.mp4"), title="baseline")
    np.savez(os.path.join(OUT, "baseline_log.npz"), **{k: v for k, v in log.items()})

    # --- anticipation: were transitions predicted by earlier plans? ----------
    ant = lab.anticipation(log, thr)
    lab.save_csv(os.path.join(OUT, "anticipation.csv"), ant)
    plot_predictions(P, log, ant)
    for kind in ("break", "make"):
        leads = np.array([e["lead"] for e in ant if e["kind"] == kind])
        print(f"{kind}: {len(leads)} events, never predicted {np.sum(leads < 0)}, "
              f"lead [steps] median {np.median(leads[leads >= 0]) if (leads >= 0).any() else np.nan}, "
              f"max {leads.max() if len(leads) else np.nan} (N = {cfg['N']})")
    cyc = [any(((cp[1:, j] != cp[:-1, j]).sum() >= 2) and cp[0, j] for j in scene.FINGERS)
           for cp in (log["phi_pred"] < thr)]
    print(f"plans containing a full break -> make cycle of one finger: {np.mean(cyc):.2%}")

    # --- mechanism: torque of a finger vs its distance, by phase -----------------
    plt, fig, ax = lab._fig(1, 2, w=11, h=4)
    dq2 = np.diff(log["x"][:, [scene.joint_index(j, 1) for j in scene.FINGERS]], axis=0)
    for j in scene.FINGERS:
        ph, tau = log["phi_tip"][:, j], log["tau"][:, j]
        ret = dq2[:, j] > 0      # joint 2 moving back toward 0 = return stroke
        ax[0].scatter(1e3 * ph[~ret], tau[~ret], s=8, color=lab.SERIES[j], label=f"finger {j + 1} stroke")
        ax[0].scatter(1e3 * ph[ret], tau[ret], s=8, facecolor="none", edgecolor=lab.SERIES[j])
        ax[1].scatter(1e3 * ph, np.linalg.norm(log["f"][:, j], axis=1), s=8, color=lab.SERIES[j])
    ax[0].axhline(0, color=lab.MUTED, lw=1)
    ax[0].set_xlabel("tip phi [mm]")
    ax[0].set_title("finger torque on object (filled: pushing stroke, open: return)", loc="left")
    ax[0].legend()
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("tip phi [mm]")
    ax[1].set_title("smoothed contact force vs distance", loc="left")
    lab.finish(fig, os.path.join(OUT, "force_vs_distance.png"), plt)

    # --- counterfactual: resume pushing right after a release? -------------------
    jobs = []
    for e in ant:
        k = e["step"] + COUNTERFACTUAL_DELAY
        if e["kind"] != "break" or k >= STEPS - 1 or e["step"] < cfg["N"]:
            continue
        j, kb = e["finger"], e["step"]
        idx = slice(4 * j, 4 * j + 4)
        hist = np.array(log["u"][kb - cfg["N"]:kb, idx])
        jobs.append((log["x"][k], mpc.shift(log["U_pred"][k - 1]), j, log["x"][kb - 1][idx], hist, k))
    cf = lab.pmap(counterfactual, jobs)
    lab.save_csv(os.path.join(OUT, "counterfactual.csv"), cf)
    if cf:
        d = np.array([r["J_push_opt"] - r["J_mpc"] for r in cf])
        print(f"counterfactual ({len(cf)} releases): J(push warm start, optimized) - J(MPC) "
              f"median {np.median(d):+.4f}; push init cost / MPC cost median "
              f"{np.median([r['J_push_init'] / r['J_mpc'] for r in cf]):.2f}; push solution keeps "
              f"contact in plan: {np.mean([r['push_recontacts_in_plan'] for r in cf]):.0%}")

    # --- ablations ----------------------------------------------------------
    jobs = [{p: v} for p, vals in ABLATIONS.items() for v in vals] + LIMIT_COMBOS + \
        [dict(kappa=k, plant="exact") for k in EXACT_KAPPAS]
    res = lab.pmap(job, jobs)
    rows = [r for r, _ in res]
    for r, j in zip(rows, jobs):
        r["ablation"] = "+".join(j)
    ex = [r for r in rows if r.get("plant") == "exact"]
    print("planner kappa -> exact-plant rotation ratio:",
          {r["kappa"]: round(r["ratio"], 3) for r in ex})
    print("share of torque from fingers beyond 3 mm (planning model):",
          {r["ablation"] + "=" + str(r.get(r["ablation"], "")): round(r.get("torque_far_frac", np.nan), 2)
           for r in rows if r.get("plant") == "model" and "+" not in r["ablation"]})
    lab.save_csv(os.path.join(OUT, "ablations.csv"), rows)
    plt, fig, ax = lab._fig(2, 4, w=15, h=7)
    for a, (p, vals) in zip(ax, ABLATIONS.items()):
        rr = [r for r in rows if r["ablation"] == p]
        xs = np.arange(len(vals))
        a.bar(xs - 0.2, [r["ratio"] for r in rr], 0.4, color=lab.SERIES[0], label="rotation / commanded")
        a2 = a.twinx()
        a2.bar(xs + 0.2, [r["min_recontacts"] for r in rr], 0.4, color=lab.SERIES[1],
               label="min re-contacts per finger")
        a2.spines["right"].set_visible(True)
        a.set_xticks(xs)
        a.set_xticklabels([str(v) for v in vals], fontsize=7)
        base = BASE.get(p, "urdf")
        a.set_title(f"{p} (baseline {base})", loc="left")
        a.set_ylim(0, 1.2)
    ax[0].legend(loc="upper left")
    a2.legend(loc="upper right")
    rr = [r for r in rows if "w_posture+" in r["ablation"] + "+" or r["ablation"] == "joint_limits"]
    ax[7].axis("off")
    ax[7].text(0, 1, "joint limits x homing:\n" + "\n".join(
        f"{r['joint_limits']:8s} W_r={r.get('w_posture', BASE['w_posture'])}: ratio {r['ratio']:.2f}, "
        f"re-contacts {r['min_recontacts']}" for r in rr if r.get("plant") == "model"
        and r["ablation"] in ("joint_limits", "joint_limits+w_posture"))
        + "\n\nplanner kappa -> ratio in exact plant\n(torque share beyond 3 mm, model):\n" + "\n".join(
        f"kappa {r['kappa']:6g}: {r['ratio']:.2f}   ("
        + f"{next((q.get('torque_far_frac', np.nan) for q in rows if q['ablation'] == 'kappa' and q.get('kappa') == r['kappa']), np.nan):.2f})"
        for r in ex), va="top", family="monospace", fontsize=8)
    lab.finish(fig, os.path.join(OUT, "ablations.png"), plt)
    # gait diagrams of every ablation run
    plt, fig, ax = lab._fig(len(res) // 3 + 1, 3, w=15, h=2.0 * (len(res) // 3 + 1))
    for a, (r, tr), j in zip(ax, res, jobs):
        if tr["t"].size < 3:
            a.axis("off")
            continue
        lab.plot_gait(a, tr["t"][:-1], tr["phi_tip"], thr, label=False)
        a.set_title(", ".join(f"{k}={v}" for k, v in j.items()) + f": {r['rotation_deg']:.0f} deg",
                    loc="left", fontsize=8)
    for a in ax[len(res):]:
        a.axis("off")
    lab.finish(fig, os.path.join(OUT, "gait_ablations.png"), plt)

    # --- one long open-loop plan: is gaiting planned? -----------------------
    lp = lab.pmap(long_plan, LONG_PLANS)
    plt, fig, ax = lab._fig(len(lp), 2, w=13, h=3.5 * len(lp))
    for i, r in enumerate(lp):
        t = cfg["h"] * np.arange(r["N"] + 1)
        lab.plot_gait(ax[2 * i], t, r["phi"], thr, yaw_deg=np.degrees(r["X"][:, -1]))
        ax[2 * i].set_title(f"single DDP plan N = {r['N']} ({r['iters']} iterations, "
                            f"{r['time']:.0f} s): contact modes + yaw", loc="left")
        ax[2 * i + 1].plot(r["costs"], color=lab.SERIES[0])
        ax[2 * i + 1].set_yscale("log")
        ax[2 * i + 1].set_title("DDP cost per iteration", loc="left")
        g = lab.gait_stats(r["phi"], thr)
        print(f"long plan N={r['N']}: final yaw {np.degrees(r['X'][-1, -1]):.1f} deg "
              f"(ref {np.degrees(cfg['omega_ref'] * t[-1]):.1f}); re-contacts per finger "
              f"{g['recontacts']}, releases {g['releases']}")
    lab.finish(fig, os.path.join(OUT, "long_horizon_plans.png"), plt)
    lab.save_csv(os.path.join(OUT, "long_plans.csv"), [dict(
        N=r["N"], iters=r["iters"], time_s=r["time"], final_cost=r["costs"][-1],
        final_yaw_deg=np.degrees(r["X"][-1, -1]),
        recontacts=str(lab.gait_stats(r["phi"], thr)["recontacts"])) for r in lp])


if __name__ == "__main__":
    main()
