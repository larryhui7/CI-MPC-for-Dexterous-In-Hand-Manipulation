"""Low-level controllers tracking CI-MPC finger motion without the ball (free space).

Isolates joint/fingertip tracking from contact. Reference: the hand-joint path of
CI-MPC executed in its own planning model (lab.closed_loop, smoothed CQDC, free
sphere, Allegro: the finger-gaiting motion the planner intends), handed to the
controller exactly as in the closed loop: a new knot every h = 0.1 s, linearly
interpolated at the 100 Hz controller rate. The Drake plant (core/sim.py, open
loop: sim.run(replan=False)) is the same as before, but the sphere starts 1 m
below the hand and never touches it.

Variants
  motion  planned force feed-forward set to zero: pure position tracking
  ff      the planned contact forces of the reference run are fed forward as the
          controllers would in contact, but they now push into free space: shows
          how far each controller moves the fingertips past the planned path

Metrics per controller: joint error |q - xi_ref|, fingertip-sphere position error
(3-D, mm), tracking lag (the shift tau minimising the RMS of q(t) - xi_ref(t - tau)),
max |tau| / effort limit. Gains: as controller_tracking.py (tuned where available,
--default for defaults).

  .venv/bin/python experiments/05_planning_execution_gap/free_space_tracking.py run  [--default]
  .venv/bin/python experiments/05_planning_execution_gap/free_space_tracking.py plot [--default]
"""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import controller_tracking as ct  # CONTROLLERS, gains, colours; puts core/ on sys.path
import slip_analysis as sa
import lab
import scene
import sim

STEPS = sa.STEPS
VARIANTS = ["motion", "ff"]
OUT = os.path.join(sa.RES, "free_space_tracking")
REF = os.path.join(OUT, "reference_plan.npz")
DROP = np.array([0.0, 0.0, -1.0])        # [m] sphere offset: out of reach of the hand


def path(ctrl, variant):
    return os.path.join(OUT, f"{sa.HAND}_{ctrl}_{variant}_{ct.GAINSET}.npz")


def reference():
    """CI-MPC in its own planning model: hand-joint knots X and CQDC finger forces F."""
    if os.path.exists(REF):
        return dict(np.load(REF))
    P = sa.problem()
    log = lab.closed_loop(P, STEPS, log_pred=False)
    ref = dict(X=log["x"], F=log["f"], t=log["t"], yaw=log["yaw"], yaw_ref=log["yaw_ref"])
    np.savez(REF, **ref)
    s = lab.summary(P.cfg, log)
    print(f"reference plan (planning model): rotation {100 * s['ratio']:.0f}% of commanded, "
          f"re-grasps per finger (min) {s['min_recontacts']}")
    return ref


def no_ball(P):
    """Same problem with the sphere moved out of reach."""
    x0 = P.x0.copy()
    x0[scene.NU + 4:scene.NU + 7] += DROP
    return SimpleNamespace(**{**vars(P), "x0": x0})


def run_one(job):
    ctrl, variant = job
    P = sa.problem()
    ref = dict(np.load(REF))
    X = ref["X"].copy()
    X[:, scene.NU + 4:scene.NU + 7] += DROP           # unused by the controller, kept consistent
    F = ref["F"] if variant == "ff" else np.zeros_like(ref["F"])
    out = sim.run(no_ball(P), ctrl, STEPS, true=ct.gains(ctrl), replan=False, plan=dict(X=X, F=F), fine=True)
    np.savez(path(ctrl, variant), **out)
    contact = float((np.linalg.norm(out["ll_F"], axis=2) > 1e-6).mean())
    print("done", ctrl, variant, "contact share", contact, flush=True)
    return dict(controller=ctrl, variant=variant, contact_share=contact)


def run():
    os.makedirs(OUT, exist_ok=True)
    reference()
    lab.pmap(run_one, [(c, v) for v in VARIANTS for c in ct.CONTROLLERS])


# ------------------------------ analysis -------------------------------------
def analyse(P, ref, o, ctrl):
    nu, nf = scene.NU, len(scene.FINGERS)
    K = STEPS
    sub = len(o["ll_t"]) // K
    tl = o["ll_t"]
    s = (np.arange(sub) + 1) / sub
    Xk = ref["X"][:, :nu]
    xi_ref = (Xk[:K, None] + s[None, :, None] * (Xk[1:K + 1, None] - Xk[:K, None])).reshape(K * sub, nu)
    q = o["ll_x"][:, :nu]
    fing = [np.arange(4 * f, 4 * f + 4) for f in range(nf)]
    T = dict(tl=tl, xi_ref=xi_ref, q=q)
    T["e_joint"] = np.degrees(np.stack([np.linalg.norm(q[:, j] - xi_ref[:, j], axis=1) for j in fing], 1))
    tip_a, tip_r = np.zeros((len(tl), nf, 3)), np.zeros((len(tl), nf, 3))
    x = o["ll_x"][0].copy()
    for i in range(len(tl)):
        for qq, dst in ((q[i], tip_a), (xi_ref[i], tip_r)):
            x[:nu] = qq
            scene.set_x(P.s, x)
            for f in range(nf):
                dst[i, f] = scene.tip_sphere_center(P.s, f, P.cfg)
    T["tip_a"], T["tip_r"] = tip_a, tip_r
    T["e_tip"] = 1e3 * np.linalg.norm(tip_a - tip_r, axis=-1)
    S = sim.build(no_ball(P), {**ct.gains(ctrl), "pd": ctrl != "osc"})
    lim = S["effort"]
    # joint torques: applied (Drake net actuation incl. the joint PD), averaged over each 10 ms
    # controller period from the 1 kHz log (the end-of-period sample is biased: the PD torque
    # swings within every period after each setpoint update); gravity; force feed-forward
    T["tau_sampled"] = o["ll_tau_cmd"]
    T["tau"] = o["fine_tau"].reshape(len(o["ll_t"]), -1, scene.NU).mean(1)
    T["tau_1khz"], T["t_1khz"] = o["fine_tau"], o["fine_t"]
    T["tau_ff"] = o["ll_tau_ff"] if ctrl != "pd" else np.zeros_like(o["ll_tau_ff"])
    g = np.zeros_like(T["tau"])
    for i, xx in enumerate(o["ll_x"]):
        sim.set_x(S, xx)
        g[i] = sim.gravity_comp(S)
    T["tau_g"] = g
    T["tau_req"] = required_torque(S, ref, o, xi_ref)
    T["sat"] = np.stack([np.abs(o["ll_tau_cmd"][:, j]).max(1) / lim[j].min() for j in fing], 1)
    # lag: shift of the reference that best explains the response
    dt = np.diff(tl).mean()
    shifts = np.arange(0, int(0.3 / dt) + 1)
    rms = [np.sqrt(np.mean((q[k:] - xi_ref[:len(q) - k]) ** 2)) for k in shifts]
    T["lag"] = float(shifts[int(np.argmin(rms))] * dt)
    T["contact"] = float((np.linalg.norm(o["ll_F"], axis=2) > 1e-6).mean())
    return T


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    P = sa.problem()
    ref = reference()
    R, rows = {}, []
    for v in VARIANTS:
        for c in ct.CONTROLLERS:
            if not os.path.exists(path(c, v)):
                print("missing", path(c, v))
                continue
            T = analyse(P, ref, dict(np.load(path(c, v))), c)
            R[(c, v)] = T
            rows.append(dict(controller=c, variant=v, gains=str(ct.gains(c)),
                             joint_err_rms_deg=float(np.sqrt(np.mean(T["e_joint"] ** 2))),
                             joint_err_max_deg=float(T["e_joint"].max()),
                             tip_err_rms_mm=float(np.sqrt(np.mean(T["e_tip"] ** 2))),
                             tip_err_max_mm=float(T["e_tip"].max()),
                             lag_s=T["lag"], max_tau_frac=float(T["sat"].max()),
                             tau_rms_Nm=float(np.sqrt(np.mean(T["tau"] ** 2))),
                             tau_max_Nm=float(np.abs(T["tau"]).max()),
                             tau_minus_gravity_rms_Nm=float(np.sqrt(np.mean((T["tau"] - T["tau_g"]) ** 2))),
                             tau_ff_rms_Nm=float(np.sqrt(np.mean(T["tau_ff"] ** 2))),
                             contact_share=T["contact"]))
    lab.save_csv(os.path.join(OUT, f"summary_{ct.GAINSET}.csv"), rows)
    tl = next(iter(R.values()))["tl"]
    q_ref = next(iter(R.values()))["xi_ref"]
    j_show = int(np.argmax(q_ref.max(0) - q_ref.min(0)))           # joint with the largest motion
    f_show = j_show // 4

    # ---- figure 1: time series, one column per variant
    fig, ax = plt.subplots(5, 2, figsize=(14, 13), sharex=True)
    for col, v in enumerate(VARIANTS):
        a = ax[0, col]
        a.plot(tl, np.degrees(q_ref[:, j_show]), color="k", lw=1.6, ls="--", label="reference (CI-MPC plan)")
        for c in ct.CONTROLLERS:
            if (c, v) not in R:
                continue
            T, cc = R[(c, v)], ct.CCOL[c]
            a.plot(tl, np.degrees(T["q"][:, j_show]), color=cc, lw=1, label=ct.NAME[c])
            ax[1, col].plot(tl, T["e_joint"].mean(1), color=cc, lw=0.9)
            ax[2, col].plot(tl, T["e_tip"].mean(1), color=cc, lw=0.9)
            ax[3, col].plot(tl, T["e_tip"][:, f_show], color=cc, lw=0.9)
            ax[4, col].plot(tl, T["sat"].max(1), color=cc, lw=0.9)
        a.set_title({"motion": "motion only (no force feed-forward)",
                     "ff": "with the plan's contact-force feed-forward (no ball to push on)"}[v], fontsize=10)
        a.set_ylabel(f"{scene.HAND_JOINTS[j_show]}\n[deg]")
        ax[1, col].set_ylabel("joint error |q − ξ_ref|\nmean over fingers [deg]")
        ax[2, col].set_ylabel("fingertip error\nmean over fingers [mm]")
        ax[3, col].set_ylabel(f"fingertip error\nfinger {f_show + 1} [mm]")
        ax[4, col].set_ylabel("max |τ| / limit")
        ax[4, col].axhline(1, color="#c0392b", lw=0.8, ls="--")
        ax[4, col].set_ylim(0, 1.1)
        ax[4, col].set_xlabel("time [s]")
    ax[0, 0].legend(fontsize=7, ncol=2, loc="upper left")
    for r in range(1, 4):  # same y-scale in both columns
        hi = max(ax[r, 0].get_ylim()[1], ax[r, 1].get_ylim()[1])
        for col in range(2):
            ax[r, col].set_ylim(0, hi)
    for a in ax.ravel():
        a.set_xlim(0, tl[-1])
    fig.suptitle(f"Low-level controllers tracking the CI-MPC finger motion without the ball — Allegro, Drake plant, "
                 f"{ct.GAINSET} gains (reference updated every 0.1 s, interpolated at 100 Hz)", fontsize=10)
    fig.tight_layout()
    lab.finish(fig, os.path.join(OUT, f"tracking_{ct.GAINSET}.png"), plt)

    # ---- figure 2: zoom on one second of the joint with the largest motion
    t0 = tl[np.argmax(np.abs(np.gradient(q_ref[:, j_show])))] - 0.4
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
    for col, v in enumerate(VARIANTS):
        a = ax[col]
        a.plot(tl, np.degrees(q_ref[:, j_show]), color="k", lw=1.8, ls="--", label="reference")
        a.plot(ref["t"], np.degrees(ref["X"][:, j_show]), "ko", ms=3, label="plan knots (0.1 s)")
        for c in ct.CONTROLLERS:
            if (c, v) in R:
                a.plot(tl, np.degrees(R[(c, v)]["q"][:, j_show]), color=ct.CCOL[c], lw=1.2, label=ct.NAME[c])
        a.set_xlim(t0, t0 + 1.0)
        a.set_title(f"{v}: {scene.HAND_JOINTS[j_show]} around its fastest move", fontsize=9)
        a.set_xlabel("time [s]")
    ax[0].set_ylabel("joint angle [deg]")
    ax[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    lab.finish(fig, os.path.join(OUT, f"zoom_{ct.GAINSET}.png"), plt)

    # ---- figure 3: bar summary
    keys = [("joint_err_rms_deg", "joint error RMS [deg]"), ("tip_err_rms_mm", "fingertip error RMS [mm]"),
            ("tip_err_max_mm", "fingertip error max [mm]"), ("lag_s", "tracking lag [s]"),
            ("max_tau_frac", "max |τ| / limit")]
    fig, ax = plt.subplots(1, len(keys), figsize=(16, 3.8))
    w = 0.38
    for a, (k, title) in zip(ax, keys):
        for iv, v in enumerate(VARIANTS):
            rr = [r for r in rows if r["variant"] == v]
            x = np.arange(len(rr)) + (iv - 0.5) * w
            a.bar(x, [r[k] for r in rr], w, color=[ct.CCOL[r["controller"]] for r in rr],
                  alpha=1.0 if v == "motion" else 0.45, edgecolor="k", lw=0.4,
                  label="motion only" if v == "motion" else "with force FF")
        a.set_xticks(range(len(ct.CONTROLLERS)))
        a.set_xticklabels(ct.CONTROLLERS, rotation=30, fontsize=8)
        a.set_title(title, fontsize=9)
    ax[0].legend(fontsize=7)
    fig.suptitle(f"Free-space tracking of the CI-MPC finger motion (no ball), {ct.GAINSET} gains: solid = motion only, "
                 f"light = with planned-force feed-forward", fontsize=9)
    fig.tight_layout()
    lab.finish(fig, os.path.join(OUT, f"summary_{ct.GAINSET}.png"), plt)
    terr = torque_error(plt, R, rows)
    plot_torques(plt, R, ref, j_show)
    print("torque error (applied = 10 ms average of the 1 kHz torque): controller variant planned_rms applied_rms "
          "error_rms error_% (f1..f4) %_of_limit [end-of-period sample error_%]")
    for r in terr:
        print(f"  {r['controller']:>10} {r['variant']:>7} {r['planned_rms_Nm']:.4f} {r['applied_rms_Nm']:.4f} "
              f"{r['error_rms_Nm']:.4f} {r['error_pct']:7.1f}%  ("
              + " ".join(f"{r[f'error_pct_f{f + 1}']:.0f}" for f in range(len(scene.FINGERS)))
              + f")  {r['error_pct_of_limit']:.2f}%  [{r['error_pct_end_of_period_sample']:.0f}%]")
    hdr = ["controller", "variant", "joint_err_rms_deg", "tip_err_rms_mm", "tip_err_max_mm",
           "tau_rms_Nm", "tau_max_Nm", "tau_minus_gravity_rms_Nm", "tau_ff_rms_Nm", "max_tau_frac"]
    print(" ".join(f"{h[:14]:>14}" for h in hdr))
    for r in rows:
        print(" ".join(f"{r[h]:>14.3f}" if isinstance(r[h], float) else f"{r[h]:>14}" for h in hdr))


def required_torque(S, ref, o, xi_ref):
    """Torque needed to follow the planned joint path exactly (Drake inverse dynamics of
    the same plant: link + rotor inertia, Coriolis, gravity and joint damping, the last
    two through the plant's force elements), at the controller samples. The path is the reference the controller receives: piecewise
    linear in the 0.1 s knots, so the planned velocity is constant per step and the
    planned acceleration is a jump (Delta v / dt) at each knot."""
    from pydrake.all import MultibodyForces
    plant, ctx, vh = S["plant"], S["pctx"], S["v_hand"]
    nu, K = scene.NU, STEPS
    sub = len(o["ll_t"]) // K
    dt = np.diff(o["ll_t"]).mean()
    h = sub * dt
    v_seg = np.diff(ref["X"][:K + 1, :nu], axis=0) / h                 # (K, nu)
    v_ref = np.repeat(v_seg, sub, axis=0)                              # at each sample
    a_ref = np.zeros_like(v_ref)
    a_ref[::sub][1:] = (v_seg[1:] - v_seg[:-1]) / dt                    # jump at each knot
    tau = np.zeros_like(v_ref)
    x = o["ll_x"][0].copy()
    for i in range(len(v_ref)):
        x[:nu] = xi_ref[i]
        sim.set_x(S, x)
        v = plant.GetVelocities(ctx)
        v[vh] = v_ref[i]
        plant.SetVelocities(ctx, v)
        f = MultibodyForces(plant)
        plant.CalcForceElementsContribution(ctx, f)                    # gravity + joint damping
        vd = np.zeros(plant.num_velocities())
        vd[vh] = a_ref[i]
        tau[i] = plant.CalcInverseDynamics(ctx, vd, f)[vh]
    return tau


def torque_error(plt, R, rows):
    """Applied vs planned joint torque. Planned = torque required to follow the planned
    path (required_torque) + the plan's force feed-forward J^T F (ff variant only)."""
    COL = lab.SERIES
    nf = len(scene.FINGERS)
    out = []
    for (c, v), T in R.items():
        tau_p = T["tau_req"] + (R[("ff_torque", v)]["tau_ff"] if v == "ff" else 0.0)
        e = T["tau"] - tau_p
        rel = lambda m: 100 * np.sqrt(np.mean(e[:, m] ** 2)) / np.sqrt(np.mean(tau_p[:, m] ** 2))
        row = dict(controller=c, variant=v,
                   planned_rms_Nm=float(np.sqrt(np.mean(tau_p ** 2))),
                   applied_rms_Nm=float(np.sqrt(np.mean(T["tau"] ** 2))),
                   error_rms_Nm=float(np.sqrt(np.mean(e ** 2))),
                   error_pct=float(rel(slice(None))),
                   error_pct_end_of_period_sample=float(100 * np.sqrt(np.mean((T["tau_sampled"] - tau_p) ** 2))
                                                        / np.sqrt(np.mean(tau_p ** 2))),
                   error_pct_of_limit=float(100 * np.sqrt(np.mean(e ** 2)) / sim.SIM["effort_limit"]),
                   error_pct_gravity_only=float(100 * np.sqrt(np.mean((T["tau"] - T["tau_g"]
                                                                       - (tau_p - T["tau_req"])) ** 2))
                                                / np.sqrt(np.mean((T["tau_g"] + tau_p - T["tau_req"]) ** 2))))
        for f in range(nf):
            row[f"error_pct_f{f + 1}"] = float(rel(slice(4 * f, 4 * f + 4)))
        out.append(row)
        T["tau_plan"] = tau_p
    lab.save_csv(os.path.join(OUT, f"torque_error_{ct.GAINSET}.csv"), out)
    # bars: % error per controller and variant
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
    w = 0.38
    for iv, v in enumerate(VARIANTS):
        rr = [r for r in out if r["variant"] == v]
        x = np.arange(len(rr)) + (iv - 0.5) * w
        b = ax[0].bar(x, [r["error_pct"] for r in rr], w, color=[ct.CCOL[r["controller"]] for r in rr],
                      alpha=1.0 if v == "motion" else 0.45, edgecolor="k", lw=0.4,
                      label="motion only" if v == "motion" else "with force FF")
        ax[0].bar_label(b, fmt="%.0f%%", fontsize=7)
    ax[0].set_xticks(range(len(ct.CONTROLLERS)))
    ax[0].set_xticklabels(ct.CONTROLLERS, rotation=20, fontsize=8)
    ax[0].set_ylabel("RMS(applied − planned) / RMS(planned) [%]")
    ax[0].set_title("joint-torque error vs the planned torque, all joints", fontsize=9)
    ax[0].legend(fontsize=7)
    rr = [r for r in out if r["variant"] == "motion"]
    for f in range(nf):
        ax[1].bar(np.arange(len(rr)) + (f - 1.5) * 0.2, [r[f"error_pct_f{f + 1}"] for r in rr], 0.2,
                  color=COL[f], label=f"finger {f + 1}")
    ax[1].set_xticks(range(len(rr)))
    ax[1].set_xticklabels([r["controller"] for r in rr], rotation=20, fontsize=8)
    ax[1].set_title("motion only: per finger", fontsize=9)
    ax[1].legend(fontsize=7, ncol=4)
    fig.suptitle("Free motion without the ball: applied joint torque vs the torque the plan requires "
                 "(inverse dynamics along the planned path + planned-force feed-forward when used)", fontsize=9)
    fig.tight_layout()
    lab.finish(fig, os.path.join(OUT, f"torque_error_{ct.GAINSET}.png"), plt)
    return out


def plot_torques(plt, R, ref, j_show):
    """Applied joint torques of every controller without the ball."""
    COL = lab.SERIES
    nf = len(scene.FINGERS)
    tl = next(iter(R.values()))["tl"]
    # ---- all joints: rows = controllers, columns = variants (joints coloured by finger)
    fig, ax = plt.subplots(len(ct.CONTROLLERS), 2, figsize=(14, 2.3 * len(ct.CONTROLLERS)), sharex=True,
                           sharey=True)
    for col, v in enumerate(VARIANTS):
        for r, c in enumerate(ct.CONTROLLERS):
            a = ax[r, col]
            if (c, v) not in R:
                continue
            T = R[(c, v)]
            for j in range(scene.NU):
                a.plot(tl, T["tau"][:, j], color=COL[j // 4], lw=0.7, alpha=0.85)
            a.axhline(0, color="#9aa0a6", lw=0.6)
            a.set_ylabel(f"{c}\nτ [N m]")
            if r == 0:
                a.set_title({"motion": "motion only (no force feed-forward)",
                             "ff": "with the plan's contact-force feed-forward (no ball)"}[v], fontsize=10)
    for f in range(nf):
        ax[0, 0].plot([], [], color=COL[f], label=f"finger {f + 1} joints")
    ax[0, 0].legend(fontsize=7, ncol=4, loc="upper left")
    for a in ax[-1]:
        a.set_xlabel("time [s]")
        a.set_xlim(0, tl[-1])
    lim = sim.SIM["effort_limit"]
    fig.suptitle(f"Applied joint torques tracking the CI-MPC finger motion without the ball — Allegro, "
                 f"{ct.GAINSET} gains (effort limit {lim:.0f} N m, far off-scale)", fontsize=10)
    fig.tight_layout()
    lab.finish(fig, os.path.join(OUT, f"torques_{ct.GAINSET}.png"), plt)

    # ---- one joint, decomposed: applied vs gravity vs force feed-forward, full run and 1 s zoom
    q_ref = next(iter(R.values()))["xi_ref"]
    t0 = tl[np.argmax(np.abs(np.gradient(q_ref[:, j_show])))] - 0.4
    fig, ax = plt.subplots(2, 2, figsize=(14, 7), sharey="row")
    for col, v in enumerate(VARIANTS):
        for row, xlim in enumerate(((0, tl[-1]), (t0, t0 + 1.0))):
            a = ax[row, col]
            T0 = None
            for c in ct.CONTROLLERS:
                if (c, v) not in R:
                    continue
                T0 = R[(c, v)]
                a.plot(tl, T0["tau"][:, j_show], color=ct.CCOL[c], lw=1.1, label=ct.NAME[c] + " (10 ms avg)")
            a.plot(tl, T0["tau_g"][:, j_show], color="#9aa0a6", lw=1.0, ls="--", label="gravity torque")
            a.plot(tl, T0["tau_plan"][:, j_show], color="k", lw=1.6, ls="-",
                   label="planned (required + feed-forward)")
            if v == "ff":
                a.plot(tl, R[("contact", v)]["tau_ff"][:, j_show], color="k", lw=1.0, ls=":",
                       label="planned-force feed-forward $J^T F$")
            a.axhline(0, color="#9aa0a6", lw=0.6)
            a.set_xlim(*xlim)
            if col == 0:
                a.set_ylabel(f"{scene.HAND_JOINTS[j_show]} torque [N m]")
            if row == 0:
                a.set_title(f"{v}: {scene.HAND_JOINTS[j_show]} (finger {j_show // 4 + 1}), full run", fontsize=9)
            else:
                a.set_title(f"{v}: 1 s around its fastest move", fontsize=9)
                a.set_xlabel("time [s]")
    ax[0, 1].legend(fontsize=7, ncol=2, loc="upper left")
    fig.tight_layout()
    lab.finish(fig, os.path.join(OUT, f"torque_joint_{ct.GAINSET}.png"), plt)

    # ---- per-finger RMS torque bars, and the part beyond gravity
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
    w = 0.16
    for col, v in enumerate(VARIANTS):
        a = ax[col]
        for ic, c in enumerate(ct.CONTROLLERS):
            if (c, v) not in R:
                continue
            T = R[(c, v)]
            rms = np.sqrt(np.mean(T["tau"] ** 2, axis=0)).reshape(nf, 4).mean(1)
            rms_g = np.sqrt(np.mean((T["tau"] - T["tau_g"]) ** 2, axis=0)).reshape(nf, 4).mean(1)
            x = np.arange(nf) + (ic - 2) * w
            a.bar(x, rms, w, color=ct.CCOL[c], label=ct.NAME[c])
            a.bar(x, rms_g, w * 0.45, color="white", edgecolor="k", lw=0.4,
                  label="beyond gravity (τ − g)" if ic == 0 else None)
        a.set_xticks(range(nf))
        a.set_xticklabels([f"finger {f + 1}" for f in range(nf)])
        a.set_title(f"{v}: RMS joint torque per finger (mean over its 4 joints)", fontsize=9)
    ax[0].set_ylabel("RMS torque [N m]")
    ax[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    lab.finish(fig, os.path.join(OUT, f"torque_summary_{ct.GAINSET}.png"), plt)


if __name__ == "__main__":
    {"run": run, "plot": plot}[sys.argv[1]]()
