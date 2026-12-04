"""Plan vs execution at the moment the free sphere slips (Allegro, contact controller).

Re-runs the `free_physics_contact` case (free 6-DOF sphere, second-order Drake plant,
paper's compliance-based contact controller) with the Allegro hand, then compares,
per finger, around the slip:
  1. fingertip gap: planned (CQDC plan made at the previous MPC step) vs actual (Drake)
  2. contact force, normal and tangential: planned (CQDC, planned input) vs measured (Drake)
  3. CQDC vs Drake force difference. Two CQDC references, both started from the
     measured Drake state x_k:
       CQDC (plan)    : the planner's input u_0 -> what the planner expected
       CQDC (replay)  : the command Drake actually received over [t_k, t_k + h)
                        (joint target + feed-forward, as an equivalent CQDC
                        position command) -> model difference only

  .venv/bin/python experiments/05_planning_execution_gap/slip_analysis.py run [--tuned]
  .venv/bin/python experiments/05_planning_execution_gap/slip_analysis.py plot [--tuned]
  .venv/bin/python experiments/05_planning_execution_gap/slip_analysis.py contact_loss [--tuned] [--finger F --t T]
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "core"))
import numpy as np

import ccp
import lab
import scene
import sim

HAND, STEPS = "allegro", 80
RES = lab.results_dir(__file__)
TUNED = "--tuned" in sys.argv
TAG = f"{HAND}_free_contact_{'tuned' if TUNED else 'default'}"
NPZ = os.path.join(RES, f"slip_{TAG}.npz")


def problem():
    cfg = lab.make_cfg("free", HAND)
    return lab.setup(cfg)


def gains():
    if not TUNED:
        return {}
    return json.load(open(os.path.join(RES, "..", "..", "06_low_level_controller", "results",
                                       "tuned_gains.json")))[HAND]["contact"]


def run():
    P = problem()
    out = sim.run(P, "contact", STEPS, true=gains())
    np.savez(NPZ, **out)
    print("saved", NPZ, sim.metrics(P.cfg, out))


def normals(P, X):
    """Unit normal object centre -> fingertip-sphere centre, per state and finger."""
    n = np.zeros((len(X), len(scene.FINGERS), 3))
    for i, x in enumerate(X):
        scene.set_x(P.s, x)
        c = scene.object_center(P.cfg, x)
        for f in scene.FINGERS:
            d = scene.tip_sphere_center(P.s, f, P.cfg) - c
            n[i, f] = d / np.linalg.norm(d)
    return n


def split(F, n):
    """Force on the object -> (normal push >= 0 when the finger presses, |tangential|)."""
    fn = -np.einsum("...k,...k->...", F, n)
    ft = np.linalg.norm(F + fn[..., None] * n, axis=-1)
    return fn, ft


def analyse(P, o):
    cfg, nu, nf = P.cfg, scene.NU, len(scene.FINGERS)
    h, K = cfg["h"], len(o["F_plan"])
    sub = len(o["ll_t"]) // K
    tr = dict(sim.SIM, **gains())
    kp_d = cfg["Kp"] * tr.get("kp_scale", 1.0)
    A = dict(t=o["t"], tl=o["ll_t"])
    # 1. gaps: actual at 100 Hz; planned = step 1 of the plan made at t_{k-1} (for t_k),
    #    and the whole plan made at each step (fans)
    A["phi_act"] = 1e3 * o["ll_phi"]
    A["phi_act_k"] = 1e3 * lab.tip_phi(P, o["x"])
    A["phi_plan_all"] = 1e3 * np.array([lab.tip_phi(P, X) for X in o["X_pred"]])  # (K, N+1, nf)
    A["phi_plan_next"] = np.vstack([np.full((1, nf), np.nan), A["phi_plan_all"][:, 1]])  # at t_k
    # 2. forces, decomposed with the measured geometry
    A["n_ll"] = normals(P, o["ll_x"])
    A["n_k"] = normals(P, o["x"][:K])
    A["fn_meas"], A["ft_meas"] = split(o["ll_F"], A["n_ll"])
    A["fn_plan"], A["ft_plan"] = split(o["F_plan"], A["n_k"])
    # step-averaged measured force over [t_k, t_k + h) (same support as the CQDC step)
    Fm_k = o["ll_F"].reshape(K, sub, nf, 3).mean(1)
    A["fn_meas_k"], A["ft_meas_k"] = split(Fm_k, A["n_k"])
    # 3. CQDC replay of the executed command from x_k: Drake's joint torque at the end of
    #    the step, kp_d (xd - q) + tau_ff, written as a CQDC spring Kp (q_cmd - q)
    F_rep, F_rep_exact = np.full((K, nf, 3), np.nan), np.full((K, nf, 3), np.nan)
    for k in range(K):
        j = (k + 1) * sub - 1
        q_end = o["ll_x"][j, :nu]
        q_cmd = q_end + (kp_d * (o["ll_xi_d"][j] - q_end) + o["ll_tau_ff"][j]) / cfg["Kp"]
        u = q_cmd - o["x"][k, :nu]
        for exact, dest in ((False, F_rep), (True, F_rep_exact)):
            try:
                _, cl = ccp.step(P.m, o["x"][k], u, contacts=True, exact=exact)
                dest[k] = lab.finger_contacts(cfg, o["x"][k], cl)[1]
            except RuntimeError:
                pass  # CQDC infeasible from a penetrating state
    A["fn_rep"], A["ft_rep"] = split(F_rep, A["n_k"])
    # net force on the ball: sum of the finger contact forces (world frame) and, with
    # gravity, the resultant; Drake's resultant is checked against m a of the object centre
    A["Fsum_meas"] = o["ll_F"].sum(1)
    A["Fsum_meas_k"] = Fm_k.sum(1)
    A["Fsum_plan"] = o["F_plan"].sum(1)
    A["Fsum_rep"] = F_rep.sum(1)
    A["fn_rep_exact"], A["ft_rep_exact"] = split(F_rep_exact, A["n_k"])
    # slip indicators: object centre speed, friction-cone use |f_t| / (mu f_n)
    c = np.array([scene.object_center(cfg, x) for x in o["ll_x"]])
    A["drift"] = 1e3 * np.linalg.norm(c - scene.object_center(cfg, P.x0), axis=1)
    A["z"] = 1e3 * (c[:, 2] - scene.object_center(cfg, P.x0)[2])
    m_obj = cfg["obj_mass"] * gains().get("obj_mass_scale", 1.0)
    W = np.array([0.0, 0.0, -9.81 * m_obj])
    A["weight"] = 9.81 * m_obj
    tc = np.r_[0.0, o["ll_t"]]
    cc = np.vstack([scene.object_center(cfg, P.x0), c])
    vel = np.diff(cc, axis=0) / np.diff(tc)[:, None]                       # at ll_t - dt/2
    acc = np.diff(vel, axis=0) / np.diff(tc[1:])[:, None]                  # at ll_t[:-1]
    A["ma"] = np.vstack([np.full((1, 3), np.nan), m_obj * acc])            # aligned with ll_t
    A["Fnet_meas"] = A["Fsum_meas"] + W
    A["Fnet_plan"] = A["Fsum_plan"] + W
    A["Fnet_rep"] = A["Fsum_rep"] + W
    A["v_obj"] = 1e3 * np.r_[0, np.linalg.norm(np.diff(c, axis=0), axis=1) / np.diff(o["ll_t"])]
    with np.errstate(invalid="ignore", divide="ignore"):
        A["cone"] = np.where(A["fn_meas"] > 0.05, A["ft_meas"] / (cfg["mu"] * A["fn_meas"]), np.nan)
    A["slip"] = 1e3 * o["ll_slip"]
    return A


SPAN, LEAD, Y_AFTER = 1.5, 1.0, 0.3  # [s] plot span, time shown before the event, y-scaling past slip


def window(t_event, t_end):
    """x-range: SPAN seconds starting LEAD before t_event (not before 0)."""
    w0 = max(0.0, t_event - LEAD)
    return w0, min(t_end, w0 + SPAN)


def slip_time(A, v_thr=100.0, hold=0.05):
    """First time the object centre moves faster than v_thr mm/s for at least `hold` s."""
    fast = A["v_obj"] > v_thr
    n = int(round(hold / np.diff(A["tl"]).mean()))
    for i in range(10, len(fast) - n):  # skip the first 0.1 s (settling into the grasp)
        if fast[i:i + n].all():
            return float(A["tl"][i])
    return float("nan")


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    P = problem()
    o = dict(np.load(NPZ))
    A = analyse(P, o)
    np.savez(NPZ.replace(".npz", "_analysis.npz"), **A)
    ts = slip_time(A)
    nf = len(scene.FINGERS)
    win = window(ts, A["tl"][-1]) if np.isfinite(ts) else (0, A["tl"][-1])
    y_end = min(win[1], ts + Y_AFTER) if np.isfinite(ts) else win[1]  # y-scaling stops after the fall
    t, tl, h = A["t"], A["tl"], P.cfg["h"]
    tk = t[:-1]
    COL = lab.SERIES
    print(f"{TAG}: slip onset t = {ts:.2f} s")
    in_w = (tl >= win[0]) & (tl <= y_end)
    ks = int(np.floor(ts / h + 1e-9))  # MPC step containing the slip onset
    for kk in (ks - 1, ks):
        print(f"  step [{tk[kk]:.1f}, {tk[kk] + h:.1f}) s  (Fn / Ft [N], gap [mm]; Drake = step mean)")
        for f in range(nf):
            print(f"    finger {f + 1}: Drake {A['fn_meas_k'][kk, f]:6.1f} / {A['ft_meas_k'][kk, f]:5.1f}"
                  f" | CQDC plan {A['fn_plan'][kk, f]:6.1f} / {A['ft_plan'][kk, f]:5.1f}"
                  f" | CQDC replay {A['fn_rep'][kk, f]:6.1f} / {A['ft_rep'][kk, f]:5.1f}"
                  f" | exact replay {A['fn_rep_exact'][kk, f]:6.1f}"
                  f" | gap at t_k+1 planned {A['phi_plan_all'][kk, 1, f]:5.1f} actual {A['phi_act_k'][kk + 1, f]:5.1f}")

    def fit_y(a, series_tl=(), series_tk=()):
        """y-limits from the values inside the time window only."""
        kw = (tk >= win[0] - h) & (tk <= y_end)
        v = np.concatenate([np.ravel(y[in_w]) for y in series_tl] + [np.ravel(y[kw]) for y in series_tk])
        v = v[np.isfinite(v)]
        lo, hi = min(0.0, v.min()), max(1.0, v.max())
        a.set_ylim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))

    def mark(ax):
        if np.isfinite(ts):
            ax.axvline(ts, color="#c0392b", lw=1, ls=":")
        ax.set_xlim(*win)

    # ---- figure 1: gaps (planned vs actual), one row per finger
    fig, ax = plt.subplots(nf + 1, 1, figsize=(9, 2.0 * (nf + 1)), sharex=True)
    for f in range(nf):
        a = ax[f]
        for k in range(len(tk)):  # faint fans: every plan's predicted gap
            if win[0] - h * P.cfg["N"] <= tk[k] <= win[1]:
                a.plot(tk[k] + h * np.arange(A["phi_plan_all"].shape[1]), A["phi_plan_all"][k, :, f],
                       color=COL[f], alpha=0.15, lw=0.8)
        a.plot(tl, A["phi_act"][:, f], color="k", lw=1.3, label="actual (Drake, 100 Hz)")
        a.plot(t, A["phi_plan_next"][:, f], "o--", color=COL[f], ms=3, lw=1,
               label="planned for $t_k$ (plan made at $t_{k-1}$)")
        a.axhline(1e3 * P.cfg["contact_phi"], color="#9aa0a6", lw=0.8, ls="--")
        a.set_ylabel(f"finger {f + 1}\ngap [mm]")
        a.set_ylim(-3, 30)
        mark(a)
    ax[0].legend(fontsize=7, loc="upper left", ncol=2)
    ax[0].set_title(f"Allegro, free sphere, contact controller ({'tuned' if TUNED else 'default'} gains): "
                    f"fingertip gap, planned vs actual (faint: full plans; dotted red: slip onset)", fontsize=9)
    a = ax[-1]
    a.plot(tl, A["drift"], color="k", lw=1.2, label="object drift [mm]")
    a.plot(tl, A["z"], color="#c0392b", lw=1, label="object height change [mm]")
    a.set_ylabel("object [mm]")
    a.set_ylim(-60, 60)
    a.legend(fontsize=7, loc="upper left")
    a.set_xlabel("time [s]")
    mark(a)
    fig.tight_layout()
    lab.finish(fig, os.path.join(RES, f"slip_{TAG}_gap.png"), plt)

    # ---- figure 2: forces, normal and tangential, planned vs measured (+ CQDC replay)
    fig, ax = plt.subplots(nf, 2, figsize=(12, 2.1 * nf), sharex=True)
    for f in range(nf):
        for c, (key, name) in enumerate((("fn", "normal"), ("ft", "tangential"))):
            a = ax[f, c]
            a.plot(tl, A[f"{key}_meas"][:, f], color="k", lw=1, label="measured (Drake, 100 Hz)")
            a.step(tk, A[f"{key}_plan"][:, f], where="post", color=COL[f], lw=1.6,
                   label="planned (CQDC, planned $u_0$)")
            a.step(tk, A[f"{key}_rep"][:, f], where="post", color=COL[f], lw=1, ls="--",
                   label="CQDC replay of executed command")
            if key == "ft":
                a.plot(tl, P.cfg["mu"] * np.clip(A["fn_meas"][:, f], 0, None), color="#9aa0a6", lw=0.8,
                       ls=":", label=r"friction limit $\mu f_n$ (measured)")
            a.set_ylabel(f"finger {f + 1}\n{name} [N]")
            fit_y(a, [A[f"{key}_meas"][:, f]], [A[f"{key}_plan"][:, f], A[f"{key}_rep"][:, f]])
            mark(a)
    ax[0, 0].legend(fontsize=7, loc="upper left")
    ax[0, 1].legend(fontsize=7, loc="upper left")
    ax[0, 0].set_title("normal force (finger pushing on the object)", fontsize=9)
    ax[0, 1].set_title("tangential force (friction)", fontsize=9)
    for a in ax[-1]:
        a.set_xlabel("time [s]")
    fig.suptitle(f"Allegro, free sphere, contact controller ({'tuned' if TUNED else 'default'} gains): "
                 "contact forces, planned vs measured", fontsize=10)
    fig.tight_layout()
    lab.finish(fig, os.path.join(RES, f"slip_{TAG}_forces.png"), plt)

    # ---- figure 3: Drake - CQDC per finger (step averages), and friction-cone use
    fig, ax = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True)
    for f in range(nf):
        ax[0].step(tk, A["fn_meas_k"][:, f] - A["fn_plan"][:, f], where="post", color=COL[f], lw=1.4,
                   label=f"finger {f + 1}")
        ax[0].step(tk, A["fn_meas_k"][:, f] - A["fn_rep"][:, f], where="post", color=COL[f], lw=1,
                   ls="--")
        ax[1].step(tk, A["ft_meas_k"][:, f] - A["ft_plan"][:, f], where="post", color=COL[f], lw=1.4)
        ax[1].step(tk, A["ft_meas_k"][:, f] - A["ft_rep"][:, f], where="post", color=COL[f], lw=1,
                   ls="--")
        ax[2].plot(tl, A["cone"][:, f], color=COL[f], lw=1)
    ax[0].plot([], [], "k-", label="Drake − CQDC (plan)")
    ax[0].plot([], [], "k--", label="Drake − CQDC (replay)")
    ax[0].legend(fontsize=7, ncol=3, loc="upper left")
    ax[0].set_ylabel("Δ normal [N]")
    ax[1].set_ylabel("Δ tangential [N]")
    for a, key in zip(ax[:2], ("fn", "ft")):
        a.axhline(0, color="#9aa0a6", lw=0.8)
        fit_y(a, (), [A[f"{key}_meas_k"] - A[f"{key}_plan"], A[f"{key}_meas_k"] - A[f"{key}_rep"]])
    ax[2].axhline(1, color="#c0392b", lw=0.8, ls="--")
    ax[2].set_ylabel(r"$|f_t| / (\mu f_n)$" + "\n(Drake)")
    ax[2].set_ylim(0, 1.5)
    ax[2].set_xlabel("time [s]")
    for a in ax:
        mark(a)
    ax[0].set_title("Force difference Drake − CQDC (0.1 s step averages; both CQDC solves start at the "
                    "measured Drake state)", fontsize=9)
    fig.tight_layout()
    lab.finish(fig, os.path.join(RES, f"slip_{TAG}_force_diff.png"), plt)

    # ---- figure 4: net force on the ball, planned vs actual
    fig, ax = plt.subplots(4, 1, figsize=(9, 9), sharex=True)
    for i, comp in enumerate("xyz"):
        a = ax[i]
        a.plot(tl, A["Fsum_meas"][:, i], color="k", lw=1, label="Drake (measured, 100 Hz)")
        a.step(tk, A["Fsum_meas_k"][:, i], where="post", color="k", lw=1, ls=":", alpha=0.7,
               label="Drake, 0.1 s step mean")
        a.step(tk, A["Fsum_plan"][:, i], where="post", color=COL[0], lw=1.6, label="planned (CQDC, planned $u_0$)")
        a.step(tk, A["Fsum_rep"][:, i], where="post", color=COL[1], lw=1.2, ls="--",
               label="CQDC replay of executed command")
        if comp == "z":
            a.axhline(A["weight"], color="#c0392b", lw=0.8, ls="--", label="weight $mg$ (needed to hold)")
        else:
            a.axhline(0, color="#9aa0a6", lw=0.8)
        a.set_ylabel(f"$\\Sigma F_{comp}$ fingers [N]")
        fit_y(a, [A["Fsum_meas"][:, i]], [A["Fsum_plan"][:, i], A["Fsum_rep"][:, i]]
              + ([np.full(len(tk), A["weight"])] if comp == "z" else []))
        mark(a)
    ax[0].legend(fontsize=7, ncol=2, loc="upper left")
    ax[2].legend(fontsize=7, loc="upper left")
    a = ax[3]
    nrm = lambda F: np.linalg.norm(F, axis=-1)
    a.plot(tl, nrm(A["Fnet_meas"]), color="k", lw=1, label="Drake: $|\\Sigma F + mg|$")
    a.plot(tl, nrm(A["ma"]), color="#9aa0a6", lw=0.8, ls=":", label="Drake: $m|a|$ (object motion, check)")
    a.step(tk, nrm(A["Fnet_plan"]), where="post", color=COL[0], lw=1.6, label="planned (CQDC)")
    a.step(tk, nrm(A["Fnet_rep"]), where="post", color=COL[1], lw=1.2, ls="--", label="CQDC replay")
    a.set_ylabel("|net force incl.\ngravity| [N]")
    fit_y(a, [nrm(A["Fnet_meas"])], [nrm(A["Fnet_plan"]), nrm(A["Fnet_rep"])])
    a.legend(fontsize=7, ncol=2, loc="upper left")
    a.set_xlabel("time [s]")
    mark(a)
    ax[0].set_title(f"Allegro, free sphere, contact controller ({'tuned' if TUNED else 'default'} gains): "
                    f"net force on the ball (sum over fingers, world frame; m = {A['weight'] / 9.81:.2f} kg)",
                    fontsize=9)
    fig.tight_layout()
    lab.finish(fig, os.path.join(RES, f"slip_{TAG}_net_force.png"), plt)
    for kk in (ks - 1, ks):
        print(f"  net, step [{tk[kk]:.1f}, {tk[kk] + h:.1f}) s: sum F Drake {np.round(A['Fsum_meas_k'][kk], 1)}"
              f" plan {np.round(A['Fsum_plan'][kk], 1)} replay {np.round(A['Fsum_rep'][kk], 1)} (mg = {A['weight']:.1f} N)")


def contact_loss():
    """Zoom on one contact loss: finger F loses contact at t (default: the first loss
    from 0.1 s before slip onset). Why does the gap open: the plan (planned gap),
    the low-level controller (gap at its joint target) or the object (normal velocities)?"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    P = problem()
    cfg, nu, nf, h = P.cfg, scene.NU, len(scene.FINGERS), P.cfg["h"]
    o = dict(np.load(NPZ))
    A = dict(np.load(NPZ.replace(".npz", "_analysis.npz")))
    tl, tk, fn = A["tl"], A["t"][:-1], A["fn_meas"]
    ts = slip_time(A)
    losses = [(tl[i], f) for f in range(nf) for i in range(1, len(tl) - 3)
              if fn[i - 1, f] > 1 and (fn[i:i + 3, f] < 0.05).all()]
    if "--finger" in sys.argv:
        f0 = int(sys.argv[sys.argv.index("--finger") + 1]) - 1
        t0 = float(sys.argv[sys.argv.index("--t") + 1])
        t_loss, f0 = min(((t, f) for t, f in losses if f == f0), key=lambda e: abs(e[0] - t0))
    else:
        t_loss, f0 = min((e for e in losses if e[0] >= ts - 0.1), key=lambda e: e[0])
    i0 = int(np.argmin(np.abs(tl - t_loss)))
    k0 = int(np.floor((t_loss - 1e-9) / h))
    planned = A["phi_plan_all"][k0, 1, f0] < 1e3 * cfg["contact_phi"] and A["fn_plan"][k0, f0] > 1.0
    win = window(t_loss, tl[-1])
    y_end = min(win[1], max(ts if np.isfinite(ts) else t_loss, t_loss) + Y_AFTER)
    sel = (tl >= win[0] - 0.02) & (tl <= win[1] + 0.02)
    ysel = sel & (tl <= y_end)  # y-scaling only up to shortly after the slip
    idx = np.where(sel)[0]
    # geometry at 100 Hz: tip-sphere centre, object centre, gap at the controller's joint target
    r, r_tip = cfg["obj_radius"], cfg["hand_spheres"]["tip"][0][-1]
    tip, cen, gap_cmd = np.zeros((len(idx), 3)), np.zeros((len(idx), 3)), np.zeros(len(idx))
    for j, i in enumerate(idx):
        x = o["ll_x"][i]
        scene.set_x(P.s, x)
        tip[j], cen[j] = scene.tip_sphere_center(P.s, f0, cfg), scene.object_center(cfg, x)
        xc = x.copy()
        xc[:nu] = o["ll_xi_d"][i]
        scene.set_x(P.s, xc)
        gap_cmd[j] = 1e3 * (np.linalg.norm(scene.tip_sphere_center(P.s, f0, cfg) - cen[j]) - r - r_tip)
    n = A["n_ll"][idx, f0]
    tt = tl[idx]
    v_tip = np.gradient(tip, tt, axis=0)
    v_obj = np.gradient(cen, tt, axis=0)
    vn_tip = 1e3 * np.einsum("ij,ij->i", v_tip, n)   # + : tip moves away from the object centre
    vn_obj = 1e3 * np.einsum("ij,ij->i", v_obj, n)   # + : object moves toward the tip
    COL = lab.SERIES
    c = COL[f0]
    fig, ax = plt.subplots(5, 1, figsize=(9, 12), sharex=True)
    # (a) gap
    a = ax[0]
    a.plot(tl[sel], A["phi_act"][sel, f0], color="k", lw=1.5, label="actual (Drake)")
    a.plot(tt, gap_cmd, color=c, lw=1, ls="-.", label="at the low-level controller's joint target")
    for k in range(max(0, k0 - 2), min(len(tk), k0 + 2)):
        ttk = tk[k] + h * np.arange(A["phi_plan_all"].shape[1])
        a.plot(ttk, A["phi_plan_all"][k, :, f0], "o--", color=c, ms=3, lw=1,
               alpha=0.35 + 0.65 * (k == k0), label=f"plan made at {tk[k]:.1f} s" if k in (k0 - 1, k0) else None)
    a.axhline(1e3 * cfg["contact_phi"], color="#9aa0a6", lw=0.8, ls="--")
    a.axhline(0, color="#9aa0a6", lw=0.8)
    a.set_ylabel("gap [mm]")
    yj = tl[idx] <= y_end
    lo = min(-3, np.nanmin(A["phi_act"][ysel, f0]) - 1, gap_cmd[yj].min() - 1)
    a.set_ylim(lo, max(8, min(30, np.nanmax(A["phi_act"][ysel, f0]) + 2)))
    a.legend(fontsize=7, ncol=2, loc="upper left")
    # (b) what opens the gap: d gap / dt = v_tip.n - v_obj.n
    a = ax[1]
    a.plot(tt, vn_tip, color=c, lw=1.3, label="fingertip moving away from the ball centre")
    a.plot(tt, vn_obj, color="k", lw=1.0, label="ball centre moving toward the fingertip")
    a.plot(tt, vn_tip - vn_obj, color="#c0392b", lw=1, ls="--", label="gap opening rate (difference)")
    a.axhline(0, color="#9aa0a6", lw=0.8)
    a.set_ylabel("speed along\ncontact normal [mm/s]")
    a.legend(fontsize=7, loc="upper left")
    # (c) normal / tangential force of this finger, friction limit
    a = ax[2]
    a.plot(tl[sel], fn[sel, f0], color="k", lw=1.4, label="normal, Drake")
    a.plot(tl[sel], A["ft_meas"][sel, f0], color="#7f8c8d", lw=1.2, label="tangential, Drake")
    a.plot(tl[sel], cfg["mu"] * np.clip(fn[sel, f0], 0, None), color="#9aa0a6", lw=0.8, ls=":",
           label=r"friction limit $\mu f_n$")
    a.step(tk, A["fn_plan"][:, f0], where="post", color=c, lw=1.6, label="normal, planned (CQDC)")
    a.step(tk, A["ft_plan"][:, f0], where="post", color=c, lw=1.0, ls="--", label="tangential, planned")
    a.set_ylabel(f"finger {f0 + 1}\nforce [N]")
    a.legend(fontsize=7, ncol=3, loc="upper left")
    # (d) friction-cone use of every finger
    a = ax[3]
    for f in range(nf):
        a.plot(tl[sel], A["cone"][sel, f], color=COL[f], lw=2.0 if f == f0 else 0.9, label=f"finger {f + 1}")
    a.axhline(1, color="#c0392b", lw=0.8, ls="--")
    a.set_ylim(0, 1.5)
    a.set_ylabel(r"$|f_t|/(\mu f_n)$" + "\n(Drake)")
    a.legend(fontsize=7, ncol=4, loc="lower left")
    # (e) other fingers: measured vs planned normal force, upward force vs weight
    a = ax[4]
    for f in range(nf):
        a.plot(tl[sel], fn[sel, f], color=COL[f], lw=2.0 if f == f0 else 0.9, label=f"finger {f + 1}")
        a.step(tk, A["fn_plan"][:, f], where="post", color=COL[f], lw=0.9, ls="--")
    a.plot(tl[sel], A["Fsum_meas"][sel, 2], color="k", lw=1.2, label=r"$\Sigma F_z$ (Drake)")
    a.axhline(A["weight"], color="#c0392b", lw=0.8, ls=":", label="weight")
    a.plot([], [], "k--", lw=0.9, label="planned (dashed)")
    a.set_ylabel("normal force [N]")
    a.legend(fontsize=7, ncol=4, loc="upper left")
    a.set_xlabel("time [s]")
    for a in ax:
        a.axvline(t_loss, color=c, lw=1, ls=":")
        if np.isfinite(ts):
            a.axvline(ts, color="#c0392b", lw=1, ls=":")
        for kk in tk[(tk >= win[0]) & (tk <= win[1])]:
            a.axvline(kk, color="#dfe3e6", lw=0.6, zorder=0)  # MPC replanning instants
        a.set_xlim(*win)
    ky = (tk >= win[0] - h) & (tk <= y_end)
    for a, ys in ((ax[1], [vn_tip[yj], vn_obj[yj], (vn_tip - vn_obj)[yj]]),
                  (ax[2], [fn[ysel, f0], A["ft_meas"][ysel, f0], A["fn_plan"][ky, f0], A["ft_plan"][ky, f0]]),
                  (ax[4], [fn[ysel], A["Fsum_meas"][ysel, 2], A["fn_plan"][ky]])):
        v = np.concatenate([np.ravel(y) for y in ys])
        v = v[np.isfinite(v)]
        pad = 0.1 * (v.max() - v.min() + 1)
        a.set_ylim(min(0, v.min()) - pad, v.max() + 3 * pad)
    ax[0].set_title(f"Allegro, free sphere, contact controller ({'tuned' if TUNED else 'default'} gains): "
                    f"finger {f0 + 1} loses contact at t = {t_loss:.2f} s\n"
                    f"({'the plan expected contact' if planned else 'planned release'}); "
                    f"red dotted: slip onset {ts:.2f} s; grey lines: MPC replans", fontsize=9)
    fig.tight_layout()
    path = os.path.join(RES, f"slip_{TAG}_contact_loss_f{f0 + 1}_{t_loss:.2f}s.png")
    lab.finish(fig, path, plt)
    # numbers around the loss
    print(f"{TAG}: finger {f0 + 1} loses contact at {t_loss:.2f} s; planned: {not planned and 'release' or 'contact'}")
    print(f"  plan made at {tk[k0]:.1f} s: gap at {tk[k0] + h:.1f} = {A['phi_plan_all'][k0, 1, f0]:.1f} mm, "
          f"Fn {A['fn_plan'][k0, f0]:.1f} N / Ft {A['ft_plan'][k0, f0]:.1f} N this step, "
          f"Fn {A['fn_plan'][min(k0 + 1, len(tk) - 1), f0]:.1f} N next step")
    for dt in (-0.05, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.05):
        i = i0 + int(round(dt / 0.01))
        j = int(np.where(idx == i)[0][0])
        print(f"  t={tl[i]:.2f}: gap act {A['phi_act'][i, f0]:5.2f} cmd {gap_cmd[j]:6.2f} mm | Fn {fn[i, f0]:5.1f} "
              f"Ft {A['ft_meas'][i, f0]:5.1f} N | v_tip.n {vn_tip[j]:7.1f} v_obj.n {vn_obj[j]:7.1f} mm/s | "
              f"cone " + " ".join(f"{v:4.2f}" for v in A["cone"][i]) + f" | sumFz {A['Fsum_meas'][i, 2]:5.1f}")


if __name__ == "__main__":
    {"run": run, "plot": plot, "contact_loss": contact_loss}[sys.argv[1]]()
