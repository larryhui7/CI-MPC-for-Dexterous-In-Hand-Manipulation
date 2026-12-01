"""03 Prediction horizon.

Question  How does the horizon (duration T = N h and number of steps N) affect
          the emergence of finger gaiting and contact discovery, and at what
          computational cost?
Math      DDP's value function propagates the object error back through the
          linearized dynamics only N steps: a release (which costs C_o now and
          pays back C_r later) is chosen only if its payback falls inside the
          horizon or is captured by the terminal cost l_f = C_o + C_r. Per DDP
          iteration the cost is O(N) model evaluations + O(N n_x^3) algebra.
Hypothesis H1: there is a minimum N for gaiting; below it fingers stall or
          push without releasing. H2: short horizons cut the return stroke short
          (premature re-contact). H3: longer horizons anticipate transitions
          further ahead but do not extend the contact-discovery radius (the
          gradient at a distance is set by kappa and the detection tolerance).
          H4: the relevant quantity is the duration T, not N (at fixed T).
Independent N (h = 0.1 s); (T, h) grid with u_max scaled by h/0.1 (same joint
          speed bound); initial gap for discovery runs.
Dependent  rotation ratio, gaiting, re-contacts, return-stroke completion,
          anticipation lead, solve time (mean / median / p95), DDP iterations.
Controlled RotZ sphere, DG-3F-M, kappa 100, omega_ref 0.79, 8 s, planner = plant.

  .venv/bin/python experiments/03_prediction_horizon/run.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "core"))
import numpy as np

import lab
import scene

# ============================ PARAMETERS =====================================
T_SIM = 8.0                                     # [s] closed loop
HORIZONS = [1, 2, 3, 4, 6, 8, 10, 15, 20, 30]   # N at h = 0.1 s
DURATIONS = [0.5, 1.0, 2.0]                     # T = N h [s]
STEP_SIZES = [0.05, 0.1, 0.2]                   # h [s]
DISCOVERY_GAPS_MM = [10, 20]
DISCOVERY_N = [2, 5, 10, 20, 30]
FAN_N = [4, 10, 30]                             # prediction fans to plot
# =============================================================================
OUT = lab.results_dir(__file__)


def return_completion(log, thr):
    """Per release: fraction of the tangential return stroke (joint 2 back to
    its nominal value) completed before the next re-contact."""
    c = log["phi_tip"] < thr
    out = []
    for j in scene.FINGERS:
        q2, q2_nom = log["x"][:-1, scene.joint_index(j, 1)], log["x"][0, scene.joint_index(j, 1)]
        k = 1
        while k < len(c):
            if c[k - 1, j] and not c[k, j]:            # release at k
                k2 = k + np.argmax(c[k:, j]) if c[k:, j].any() else None
                if k2 is None:
                    break
                stroke = q2_nom - q2[k]
                if abs(stroke) > 1e-3:
                    out.append(float((q2[k2] - q2[k]) / stroke))
                k = k2
            k += 1
    return out


def job(spec):
    spec = dict(spec)
    log_pred = spec.pop("log_pred", True)
    gap = spec.pop("gap_mm", None)
    h = spec.get("h", 0.1)
    over = dict(spec, u_max=0.05 * h / 0.1)
    if gap is not None:
        over["grasp_gap"] = 1e-3 * gap
    cfg = lab.make_cfg("rotz", **over)
    P = lab.setup(cfg)
    log = lab.closed_loop(P, int(round(T_SIM / h)), log_pred=log_pred)
    s = lab.summary(cfg, log, 0.5 if gap else 0.8)
    s.update(spec, gap_mm=gap, T=cfg["N"] * h, solve_ms_median=1e3 * np.median(log["time"][1:]),
             solve_ms_p95=1e3 * np.percentile(log["time"][1:], 95), solve_ms_max=1e3 * log["time"].max())
    rc = return_completion(log, cfg["contact_phi"])
    s["return_completion_median"] = float(np.median(rc)) if rc else np.nan
    trace = dict(phi_tip=log["phi_tip"], yaw=log["yaw"], t=log["t"], rc=rc)
    if log_pred:
        ant = lab.anticipation(log, cfg["contact_phi"])
        for kind in ("break", "make"):
            L = np.array([e["lead"] for e in ant if e["kind"] == kind])
            s[f"{kind}_events"] = len(L)
            s[f"{kind}_unpredicted"] = int((L < 0).sum()) if len(L) else 0
            s[f"{kind}_lead_median"] = float(np.median(L[L >= 0])) if (L >= 0).any() else np.nan
        trace.update(ant=ant)
        if cfg["N"] in FAN_N and h == 0.1 and gap is None:
            trace.update(phi_pred=log["phi_pred"], X_pred=log["X_pred"], x=log["x"])
    return s, trace


def main():
    thr = lab.make_cfg("rotz")["contact_phi"]
    jobs = ([dict(N=n) for n in HORIZONS]
            + [dict(N=int(round(T / h)), h=h) for T in DURATIONS for h in STEP_SIZES
               if not (h == 0.1 and int(round(T / h)) in HORIZONS)]
            + [dict(N=n, gap_mm=g, log_pred=False) for g in DISCOVERY_GAPS_MM for n in DISCOVERY_N])
    res = lab.pmap(job, jobs)
    rows = [r for r, _ in res]
    lab.save_csv(os.path.join(OUT, "metrics.csv"), rows)
    hz = [(r, tr) for r, tr in res if r.get("h", 0.1) == 0.1 and r["gap_mm"] is None]
    hz.sort(key=lambda p: p[0]["N"])

    # --- horizon sweep ------------------------------------------------------------
    plt, fig, ax = lab._fig(2, 3, w=16, h=8)
    Ns = [r["N"] for r, _ in hz]
    ax[0].plot(Ns, [r["ratio"] for r, _ in hz], "o-", color=lab.SERIES[0], label="rotation / commanded")
    ax[0].plot(Ns, [r["min_recontacts"] / max(1, max(q["min_recontacts"] for q, _ in hz)) for r, _ in hz],
               "s-", color=lab.SERIES[1], label="min re-contacts (normalized)")
    ax[0].set_title("task success and gaiting vs N (h = 0.1 s)", loc="left")
    ax[0].legend(fontsize=7)
    ax[1].plot(Ns, [r["mean_abs_err_deg"] for r, _ in hz], "o-", color=lab.SERIES[0])
    ax[1].set_yscale("log")
    ax[1].set_title("mean |yaw tracking error| [deg]", loc="left")
    for key, c, lbl in (("mean_solve_ms", 0, "mean"), ("solve_ms_median", 1, "median"),
                        ("solve_ms_p95", 2, "p95"), ("solve_ms_max", 3, "max")):
        ax[2].plot(Ns, [r[key] for r, _ in hz], "o-", color=lab.SERIES[c], label=lbl)
    ax[2].axhline(100, color=lab.MUTED, ls="--", lw=1)
    ax[2].set_yscale("log")
    ax[2].set_title("MPC solve time [ms] (dashed: h = 100 ms)", loc="left")
    ax[2].legend(fontsize=7)
    for i, kind in enumerate(("break", "make")):
        ax[3].plot(Ns, [r.get(f"{kind}_lead_median", np.nan) for r, _ in hz], "o-", color=lab.SERIES[i],
                   label=f"{kind}: median lead [steps]")
        ax[3].plot(Ns, [r.get(f"{kind}_unpredicted", 0) / max(1, r.get(f"{kind}_events", 0))
                        * 10 for r, _ in hz], "x--", color=lab.SERIES[i],
                   label=f"{kind}: fraction never predicted x10")
    ax[3].plot(Ns, Ns, color=lab.MUTED, lw=1, ls=":", label="lead = N")
    ax[3].set_title("anticipation of contact transitions", loc="left")
    ax[3].legend(fontsize=7)
    for r, tr in hz:
        if tr["rc"]:
            ax[4].scatter(np.full(len(tr["rc"]), r["N"]), tr["rc"], s=10, color=lab.SERIES[0], alpha=0.6)
    ax[4].axhline(1, color=lab.MUTED, ls="--", lw=1)
    ax[4].set_title("return stroke completed before re-contact", loc="left")
    ax[4].set_ylabel("fraction (1 = back at nominal)")
    ax[5].plot(Ns, [r["mean_iters"] for r, _ in hz], "o-", color=lab.SERIES[0])
    ax[5].set_title("DDP iterations per MPC step", loc="left")
    for a in ax:
        a.set_xlabel("N")
        a.set_xscale("log")
    lab.finish(fig, os.path.join(OUT, "horizon_sweep.png"), plt)
    plt, fig, ax = lab._fig(len(hz), 1, w=12, h=1.1 * len(hz))
    for a, (r, tr) in zip(ax, hz):
        lab.plot_gait(a, tr["t"][:-1], tr["phi_tip"], thr, label=False)
        a.set_title(f"N = {r['N']}: {r['rotation_deg']:.0f} deg", loc="left", fontsize=8)
    lab.finish(fig, os.path.join(OUT, "gaits_vs_N.png"), plt)

    # --- duration vs number of steps -----------------------------------------------
    grid = {(round(r["T"], 3), r.get("h", 0.1)): r for r, _ in res if r["gap_mm"] is None}
    plt, fig, ax = lab._fig(1, 3, w=15, h=4)
    for i, h in enumerate(STEP_SIZES):
        rr = [grid.get((T, h)) for T in DURATIONS]
        for a, key in zip(ax, ("ratio", "min_recontacts", "mean_solve_ms")):
            a.plot(DURATIONS, [r[key] if r else np.nan for r in rr], "o-", color=lab.SERIES[i],
                   label=f"h = {h} s")
    for a, ttl in zip(ax, ("rotation / commanded", "min re-contacts per finger", "mean solve [ms]")):
        a.set_title(ttl, loc="left")
        a.set_xlabel("horizon duration T = N h [s]")
        a.legend(fontsize=7)
    ax[2].set_yscale("log")
    lab.finish(fig, os.path.join(OUT, "duration_vs_steps.png"), plt)

    # --- discovery vs horizon ---------------------------------------------------------
    plt, fig, ax = lab._fig(1, 1, w=6, h=4)
    for i, g in enumerate(DISCOVERY_GAPS_MM):
        rr = sorted([r for r, _ in res if r["gap_mm"] == g], key=lambda r: r["N"])
        ax[0].plot([r["N"] for r in rr], [r["ratio"] for r in rr], "o-", color=lab.SERIES[i],
                   label=f"gap {g} mm (posture ref = start pose)")
    ax[0].set_xlabel("N")
    ax[0].set_ylabel("rotation / commanded (8 s)")
    ax[0].set_title("contact discovery vs horizon", loc="left")
    ax[0].legend(fontsize=7)
    lab.finish(fig, os.path.join(OUT, "discovery_vs_N.png"), plt)

    # --- prediction fans ------------------------------------------------------------------
    fans = [(r, tr) for r, tr in hz if "phi_pred" in tr]
    plt, fig, ax = lab._fig(len(fans), 2, w=15, h=3.2 * len(fans))
    for i, (r, tr) in enumerate(fans):
        t, N = tr["t"], r["N"]
        for k in range(0, len(tr["phi_pred"]), 2):
            tt = t[k] + 0.1 * np.arange(N + 1)
            ax[2 * i].plot(tt, 1e3 * tr["phi_pred"][k][:, 0], color=lab.SERIES[0], lw=0.6, alpha=0.4)
            ax[2 * i + 1].plot(tt, np.degrees(tr["X_pred"][k][:, -1]), color=lab.SERIES[1], lw=0.6,
                               alpha=0.4)
        ax[2 * i].plot(t[:-1], 1e3 * tr["phi_tip"][:, 0], color=lab.INK, lw=1.4)
        ax[2 * i + 1].plot(t, np.degrees(tr["yaw"]), color=lab.INK, lw=1.4)
        ax[2 * i].axhline(1e3 * thr, color=lab.MUTED, ls="--", lw=1)
        ax[2 * i].set_title(f"N = {N}: finger 1 tip phi [mm], every 2nd plan (thin) vs realized",
                            loc="left")
        ax[2 * i + 1].set_title(f"N = {N}: object yaw [deg] plans vs realized", loc="left")
    lab.finish(fig, os.path.join(OUT, "prediction_fans.png"), plt)


if __name__ == "__main__":
    main()
