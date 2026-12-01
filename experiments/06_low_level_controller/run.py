"""06 Low-level controller: the paper's compliance-based contact controller vs
conventional operational-space control (OSC) and the paper's baselines.

Question  Does the contact controller (Eqs. 6-19) offer a measurable advantage
          over OSC / joint impedance with force feed-forward, and how much of
          the manipulation performance is due to the planner vs the controller?
Math      (README) Under quasi-statics, joint PD K_r(xi_d - xi) = J^T F_e makes
          the fingertip a Cartesian spring K_x = (J K_r^-1 J^T)^-1 in series
          with the contact spring K_c. The contact controller chooses xi_d to
          track (xi_ref, F_ref) through that series model (an admittance law);
          OSC with force feed-forward sets tau = J^T [K_x e + F_ref] directly (an
          impedance law). With K_c -> 0 (no contact) the contact controller is
          a joint impedance tracker with feed-forward J^T F_ref = FF+torque;
          FF+pos equals FF+torque exactly for an unsaturated implicit PD.
Hypothesis H1: the force feed-forward (present in ff_torque, ff_pos, contact,
          osc) - not the feedback structure - is what makes execution work;
          pd (no feed-forward) fails. H2: OSC with the same feed-forward
          performs like the contact controller in nominal conditions; the
          contact controller's force feedback helps only under disturbance or
          friction mismatch. H3: across planner variants the planner explains
          more variance in rotation speed than the controller (among
          feed-forward controllers).
Independent controller (pd, ff_torque, ff_pos, contact, osc); planner variant
          (baseline N 10 kappa 100; short horizon N 3; heavier smoothing kappa
          30); condition (nominal; disturbance torque; friction mismatch);
          controller gains (sensitivity).
Dependent  Table I metrics: average slippage, rotation speed, joint speed; final
          error, max applied torque, planner failures.
Controlled RotZ sphere, DG-3F-M, 8 s, physics plant of core/sim.py.

  .venv/bin/python experiments/06_low_level_controller/run.py          # main study (DG-3F-M)
  .venv/bin/python experiments/06_low_level_controller/run.py tune     # per-hand gain tuning

Tuning: the same grid of physics/controller gains on the nominal hinge task for
every hand in TUNE_HANDS; the best setting per (hand, controller) is the one with
the lowest slip among those within TUNE_TOL of the best rotation ratio (then
smallest |final error|). Writes results/tuning.csv and results/tuned_gains.json,
which experiments/make_videos.py applies to physics cases.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "core"))
import numpy as np

import lab
import sim

# ============================ PARAMETERS =====================================
STEPS = 80
PLANNERS = {"baseline": {}, "N=3": dict(N=3), "kappa=30": dict(kappa=30.0)}
CONDITIONS = {"nominal": dict(), "disturbance": dict(disturbance=(3.0, 3.5, -0.3)),
              "mu=0.5": dict(true=dict(mu=0.5))}
GAINS = [("contact", dict(cc_w_f=w)) for w in (0.001, 0.01, 0.1, 1.0)] + \
        [("contact", dict(cc_alpha=a)) for a in (0.05, 1.0)] + \
        [("osc", dict(osc_omega=w)) for w in (100.0, 250.0, 400.0)]
TUNE_HANDS = ["dg3fm", "allegro"]
TUNE_TOL = 0.02                                # ratio tolerance for "as good as the best"
TUNE_GRID = {
    "ff_pos": [dict(kp_scale=k) for k in (0.5, 1.0, 2.0)],
    "osc": [dict(osc_omega=w, osc_k_null=kn) for w in (100.0, 150.0, 250.0, 400.0) for kn in (3.0, 10.0, 30.0)],
    "contact": [dict(cc_w_f=wf, cc_w_u=wu, kp_scale=k) for wf in (0.001, 0.003, 0.01, 0.03)
                for wu in (10.0, 30.0, 100.0) for k in (0.5, 1.0, 2.0)],
}
# =============================================================================
OUT = lab.results_dir(__file__)


def job(spec):
    controller, planner, condition, gains = spec
    cfg = lab.make_cfg("rotz", **PLANNERS[planner])
    P = lab.setup(cfg)
    cond = dict(CONDITIONS[condition])
    true = dict(cond.pop("true", {}), **gains)
    try:
        out = sim.run(P, controller, STEPS, true=true, **cond)
    except RuntimeError as e:
        return dict(controller=controller, planner=planner, condition=condition, gains=str(gains),
                    error=str(e)[:80]), None
    m = sim.metrics(cfg, out)
    return dict(controller=controller, planner=planner, condition=condition, gains=str(gains), **m), \
        dict(t=out["t"], yaw=out["yaw"], yaw_ref=out["yaw_ref"], ll_t=out["ll_t"], ll_F=out["ll_F"])


def tune_job(spec):
    hand, controller, gains = spec
    cfg = lab.make_cfg("rotz", hand)
    P = lab.setup(cfg)
    row = dict(hand=hand, controller=controller, **gains)
    try:
        m = sim.metrics(cfg, sim.run(P, controller, STEPS, true=gains))
    except RuntimeError as e:
        return dict(row, error=str(e)[:80], ratio=0.0)
    return dict(row, **m)


def tune():
    import json
    jobs = [(h, c, g) for h in TUNE_HANDS for c, grid in TUNE_GRID.items() for g in grid]
    rows = lab.pmap(tune_job, jobs)
    lab.save_csv(os.path.join(OUT, "tuning.csv"), rows)
    best = {}
    for h in TUNE_HANDS:
        best[h] = {}
        for c, grid in TUNE_GRID.items():
            rr = [r for r in rows if r["hand"] == h and r["controller"] == c and "error" not in r]
            top = max(min(r["ratio"], 1.0) for r in rr)
            ok = [r for r in rr if min(r["ratio"], 1.0) >= top - TUNE_TOL]
            b = min(ok, key=lambda r: (r["slip_mm_s"] if np.isfinite(r["slip_mm_s"]) else 1e9,
                                       abs(r["final_err_deg"])))
            best[h][c] = {k: b[k] for k in grid[0]}
            print(f"{h:8s} {c:8s} best {best[h][c]}: ratio {b['ratio']:.3f}, slip {b['slip_mm_s']:.1f} mm/s, "
                  f"final error {b['final_err_deg']:.2f} deg, max torque {b['max_tau']:.1f} N m")
    with open(os.path.join(OUT, "tuned_gains.json"), "w") as fh:
        json.dump(best, fh, indent=2)


def main():
    if "tune" in sys.argv[1:]:
        return tune()
    jobs = [(c, p, k, {}) for c in sim.CONTROLLERS for p in PLANNERS for k in CONDITIONS]
    jobs += [(c, "baseline", "nominal", g) for c, g in GAINS] + \
            [(c, "baseline", "disturbance", g) for c, g in GAINS]
    res = lab.pmap(job, jobs)
    rows = [r for r, _ in res]
    lab.save_csv(os.path.join(OUT, "metrics.csv"), rows)

    main_rows = [r for r in rows if r["gains"] == "{}" and "error" not in r]
    plt, fig, ax = lab._fig(3, 3, w=16, h=11)
    C = sim.CONTROLLERS
    for row_i, cond in enumerate(CONDITIONS):
        for col, key, ttl in ((0, "rot_speed", "rotation speed [rad/s]"), (1, "slip_mm_s",
                                                                           "average slippage [mm/s]"),
                              (2, "joint_speed", "average joint speed [rad/s]")):
            a = ax[3 * row_i + col]
            for i, p in enumerate(PLANNERS):
                v = [next((r[key] for r in main_rows if r["controller"] == c and r["planner"] == p
                           and r["condition"] == cond), np.nan) for c in C]
                a.bar(np.arange(len(C)) + 0.27 * (i - 1), v, 0.27, color=lab.SERIES[i], label=p)
            a.set_xticks(range(len(C)), C, fontsize=8)
            a.set_title(f"{cond}: {ttl}", loc="left")
    ax[0].axhline(0.79, color=lab.MUTED, ls="--", lw=1)
    ax[0].legend(fontsize=7)
    lab.finish(fig, os.path.join(OUT, "controller_comparison.png"), plt)

    # yaw traces under disturbance, baseline planner
    plt, fig, ax = lab._fig(1, 2, w=13, h=4)
    for i, c in enumerate(C):
        for a, cond in zip(ax, ("nominal", "disturbance")):
            tr = next((tr for (r, tr) in res if r["controller"] == c and r["planner"] == "baseline"
                       and r["condition"] == cond and r["gains"] == "{}" and tr), None)
            if tr is not None:
                a.plot(tr["t"], np.degrees(tr["yaw"]), color=(lab.SERIES + [lab.INK])[i], label=c)
    for a, cond in zip(ax, ("nominal", "disturbance (-0.3 N m, 3.0-3.5 s)")):
        a.plot(tr["t"], np.degrees(tr["yaw_ref"]), color=lab.MUTED, ls="--", lw=1)
        a.set_title(f"object yaw [deg], baseline planner, {cond}", loc="left")
        a.set_xlabel("time [s]")
    ax[0].legend(fontsize=7)
    lab.finish(fig, os.path.join(OUT, "yaw_traces.png"), plt)

    # gain sensitivity
    g_rows = [r for r in rows if r["gains"] != "{}" or (r["planner"] == "baseline" and r["controller"]
                                                         in ("contact", "osc") and r["condition"] in
                                                         ("nominal", "disturbance"))]
    lab.save_csv(os.path.join(OUT, "gain_sensitivity.csv"), g_rows)

    # planner vs controller attribution (two-way decomposition of rotation speed,
    # feed-forward controllers only, per condition)
    att = []
    for cond in CONDITIONS:
        ctrls = [c for c in C if c != "pd"]
        Y = np.array([[next((r["rot_speed"] for r in main_rows if r["controller"] == c and r["planner"] == p
                             and r["condition"] == cond), np.nan) for c in ctrls] for p in PLANNERS])
        if np.isnan(Y).any():
            continue
        g = Y.mean()
        ss_p = Y.shape[1] * ((Y.mean(1) - g) ** 2).sum()
        ss_c = Y.shape[0] * ((Y.mean(0) - g) ** 2).sum()
        ss_t = ((Y - g) ** 2).sum()
        att.append(dict(condition=cond, planner_share=ss_p / ss_t, controller_share=ss_c / ss_t,
                        interaction_share=(ss_t - ss_p - ss_c) / ss_t, grand_mean=g))
    lab.save_csv(os.path.join(OUT, "attribution.csv"), att)
    for a in att:
        print(a)


if __name__ == "__main__":
    main()
