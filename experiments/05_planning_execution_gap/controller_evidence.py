"""Evidence that the low-level controllers execute the CI-MPC plan well (Allegro, free sphere, free-tuned gains).

Reads results already produced by
  controller_tracking.py run/plot --free-tuned   (closed loop on the ball, 8 s, kappa = 100, W_r = 0.1)
  free_space_tracking.py run/plot --free-tuned   (the planned finger motion without the ball)
  ../free_physics.py run                         (experiments 01-04 on the free sphere, 3 controllers)
and draws one summary figure: results/controller_evidence.png.

  .venv/bin/python experiments/05_planning_execution_gap/controller_evidence.py
"""
import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
EXP = os.path.dirname(HERE)
HOLD = ["ff_torque", "ff_pos", "contact", "osc"]
NAME = {"pd": "PD", "ff_torque": "FF+torque", "ff_pos": "FF+pos", "contact": "contact ctrl.", "osc": "OSC"}
COL = {"pd": "#7f8c8d", "ff_torque": "#2a78d6", "ff_pos": "#1baf7a", "contact": "#eb6834", "osc": "#8e44ad"}
F_ON = 1.0


def tracking(ctrl):
    return np.load(os.path.join(RES, "controller_tracking", f"allegro_free_{ctrl}_freetuned_tracking.npz"))


def agreement():
    out = {"all held": 0, "all drop < 1 s": 0, "all drop ≥ 1 s": 0, "mixed": 0}
    for d in ("01_finger_gaiting", "02_contact_mode_discovery", "03_prediction_horizon", "04_trajectory_initialization"):
        by = {}
        for r in csv.DictReader(open(os.path.join(EXP, d, "results", "free_physics", "summary.csv"))):
            if r.get("error") not in (None, "", "None"):
                continue
            c = "held" if r["held"] == "True" else (
                "early" if r["dropped_s"] not in ("None", "") and float(r["dropped_s"]) < 1 else "late")
            by.setdefault(r["case"], {})[r["controller"]] = c
        for v in by.values():
            s = set(v.values())
            out[{"held": "all held", "early": "all drop < 1 s", "late": "all drop ≥ 1 s"}[s.pop()]
                if len(s) == 1 else "mixed"] += 1
    return out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    # (a) free space: fingertip tracking error, motion only
    rows = {r["controller"]: r for r in csv.DictReader(open(os.path.join(RES, "free_space_tracking", "summary_freetuned.csv")))
            if r["variant"] == "motion"}
    cs = ["pd", "ff_torque", "ff_pos", "contact", "osc"]
    a = ax[0, 0]
    x = np.arange(len(cs))
    a.bar(x - 0.2, [float(rows[c]["tip_err_rms_mm"]) for c in cs], 0.4, color=[COL[c] for c in cs], label="RMS")
    a.bar(x + 0.2, [float(rows[c]["tip_err_max_mm"]) for c in cs], 0.4, color=[COL[c] for c in cs], alpha=0.4, label="max")
    a.set_xticks(x, [NAME[c] for c in cs], fontsize=8)
    a.set_ylabel("fingertip position error [mm]")
    a.set_ylim(0, 1)
    a.set_title("(a) No ball: tracking the planned finger motion", fontsize=10)
    a.legend(fontsize=8)
    for i, c in enumerate(cs):
        a.text(i - 0.2, float(rows[c]["tip_err_rms_mm"]) + 0.02, f"{float(rows[c]['tip_err_rms_mm']):.2f}", ha="center", fontsize=7)
    # (b) on the ball: measured vs planned normal force, fingers the plan loads
    b = ax[0, 1]
    for c in HOLD:
        T = tracking(c)
        m = T["fn_ref"] > F_ON
        b.scatter(T["fn_ref"][m][::3], T["fn_meas"][m][::3], s=3, alpha=0.25, color=COL[c],
                  label=f"{NAME[c]}: delivered {100 * np.clip(T['fn_meas'][m], 0, None).sum() / T['fn_ref'][m].sum():.0f}%")
    b.plot([0, 70], [0, 70], "k--", lw=0.8)
    b.set_xlim(0, 70)
    b.set_ylim(0, 70)
    b.set_xlabel("planned normal force [N]")
    b.set_ylabel("measured normal force in Drake [N]")
    b.set_title("(b) On the ball: force delivered vs planned (100 Hz)", fontsize=10)
    b.legend(fontsize=7, markerscale=4)
    # (c) one finger over time, contact controller
    c_ = ax[0, 2]
    T = tracking("contact")
    f = 1
    c_.plot(T["tl"], T["fn_ref"][:, f], "--", color="#202124", lw=1, label="planned")
    c_.plot(T["tl"], T["fn_meas"][:, f], color=COL["contact"], lw=1, label="measured")
    c_.set_xlabel("time [s]")
    c_.set_ylabel(f"normal force, finger {f + 1} [N]")
    c_.set_title("(c) Contact controller, one finger: measured follows the plan", fontsize=10)
    c_.legend(fontsize=8)
    # (d) yaw tracking
    d = ax[1, 0]
    T0 = tracking("contact")
    d.plot(T0["t"], np.degrees(T0["yaw_ref"] - T0["yaw_ref"][0]), "k--", lw=1.2, label="reference")
    for c in HOLD:
        T = tracking(c)
        d.plot(T["t"], np.degrees(T["yaw"] - T["yaw"][0]), color=COL[c], lw=1,
               label=f"{NAME[c]}: mean |error| {np.mean(np.abs(T["e_yaw"])):.1f}°")
    d.set_xlabel("time [s]")
    d.set_ylabel("ball yaw [deg]")
    d.set_title("(d) Ball rotation vs reference (8 s, ball held)", fontsize=10)
    d.legend(fontsize=7)
    # (e) what the controllers can't deliver: planned force from fingers the plan puts > 3 mm away
    e = ax[1, 1]
    share, gaps = [], []
    for c in HOLD:
        T = tracking(c)
        share.append(100 * T["fn_far"].sum() / T["fn_plan"].sum())
        gaps.append(np.mean(T["gap_plan"][T["fn_plan"] > F_ON]))
    e.bar(range(len(HOLD)), share, color=[COL[c] for c in HOLD])
    e.set_xticks(range(len(HOLD)), [NAME[c] for c in HOLD], fontsize=8)
    for i, (s, g) in enumerate(zip(share, gaps)):
        e.text(i, s + 0.8, f"{s:.0f}%", ha="center", fontsize=8)
    e.set_ylabel("planned normal force from fingertips\nthe plan puts > 3 mm away [%]")
    e.set_ylim(0, max(share) * 1.3)
    e.set_title("(e) Planner side: force requested from a distance", fontsize=10)
    # (f) agreement across controllers, experiments 01-04
    g = ax[1, 2]
    ag = agreement()
    n = sum(ag.values())
    ks = list(ag)
    g.barh(range(len(ks)), [ag[k] for k in ks], color=["#1baf7a", "#c0392b", "#e8a33c", "#9aa0a6"])
    g.set_yticks(range(len(ks)), ks)
    g.invert_yaxis()
    for i, k in enumerate(ks):
        g.text(ag[k] + 1, i, f"{ag[k]} ({100 * ag[k] / n:.0f}%)", va="center", fontsize=8)
    g.set_xlim(0, max(ag.values()) * 1.25)
    g.set_xlabel(f"conditions of experiments 01-04 (n = {n}, reachable)")
    g.set_title("(f) Contact ctrl., OSC and FF+pos reach the same outcome", fontsize=10)
    fig.suptitle("Are the low-level controllers the bottleneck? Allegro, free 1 kg sphere, Drake, gains tuned on the "
                 "free task (κ = 100, W_r = 0.1 unless stated)", fontsize=11)
    fig.tight_layout()
    out = os.path.join(RES, "controller_evidence.png")
    fig.savefig(out, dpi=130)
    print("saved", out)
    for c, s, gg in zip(HOLD, share, gaps):
        print(f"{c}: {s:.1f}% of planned normal force from fingertips > 3 mm away; mean planned gap where loaded {gg:.2f} mm")
    print(ag)


if __name__ == "__main__":
    main()
