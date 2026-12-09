"""Why the free Allegro sphere doesn't gait: planned vs measured fingertip gaps.

Uses the saved W_r = 0.1 runs of homing_gait.py (free sphere, kappa = 100):
  - planning model (model_wr0.1.npz): where the plan puts each fingertip and how hard it pushes;
  - Drake physics, closed loop (phys_wr0.1_<ctrl>.npz): the plan's next-step gap (from each MPC
    solve) against the measured fingertip gap at 100 Hz, for the same run.

The smoothed (log-barrier) contact impulse of qsim's kLogIcecream mode at rest is
lambda = 2 / (kappa w0) with w0 = phi / (h mu), i.e. a force F = lambda / h ~ 2 mu / (kappa phi)
for a fingertip at gap phi (quasistatic_simulator.cc, ForwardLogIcecream).

  .venv/bin/python experiments/05_planning_execution_gap/why_no_gait.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "core"))
import numpy as np

import lab

D = os.path.join(HERE, "results", "homing_gait")
CTRLS = ["contact", "osc", "ff_pos", "ff_torque"]  # the four that hold the ball for 8 s at W_r = 0.1
COLORS = ["#2a78d4", "#e8613c", "#1aa37a", "#f2a516"]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    P = lab.setup(lab.make_cfg("free", "allegro", w_posture=0.1))
    mu, kappa, h = P.cfg["mu"], P.cfg["kappa"], P.cfg["h"]
    # planning model: gap and planned force per finger-step
    o = np.load(os.path.join(D, "model_wr0.1.npz"))
    phi_m = 1e3 * lab.tip_phi(P, o["x"][:80])
    F_m = np.linalg.norm(o["f"], axis=-1)[:80]
    far = phi_m > 3
    print(f"planning model: {100 * far.mean():.0f}% of finger-steps have gap > 3 mm; planned force there: "
          f"median {np.median(F_m[far]):.1f} N, min {F_m[far].min():.1f} N; max gap {phi_m.max():.1f} mm; "
          f"finger-steps with force < 0.5 N: {(F_m < 0.5).sum()}")
    # physics: planned next-step gap vs measured gap, same run
    stats = {}
    for c in CTRLS:
        q = np.load(os.path.join(D, f"phys_wr0.1_{c}.npz"))
        phi_p = 1e3 * np.array([lab.tip_phi(P, Xp[1:2])[0] for Xp in q["X_pred"]])
        phi_l = 1e3 * np.asarray(q["ll_phi"])
        t_l = np.asarray(q["ll_t"])
        k = t_l > 0.2  # after closing onto the ball
        stats[c] = (phi_p, phi_l, t_l, np.linalg.norm(q["F_plan"], axis=-1))
        print(f"physics {c:9s}: planned gap > 3 mm in {100 * (phi_p > 3).mean():.0f}% of finger-steps "
              f"(max {phi_p.max():.1f} mm); measured gap > 1 mm {100 * (phi_l[k] > 1).mean():.1f}%, "
              f"> 3 mm {100 * (phi_l[k] > 3).mean():.2f}% of finger-time, max {phi_l[k].max():.1f} mm, "
              f"median {np.median(phi_l[k]):.2f} mm")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    # (a) force at a distance
    g = np.linspace(0.3, 30, 400)
    for kp, ls in ((100.0, "-"), (3000.0, "--")):
        ax[0].plot(g, 2 * mu / (kp * g * 1e-3), ls, color="#202124", lw=1.2,
                   label=f"κ = {kp:g}, finger at rest: F ≈ 2μ/(κφ)")
    ax[0].scatter(phi_m.ravel(), F_m.ravel(), s=7, color=COLORS[0], alpha=0.45,
                  label="planned force per finger-step (κ = 100)")
    ax[0].axvline(3, color="#9aa0a6", ls=":", lw=1)
    ax[0].axvline(25, color="#9aa0a6", ls=":", lw=1)
    ax[0].text(3.2, 33, "3 mm", fontsize=7, color="#6b7280")
    ax[0].text(25.4, 33, "25 mm cutoff", fontsize=7, color="#6b7280")
    ax[0].axhline(9.81 / 4, color="#c0392b", ls=":", lw=1)
    ax[0].text(16, 9.81 / 4 + 0.6, "ball weight / 4 fingers", fontsize=7, color="#c0392b")
    ax[0].set_xlim(0, 30)
    ax[0].set_ylim(0, 36)
    ax[0].set_xlabel("fingertip gap φ [mm]")
    ax[0].set_ylabel("contact force [N]")
    ax[0].set_title("(a) The plan pushes from a distance", fontsize=10)
    ax[0].legend(fontsize=7)
    # (b) one finger, contact controller: planned next-step gap vs measured
    phi_p, phi_l, t_l, Fp = stats["contact"]
    f = int(np.argmax(phi_p.max(0)))
    tp = np.arange(len(phi_p)) * h + h
    ax[1].step(tp, phi_p[:, f], where="post", color=COLORS[1], label=f"planned (next MPC step), finger {f + 1}")
    ax[1].plot(t_l, phi_l[:, f], color=COLORS[0], lw=1.2, label=f"measured in Drake, finger {f + 1}")
    a2 = ax[1].twinx()
    a2.step(tp, Fp[:, f], where="post", color="#9aa0a6", lw=0.9, ls="--")
    a2.set_ylabel("planned force [N] (dashed)", fontsize=8, color="#6b7280")
    a2.set_ylim(0, max(1.0, 1.2 * Fp[:, f].max()))
    ax[1].axhline(3, color="#9aa0a6", ls=":", lw=1)
    ax[1].set_xlabel("time [s]")
    ax[1].set_ylabel("fingertip gap [mm] (< 0: pressed in)")
    ax[1].set_title("(b) Same run: planned lift-off vs measured gap (contact ctrl.)", fontsize=10)
    ax[1].legend(fontsize=7, loc="upper left")
    # (c) distribution: planned vs measured, all fingers, four controllers
    bins = np.linspace(-3, 9, 49)
    for j, c in enumerate(CTRLS):
        phi_p, phi_l, t_l, _ = stats[c]
        k = t_l > 0.2
        ax[2].hist(phi_l[k].ravel(), bins=bins, histtype="step", density=True, color=COLORS[j], lw=1.3,
                   label=f"measured, {c}")
    allp = np.concatenate([stats[c][0].ravel() for c in CTRLS])
    ax[2].hist(allp, bins=bins, histtype="stepfilled", density=True, color="#9aa0a6", alpha=0.35,
               label="planned next-step gap (all four runs)")
    ax[2].axvline(3, color="#9aa0a6", ls=":", lw=1)
    ax[2].set_yscale("log")
    ax[2].set_xlabel("fingertip gap [mm] (< 0: pressed into the ball)")
    ax[2].set_ylabel("density (log)")
    ax[2].set_title("(c) Planned vs measured gaps, all fingers", fontsize=10)
    ax[2].legend(fontsize=7)
    fig.suptitle("Free Allegro sphere, κ = 100, W_r = 0.1: the plan lifts fingers but keeps pushing, "
                 "so in physics they stay on the ball", fontsize=11)
    fig.tight_layout()
    out = os.path.join(D, "why_no_gait.png")
    fig.savefig(out, dpi=130)
    print("saved", out)


if __name__ == "__main__":
    main()
