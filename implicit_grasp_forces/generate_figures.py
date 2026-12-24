"""Figures 1-10 from results/ (no simulation).  ../.venv/bin/python generate_figures.py"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import ig_core as IG  # noqa: E402

R = IG.RES
F = IG.FIG
GROUPS = ("free_rot", "reloc", "rotz")
COL = {"free_rot": "#3b6fb6", "reloc": "#d1495b", "rotz": "#6c9a3b"}


def load(name):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else None


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(F, name), dpi=150)
    plt.close(fig)
    print("wrote", name)


def fig1():
    d = load("crossed_summary_main.json")
    if not d:
        return
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6), gridspec_kw=dict(width_ratios=[1, 1, 1, 2.4]))
    for ax, g in zip(axs[:3], GROUPS):
        M = np.array([[d[g]["A"][0], d[g]["B"][0]], [d[g]["C"][0], d[g]["D"][0]]])
        ax.imshow(M, vmin=0, vmax=1, cmap="viridis")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="w" if M[i, j] < 0.6 else "k")
        ax.set_xticks([0, 1], ["force M_L", "force M_H"])
        ax.set_yticks([0, 1], ["motion M_L", "motion M_H"])
        ax.set_title(f"{g}: force {d[g]['force_main'][0]:+.2f}, motion {d[g]['motion_main'][0]:+.2f}", fontsize=9)
    cells = ["A", "B", "C", "D", "E", "F", "G", "H", "Cl", "Ce", "SL", "SH", "CR"]
    x = np.arange(len(cells))
    for k, g in enumerate(GROUPS):
        v = np.array([d[g][c] for c in cells])
        axs[3].bar(x + (k - 1) * 0.27, v[:, 0], 0.27, yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=COL[g], label=g,
                   capsize=2)
    axs[3].set_xticks(x, cells)
    axs[3].set_ylabel("Drake success")
    axs[3].legend(fontsize=8)
    axs[3].set_title("crossed cells (motion/force): A L/L B L/H C H/L D H/H E L/0 F H/0 G,H alloc; S* = 10 N squeeze", fontsize=8)
    save(fig, "fig1_crossed_execution.png")


def fig2():
    d = load("decomposition_summary_main.json")
    if not d:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    qs = ["sum", "i", "w", "sep"]
    lab = ["sum |F|", "internal |F_i|", "wrench |F_w|", "on gap > 1 mm"]
    x = np.arange(len(qs))
    for k, g in enumerate(GROUPS):
        ax[0].bar(x + (k - 1) * 0.27 - 0.06, [d[g][f"L_{q}"][0] for q in qs], 0.12, color=COL[g], label=f"{g} M_L")
        ax[0].bar(x + (k - 1) * 0.27 + 0.06, [d[g][f"H_{q}"][0] for q in qs], 0.12, color=COL[g], alpha=0.4, label=f"{g} M_H")
    ax[0].set_xticks(x, lab)
    ax[0].set_ylabel("planned force [N] (mean over steps)")
    ax[0].legend(fontsize=6, ncol=2)
    ax[1].bar(range(3), [d[g]["r_int_common"][0] for g in GROUPS], color=[COL[g] for g in GROUPS],
              yerr=[[d[g]["r_int_common"][0] - d[g]["r_int_common"][1] for g in GROUPS],
                    [d[g]["r_int_common"][2] - d[g]["r_int_common"][0] for g in GROUPS]])
    ax[1].set_xticks(range(3), GROUPS)
    ax[1].set_ylim(0, 1)
    ax[1].set_ylabel("r_int = |Δλ_int| / |Δλ|  (Δλ = λ_L − λ_H)")
    save(fig, "fig2_force_decomposition.png")


def fig3():
    d = load("gates.json")
    if not d or "beta" not in d:
        return
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    names = {"IA_": "X_L, F_w(L) + β F_i(L)", "IAh_": "X_H, F_w(L) + β F_i(L)", "IB_": "X_H, F_H + β F_i(L)"}
    for ax, g in zip(axs, GROUPS):
        for fam, ls in zip(names, ("-", "--", ":")):
            c = d["beta"].get(f"{g}:{fam}")
            if c:
                ax.plot([a for a, _ in c], [b for _, b in c], ls, marker="o", label=names[fam])
        ax.set_title(g)
        ax.set_xlabel("β (internal-force scale)")
    axs[0].set_ylabel("Drake success")
    axs[0].legend(fontsize=7)
    save(fig, "fig3_beta_interventions.png")


def fig4():
    d = load("gates.json")
    if not d or "squeeze" not in d:
        return
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for g in GROUPS:
        c = d["squeeze"].get(g)
        if c:
            ax.plot([a for a, _ in c], [b for _, b in c], marker="o", color=COL[g], label=f"{g}: M_L wrench + s")
            full = [v for k, v in d["beta"].items() if k == f"{g}:IA_"][0]
            ax.axhline(dict(full)[1.0], color=COL[g], ls="--", lw=1)
    ax.set_xlabel("constant squeeze s per finger [N]")
    ax.set_ylabel("Drake success")
    ax.set_title("constant squeeze vs the planned internal force (dashed: full M_L force)", fontsize=9)
    ax.legend(fontsize=7)
    save(fig, "fig4_constant_squeeze.png")


def fig5():
    d = load("gates.json")
    if not d or "masks" not in d:
        return
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, g in zip(axs, GROUPS):
        for fam, lab in (("Mest_", "only established (gap ≤ thr)"), ("Msep_", "only separated (gap > thr)"),
                         ("Msm_", "smooth gate")):
            c = d["masks"].get(f"{g}:{fam}")
            if c:
                ax.semilogx([a for a, _ in c], [b for _, b in c], marker="o", label=lab)
        ax.set_title(g)
        ax.set_xlabel("gap threshold [mm]")
    axs[0].set_ylabel("Drake success")
    axs[0].legend(fontsize=7)
    save(fig, "fig5_feedforward_masks.png")


def fig6():
    d = load("gates.json")
    if not d or "dose" not in d:
        return
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for g in GROUPS:
        b = d["dose"][g]["bins"]
        xs = [np.sqrt(max(lo, 0.5) * min(hi, 150)) for lo, hi, n, s in b if n >= 20]
        ys = [s for lo, hi, n, s in b if n >= 20]
        ax.semilogx(xs, ys, marker="o", color=COL[g], label=g)
    ax.set_xlabel("measured internal force in Drake [N] (bin centre)")
    ax.set_ylabel("success rate")
    ax.set_title("dose-response over all PT runs (bins with n ≥ 20)", fontsize=9)
    ax.legend()
    save(fig, "fig6_dose_response.png")


def fig7():
    p = os.path.join(R, "minimal_probe.npy")
    d = load("minimal_models.json")
    if not os.path.exists(p) or not d:
        return
    A = np.load(p)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    m = (A[:, 2] <= 0) & (A[:, 6] > 0.01) & (A[:, 5] > 1e-5)
    for kap in (30, 100, 300, 1000, 3000):
        s = m & (A[:, 1] == kap)
        ax[0].loglog(1e3 * A[s, 5], A[s, 6], ".", ms=3, label=f"κ = {kap}")
    g = np.logspace(-1, 1.2, 50)
    for kap in (30, 3000):
        ax[0].loglog(g, d["no_penetration"]["C_median"] / (kap * 0.1 * g * 1e-3), "k--", lw=0.8)
    ax[0].set_xlabel("gap after the step [mm]")
    ax[0].set_ylabel("planned finger force [N]")
    ax[0].set_title("qsim: F ≈ C / (κ h gap)  (dashed, C = %.2f)" % d["no_penetration"]["C_median"], fontsize=9)
    ax[0].legend(fontsize=7)
    ks = [30, 100, 300, 1000, 3000]
    for kp, pred in zip((50, 100, 200, 400), d["one_d_pred"]):
        l, = ax[1].loglog(ks, d["hold"][str(float(kp))] if str(float(kp)) in d["hold"] else d["hold"][str(kp)], "o", label=f"qsim Kp {kp}")
        ax[1].loglog(ks, pred, "--", color=l.get_color())
    ax[1].set_xlabel("κ")
    ax[1].set_ylabel("planned hold squeeze (sum, N)")
    ax[1].set_title("hold command at 1 mm clearance: closed form (dashed) vs qsim", fontsize=9)
    ax[1].legend(fontsize=7)
    save(fig, "fig7_central_path_law.png")


def _sweep_curve(d, prefix, vals, g, key):
    xs, ys = [], []
    for v in vals:
        k = f"{prefix}{v}" if v != "base" else "base"
        if k in d and g in d[k]:
            xs.append(v)
            ys.append(d[k][g][key])
    return xs, ys


def fig8():
    d = load("sweeps_summary.json")
    if not d:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    vals = [30, 100, 300, 1000, 3000, 10000]
    for g in GROUPS:
        xs, fi, sa = [], [], []
        for v in vals:
            k = "base" if v == 100 else f"kappa_{v:g}"
            if k in d and g in d[k]:
                xs.append(v)
                fi.append(d[k][g]["L_F_int"])
                sa.append(d[k][g]["A"])
        ax[0].loglog(xs, fi, marker="o", color=COL[g], label=g)
        ax[1].semilogx(xs, sa, marker="o", color=COL[g], label=f"{g} PT (own force)")
        xs2 = [v for v in vals if (("base" if v == 100 else f"kappa_{v:g}") in d)]
        ax[1].semilogx(xs2, [d["base" if v == 100 else f"kappa_{v:g}"][g]["S"] for v in xs2], ls=":", color=COL[g])
    ax[0].set_xlabel("planner κ")
    ax[0].set_ylabel("planned internal force [N]")
    ax[0].legend(fontsize=7)
    ax[1].set_xlabel("planner κ (re-planned)")
    ax[1].set_ylabel("Drake success (solid: own force; dotted: 10 N squeeze)")
    save(fig, "fig8_kappa_sweep.png")


def fig9():
    d = load("sweeps_summary.json")
    if not d:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    gs = [0, 0.25, 0.5, 0.75, 1.0, 1.25]
    for g in ("free_rot", "reloc"):
        xs, fi, sa, se = [], [], [], []
        for v in gs:
            k = "base" if v == 1.0 else f"g_{v:g}"
            if k in d and g in d[k]:
                xs.append(v)
                fi.append(d[k][g]["L_F_int"])
                sa.append(d[k][g]["A"])
                se.append(d[k][g]["E"])
        ax[0].plot(xs, fi, marker="o", color=COL[g], label=f"{g} M_L")
        ax[0].plot(xs, [d["base" if v == 1.0 else f"g_{v:g}"][g]["H_F_int"] for v in xs], marker="s", ls="--", color=COL[g], label=f"{g} M_H")
        ax[1].plot(xs, sa, marker="o", color=COL[g], label=f"{g} PT own force")
        ax[1].plot(xs, se, marker="x", ls=":", color=COL[g], label=f"{g} zero force")
    ax[0].set_xlabel("gravity scale (planner = Drake)")
    ax[0].set_ylabel("planned internal force [N]")
    ax[0].legend(fontsize=7)
    ax[1].set_xlabel("gravity scale")
    ax[1].set_ylabel("Drake success")
    ax[1].legend(fontsize=7)
    save(fig, "fig9_gravity_ablation.png")


def fig10():
    d = load("tuning_summary.json")
    n = load("nonspherical_summary.json")
    if not d and not n:
        return
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    if d:
        fams = list(d["free"])
        lab = {"T_A": "PT F_L", "T_B": "PT F_H", "T_C": "X_L+squeeze", "T_D": "X_H+F_H+squeeze", "T_E": "LP alloc",
               "T_F": "CR", "T_G": "γ F_L"}
        for k, sc in enumerate(("free", "rotz")):
            v = np.array([d[sc][f]["test"] for f in fams])
            ax[0].bar(np.arange(len(fams)) + (k - 0.5) * 0.38, v[:, 0], 0.38,
                      yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], capsize=2, label=sc)
        ax[0].set_xticks(range(len(fams)), [lab[f] + f"\n({d['free'][f]['best']:g})" for f in fams], fontsize=7)
        ax[0].set_ylabel("held-out success (tuned on train)")
        ax[0].legend()
    if n:
        cells = ["A", "E", "W", "S", "G", "K", "KL", "CR", "A_cyl"]
        for k, m in enumerate(sorted(n, key=float)):
            ax[1].bar(np.arange(len(cells)) + (k - 1) * 0.27, [n[m][c][0] for c in cells], 0.27, label=f"rod {m} kg")
        ax[1].set_xticks(range(len(cells)), cells)
        ax[1].set_ylabel("Drake success (free rod)")
        ax[1].legend(fontsize=7)
    save(fig, "fig10_tuning_and_rod.png")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10):
        try:
            f()
        except Exception as ex:      # noqa: BLE001
            print("skip", f.__name__, repr(ex)[:200])
