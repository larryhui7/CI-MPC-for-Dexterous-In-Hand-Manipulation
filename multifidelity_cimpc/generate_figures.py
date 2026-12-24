"""Figures from results/ (no re-simulation).   ../.venv/bin/python generate_figures.py"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
                     "legend.frameon": False})
GROUPS = ["rotz", "rod", "free_rot", "reloc"]
GLAB = {"rotz": "RotZ sphere", "rod": "RotZ rod", "free_rot": "Free rotation", "reloc": "Free relocation"}
MODELS = ["L", "L3k", "Lx", "Msel", "M1", "Hk", "H"]
MCOL = {"L": "#1f5f8b", "L3k": "#5b9bd5", "Lx": "#c4572a", "Msel": "#d9a441", "M1": "#7a5a9a", "Hk": "#a3c46b",
        "H": "#3d6b1f"}


def load(n):
    p = os.path.join(RES, n)
    return json.load(open(p)) if os.path.exists(p) else None


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def fig1_ranking():
    fig, axs = plt.subplots(1, 3, figsize=(10, 2.8), sharey=True)
    for ax, tgt in zip(axs, ("CR", "PT_L", "PT_H")):
        S = load(f"ranking_summary_{tgt}.json")
        w = 0.11
        for j, m in enumerate(MODELS):
            xs, ys, lo, hi = [], [], [], []
            for i, g in enumerate(GROUPS):
                if g in S and m in S[g]:
                    sp = S[g][m]["spearman"]
                    xs.append(i + (j - 3) * w)
                    ys.append(sp[0])
                    lo.append(sp[0] - sp[1])
                    hi.append(sp[2] - sp[0])
            ax.bar(xs, ys, w, yerr=[lo, hi], color=MCOL[m], label=m, error_kw=dict(lw=0.6))
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(range(len(GROUPS)))
        ax.set_xticklabels([GLAB[g] for g in GROUPS], rotation=15)
        ax.set_title({"CR": "Drake, command replay (model-independent)", "PT_L": "Drake, tracking the M_L plan + forces",
                      "PT_H": "Drake, tracking the M_H plan + forces"}[tgt])
    axs[0].set_ylabel("within-instance Spearman(J_model, J_Drake)\nmean over instances, 95% cluster CI")
    axs[-1].legend(ncol=2, fontsize=7)
    save(fig, "fig1_ranking.png")


def fig2_homotopy():
    h = load("homotopy.json")
    fig, axs = plt.subplots(1, 2, figsize=(7, 2.6))
    c = h["continuity"]
    axs[0].plot(c["alpha"], c["F"], "o", ms=2.5, color="#3d6b1f", label="fixed point (planar toy)")
    axs[0].plot(c["alpha"], c["law"], "-", color="0.4", lw=1, label="P2 force law")
    axs[0].set_xlabel("α")
    axs[0].set_ylabel("lifted-finger normal force [N]")
    axs[0].set_title("gap 10 mm, slide 13.6 mm per step")
    axs[0].legend()
    al = sorted(h["allegro"]["F"], key=float)
    axs[1].boxplot([h["allegro"]["F"][a] for a in al], tick_labels=[f"{float(a):g}" for a in al], showfliers=False)
    axs[1].set_xlabel("α")
    axs[1].set_ylabel("force on lifted Allegro tips [N]")
    axs[1].set_title("82 lifted steps (oracle demos)")
    save(fig, "fig2_alpha_homotopy.png")


def fig3_gradient():
    import glob
    rows = {g: [] for g in ("rotz", "free_rot", "reloc")}
    for f in glob.glob(os.path.join(RES, "gradient", "*.json")):
        d = json.load(open(f))
        g = d["name"].split("_")[0].replace("free", "free_rot")
        rows[g] += d["rows"]
    fig, axs = plt.subplots(1, 3, figsize=(10, 2.6))
    for k, (key, lab) in enumerate((("cos_LH", "cos(g_L, g_H)"), ("cos_DH", "cos(g_D, g_H)"), ("sep_share_L", "share of |g_L| on separated fingers"))):
        axs[k].boxplot([[r[key] for r in rows[g] if r[key] is not None and np.isfinite(r[key])] for g in rows],
                       tick_labels=[GLAB[g] for g in rows], showfliers=True)
        axs[k].set_title(lab)
        axs[k].axhline(0, color="k", lw=0.5)
    save(fig, "fig3_gradient_alignment.png")
    S = load("gradient_summary.json")
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.4), sharey=True)
    cases = ["A", "B", "C", "D", "noL"]
    for ax, w in zip(axs, ("CR", "PT")):
        for i, g in enumerate(("rotz", "free_rot", "reloc")):
            bottom = 0
            for c, col in zip(cases, ("#3d6b1f", "#c4572a", "#5b9bd5", "#d9a441", "0.7")):
                v = S[g]["cases"][w][c]
                ax.bar(i, v, bottom=bottom, color=col, label=c if i == 0 else None)
                bottom += v
        ax.set_xticks(range(3))
        ax.set_xticklabels([GLAB[g] for g in ("rotz", "free_rot", "reloc")], rotation=10)
        ax.set_title(f"line-search outcome of one DDP-L step ({w})")
    axs[0].set_ylabel("plans (4 instances x 3 nominals)")
    axs[1].legend(fontsize=7, title="case")
    save(fig, "fig3b_line_search_cases.png")


def fig4_landscape():
    cases = json.load(open(os.path.join(RES, "landscape", "cases.json")))
    fig, axs = plt.subplots(len(cases), 3, figsize=(10, 2.6 * len(cases)))
    for r, c in enumerate(cases):
        z = np.load(os.path.join(RES, "landscape", f"{c}.npz"))
        for k, m in enumerate(("JL", "JH")):
            J = np.log10(np.clip(np.where(np.isfinite(z[m]), z[m], 1e9), 1e-3, 1e9))
            im = axs[r, k].contourf(z["B"], z["A"], J, 20, cmap="viridis")
            axs[r, k].plot([0], [0], "w*")
            axs[r, k].plot([0], [-1], "wo", ms=3)
            plt.colorbar(im, ax=axs[r, k], label="log10 J")
            axs[r, k].set_title(f"{c}: {'M_L' if m == 'JL' else 'M_H'}")
            axs[r, k].set_xlabel("b (random orthogonal dir.)")
            axs[r, k].set_ylabel("a (hold → DDP-L final)")
        ax = axs[r, 2]
        ax.semilogy(z["a1"], z["lineL"], color=MCOL["L"], label="J_L")
        ax.semilogy(z["a1"], z["lineH"], color=MCOL["H"], label="J_H")
        ax.semilogy(z["a_cr"], z["cr"], "ko-", ms=3, lw=0.8, label="J_Drake (CR)")
        ax.axvline(-1, color="0.6", lw=0.5)
        ax.axvline(0, color="0.6", lw=0.5)
        ax.set_xlabel("a  (−1 hold, 0 DDP-L final)")
        ax.legend(fontsize=7)
    save(fig, "fig4_landscape.png")


def fig5_sequential():
    S = load("sequential_paired.json")
    strat = ["B_H", "C_0.1", "C_0.25", "C_0.5", "C_0.75", "C_0.9", "D_HL", "E_LL", "G_kap", "MS_L", "MS_H", "AC_lin",
             "AC_geo", "AC_late", "AC_early", "AC_adapt"]
    gs = [g for g in GROUPS if g in S]
    fig, axs = plt.subplots(1, len(gs), figsize=(2.7 * len(gs), 3.6), sharey=True)
    for ax, g in zip(np.atleast_1d(axs), gs):
        for k, (ex, col) in enumerate((("CR", "#1f5f8b"), ("PT", "#c4572a"))):
            y = np.arange(len(strat)) + (k - 0.5) * 0.35
            m = [S[g].get(f"{ex}_{s}", {}).get("dlog", [np.nan] * 3) for s in strat]
            ax.errorbar([v[0] for v in m], y, xerr=[[v[0] - v[1] for v in m], [v[2] - v[0] for v in m]], fmt="o",
                        ms=3, color=col, label=ex, lw=0.8)
        ax.axvline(0, color="k", lw=0.5)
        ax.set_yticks(range(len(strat)))
        ax.set_yticklabels(strat)
        ax.invert_yaxis()
        ax.set_title(GLAB[g])
        ax.set_xlabel("log10 J_Drake(s) / J_Drake(A_L)\n(< 0: better than relaxed-only)")
    np.atleast_1d(axs)[0].legend()
    save(fig, "fig5_sequential_paired.png")
    # transition fraction curve (success counts under PT)
    T = load("sequential_summary.json")
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    fr = [0.1, 0.25, 0.5, 0.75, 0.9]
    for g in gs:
        if g not in T:
            continue
        n = T[g]["A_L"]["n"]
        ys = [T[g]["B_H"]["PT"] / n] + [T[g][f"C_{f}"]["PT"] / n for f in fr] + [T[g]["A_L"]["PT"] / n]
        ax.plot([0] + fr + [1], ys, "o-", ms=3, label=GLAB[g])
    ax.set_xlabel("fraction of the 100 iterations spent on M_L (then M_H)\n0 = M_H only, 1 = M_L only")
    ax.set_ylabel("Drake success rate (PT)")
    ax.legend(fontsize=7)
    save(fig, "fig5b_transition_fraction.png")


def fig6_value():
    S = load("value_summary2_CR.json")
    strat = ["rand", "gap", "force", "blr", "lag", "disc", "val1", "val2", "valV", "knap", "orac"]
    gs = [g for g in GROUPS if g in S]
    fig, axs = plt.subplots(1, len(gs), figsize=(2.7 * len(gs), 2.6), sharey=True)
    ms = [1, 2, 3, 5]
    cmap = plt.get_cmap("tab20")
    for ax, g in zip(np.atleast_1d(axs), gs):
        for k, s in enumerate(strat):
            ax.plot(ms, [S[g]["residual"][s][str(m)] for m in ms], "o", ms=2.5, lw=0.9, color=cmap(k),
                    label=s, ls="--" if s in ("disc", "val1", "val2", "valV", "knap") else "-")
        ax.set_title(GLAB[g])
        ax.set_xlabel("M_H stages m (of N = 10)")
        ax.set_ylim(0, 2)
    np.atleast_1d(axs)[0].set_ylabel("median |J_S − J_H| / |J_H − J_L|")
    np.atleast_1d(axs)[-1].legend(fontsize=6, ncol=2)
    save(fig, "fig6_stage_selection.png")
    import glob
    fig, axs = plt.subplots(1, 3, figsize=(9, 2.6))
    for ax, g in zip(axs, ("rotz", "free_rot", "reloc")):
        P1, P2, T_ = [], [], []
        for f in glob.glob(os.path.join(RES, "value", f"{g.split('_')[0]}_*.json")):
            for r in json.load(open(f))["rows"]:
                if "error" not in r and np.isfinite(r["J_H"]):
                    P1.append(r["pred1"])
                    P2.append(r["pred2"])
                    T_.append(r["J_H"] - r["J_L"])
        sl = lambda v: np.sign(v) * np.log10(1 + np.abs(v))  # noqa: E731
        ax.scatter(sl(np.array(T_)), sl(np.array(P1)), s=2, label="first order λᵀδf")
        ax.scatter(sl(np.array(T_)), sl(np.array(P2)), s=2, label="+ ½ δfᵀSδf")
        lim = max(np.abs(sl(np.array(T_))).max(), 1)
        ax.plot([-lim, lim], [-lim, lim], "k", lw=0.5)
        ax.set_xlabel("true J_H − J_L (signed log)")
        ax.set_title(GLAB[g])
    axs[0].set_ylabel("predicted (signed log)")
    axs[0].legend(fontsize=7, markerscale=4)
    save(fig, "fig6b_value_prediction.png")


def fig7_pareto():
    T = load("sequential_summary.json")
    gs = [g for g in GROUPS if g in T]
    fig, axs = plt.subplots(1, len(gs), figsize=(2.8 * len(gs), 2.8), sharey=True)
    for ax, g in zip(np.atleast_1d(axs), gs):
        for s, r in T[g].items():
            ends_H = s.startswith(("B_", "C_", "AC_")) or s == "G_kap"
            ax.scatter(r["wall"], r["PT"] / r["n"], s=14, color="#c4572a" if ends_H else "#1f5f8b")
            ax.annotate(s, (r["wall"], r["PT"] / r["n"]), fontsize=5, xytext=(2, 2), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_title(GLAB[g])
        ax.set_xlabel("median wall-clock per plan [s]")
    np.atleast_1d(axs)[0].set_ylabel("Drake success rate (PT)\nblue: ends on M_L, orange: ends on M_H / κ3000")
    save(fig, "fig7_pareto.png")


if __name__ == "__main__":
    for f in (fig1_ranking, fig2_homotopy, fig3_gradient, fig4_landscape, fig5_sequential, fig6_value, fig7_pareto):
        try:
            f()
        except Exception as e:      # noqa: BLE001
            print("FAILED", f.__name__, type(e).__name__, e)
