"""Figures from results/ (no re-simulation).   ../.venv/bin/python generate_figures.py"""
import glob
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
COL = {"ref": "k", "law": "0.55", "cqdc": "#1f5f8b", "cqdc3000": "#5b9bd5", "exact": "#c4572a",
       "desaxce": "#6a8f3c", "desaxce_k": "#a3c46b", "oneshot": "#7a5a9a", "oneshot_k": "#b49bd0",
       "selective_k": "#d9a441"}
LAB = {"ref": "reference (400 sub-steps)", "law": "law (6)", "cqdc": "CQDC κ100", "cqdc3000": "CQDC κ3000",
       "exact": "Anitescu SOCP", "desaxce": "De Saxcé fixed pt", "desaxce_k": "De Saxcé + κ100",
       "oneshot": "one-shot shift", "oneshot_k": "one-shot + κ100", "selective_k": "selective + κ100"}


def load(n):
    p = os.path.join(RES, n)
    return json.load(open(p)) if os.path.exists(p) else None


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name + ".png"))
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    plt.close(fig)
    print("wrote", name)


def fig1_sweeps():
    b = load("benchmark.json")
    if not b:
        return
    keys = [("g", "gap g [mm]", 1e3), ("D", "tangential travel / step [mm]", 1e3), ("Dn", "normal travel / step [mm]", 1e3),
            ("mu", "μ", 1), ("h", "h [s] (speed fixed 0.136 m/s)", 1), ("kappa", "κ", 1), ("K", "finger stiffness K [N/m]", 1),
            ("k_s", "grasp stiffness k_s [N/m]", 1)]
    fig, axs = plt.subplots(2, 4, figsize=(9.0, 4.4))
    models = ["cqdc", "exact", "desaxce", "desaxce_k", "oneshot"]
    for ax, (k, xl, sc) in zip(axs.ravel(), keys):
        rows = b["sweeps"][k]
        x = np.array([r["params"][k] for r in rows]) * sc
        ax.plot(x, [r["ref"]["Fn"] for r in rows], "-", color=COL["ref"], lw=2.2, label=LAB["ref"])
        ax.plot(x, [r["law"] for r in rows], ":", color=COL["law"], lw=2, label=LAB["law"])
        for m in models:
            y = [r[m].get("Fn", np.nan) for r in rows]
            ax.plot(x, y, "-o", ms=2.5, lw=1, color=COL[m], label=LAB[m])
        if k in ("kappa", "K", "k_s"):
            ax.set_xscale("symlog" if k == "k_s" else "log", **({"linthresh": 100} if k == "k_s" else {}))
        ax.set_xlabel(xl)
        ax.set_ylabel("normal force [N]")
    axs[0, 0].legend(fontsize=6, loc="upper right")
    fig.suptitle("Planar benchmark: fingertip traversing above a held disk (nominal g 10 mm, 13.6 mm/step, h 0.1, μ 1)")
    save(fig, "fig1_planar_sweeps")


def fig2_phase():
    b = load("benchmark.json")
    if not b:
        return
    ph = b["phase"]
    g = sorted({r["params"]["g"] for r in ph})
    D = sorted({r["params"]["D"] for r in ph})
    fig, axs = plt.subplots(1, 3, figsize=(8.4, 2.8), sharey=True)
    for ax, m, title in zip(axs, ["exact", "cqdc", "desaxce"], ["Anitescu SOCP (exact)", "CQDC κ100", "De Saxcé fixed point"]):
        Z = np.full((len(g), len(D)), np.nan)
        for r in ph:
            Z[g.index(r["params"]["g"]), D.index(r["params"]["D"])] = r[m].get("Fn", np.nan)
        im = ax.pcolormesh(1e3 * np.array(D), 1e3 * np.array(g), Z, shading="nearest", cmap="viridis", vmin=0, vmax=40)
        dd = np.linspace(0, 1e3 * max(D), 50)
        ax.plot(dd, dd, "w--", lw=1.2, label="g = μD: edge of strip (5)")
        ax.set_xlim(0, 1e3 * max(D))
        ax.set_ylim(0, 1e3 * max(g))
        ax.set_title(title)
    axs[1].set_xlabel("commanded tangential travel per step D [mm]   (μ = 1)")
    axs[0].set_ylabel("gap g [mm]")
    axs[0].legend(fontsize=6, loc="upper left")
    fig.colorbar(im, ax=axs, label="artificial normal force [N]", shrink=0.9)
    fig.suptitle("Consistency boundary: reference force is 0 everywhere in this plot (no closing motion)", y=1.02)
    fig.savefig(os.path.join(FIG, "fig2_consistency_boundary.png"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "fig2_consistency_boundary.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote fig2_consistency_boundary")


def fig3_allegro():
    a = load("allegro_boundary_layer.json")
    lc = load("law_check.json")
    if not a:
        return
    models = ["cqdc", "exact", "desaxce", "desaxce_exact"]
    names = {"cqdc": "CQDC κ100", "exact": "Anitescu SOCP", "desaxce": "De Saxcé + κ100", "desaxce_exact": "De Saxcé exact"}
    fig, axs = plt.subplots(1, 3, figsize=(8.6, 2.7))
    lifted = [r for r in a["step"] if r["lifted"]]
    axs[0].boxplot([[r[m]["F"] for r in lifted] for m in models], showfliers=False)
    axs[0].set_xticks(range(1, len(models) + 1), [names[m] for m in models], rotation=20, fontsize=6)
    axs[0].set_ylabel("force on object from lifted finger [N]")
    axs[0].set_title(f"(a) {len(lifted)} lifted steps (Drake force = 0)")
    axs[1].boxplot([[r[m]["rot_err_deg"] for r in lifted] for m in models], showfliers=False)
    axs[1].set_xticks(range(1, len(models) + 1), [names[m] for m in models], rotation=20, fontsize=6)
    axs[1].set_ylabel("one-step object rotation error vs Drake [deg]")
    axs[1].set_title("(b) one-step prediction, lifted steps")
    if lc:
        F = np.array([o["F"] for o in lc])
        axs[2].scatter([max(-o["margin"], 0) * 1e3 for o in lc], F, s=6, c=COL["exact"], label="exact SOCP")
        axs[2].scatter([max(-o["margin"], 0) * 1e3 for o in lc], [o["law_fd"] for o in lc], s=6, marker="x",
                       c="k", label="law, local stiffness")
        axs[2].set_xlabel("μ|D_t| − φ − D_n  (leave-one-out) [mm]")
        axs[2].set_ylabel("normal force [N]")
        axs[2].set_title("(c) boundary-layer law, Allegro")
        axs[2].legend(fontsize=6)
    save(fig, "fig3_allegro_boundary_layer")


def fig4_phase5():
    files = glob.glob(os.path.join(RES, "phase5", "*.json"))
    if not files:
        return
    res = [json.load(open(f)) for f in files]
    variants = ["B0", "B1", "K0", "F1", "F3", "F2", "F4", "B0t", "B1t", "K0t", "F1t", "F3t", "F2t", "F4t", "G3t", "G4t"]
    inits = ["oracle_raw", "zero", "oracle", "oracle_noise", "pin"]
    M = np.full((len(inits), len(variants)), np.nan)
    for j, v in enumerate(variants):
        for i, ini in enumerate(inits):
            rows = [x for r in res if r["variant"] == v for x in r["rows"] if x["init"] == ini]
            if rows:
                M[i, j] = sum(bool(x.get("drake", {}).get("gait", False)) for x in rows)
    fig, ax = plt.subplots(figsize=(7.6, 2.4))
    im = ax.imshow(M, cmap="Greens", vmin=0, vmax=16)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{int(M[i, j])}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(len(variants)), variants)
    ax.set_yticks(range(len(inits)), inits)
    ax.set_title("Drake-executed gaits out of 16 relocation tasks (open loop)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    save(fig, "fig4_phase5_gaits")


def fig5_pareto():
    """Task A gaits from zero (t objective, open loop) vs Task B outcome (closed loop, 365 deg without drop).
    A dropped ball is often flung and spun, so 'rotation before drop' is not well defined from the logs; we plot
    the binary outcome."""
    pts = []
    for vn in ["B0", "B1", "K0", "K1", "F1", "F2", "F3", "F4"]:
        fa = glob.glob(os.path.join(RES, "phase5", f"*_{vn}t.json"))
        fb = os.path.join(RES, "phase6", f"B_{vn}.json")
        if not fa or not os.path.exists(fb):
            continue
        rows = [x for f in fa for x in json.load(open(f))["rows"] if x["init"] == "zero"]
        b = json.load(open(fb))
        if "error" in b:
            continue
        ok = (not b["dropped"]) and b["rotation_deg"] >= 360.0
        pts.append((vn, sum(bool(x.get("drake", {}).get("gait", False)) for x in rows), ok))
    fig, ax = plt.subplots(figsize=(4.6, 2.0))
    off = {}
    for vn, ga, ok in pts:
        y = 1.0 if ok else 0.0
        k = (ga, y)
        dy = 0.12 * off.get(k, 0)
        off[k] = off.get(k, 0) + 1
        c = "#c4572a" if vn.startswith("F") else ("#1f5f8b" if vn.startswith("B") else "#7a7a7a")
        ax.scatter(ga, y + dy, s=40, color=c, marker="o" if ok else "x", zorder=3)
        ax.annotate(vn, (ga, y + dy), textcoords="offset points", xytext=(5, -2), fontsize=7)
    ax.set_yticks([0, 1], ["dropped", "365° held"])
    ax.set_ylim(-0.4, 1.6)
    ax.set_xlim(-0.8, 16)
    ax.set_xlabel("Task A: Drake gaits from zero init (/16)")
    ax.set_ylabel("Task B")
    ax.set_title("No setting does both.  B qsim, K qsim Kp 30, F corrected", fontsize=8)
    save(fig, "fig5_pareto")


def fig6_closed_loop():
    p = os.path.join(RES, "phase7_summary.json")
    if not os.path.exists(p):
        return
    S = json.load(open(p))
    forms = ["R0", "R1", "R2", "R3", "R4", "R5", "R6"]
    lab_ = ["receding", "deadline", "shrinking", "time-ref", "progress", "terminal", "commit"]
    g = [S.get(f"B1t/{f}", {}).get("success_gait", 0) for f in forms]
    sl = [S.get(f"B1t/{f}", {}).get("success_sliding", 0) for f in forms]
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    x = np.arange(len(forms))
    ax.bar(x, g, color="#2e7d32", label="done by a gait")
    ax.bar(x, sl, bottom=g, color="#9ccc65", label="done by sliding")
    ax.set_xticks(x, [f"{a}\n{b}" for a, b in zip(forms, lab_)])
    ax.set_ylabel("relocation tasks done (/16)")
    ax.set_ylim(0, 16)
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("Closed loop in Drake, model fixed (qsim κ3000, V6)", fontsize=8)
    save(fig, "fig6_closed_loop")


if __name__ == "__main__":
    fig1_sweeps()
    fig2_phase()
    fig3_allegro()
    fig4_phase5()
    fig5_pareto()
    fig6_closed_loop()
