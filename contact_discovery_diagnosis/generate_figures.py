"""Figures from results/*.json (no re-simulation). ../.venv/bin/python generate_figures.py"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
C1, C2, C3, C4 = "#1f5f8b", "#c4572a", "#6a8f3c", "#7a5a9a"


def load(n):
    p = os.path.join(RES, n)
    return json.load(open(p)) if os.path.exists(p) else None


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name + ".png"))
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    plt.close(fig)
    print("wrote", name)


def fig_force_floor():
    g = load("gradient_analysis.json")
    if not g:
        return
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for k, c in zip([100, 300, 1000, 3000, 10000], [C1, C2, C3, C4, "0.4"]):
        r = sorted([x for x in g if x["kappa"] == k and x["h"] == 0.1 and x["tol"] == 0.025 and x["finger"] == 0],
                   key=lambda x: x["gap"])
        ax.semilogy([1e3 * x["gap"] for x in r], [max(x["F"], 1e-3) for x in r], "-o", ms=2, color=c, label=f"κ={k}")
    ax.axhline(0.5, ls=":", color="k", lw=0.8)
    ax.set(xlabel="fingertip gap [mm] (static, no tangential motion)", ylabel="qsim contact force [N]",
           title="Log-barrier force at a distance")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig1_force_floor")


def fig_anitescu():
    a = load("anitescu_test.json")
    if not a:
        return
    fig, axs = plt.subplots(1, 2, figsize=(7, 2.7), sharey=True)
    for ax, f in zip(axs, (0, 3)):
        for g, c in zip([2, 5, 10, 15, 20], [C1, C2, C3, C4, "0.4"]):
            r = sorted([x for x in a if x["mu"] == 1.0 and x["finger"] == f and x["gap_mm"] == g and x["mode"] == "exact"],
                       key=lambda x: x["dt_mm"])
            ax.plot([x["dt_mm"] for x in r], [x["F"] for x in r], "-o", ms=2.5, color=c, label=f"gap {g} mm")
            ax.axvline(g / 1.0, color=c, ls=":", lw=0.7)
        ax.set(xlabel="tangential tip displacement in one step [mm]", title=["index", "thumb"][f // 3])
    axs[0].set_ylabel("force from separated tip [N]")
    fig.suptitle("Anitescu boundary layer, unsmoothed CQDC (exact SOCP), μ = 1, h = 0.1 s; dotted: Δt = gap/μ",
                 fontsize=9)
    axs[0].legend(frameon=False, fontsize=7)
    save(fig, "fig2_anitescu_boundary_layer")


def fig_objective():
    o = load("objective_analysis.json")
    if not o:
        return
    trajs = ["oracle", "pinned_O1", "base_O1", "hold", "hover", "slide"]
    fig, axs = plt.subplots(1, 2, figsize=(7, 2.7), sharey=True)
    for ax, k in zip(axs, (100.0, 3000.0)):
        for i, fn in enumerate(["index", "middle", "ring", "thumb"]):
            vals = []
            for t in trajs:
                r = [x for x in o if x["kappa"] == k and x["traj"] == t and x["name"].startswith(f"demo_{fn}_")]
                vals.append(r[0]["costs"]["O1"]["total"] if r and r[0]["costs"]["O1"] else np.nan)
            ax.bar(np.arange(len(trajs)) + 0.2 * i - 0.3, vals, 0.2, label=fn, color=[C1, C2, C3, C4][i])
        ax.set_yscale("log")
        ax.set_xticks(range(len(trajs)), ["oracle\ngait", "pinned\ngait", "DDP\noptimum", "hold", "hover", "slide"])
        ax.set_title(f"κ = {k:g}, h = 0.1 s")
    axs[0].set_ylabel("planning objective J (O1)")
    axs[0].legend(frameon=False, fontsize=7)
    save(fig, "fig3_objective_autopsy")


def fig_discretization():
    d = load("discretization_analysis.json")
    if not d:
        return
    hs = [0.1, 0.05, 0.025, 0.02, 0.01]
    fig, axs = plt.subplots(1, 3, figsize=(8.5, 2.6))
    for k, c in ((100.0, C1), (3000.0, C2)):
        fs, jo, jp, jz, gd = [], [], [], [], []
        for h in hs:
            rr = [r for r in d if r["kappa"] == k and r["h"] == h and r["rescale"]]
            o = [r for r in rr if r["sol"] == "oracle"]
            fl = [r["qsim"].get("force_when_lifted") for r in o if r["qsim"].get("force_when_lifted") is not None]
            fs.append(np.median(fl) if fl else np.nan)
            jo.append(np.median([r["J"] for r in o if r["J"] is not None]))
            jp.append(np.median([r["J"] for r in rr if r["sol"] == "pinned" and r["J"] is not None]))
            jz.append(np.median([r["J"] for r in rr if r["sol"] == "zero" and r["J"] is not None]))
            gd.append(sum(bool(r["drake"].get("gait")) for r in rr if r["sol"] == "zero"))
        axs[0].loglog(hs, fs, "-o", color=c, label=f"κ={k:g}")
        axs[1].loglog(hs, jo, "-o", color=c, label=f"oracle, κ={k:g}")
        axs[1].loglog(hs, jp, "--s", color=c, label=f"pinned gait, κ={k:g}")
        axs[1].loglog(hs, jz, ":^", color=c, label=f"DDP from zero, κ={k:g}")
        axs[2].plot(hs, gd, "-o", color=c, label=f"κ={k:g}")
    axs[0].set(xlabel="planner step h [s]", ylabel="force from separated tip [N]", title="oracle gait in qsim")
    axs[1].set(xlabel="planner step h [s]", ylabel="J (rescaled O1), median of 4")
    axs[2].set(xlabel="planner step h [s]", ylabel="Drake gaits / 4", title="DDP from zero inputs", xscale="log")
    axs[0].legend(frameon=False, fontsize=7)
    axs[1].legend(frameon=False, fontsize=6)
    save(fig, "fig4_discretization")


def fig_landscape():
    L = load("landscape_analysis.json")
    if not L:
        return
    gaps = sorted(set(r["gap_mm"] for r in L["grid"]))
    dazs = sorted(set(r["daz_deg"] for r in L["grid"]))
    fig, axs = plt.subplots(2, 2, figsize=(7, 5.4))
    for i, nm in enumerate(["demo_index_d+25_t200_g10", "demo_thumb_d+25_t200_g10"]):
        for j, kk in enumerate(["k100", "k3000"]):
            ax = axs[i, j]
            Z = np.full((len(gaps), len(dazs)), np.nan)
            for r in L["grid"]:
                if r["name"] != nm or "cost" not in r[kk]:
                    continue
                Z[gaps.index(r["gap_mm"]), dazs.index(r["daz_deg"])] = r[kk]["cost"]["total"]
                dr = r["k100"].get("drake", {}) if kk == "k100" else r[kk].get("drake", {})
                if dr.get("gait"):
                    ax.text(dazs.index(r["daz_deg"]), gaps.index(r["gap_mm"]), "G", ha="center", va="center",
                            color="w", fontsize=7, weight="bold")
            im = ax.imshow(np.log10(Z), origin="lower", aspect="auto", cmap="viridis")
            ax.set_xticks(range(len(dazs)), dazs)
            ax.set_yticks(range(len(gaps)), [f"{g:g}" for g in gaps])
            ax.set(xlabel="relocation Δaz [deg]", ylabel="lift gap [mm]",
                   title=f"{nm.split('_')[1]}, κ = {kk[1:]}  (G = Drake gait)")
            fig.colorbar(im, ax=ax, label="log10 J")
    save(fig, "fig5_landscape")


def fig_ddp():
    d = load("ddp_diagnostics.json")
    if not d:
        return
    fig, axs = plt.subplots(1, 2, figsize=(7, 2.6))
    for k, ls in ((100.0, "-"), (3000.0, "--")):
        for fn, c in zip(["index", "middle", "ring", "thumb"], [C1, C2, C3, C4]):
            r = sorted([x for x in d if x["kappa"] == k and x["kind"] == "ddp" and x["name"].startswith(f"demo_{fn}_")],
                       key=lambda x: x["it"])
            it = [x["it"] for x in r]
            axs[0].semilogy(it, [x["J"] for x in r], ls, marker="o", ms=2.5, color=c, label=f"{fn} κ={k:g}")
            axs[1].plot(it, [x["qsim"].get("max_gap_mm", np.nan) for x in r], ls, marker="o", ms=2.5, color=c)
            for x in r:
                if x.get("drake", {}).get("gait"):
                    axs[1].plot(x["it"], x["qsim"]["max_gap_mm"], "*", color=c, ms=8)
    axs[0].set(xlabel="box-DDP iteration (from oracle)", ylabel="J (O1)")
    axs[1].set(xlabel="box-DDP iteration (from oracle)", ylabel="max lift gap [mm]", title="★ = Drake gait")
    axs[0].legend(frameon=False, fontsize=6, ncol=2)
    save(fig, "fig6_ddp_iterations")


def fig_long():
    t = load("task_definitions.json")
    if not t:
        return
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    for r, c in zip(t["long_rotation"], [C1, C2, C3, C4, "0.4", "0.7"]):
        if "error" in r:
            continue
        y = np.array(r["yaw_deg"])
        ax.plot(0.1 * np.arange(len(y)), y, color=c, label=r["plant"])
    tt = np.linspace(0, 22, 50)
    ax.plot(tt, np.degrees(0.29 * tt), "k:", lw=0.8, label="reference")
    fc = [r["theta_max_deg"] for r in t["fixed_contact"] if r["offset_mm"] == [0.0, 0.0, 0.0] and r["sign"] == 1]
    if fc:
        ax.axhline(fc[0], color="k", lw=0.6, ls="--")
        ax.text(0.5, fc[0] + 5, "fixed-contact limit", fontsize=7)
    ax.set(xlabel="time [s]", ylabel="unwrapped object yaw [deg]", title="unmodified CI-MPC, 365° commanded",
           ylim=(-60, 430))
    ax.legend(frameon=False, fontsize=6)
    save(fig, "fig7_long_rotation")


def fig_corrections():
    c = load("closed_loop_evaluation.json")
    if not c:
        return
    vs = ["V0", "V1", "V2", "V3", "V4", "V5", "V6"]
    keys = [("held", "held"), ("released", "release"), ("recontact", "recontact"), ("gait", "gait")]
    fig, ax = plt.subplots(figsize=(5.5, 2.7))
    for i, (k, lab) in enumerate(keys):
        vals = [sum(bool(r.get("drake", {}).get(k)) for r in c if r["variant"] == v and not r.get("closed_loop")) for v in vs]
        ax.bar(np.arange(len(vs)) + 0.2 * i - 0.3, vals, 0.2, label=lab, color=[C1, C2, C3, C4][i])
    ax.set_xticks(range(len(vs)), ["V0\nbaseline", "V1\nκ3000", "V2\nh0.05", "V3\nκ+h", "V4\nκ+h+term", "V5\nterm", "V6\nκ+term"])
    ax.set(ylabel="Drake outcomes (of 16 tasks)", title="Task A family, DDP from zero inputs")
    ax.legend(frameon=False, fontsize=7, ncol=4)
    save(fig, "fig8_corrections")


if __name__ == "__main__":
    for fn in (fig_force_floor, fig_anitescu, fig_objective, fig_discretization, fig_landscape, fig_ddp, fig_long,
               fig_corrections):
        try:
            fn()
        except Exception as ex:      # noqa: BLE001
            print("FAILED", fn.__name__, repr(ex))
