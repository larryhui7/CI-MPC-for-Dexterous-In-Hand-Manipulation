"""All figures from saved results (no recomputation). Static PNGs, light surface, validated default palette
slots 1-4 (dataviz reference palette), recessive grid, direct labels where there are <= 4 series.

fig01  Gate 1: twin divergence at 1 s by contact condition (all systems)
fig02  Gate 1: momentum 1/e time vs contact condition (hinge: I/b reference)
fig03  Gate 2: 1 s prediction error, CQDC vs MCQDC (smoothed / exact / smaller h), by regime
fig04  Gamma variants on unconstrained / single-contact hinge (Phase 6)
fig05  Gamma spectrum over settled states (Prop. 3)
fig06  Validity criterion ROC, held-out Free systems (Phase 7)
fig07  Energy change vs Prop. 4/5 bound
fig08  Closed loop RotZ: paired RMS differences (A->F, Ab->F, Q0->F) by task, contact controller
fig09  Closed loop traces: spin-and-stop, b = 5e-5, contact vs pd controller
fig10  Seeds: RMS error spread per task / planner
fig11  Free sphere / supported sphere closed loop
fig12  Computation per step and per solve
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402

FIG = C.FIGURES
os.makedirs(FIG, exist_ok=True)
S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
PL = {"A": S[0], "Ab": S[1], "Q0": S[2], "F": S[3]}
TXT, TXT2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
                     "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False})
R = C.RESULTS


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    print("wrote", name)


def pairs():
    return pd.read_csv(os.path.join(R, "pairs_rows.csv"))


ORDER = ["none", "single", "two", "four_loose", "four_firm", "free_loose", "free_nom", "free_firm",
         "sup_none", "sup_touch", "sup_loose", "sup_nom"]


def fig01():
    d = pairs()
    d = d[(d.t == 1.0) & (d.set == "pairs") & (d.nu0_norm > 0)]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    systems = ["rotz", "rotz_rod", "free", "free_rod", "supported"]
    labels = []
    xs = 0
    for i, s in enumerate(systems):
        for c in ORDER:
            g = d[(d.system == s) & (d.contact == c)]
            if not len(g):
                continue
            y = np.maximum(g.div_rot_deg, 1e-3)
            ax.scatter(np.full(len(y), xs) + np.random.default_rng(0).uniform(-.2, .2, len(y)), y, s=10,
                       color=S[i], alpha=.7, linewidths=0)
            labels.append((xs, f"{s}\n{c}"))
            xs += 1
        xs += 0.6
    ax.set_yscale("log")
    ax.axhline(1, color=TXT2, lw=1, ls="--")
    ax.text(xs - 0.5, 1.15, "1°", color=TXT2, ha="right")
    ax.set_xticks([p for p, _ in labels])
    ax.set_xticklabels([lab.split("\n")[1] for _, lab in labels], rotation=60, ha="right", fontsize=7)
    for i, s in enumerate(systems):
        px = [p for p, lab in labels if lab.startswith(s + "\n")]
        if px:
            ax.text(np.mean(px), 2e3, s, color=TXT, ha="center", fontsize=8)
            ax.plot([min(px) - .3, max(px) + .3], [1.2e3] * 2, color=S[i], lw=2)
    ax.set_ylim(1e-3, 5e3)
    ax.set_ylabel("Drake twin divergence at 1 s [deg]\n(same configuration, different ν₀)")
    ax.set_title("When does object momentum change the outcome? (all ν₀ ≠ 0, all dampings)", fontsize=9)
    save(fig, "fig01_twin_divergence.png")


def fig02():
    d = pairs()
    d = d[(d.t == 1.0) & (d.set == "pairs") & (d.nu0_norm > 0) & d.system.isin(["rotz", "rotz_rod"])]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    I = {"rotz": 6.4e-5, "rotz_rod": 1.7333e-4}
    for i, c in enumerate(["none", "single", "two", "four_loose"]):
        g = d[(d.system == "rotz") & (d.contact == c)].groupby("damping").t_e.median()
        ax.plot(g.index, np.maximum(g.values, 1e-3), "o-", color=S[i], ms=4)
        ax.text(g.index[0] * 0.8, max(g.values[0], 1e-3), c, color=TXT, ha="right", va="center", fontsize=8)
    b = np.logspace(np.log10(5e-5), np.log10(0.5), 20)
    ax.plot(b, np.minimum(I["rotz"] / b, 1.0), color=TXT2, lw=1, ls="--")
    ax.text(3e-4, 0.35, "I/b (no contact)", color=TXT2, fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-5, 1)
    ax.set_xlabel("hinge damping b [N m s/rad]")
    ax.set_ylabel("momentum 1/e time t_e [s] (median)")
    ax.set_title("RotZ sphere: any loaded finger removes momentum in ≤ 4 ms", fontsize=9)
    save(fig, "fig02_momentum_time.png")


def fig03():
    d = pairs()
    d = d[(d.t == 1.0) & (d.nu0_norm > 0) & (d.set == "pairs")]
    d["regime"] = np.where(d.contact.isin(["none", "sup_none"]), "no contact",
                           np.where(d.contact.isin(["single", "sup_touch"]), "unilateral / touching", "grasped"))
    models = [("cqdc", "CQDC"), ("mcqdc", "MCQDC κ100"), ("mcqdc_x", "MCQDC exact"), ("mcqdc_h025", "MCQDC h=0.025")]
    fig, axs = plt.subplots(1, 3, figsize=(8, 3), sharey=True)
    for ax, reg in zip(axs, ["no contact", "unilateral / touching", "grasped"]):
        g = d[d.regime == reg]
        for j, (m, lab) in enumerate(models):
            v = g[f"err_rot_{m}"].dropna()
            q = np.percentile(v, [25, 50, 75, 90]) if len(v) else [np.nan] * 4
            ax.plot([j, j], [max(q[0], 1e-3), max(q[3], 1e-3)], color=S[j], lw=2)
            ax.plot(j, max(q[1], 1e-3), "o", color=S[j], ms=7)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([lab for _, lab in models], rotation=40, ha="right", fontsize=7)
        ax.set_yscale("log")
        ax.set_title(f"{reg} (n={len(g)})", fontsize=8)
    axs[0].set_ylabel("1 s rotation error vs Drake [deg]\n(dot median, bar 25–90 %)")
    save(fig, "fig03_prediction_error.png")


def fig04():
    p = os.path.join(R, "gamma_variants.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    gs = [c for c in d.columns if c.startswith("g")]
    gv = [float(c[1:]) for c in gs]
    fig, ax = plt.subplots(figsize=(5, 3))
    for i, (s, c) in enumerate([("rotz", "none"), ("rotz_rod", "none"), ("rotz", "single"), ("rotz_rod", "single")]):
        g = d[(d.system == s) & (d.contact == c) & (d.b <= 5e-3)]
        e = [float((g[col] - g.truth_deg).abs().median()) for col in gs]
        ax.plot(gv, np.maximum(e, 1e-3), "o-", color=S[i], ms=4)
        ax.text(1.02, max(e[-1], 1e-3), f"{s}/{c}", color=TXT, fontsize=7, va="center")
    ax.set_yscale("log")
    ax.set_xlim(-0.05, 1.3)
    ax.set_xlabel("retention Γ (scalar), Q_u = I + hb;  Γ = 1 is backward Euler (MCQDC)")
    ax.set_ylabel("median 1 s yaw error [deg] (b ≤ 5e-3)")
    ax.set_title("Physically derived Γ = 1 is best where momentum matters;\ncontact errors are Γ-independent", fontsize=9)
    save(fig, "fig04_gamma_variants.png")


def fig05():
    d = json.load(open(os.path.join(R, "momentum_retention.json")))["retention"]
    d = pd.DataFrame(d)
    fig, ax = plt.subplots(figsize=(6, 3))
    cats = [c for c in ORDER if c in set(d.contact)]
    for i, c in enumerate(cats):
        g = d[d.contact == c]
        ax.scatter(np.full(len(g), i) + np.random.default_rng(1).uniform(-.2, .2, len(g)), np.maximum(g.rho, 1e-6),
                   s=12, color=S[0], alpha=.7, linewidths=0)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats, rotation=45, ha="right", fontsize=7)
    ax.set_yscale("log")
    ax.axhline(1, color=TXT2, lw=1, ls="--")
    ax.set_ylabel("ρ(Γ), Γ = ∂ν⁺/∂ν at settled state")
    ax.set_title(f"Retention operator spectrum, {len(d)} Drake-settled states (all eigenvalues real, ∈ [0, 1])",
                 fontsize=9)
    save(fig, "fig05_gamma_spectrum.png")


def fig06():
    d = pd.read_csv(os.path.join(R, "validity_eval.csv"))
    test = ~d.system.str.startswith("rotz")
    y = d.truth[test].values
    scores = {"ρ(Γ)·|ν₀| (model, contact-aware)": (d.k10000_rho * d.nu0_norm)[test],
              "fixed-mode linear Δq(1 s)": (d.k10000_lin_rot + d.k10000_lin_tr)[test],
              "|ν₀| / χ (contact-blind)": (d.nu0_norm / np.maximum(d.chi, 1e-9))[test],
              "− loaded contacts": (-d.k100_nload + 1e-3 * d.nu0_norm)[test]}
    fig, ax = plt.subplots(figsize=(4.6, 4))
    for i, (lab, s) in enumerate(scores.items()):
        s = np.nan_to_num(np.asarray(s, float), nan=1e9, posinf=1e9)
        th = np.unique(s)[::-1]
        tpr = [np.mean(s[y] >= t) for t in th]
        fpr = [np.mean(s[~y] >= t) for t in th]
        auc = np.mean(s[y][:, None] > s[~y][None, :]) + 0.5 * np.mean(s[y][:, None] == s[~y][None, :])
        ax.plot([0] + fpr, [0] + tpr, color=S[i], label=f"{lab}  AUC {auc:.2f}")
    ax.plot([0, 1], [0, 1], color="#cccccc", lw=1)
    ax.set_xlabel("false-positive rate")
    ax.set_ylabel("true-positive rate")
    ax.set_title(f"Held-out Free systems: does momentum change the 1 s outcome?\n(n={test.sum()}, "
                 f"{int(y.sum())} positive; thresholds fit on RotZ)", fontsize=8)
    ax.legend(fontsize=7, loc="lower right")
    save(fig, "fig06_validity_roc.png")


def fig07():
    d = json.load(open(os.path.join(R, "momentum_retention.json")))
    rows = [dict(r, system=k[7:]) for k, v in d.items() if k.startswith("energy_") for r in v]
    d = pd.DataFrame(rows)
    d["kap"] = d.kappa.fillna(0)
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for ax, st in zip(axs, ["touch", "settled"]):
        for i, k in enumerate([0, 100.0, 1000.0]):
            g = d[(d.start == st) & (d.kap == k)]
            ax.scatter(g.bound, g.dE, s=10, color=S[i], alpha=.7, linewidths=0,
                       label="exact" if k == 0 else f"κ = {k:g}")
        lim = max(d.bound.max(), 0.1)
        ax.plot([0, lim], [0, lim], color=TXT2, lw=1, ls="--")
        ax.axhline(0, color="#cccccc", lw=1)
        ax.set_xscale("symlog", linthresh=1e-2)
        ax.set_xlabel("bound 2n_c/κ + Σλ_n·max(−φ,0)/(μh) [J]")
        ax.set_title("touching start (φ ≥ 0)" if st == "touch" else "Drake-settled start (penetrating)", fontsize=8)
    axs[0].set_ylabel("one-step energy change ΔE [J]")
    axs[0].legend(fontsize=7)
    save(fig, "fig07_energy_bound.png")


def cl():
    import analyze_closed_loop as A
    return A.load("rotz")


def fig08():
    d = cl()
    d = d[d.error.isna() & (d.seed == 0) & (d.inertia_scale == 1.0) & (d.controller == "contact")]
    keys = ["system", "task", "b"]
    tasks = ["track", "fast15", "spinstop", "reversal", "catch", "impulse"]
    fig, axs = plt.subplots(1, 3, figsize=(9, 3.2), sharey=True)
    for ax, (a, b) in zip(axs, [("A", "F"), ("Ab", "F"), ("Q0", "F")]):
        for i, task in enumerate(tasks):
            g = d[d.task == task]
            pa = g[g.planner == a].set_index(keys).rms_err_deg
            pb = g[g.planner == b].set_index(keys).rms_err_deg
            j = pd.concat([pa.rename("a"), pb.rename("b")], axis=1).dropna()
            diff = j.b - j.a
            low = j.index.get_level_values("b") <= 5e-4
            ax.scatter(np.full(len(diff), i) + np.random.default_rng(2).uniform(-.15, .15, len(diff)), diff,
                       s=14, c=np.where(low, S[3], S[0]), linewidths=0)
        ax.axhline(0, color=TXT2, lw=1)
        ax.set_xticks(range(len(tasks)))
        ax.set_xticklabels(tasks, rotation=40, ha="right", fontsize=7)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_title(f"{a} → {b}", fontsize=9)
    axs[0].set_ylabel("paired Δ RMS yaw error [deg]\n(< 0: momentum planner better)")
    axs[2].text(5.4, 30, "b ≤ 5e-4", color=TXT, fontsize=7)
    axs[2].scatter([5.25], [30], color=S[3], s=14)
    axs[2].text(5.4, 12, "b ≥ 5e-3", color=TXT, fontsize=7)
    axs[2].scatter([5.25], [12], color=S[0], s=14)
    fig.suptitle("Closed loop, RotZ sphere + rod, contact controller (A: repo CQDC; Ab: damper matched; "
                 "Q0: physical mass; F: MCQDC)", fontsize=8)
    save(fig, "fig08_closed_loop_paired.png")


def fig09():
    d = cl()
    d = d[d.error.isna() & (d.seed == 0) & (d.inertia_scale == 1.0) & (d.system == "rotz") & (d.task == "spinstop")
          & (d.b == 5e-5)]
    if not len(d):
        return
    fig, axs = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
    for ax, ctrl in zip(axs, ["contact", "pd"]):
        for pl in ("A", "Ab", "Q0", "F"):
            r = d[(d.controller == ctrl) & (d.planner == pl)]
            if not len(r):
                continue
            z = np.load(os.path.join(C.TRAJ, "closed_loop", r.iloc[0].hash + ".npz"))
            ax.plot(z["t"], np.degrees(z["yaw"] - z["yaw"][0]), color=PL[pl], lw=1.5)
            ax.text(z["t"][-1] + 0.05, np.degrees(z["yaw"][-1] - z["yaw"][0]), pl, color=TXT, fontsize=7,
                    va="center")
        z0 = z
        ax.plot(z0["t"], np.degrees(z0["yref"] - z0["yaw"][0]), color=TXT2, lw=1, ls="--")
        ax.set_xlabel("t [s]")
        ax.set_title(f"spin-and-stop 90°, b = 5e-5, {ctrl} controller", fontsize=8)
    axs[0].set_ylabel("object yaw [deg] (dashed: reference)")
    save(fig, "fig09_spinstop_traces.png")


def fig10():
    d = cl()
    d = d[d.error.isna() & (d.seed > 0)]
    if not len(d):
        return
    tasks = [t for t in ["track", "fast15", "spinstop", "reversal"] if t in set(d.task)]
    bs = sorted(d.b.unique())
    fig, axs = plt.subplots(1, len(bs), figsize=(3 * len(bs), 3), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, b in zip(axs, bs):
        for i, task in enumerate(tasks):
            for j, pl in enumerate(["A", "Ab", "Q0", "F"]):
                v = d[(d.b == b) & (d.task == task) & (d.planner == pl)].rms_err_deg
                x = i + (j - 1.5) * 0.18
                ax.scatter(np.full(len(v), x), v, s=9, color=PL[pl], linewidths=0)
                if len(v):
                    ax.plot([x - .07, x + .07], [v.median()] * 2, color=TXT, lw=1)
        ax.set_xticks(range(len(tasks)))
        ax.set_xticklabels(tasks, fontsize=7)
        ax.set_yscale("log")
        ax.set_title(f"b = {b:g}", fontsize=8)
    axs[0].set_ylabel("RMS yaw error [deg] (6 seeds, line = median)")
    for j, pl in enumerate(["A", "Ab", "Q0", "F"]):
        axs[-1].scatter([], [], color=PL[pl], s=12, label=pl)
    axs[-1].legend(fontsize=7, loc="upper right")
    save(fig, "fig10_seeds.png")


def fig11():
    import analyze_closed_loop as A
    d = A.load("free")
    if not len(d) or "rms_orient_err_deg" not in d:
        return
    d = d[d.error.isna() & (d.seed == 0)]
    systems = [s for s in ("free", "supported", "free_rod") if s in set(d.system)]
    fig, axs = plt.subplots(1, len(systems), figsize=(3.6 * len(systems), 3.2), sharey=True)
    axs = np.atleast_1d(axs)
    tasks = ["track", "fast", "catch", "impulse", "push"]
    for ax, s in zip(axs, systems):
        g = d[(d.system == s) & (d.controller == "contact")]
        for i, task in enumerate(tasks):
            for j, pl in enumerate(["A", "Q0", "F"]):
                r = g[(g.task == task) & (g.planner == pl)]
                x = i + (j - 1) * 0.22
                for _, rr in r.iterrows():
                    ax.scatter(x, rr.rms_orient_err_deg, s=18, color=PL[pl],
                               marker="x" if rr.dropped else "o", linewidths=1.2 if rr.dropped else 0)
        ax.set_xticks(range(len(tasks)))
        ax.set_xticklabels(tasks, fontsize=7)
        ax.set_yscale("log")
        ax.set_title(f"{s}, contact controller (× = dropped)", fontsize=8)
    axs[0].set_ylabel("RMS orientation error [deg] (β ∈ {0, 1})")
    for pl in ("A", "Q0", "F"):
        axs[-1].scatter([], [], color=PL[pl], s=12, label=pl)
    axs[-1].legend(fontsize=7)
    save(fig, "fig11_free_closed_loop.png")


def fig12():
    p = os.path.join(R, "computational.json")
    if not os.path.exists(p):
        return
    d = json.load(open(p))
    systems = [s for s in ("rotz", "rotz_rod", "free", "free_rod") if s in d]
    fig, axs = plt.subplots(1, 2, figsize=(8, 3))
    for j, kind in enumerate(("cqdc", "mcqdc")):
        g = [d[s][kind]["step"]["grad_med_ms"] for s in systems]
        axs[0].bar(np.arange(len(systems)) + (j - .5) * 0.38, g, 0.36, color=S[j], label=kind.upper())
        m = [d[s][kind]["mpc"]["solve_med_s"] for s in systems]
        axs[1].bar(np.arange(len(systems)) + (j - .5) * 0.38, m, 0.36, color=S[j], label=kind.upper())
    for ax, lab in zip(axs, ("forward + gradient per step [ms]", "MPC solve, 20 iterations, N = 10 [s]")):
        ax.set_xticks(range(len(systems)))
        ax.set_xticklabels(systems, fontsize=8)
        ax.set_ylabel(lab)
        ax.grid(axis="x", visible=False)
    axs[0].legend(fontsize=7)
    save(fig, "fig12_computation.png")


if __name__ == "__main__":
    for f in (fig01, fig02, fig03, fig04, fig05, fig06, fig07, fig08, fig09, fig10, fig11, fig12):
        try:
            f()
        except Exception as ex:  # noqa: BLE001
            print("FAILED", f.__name__, repr(ex)[:200])
