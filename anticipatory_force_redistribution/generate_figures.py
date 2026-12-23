"""Figures for the research assessment (figures/*.png). Reads results/*.json.

  ../.venv/bin/python generate_figures.py
"""
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import evaluate as ev
import force_identification as fi
import static_feasibility as sf

RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
INK, MUTED = "#202124", "#5f6368"
COL = {"pd": "#d93025", "ffr": "#f29900", "gc": "#1a73e8", "opt": "#188038", "ramp": "#9334e6", "wait": "#5f6368"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})


def save(fig, name):
    fig.tight_layout()
    p = os.path.join(FIG, name)
    fig.savefig(p, dpi=200)
    plt.close(fig)
    print("saved", p)


def fig_ident():
    fits = ev.load(os.path.join("ident", "fits.json"))
    raw = ev.load(os.path.join("ident", "raw.json"))
    if not fits:
        return
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.0))
    show = [("base", "torque control, 100 Hz, k_f 0.5"), ("rate1k", "torque control, 1 kHz"), ("kf0", "100 Hz, no force feedback"),
            ("pd", "PD hold, open-loop feed-forward"), ("lag20ms", "+ 20 ms actuator lag"), ("delay10ms", "+ 10 ms delay")]
    cols = ["#1a73e8", "#188038", "#5f6368", "#d93025", "#9334e6", "#f29900"]
    for (cn, lab), c in zip(show, cols):
        if cn not in fits or "curve" not in fits[cn]:
            continue
        t = 1e3 * np.array(fits[cn]["curve"]["t"])
        y = np.array(fits[cn]["curve"]["y"])
        ax[0].plot(t, y, color=c, lw=1.2, label=lab)
        p = fits[cn]["fit"]["sopdt"]
        ax[0].plot(t, fi.sopdt([1.0, p["wn"], p["zeta"], p["d"]], t / 1e3), color=c, lw=0.7, ls="--")
    ax[0].set_xlim(0, 120); ax[0].set_xlabel("time after commanded internal-force step [ms]")
    ax[0].set_ylabel("normal force / final value"); ax[0].legend(frameon=False, fontsize=6)
    ax[0].set_title("A. step response (solid) and 2nd-order fit (dashed)", fontsize=8)
    # held-out validation trace
    rows = [r for r in raw if r["cond"] == "base" and r["input"] in ("seq0", "null")]
    null = [r for r in rows if r["input"] == "null"][0]
    r = [r for r in rows if r["input"] == "seq0"][0]
    r["_null"] = null
    N, _ = fi.normal_forces(r)
    t = np.array(r["t"])[:len(N)]
    al = fi.pattern_normal(r)
    base_rows = [x for x in raw if x["cond"] == "base"]
    for x in base_rows:
        x["_null"] = null
    gain = fi.finger_gains(base_rows)
    u = np.array(r["u"])[:len(N)]
    c = int(np.argmax(np.abs(al)))
    pre = N[t < fi.T0].mean(0)
    pred = fi.simulate("sopdt", fits["base"]["fit"]["sopdt"], u) * al[c] * gain[c]
    ax[1].plot(1e3 * t, N[:, c] - pre[c], color=INK, lw=1.0, label="Drake (measured)")
    ax[1].plot(1e3 * t, pred, color="#1a73e8", lw=1.0, ls="--", label="2nd-order model")
    ax[1].plot(1e3 * t, u * al[c] * gain[c], color=MUTED, lw=0.7, ls=":", label="static model (no dynamics)")
    v = fits["base"]["validation"]["seq0"]
    ax[1].set_title(f"B. held-out random steps, {ev.FINGER[c]}"
                    f" (VAF 2nd-order {v['sopdt']['vaf']:.3f}, static {v['static']['vaf']:.3f})", fontsize=8)
    ax[1].set_xlabel("time [ms]"); ax[1].set_ylabel("normal force change [N]"); ax[1].legend(frameon=False, fontsize=6)
    # rise time and bandwidth per condition
    names = [k for k in fits if "fit" in fits[k]]
    rise = [1e3 * fits[k]["fit"]["rise"] for k in names]
    bw = [fits[k]["fit"]["bw_hz"] for k in names]
    x = np.arange(len(names))
    ax[2].bar(x - 0.2, rise, 0.4, color="#1a73e8", label="rise 10-90 % [ms]")
    ax[2].bar(x + 0.2, bw, 0.4, color="#9aa0a6", label="-3 dB bandwidth [Hz]")
    ax[2].axhline(100, color="#d93025", lw=0.8, ls="--")
    ax[2].text(-0.4, 103, "CI-MPC step h = 100 ms", color="#d93025", fontsize=6)
    ax[2].set_xticks(x); ax[2].set_xticklabels(names, rotation=60, ha="right", fontsize=6)
    ax[2].set_title("C. force rise time and bandwidth per condition", fontsize=8)
    ax[2].legend(frameon=False, fontsize=6, loc="upper right", bbox_to_anchor=(1.0, 0.92)); ax[2].set_ylim(0, 115)
    unstable = [k for k in fits if fits[k].get("unstable")]
    if unstable:
        ax[2].text(0.98, 0.70, "unstable (not shown): " + ", ".join(unstable), transform=ax[2].transAxes, ha="right",
                   fontsize=6, color="#d93025")
    save(fig, "fig1_force_identification.png")


def fig_dataset():
    rows = ev.load("dataset.json")
    if not rows:
        return
    base = {}
    for r in rows:
        if not r["spec"]["release"]:
            base[(ev.tkey(r["spec"])[:3], r["spec"]["label"])] = r["held"]
    labs = ["A_pd", "B_ffr", "C_gc", "C_gc_sense", "D_gc_1k"]
    classes = ["strict", "small", "marginal", "infeasible"]
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.2))
    w = 0.16
    for i, lab in enumerate(labs):
        cnt = collections.defaultdict(lambda: [0, 0])
        for r in rows:
            if not r["spec"]["release"] or r["spec"]["label"] != lab or not base.get((ev.tkey(r["spec"])[:3], lab)):
                continue
            cl = sf.margin_class(r["margin_keep"]["s"])
            cnt[cl][0] += r["success"]; cnt[cl][1] += 1
        p = [ev.wilson(*cnt[c]) for c in classes]
        xs = np.arange(len(classes)) + (i - 2) * w
        ax[0].bar(xs, [100 * q[0] for q in p], w, color=["#d93025", "#f29900", "#1a73e8", "#4285f4", "#188038"][i], label=lab)
        ax[0].errorbar(xs, [100 * q[0] for q in p], yerr=np.nan_to_num(np.clip([[100 * (q[0] - q[1]) for q in p], [100 * (q[2] - q[0]) for q in p]], 0, None)),
                       fmt="none", ecolor=INK, lw=0.6, capsize=1.5)
    ns = collections.Counter(sf.margin_class(r["margin_keep"]["s"]) for r in rows
                             if r["spec"]["release"] and r["spec"]["label"] == "C_gc" and base.get((ev.tkey(r["spec"])[:3], "C_gc")))
    ax[0].set_xticks(range(len(classes)))
    ax[0].set_xticklabels([f"{c}\n(n={ns[c]})" for c, lab in zip(classes, classes)])
    ax[0].set_ylabel("release success [%] (Wilson 95 % CI)")
    ax[0].set_xlabel("static class of the 3-finger end state (load margin s: >=2, >=1.25, >=1, <1)")
    ax[0].legend(frameon=False, fontsize=6, ncol=2); ax[0].set_ylim(0, 105)
    ax[0].set_title("Experiment B: reactive release, T_prep = 0, 75 plants x 4 fingers", fontsize=8)
    # transient vs released force
    rs = [r for r in rows if r["spec"]["release"] and r["spec"]["label"] in ("C_gc", "D_gc_1k") and r["success"]]
    for lab, mk, c in (("C_gc", "o", "#1a73e8"), ("D_gc_1k", "s", "#188038")):
        q = [r for r in rs if r["spec"]["label"] == lab]
        x = np.array([ev.released_force(r) / ev.mass(r) for r in q])
        y = np.array([r["vmax"] for r in q])
        ax[1].scatter(x, 1e3 * y, s=6, marker=mk, facecolors="none", edgecolors=c, lw=0.6, label=f"{lab} (Drake)")
    xx = np.logspace(-0.5, 2.5, 50)
    s = ev.load("summary.json") or {}
    td = s.get("B_prop4", {}).get("tau_d", 0.008)
    ax[1].plot(xx, 1e3 * xx * td, color=INK, lw=0.8, ls="--", label=f"Prop. 4 bound, tau + d = {1e3 * td:.0f} ms")
    ax[1].plot(xx, 1e3 * xx * 0.03, color="#d93025", lw=0.8, ls=":", label="same bound at tau + d = 30 ms")
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_xlabel("released finger's force / object mass at release [m/s^2]")
    ax[1].set_ylabel("peak object speed after release [mm/s]")
    ax[1].legend(frameon=False, fontsize=6)
    ax[1].set_title("reactive transient vs load to redistribute", fontsize=8)
    save(fig, "fig2_dataset_reactive.png")


def fig_ablation():
    rows = ev.load("ablation.json")
    if not rows:
        return
    rows = [r for r in rows if "error" not in r]
    by = collections.defaultdict(dict)
    for r in rows:
        by[(r["spec"]["label"], r["spec"]["T_prep"])][ev.tkey(r["spec"])] = r
    Ts = sorted({k[1] for k in by})
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    spec = [("pd_wait", "#d93025", "-", "PD, wait"), ("pd_ramp", "#d93025", "--", "PD, unloading ramp"),
            ("ffr_wait", "#f29900", "-", "reactive LP ff, wait"), ("ffr_ramp", "#f29900", "--", "LP ff + ramp"),
            ("gc_react", "#1a73e8", "-", "force ctrl, wait (reactive)"), ("gc_ramp", "#9334e6", "--", "force ctrl, linear ramp (E)"),
            ("gc_opt", "#188038", "-.", "force ctrl, optimised (F)"),
            ("gc1k_react", "#174ea6", ":", "force ctrl 1 kHz, wait (D)"), ("gc1k_ramp", "#c58af9", ":", "1 kHz, ramp")]
    for lab, c, ls, name in spec:
        xs, p, lo, hi, vm, vlo, vhi, dm = [], [], [], [], [], [], [], []
        for T in Ts:
            d = by.get((lab, T))
            if not d:
                continue
            rs = list(d.values())
            q = ev.wilson(sum(r["success"] for r in rs), len(rs))
            xs.append(max(T, 0.002) * 1e3); p.append(100 * q[0]); lo.append(100 * q[1]); hi.append(100 * q[2])
            m = ev.boot_median([r["vmax"] for r in rs if r["success"]])
            vm.append(1e3 * m[0]); vlo.append(1e3 * m[1]); vhi.append(1e3 * m[2])
            dm.append(1e3 * ev.boot_median([r["dev_post"] for r in rs if r["success"]])[0])
        ax[0].plot(xs, p, color=c, ls=ls, lw=1, marker="o", ms=2, label=name)
        ax[0].fill_between(xs, lo, hi, color=c, alpha=0.08, lw=0)
        ax[1].plot(xs, vm, color=c, ls=ls, lw=1, marker="o", ms=2, label=name)
        ax[1].fill_between(xs, vlo, vhi, color=c, alpha=0.1, lw=0)
        ax[2].plot(xs, dm, color=c, ls=ls, lw=1, marker="o", ms=2, label=name)
    for a in ax:
        a.set_xscale("log"); a.set_xlabel("preparation time T_prep [ms] (0 plotted at 2)")
    n = len(next(iter(by.values())))
    ax[0].set_ylabel("success [%] (Wilson 95 % CI)"); ax[0].set_title(f"C. statically feasible releases (n = {n})", fontsize=8)
    ax[1].set_ylabel("median peak object speed [mm/s] (bootstrap 95 % CI)"); ax[1].set_yscale("log")
    ax[1].set_title("transient after release", fontsize=8)
    ax[2].set_ylabel("median max deviation after release [mm]"); ax[2].set_yscale("log")
    ax[2].set_title("position deviation after release", fontsize=8)
    ax[0].legend(frameon=False, fontsize=6)
    save(fig, "fig3_anticipation_ablation.png")


def fig_stress():
    rows = ev.load("stress.json")
    if not rows:
        return
    rows = [r for r in rows if "error" not in r]
    by = collections.defaultdict(dict)
    for r in rows:
        by[(r["spec"]["stress"], r["spec"]["label"], r["spec"]["T_prep"])][ev.tkey(r["spec"])] = r
    conds = list(dict.fromkeys(r["spec"]["stress"] for r in rows))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
    sets = [("ffr", 0.0, "#f29900", "reactive LP ff"), ("gc_wait", 0.0, "#1a73e8", "force ctrl, reactive"),
            ("gc_wait", 0.1, "#5f6368", "force ctrl, wait 100 ms"), ("gc_ramp", 0.1, "#9334e6", "ramp 100 ms"),
            ("gc_opt", 0.1, "#188038", "optimised 100 ms"), ("gc_ramp", 0.2, "#c58af9", "ramp 200 ms")]
    w = 0.13
    for i, (lab, T, c, name) in enumerate(sets):
        p, lo, hi, vm = [], [], [], []
        for cn in conds:
            d = by.get((cn, lab, T), {})
            k, n = sum(r["success"] for r in d.values()), len(d)
            q = ev.wilson(k, n)
            p.append(100 * q[0]); lo.append(100 * (q[0] - q[1])); hi.append(100 * (q[2] - q[0]))
            vm.append(1e3 * np.median([r["vmax"] for r in d.values() if r["success"]]) if k else np.nan)
        x = np.arange(len(conds)) + (i - 2.5) * w
        ax[0].bar(x, p, w, color=c, label=name)
        ax[0].errorbar(x, p, yerr=np.nan_to_num(np.clip([lo, hi], 0, None)), fmt="none", ecolor=INK, lw=0.5, capsize=1)
        ax[1].bar(x, vm, w, color=c, label=name)
    for a in ax:
        a.set_xticks(range(len(conds))); a.set_xticklabels(conds, rotation=40, ha="right", fontsize=6)
    ax[0].set_ylabel("success [%] (Wilson 95 % CI)"); ax[0].set_ylim(0, 105)
    ax[0].set_title("Stress: feasible releases under hardware-like limits", fontsize=8)
    ax[1].set_ylabel("median peak object speed [mm/s]"); ax[1].set_yscale("log")
    ax[1].set_title("transient", fontsize=8); ax[0].legend(frameon=False, fontsize=6, ncol=2)
    save(fig, "fig4_stress.png")


def fig_theory():
    th = ev.load("theory_checks.json")
    if not th:
        return
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.0))
    rows = [r for r in th["P1_P2_rows"] if r.get("endpoint_feasible")]
    T = np.array([1e3 * r["T_star"] for r in rows])
    N = np.array([r["N"] for r in rows])
    ax[0].scatter(T, 5 * N, s=8, color="#1a73e8", label="smallest feasible horizon N dt (trajectory LP)")
    ax[0].scatter(T, 5 * (N - 1), s=8, marker="x", color="#d93025", label="N - 1 steps: infeasible (all cases)")
    ax[0].plot([0, T.max()], [0, T.max()], color=MUTED, lw=0.7, ls="--")
    ax[0].set_xlabel("T* from the single LP (Prop. 2) [ms]"); ax[0].set_ylabel("horizon [ms]")
    ax[0].legend(frameon=False, fontsize=6); ax[0].set_title("Prop. 2: T* = one LP (64 random grasps)", fontsize=8)
    a = np.logspace(0, 1.5, 100)
    from reachability import critical_tau
    for d, ls in ((0.0, "-"), (0.005, "--"), (0.01, ":")):
        ax[1].plot(a, [1e3 * critical_tau(x, 1.0, 0.005, d) for x in a], color=INK, ls=ls, lw=0.9,
                   label=f"tau_crit for 5 mm, delay {1e3 * d:.0f} ms")
    ax[1].axhspan(1, 4, color="#1a73e8", alpha=0.15, lw=0)
    ax[1].text(1.05, 2.0, "identified tau, ideal actuators (A)", fontsize=6, color="#1a73e8")
    ax[1].axhspan(9, 12, color="#9334e6", alpha=0.15, lw=0)
    ax[1].text(1.05, 10, "identified tau, + 20 ms actuator lag", fontsize=6, color="#9334e6")
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_xlabel("released force / object mass [m/s^2]"); ax[1].set_ylabel("force-loop time constant [ms]")
    ax[1].set_title("Prop. 4: when can anticipation matter?", fontsize=8); ax[1].legend(frameon=False, fontsize=6)
    save(fig, "fig5_theory.png")


def fig_relocate():
    rows = ev.load("relocate.json")
    if not rows:
        return
    rows = [r for r in rows if "error" not in r]
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["spec"]["label"], r["spec"]["T_prep"])].append(r)
    fig, ax = plt.subplots(figsize=(5, 3))
    for lab, c in (("gc_wait", "#1a73e8"), ("gc_ramp", "#9334e6"), ("gc_opt", "#188038")):
        Ts = sorted(T for (l, T) in by if l == lab)
        q = [ev.wilson(sum(r["success"] for r in by[(lab, T)]), len(by[(lab, T)])) for T in Ts]
        x = [max(T, 0.002) * 1e3 for T in Ts]
        ax.plot(x, [100 * v[0] for v in q], color=c, marker="o", ms=3, label=lab)
        ax.fill_between(x, [100 * v[1] for v in q], [100 * v[2] for v in q], color=c, alpha=0.1, lw=0)
    for lab, c in (("pd", "#d93025"), ("ffr", "#f29900")):
        rs = by.get((lab, 0.0), [])
        if rs:
            v = ev.wilson(sum(r["success"] for r in rs), len(rs))
            ax.axhline(100 * v[0], color=c, lw=0.8, ls="--", label=f"{lab} (T_prep 0)")
    ax.set_xscale("log"); ax.set_xlabel("preparation (and reload ramp) time [ms]"); ax.set_ylabel("success [%]")
    ax.set_ylim(0, 105); ax.legend(frameon=False, fontsize=6)
    ax.set_title("Release, relocate 25 deg, recontact (60 feasible transitions)", fontsize=8)
    save(fig, "fig6_relocation.png")


if __name__ == "__main__":
    fig_ident(); fig_dataset(); fig_ablation(); fig_stress(); fig_theory(); fig_relocate()
