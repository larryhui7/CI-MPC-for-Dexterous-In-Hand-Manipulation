"""Report for experiment 13: tables (CSV), figures, group-collapse scores. Run via `run.py report`."""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

import run as R

OUT = R.OUT
MARK = {0.0: "o", 0.03: "s", 0.3: "^", 1.0: "D"}
CMAP = plt.get_cmap("viridis")


def kj_color(kj):
    return CMAP(np.log(kj) / np.log(256) * 0.9)


# ------------------------------ grasp model ------------------------------------
def grasp_model():
    """Model-based grasp parameters from the identification (tau = 0.02 N m, k_J <= 16 where the
    linear second-order fit is good): J_hand = J_eff - J_obj, b_hand = b_eff(b_add = 0), k_theta."""
    ids = [r for r in R.load("ident") if r["spec"]["tau"] == R.TAU_ID[0]]
    good = [r for r in ids if r["spec"]["k_J"] <= 16]
    J_hand = float(np.median([r["J_eff"] - r["J_obj"] for r in good]))
    b_hand = float(np.median([r["b_eff"] for r in good if r["spec"]["b_add"] == 0]))
    k_th = float(np.median([r["k_theta"] for r in good]))
    fn = float(np.median([r["fn_sum_N"] for r in ids]))
    tau_mu = R.problem().cfg.get("mu", 1.0) * fn * R.problem().cfg["obj_radius"]
    return dict(J_hand=J_hand, b_hand=b_hand, k_theta=k_th, fn_sum=fn, tau_mu=tau_mu, ids=ids)


def groups(spec, G, cmd_inc=None):
    J = R.I0() * spec["k_J"] + G["J_hand"]
    b_add = spec["b_add"]
    b = G["b_hand"] + b_add
    k = G["k_theta"]
    T, Th = spec["T"], spec["Theta"]
    w, a = R.S_PEAK_V * Th / T, R.S_PEAK_A * Th / T ** 2
    out = dict(J_eff=J, b_eff=b, Pi_rot=J / (b * T), Pi_k=J / (k * T ** 2), Pi_b=b_add / (k * T),
               w_pk=w, a_pk=a, lag=(b_add * w + J * a) / k, Pi_mu=(J * a + b_add * w) / G["tau_mu"],
               zeta=b / (2 * np.sqrt(k * J)), Tn=2 * np.pi * np.sqrt(J / k))
    if cmd_inc:
        out["Pi_lag"] = out["lag"] / cmd_inc
    out["Pi_lag_T"] = out["lag"] / Th
    return out


# ------------------------------ collapse scores ---------------------------------
def collapse_score(g, e, tol=0.15):
    """Spearman rho(log g, log e) and the equal-group spread: median |log10(e_i/e_j)| over pairs with
    |log(g_i/g_j)| < log(1 + tol). Lower spread = better collapse."""
    g, e = np.asarray(g, float), np.asarray(e, float)
    ok = np.isfinite(g) & np.isfinite(e) & (g > 0) & (e > 0)
    g, e = g[ok], e[ok]
    rho = spearmanr(np.log(g), np.log(e)).correlation
    lg, le = np.log(g), np.log10(e)
    d = []
    for i in range(len(g)):
        for j in range(i + 1, len(g)):
            if abs(lg[i] - lg[j]) < np.log(1 + tol):
                d.append(abs(le[i] - le[j]))
    return float(rho), (float(np.median(d)) if d else np.nan), len(d)


def best_threshold_accuracy(g, invalid):
    """Balanced accuracy of the best single threshold on log g at classifying invalid trials."""
    g, y = np.asarray(g, float), np.asarray(invalid, bool)
    ok = np.isfinite(g) & (g > 0)
    g, y = g[ok], y[ok]
    if y.all() or (~y).all():
        return np.nan, np.nan
    best = (0, None)
    for c in np.unique(g):
        p = g >= c
        ba = 0.5 * ((p & y).sum() / y.sum() + (~p & ~y).sum() / (~y).sum())
        if ba > best[0]:
            best = (ba, c)
    return float(best[0]), float(best[1])


def write_csv(name, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()})


def flat(r):
    out = {k: v for k, v in r["spec"].items() if k != "gains"}
    out.update({k: v for k, v in r.items() if k not in ("spec", "kind")})
    return out


# ------------------------------ figures ------------------------------------------
def fig_ident(G):
    ids = sorted(G["ids"], key=lambda r: (r["spec"]["b_add"], r["spec"]["k_J"]))
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for b in R.B_ADD:
        rs = [r for r in ids if r["spec"]["b_add"] == b]
        if not rs:
            continue
        kj = np.array([r["spec"]["k_J"] for r in rs])
        ax[0].loglog(R.I0() * kj, [max(r["J_eff"], 1e-5) for r in rs], MARK[b], ls="-", label=f"b_add={b}")
        ax[1].semilogx(kj, [r["b_eff"] for r in rs], MARK[b], ls="-", label=f"b_add={b}")
        ax[2].semilogx(kj, [r["k_theta"] for r in rs], MARK[b], ls="-", label=f"b_add={b}")
    jj = np.logspace(np.log10(R.I0()), np.log10(R.I0() * 256), 50)
    ax[0].loglog(jj, jj + G["J_hand"], "k--", lw=1, label=f"J_obj + {G['J_hand'] * 1e3:.1f}e-3")
    ax[0].set(xlabel="object inertia J_obj [kg m²]", ylabel="identified J_eff [kg m²]", title="effective inertia")
    for b in R.B_ADD:
        ax[1].axhline(G["b_hand"] + b, color="gray", lw=0.6, ls=":")
    ax[1].set(xlabel="inertia scale k_J", ylabel="b_eff [N m s/rad]", title=f"effective damping (≈ {G['b_hand']:.2f} + b_add)")
    ax[2].set(xlabel="inertia scale k_J", ylabel="k_θ [N m/rad]", title="grasp torsional stiffness")
    for a in ax:
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    ax[2].text(0.03, 0.05, "fit unreliable at k_J ≥ 64\n(lightly damped, creep: fit residual 5–32%)",
               transform=ax[2].transAxes, fontsize=7)
    fig.suptitle("Fixed-grasp identification (Drake, torque step 0.02 N m about z): J θ'' + b θ' + k θ = τ", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "ident.png"), dpi=130)
    plt.close(fig)


def scatter(ax, rows, xkey, ykey, thr=None, legend=False):
    for r in rows:
        x, y = r[xkey], r[ykey]
        if not (np.isfinite(x) and np.isfinite(y)) or x <= 0 or y <= 0:
            continue
        ax.scatter(x, y, c=[kj_color(r["k_J"])], marker=MARK.get(r["b_add"], "o"),
                   s=14 + 10 * np.log2(r["T"] / 0.0625), edgecolor="k", lw=0.3, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    if thr:
        ax.axhline(thr, color="r", lw=0.8, ls="--")
    ax.grid(alpha=0.3, which="both", lw=0.3)
    if legend:
        for b, m in MARK.items():
            ax.scatter([], [], marker=m, c="w", edgecolor="k", label=f"b_add={b}")
        for kj in R.J_SCALES:
            ax.scatter([], [], marker="o", c=[kj_color(kj)], label=f"k_J={kj}")
        ax.legend(fontsize=6, ncol=2, loc="lower right")


def fig_collapse(rows, scores, ykey, fname, title):
    keys = [("Pi_rot", "Π_rot = J_eff/(b_eff T)  [hypothesis]"), ("Pi_k", "Π_k = J_eff/(k_θ T²)"),
            ("Pi_b", "Π_b = b_add/(k_θ T)"), ("Pi_lag", "Π_lag = (b_add ω̂ + J_eff α̂)/(k_θ Δθ_h)")]
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
    for a, (k, lab) in zip(ax, keys):
        scatter(a, rows, k, ykey, thr=R.EPS_VALID, legend=(k == "Pi_lag"))
        s = scores[(ykey, k)]
        a.set_title(f"{lab}\nSpearman ρ={s[0]:.2f}, equal-Π spread={s[1]:.2f} dec", fontsize=8)
        a.set_xlabel(k)
    ax[3].plot([1e-3, 1e2], [1e-3, 1e2], "k:", lw=0.8)
    ax[0].set_ylabel(ykey)
    fig.suptitle(title + "  (marker size ∝ log T; red: validity threshold 0.2)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=130)
    plt.close(fig)


def fig_equal_pi(rows, ykey):
    """Members of explicit equal-Π sets (b_add = 0): equal Π_rot (k_J x4, T x4) and equal Π_k (k_J x4, T x2)."""
    look = {(r["k_J"], r["b_add"], r["T"]): r for r in rows}
    sets_rot = [[(1, 0.125), (4, 0.5), (16, 2.0)], [(4, 0.125), (16, 0.5), (64, 2.0)],
                [(16, 0.125), (64, 0.5), (256, 2.0)], [(1, 0.25), (4, 1.0), (16, 4.0)],
                [(4, 0.25), (16, 1.0), (64, 4.0)], [(16, 0.25), (64, 1.0), (256, 4.0)]]
    sets_k = [[(1, 0.125), (4, 0.25), (16, 0.5), (64, 1.0), (256, 2.0)],
              [(1, 0.25), (4, 0.5), (16, 1.0), (64, 2.0), (256, 4.0)],
              [(4, 0.125), (16, 0.25), (64, 0.5), (256, 1.0)], [(16, 0.125), (64, 0.25), (256, 0.5)]]
    # equal Pi_rot through damping: b_eff ratio ~ (b_hand + 1.0)/b_hand at fixed T
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    out = []
    for a, sets, gk, name in ((ax[0], sets_rot, "Pi_rot", "equal Π_rot"), (ax[1], sets_k, "Pi_k", "equal Π_k")):
        for i, s in enumerate(sets):
            mem = [look.get((kj, 0.0, T)) for kj, T in s]
            mem = [m for m in mem if m]
            if len(mem) < 2:
                continue
            ys = [m[ykey] for m in mem]
            a.plot([i] * len(ys), ys, "-", color="gray", lw=0.8)
            for m in mem:
                a.scatter(i, m[ykey], c=[kj_color(m["k_J"])], s=30, edgecolor="k", lw=0.3, zorder=3)
                a.annotate(f"{m['k_J']},{m['T']:g}", (i, m[ykey]), fontsize=6, xytext=(4, 0), textcoords="offset points")
            out.append(dict(set=name, Pi=float(np.median([m[gk] for m in mem])),
                            members=";".join(f"kJ{m['k_J']}/T{m['T']:g}" for m in mem),
                            err_min=float(min(ys)), err_max=float(max(ys)), ratio=float(max(ys) / max(min(ys), 1e-9))))
        a.set_yscale("log")
        a.axhline(R.EPS_VALID, color="r", ls="--", lw=0.8)
        a.set_xticks(range(len(sets)))
        a.set_xticklabels([f"{np.median([look[(kj, 0.0, T)][gk] for kj, T in s if (kj, 0.0, T) in look]):.2g}"
                           for s in sets], fontsize=7)
        a.set_xlabel(f"{gk} of the set (b_add = 0; labels: k_J, T)")
        a.set_ylabel(ykey)
        a.set_title(name + " sets: an ideal group gives equal errors within a set", fontsize=9)
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "equal_pi.png"), dpi=130)
    plt.close(fig)
    return out


def heat(ax, rows, key, b, vmin=1e-2, vmax=3, title=""):
    from matplotlib.colors import LogNorm
    Z = np.full((len(R.J_SCALES), len(R.T_LIST)), np.nan)
    for r in rows:
        if r["b_add"] == b and r["k_J"] in R.J_SCALES and r["T"] in R.T_LIST:
            Z[R.J_SCALES.index(r["k_J"]), R.T_LIST.index(r["T"])] = r[key]
    im = ax.imshow(Z, origin="lower", norm=LogNorm(vmin, vmax), cmap="magma_r", aspect="auto")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            if np.isfinite(Z[i, j]):
                ax.text(j, i, f"{Z[i, j]:.2g}", ha="center", va="center", fontsize=6,
                        color="w" if Z[i, j] > 0.3 else "k", fontweight="bold" if Z[i, j] > R.EPS_VALID else None)
    ax.set_xticks(range(len(R.T_LIST)))
    ax.set_xticklabels([f"{t:g}" for t in R.T_LIST], fontsize=7)
    ax.set_yticks(range(len(R.J_SCALES)))
    ax.set_yticklabels([str(k) for k in R.J_SCALES], fontsize=7)
    ax.set_xlabel("maneuver time T [s]")
    ax.set_ylabel("inertia scale k_J")
    ax.set_title(title, fontsize=8)
    return im


def fig_open_maps(rows):
    fig, ax = plt.subplots(2, 4, figsize=(16, 6.5))
    for j, b in enumerate(R.B_ADD):
        im = heat(ax[0, j], rows, "exact_h0.1_eps_dyn", b, title=f"exact CQDC, ε_dyn (h 0.1)  b_add={b}")
        heat(ax[1, j], rows, "smoothed_h0.1_eps_rot", b, title=f"smoothed κ=100 (planner), ε_rot  b_add={b}")
    fig.colorbar(im, ax=ax, shrink=0.6, label="error / max commanded window increment")
    fig.suptitle("Open loop, matched states and commands: one-step QD yaw error (bold: > 0.2 = invalid)", fontsize=10)
    fig.savefig(os.path.join(OUT, "open_maps.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def fig_traj():
    cases = [(1, 0.0, 1.0), (64, 0.0, 0.25), (16, 1.0, 1.0), (256, 0.0, 0.5)]
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    for a, (kj, b, T) in zip(ax, cases):
        spec = dict(k_J=kj, b_add=b, T=T, Theta=R.THETA, dt=1e-3, squeeze=R.SQUEEZE, kappa=R.KAPPA, tag="main")
        f = os.path.join(R.TRIALS, R.tid("open", spec) + ".npz")
        if not os.path.exists(f):
            continue
        d = np.load(f)
        t = d["t"] - R.SETTLE
        a.plot(t, np.degrees(d["yaw"] - d["yaw"][0]), "k", lw=1.2, label="Drake")
        a.plot(t, np.degrees(d["th_cmd"]), "C7", ls="--", lw=0.8, label="command θ(t) (tip azimuth)")
        y0 = d["yaw"][0]
        for m, c in (("exact", "C0"), ("smoothed", "C3")):
            t0, dd, dq = d[f"w_{m}_0.1_t0"], d[f"w_{m}_0.1_dyaw_drake"], d[f"w_{m}_0.1_dyaw_qd"]
            yi = np.interp(t0, d["t"], d["yaw"]) - y0
            for k in range(0, len(t0), 3):
                a.plot([t0[k] - R.SETTLE, t0[k] + 0.1 - R.SETTLE], np.degrees([yi[k], yi[k] + dq[k]]), c, lw=0.9,
                       label=f"QD one step ({m})" if k == 0 else None)
        a.set(title=f"k_J={kj}, b_add={b}, T={T}", xlabel="t − t_start [s]", xlim=(-0.1, T + 0.5))
        a.grid(alpha=0.3)
    ax[0].set_ylabel("object yaw [deg]")
    ax[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "traj_open.png"), dpi=130)
    plt.close(fig)


def fig_vel(G):
    rows = []
    for r in R.load("vel"):
        s = r["spec"]
        J = R.I0() * s["k_J"] + G["J_hand"]
        rows.append(dict(flat(r), Pi_slip=s["omega0"] * np.sqrt(J * G["k_theta"]) / G["tau_mu"],
                         Pi_rot_v=J / ((G["b_hand"] + s["b_add"]) * 0.1)))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for r in rows:
        kw = dict(c=[kj_color(r["k_J"])], marker=MARK.get(r["b_add"], "o"), edgecolor="k", lw=0.3, s=30)
        ax[0].scatter(r["Pi_slip"], max(r["coast_peak_deg"], 1e-3), **kw)
        ax[1].scatter(r["Pi_slip"], max(r["exact_h0.1_e_yaw_deg"], 1e-3), **kw)
    ax[0].set(xscale="log", yscale="log", xlabel="Π_slip = ω₀ √(J_eff k_θ) / τ_μ",
              ylabel="Drake coast after the kick [deg]", title="momentum: coast is ≈ω₀√(J/k) until the grasp slips")
    ax[1].set(xscale="log", yscale="log", xlabel="Π_slip", ylabel="QD (exact) one-step yaw error, h 0.1 [deg]",
              title="QD has no momentum: predicts 0 coast")
    for a in ax:
        a.axvline(1, color="r", ls="--", lw=0.8)
        a.grid(alpha=0.3, which="both", lw=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "velocity.png"), dpi=130)
    plt.close(fig)
    return rows


def fig_rollout(G):
    rows = []
    for r in R.load("roll"):
        rows.append(dict(flat(r), **groups(r["spec"], G)))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, k in zip(ax, ("Pi_rot", "Pi_k", "Pi_lag_T")):
        for r in rows:
            a.scatter(r[k] if r[k] > 0 else np.nan, max(r["exact_max_err_deg"] / np.degrees(r["Theta"]), 1e-4),
                      c=[kj_color(r["k_J"])], marker=MARK.get(r["b_add"], "o"), edgecolor="k", lw=0.3,
                      s=14 + 10 * np.log2(r["T"] / 0.0625))
        rho, spread, n = collapse_score([r[k] for r in rows], [r["exact_max_err_deg"] for r in rows])
        a.set(xscale="log", yscale="log", xlabel=k, title=f"ρ={rho:.2f}, equal-Π spread {spread:.2f} dec (n={n})")
        a.axhline(0.1, color="r", ls="--", lw=0.8)
        a.grid(alpha=0.3, which="both", lw=0.3)
    ax[0].set_ylabel("max |QD rollout − Drake| / Θ  (exact, whole maneuver)")
    fig.suptitle("Accumulated open-loop error: QD rolled out over the whole maneuver from the settled grasp", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "rollout.png"), dpi=130)
    plt.close(fig)
    return rows


def fig_closed(rows_c, open_look):
    main = [r for r in rows_c if r["tag"] == "main" and "max_err_deg" in r]
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.2))
    cat_c = {"tracked": "tab:green", "poor_tracking": "tab:orange", "dropped": "tab:red",
             "planner_failure": "k", "numerical_failure": "k"}
    for j, b in enumerate(R.CL_B):
        a = ax[j]
        for r in rows_c:
            if r["tag"] != "main" or r["b_add"] != b:
                continue
            x, y = R.CL_T.index(r["T"]), R.CL_J.index(r["k_J"])
            a.scatter(x, y, s=900, c=cat_c.get(r.get("category"), "gray"), marker="s", alpha=0.75)
            if "max_err_deg" in r:
                a.text(x, y, f"{r['max_err_deg']:.1f}°\n{r['slip_max_mm_s']:.0f}mm/s", ha="center", va="center", fontsize=6)
        a.set(xticks=range(len(R.CL_T)), xticklabels=[f"{t:g}" for t in R.CL_T], yticks=range(len(R.CL_J)),
              yticklabels=[str(k) for k in R.CL_J], xlabel="T [s]", ylabel="k_J", title=f"closed loop, b_add={b}",
              xlim=(-0.6, len(R.CL_T) - 0.4), ylim=(-0.6, len(R.CL_J) - 0.4))
    for c, col in cat_c.items():
        if c != "numerical_failure":
            ax[0].scatter([], [], c=col, marker="s", label=c)
    ax[0].legend(fontsize=6, loc="upper right")
    a = ax[3]
    for r in main:
        o = open_look.get((r["k_J"], r["b_add"], r["T"]))
        if o is None:
            continue
        a.scatter(o["Pi_lag_T"], r["max_err_deg"] / np.degrees(r["Theta"]), c=[kj_color(r["k_J"])],
                  marker=MARK.get(r["b_add"], "o"), edgecolor=cat_c.get(r["category"]), lw=1.5,
                  s=14 + 10 * np.log2(r["T"] / 0.0625))
    sc = {k: collapse_score([open_look[(r["k_J"], r["b_add"], r["T"])][k] for r in main],
                            [r["max_err_deg"] for r in main])[0] for k in ("Pi_rot", "Pi_lag_T")}
    a.set(xscale="log", yscale="log", xlabel="Π_lag,Θ = (b_add ω̂ + J_eff α̂)/(k_θ Θ)",
          ylabel="closed-loop max tracking error / Θ",
)
    a.set_title(f"closed-loop error vs Π_lag,Θ: ρ={sc['Pi_lag_T']:.2f} (Π_rot: ρ={sc['Pi_rot']:.2f})", fontsize=9)
    a.grid(alpha=0.3, which="both", lw=0.3)
    fig.suptitle(f"Closed-loop CI-MPC (κ={R.KAPPA:g}, tuned contact controller) tracking a {np.degrees(R.THETA):.1f}° "
                 "minimum-jerk yaw in Drake (cell: max tracking error, max slip)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "closed_maps.png"), dpi=130)
    plt.close(fig)


def fig_closed_traj(rows_c):
    cases = [(1, 0.0, 0.5), (64, 0.0, 0.25), (256, 0.0, 0.5), (16, 1.0, 0.25)]
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.5))
    for a, (kj, b, T) in zip(ax, cases):
        r = [r for r in rows_c if r["tag"] == "main" and (r["k_J"], r["b_add"], r["T"]) == (kj, b, T)]
        if not r:
            continue
        f = os.path.join(R.TRIALS, r[0]["id"] + ".npz")
        if not os.path.exists(f):
            continue
        d = np.load(f)
        a.plot(d["t"], np.degrees(d["ref"]), "C7", ls="--", label="reference")
        a.plot(d["t"], np.degrees(d["yaw"]), "k", label="Drake yaw")
        a2 = a.twinx()
        a2.plot(d["t_mpc"], d["e_pred"], "C3.", ms=3, label="planner one-step error")
        a2.set_ylabel("one-step prediction error [deg]", color="C3", fontsize=7)
        a.set(title=f"k_J={kj}, b_add={b}, T={T}: {r[0].get('category')}", xlabel="t [s]")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("yaw [deg]")
    ax[0].legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "closed_traj.png"), dpi=130)
    plt.close(fig)


def fig_kappa(rows_c):
    rs = [r for r in rows_c if r["tag"] == "kappa" and "max_err_deg" in r]
    if not rs:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for (kj, T), c in zip(((1, 0.25), (1, 1.0), (256, 0.25), (256, 1.0)), ("C0", "C1", "C2", "C3")):
        s = sorted([r for r in rs if r["k_J"] == kj and r["T"] == T], key=lambda r: r["kappa"])
        if not s:
            continue
        k = [r["kappa"] for r in s]
        ax[0].semilogx(k, [r["max_err_deg"] for r in s], "o-", color=c, label=f"k_J={kj}, T={T}")
        ax[1].semilogx(k, [r["pred_err_man_max_deg"] for r in s], "o-", color=c)
        for r in s:
            if r["category"] != "tracked":
                ax[0].annotate(r["category"][:4], (r["kappa"], r["max_err_deg"]), fontsize=6)
    ax[0].set(xlabel="κ", ylabel="closed-loop max tracking error [deg]", yscale="log")
    ax[1].set(xlabel="κ", ylabel="planner one-step prediction error, maneuver max [deg]", yscale="log")
    ax[0].legend(fontsize=7)
    for a in ax:
        a.grid(alpha=0.3, which="both", lw=0.3)
    fig.suptitle("Secondary: smoothing κ ∈ {50 … 5000} at fixed gains (b_add = 0)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "kappa.png"), dpi=130)
    plt.close(fig)


def mechanism(r, thr):
    """Primary failure mechanism of an open-loop trial whose planner error (smoothed) exceeds thr."""
    if r.get("smoothed_h0.1_qd_failures", 0) or r.get("exact_h0.1_qd_failures", 0):
        return "planner/numerical"
    if r["smoothed_h0.1_eps_rot"] <= thr:
        return "valid"
    if r["torque_sat_frac"] > 0:
        return "actuator saturation"
    if r["exact_h0.1_eps_dyn"] <= thr:
        return "smoothing (exact CQDC valid)"
    if r["slip_max_mm_s"] > 10 or r["contacts_lost"] > 0:
        return "contact loss / slip"
    return "inertial lag (stick)" if r["J_eff"] * r["a_pk"] >= r["b_add"] * r["w_pk"] else "damping lag (stick)"


def main():
    G = grasp_model()
    print("grasp model:", {k: round(v, 5) for k, v in G.items() if k != "ids"})
    fig_ident(G)
    write_csv("ident.csv", [flat(r) for r in G["ids"]])
    rows = []
    for r in R.load("open"):
        if "error" in r:
            continue
        f = flat(r)
        f.update(groups(r["spec"], G, np.radians(r["smoothed_h0.1_cmd_inc_max_deg"])))
        rows.append(f)
    main_rows = [r for r in rows if r["tag"] == "main"]
    large_rows = [r for r in rows if r["tag"] == "large"]
    write_csv("open.csv", rows)
    scores, score_rows = {}, []
    for ykey in ("exact_h0.1_eps_dyn", "smoothed_h0.1_eps_rot", "exact_h0.1_e_dyn_max_deg", "exact_h0.02_eps_dyn"):
        for gk in ("Pi_rot", "Pi_k", "Pi_b", "Pi_lag", "Pi_lag_T", "Pi_mu"):
            for name, rs in (("main", main_rows), ("large", large_rows)):
                sc = collapse_score([r[gk] for r in rs], [r[ykey] for r in rs])
                ba = {t: best_threshold_accuracy([r[gk] for r in rs], [r[ykey] > t for r in rs]) for t in R.EPS_SENS}
                if name == "main":
                    scores[(ykey, gk)] = sc
                score_rows.append(dict(set=name, error=ykey, group=gk, spearman=sc[0], equal_pi_spread_dec=sc[1],
                                       n_pairs=sc[2], **{f"bal_acc_thr{t}": ba[t][0] for t in R.EPS_SENS},
                                       **{f"best_cut_thr{t}": ba[t][1] for t in R.EPS_SENS}))
    write_csv("group_scores.csv", score_rows)
    fig_collapse(main_rows, scores, "exact_h0.1_eps_dyn", "collapse_exact.png",
                 "Open loop, exact CQDC vs Drake (bias-corrected ε_dyn): which group collapses the error?")
    fig_collapse(main_rows, scores, "smoothed_h0.1_eps_rot", "collapse_smoothed.png",
                 "Open loop, smoothed planner model (κ=100) vs Drake (ε_rot, incl. smoothing bias)")
    eq = fig_equal_pi(main_rows, "exact_h0.1_eps_dyn")
    write_csv("equal_pi.csv", eq)
    fig_open_maps(main_rows)
    fig_traj()
    vel_rows = fig_vel(G)
    write_csv("velocity.csv", vel_rows)
    roll_rows = fig_rollout(G)
    write_csv("rollout.csv", roll_rows)
    # thresholds and mechanisms
    th_rows = []
    for t in R.EPS_SENS:
        for name, rs in (("main", main_rows), ("large", large_rows)):
            mech = {}
            for r in rs:
                m = mechanism(r, t)
                mech[m] = mech.get(m, 0) + 1
            th_rows.append(dict(threshold=t, set=name, n=len(rs),
                                exact_valid=sum(r["exact_h0.1_eps_dyn"] <= t for r in rs),
                                smoothed_valid=sum(r["smoothed_h0.1_eps_rot"] <= t for r in rs), **mech))
    write_csv("thresholds.csv", th_rows)
    for r in main_rows + large_rows:
        r["mechanism"] = mechanism(r, R.EPS_VALID)
    write_csv("open.csv", main_rows + large_rows + [r for r in rows if r["tag"] == "dt"])
    # closed loop
    rows_c = [flat(r) for r in R.load("closed")]
    for r in rows_c:
        r.update(groups(r, G))
    write_csv("closed.csv", rows_c)
    open_look = {(r["k_J"], r["b_add"], r["T"]): r for r in main_rows}
    fig_closed(rows_c, open_look)
    cm = [r for r in rows_c if r["tag"] == "main" and "max_err_deg" in r]
    for k in ("Pi_rot", "Pi_k", "Pi_b", "Pi_lag", "Pi_lag_T"):  # Pi_b: b_add > 0 trials only (0 at b_add = 0)
        for y in ("max_err_deg", "pred_err_man_max_deg"):
            sc = collapse_score([open_look[(r["k_J"], r["b_add"], r["T"])][k] for r in cm], [r[y] for r in cm])
            score_rows.append(dict(set="closed_main", error=y, group=k, spearman=sc[0], equal_pi_spread_dec=sc[1],
                                   n_pairs=sc[2]))
            print(f"closed {y:22s} {k:7s} rho {sc[0]:.2f} spread {sc[1]:.2f}")
    write_csv("group_scores.csv", score_rows)
    fig_closed_traj(rows_c)
    fig_kappa(rows_c)
    # console summary
    print("\ngroup scores (main, exact eps_dyn):")
    for s in score_rows:
        if s["set"] == "main" and s["error"] in ("exact_h0.1_eps_dyn", "smoothed_h0.1_eps_rot"):
            print(f"  {s['error']:24s} {s['group']:9s} rho {s['spearman']:.2f} spread {s['equal_pi_spread_dec']:.2f} "
                  f"bal.acc@0.1/0.2/0.5 {s['bal_acc_thr0.1']:.2f}/{s['bal_acc_thr0.2']:.2f}/{s['bal_acc_thr0.5']:.2f}")
    print("\nthresholds:")
    for r in th_rows:
        print("  ", r)
    print("\nequal-Pi sets:")
    for r in eq:
        print("  ", r)
    print("\nclosed:")
    for r in sorted(rows_c, key=lambda r: (r["tag"], r["b_add"], r["k_J"], r["T"], r["kappa"])):
        print(f"  {r['tag']:6s} b{r['b_add']:<4} kJ{r['k_J']:<4} T{r['T']:<6} κ{r['kappa']:<6g} {r.get('category'):15s} "
              f"max {r.get('max_err_deg', np.nan):6.2f}° final {r.get('final_err_deg', np.nan):6.2f}° slip {r.get('slip_max_mm_s', np.nan):6.1f} "
              f"pred {r.get('pred_err_man_max_deg', np.nan):6.2f}° predeps {r.get('pred_eps_rot', np.nan):5.2f} sag {r.get('sag_max_mm', np.nan):5.2f} "
              f"sat {r.get('torque_sat_frac', np.nan):.3f} fail {r.get('plan_failures')} faad {r.get('faad_max_N', np.nan):.1f}")


if __name__ == "__main__":
    main()
