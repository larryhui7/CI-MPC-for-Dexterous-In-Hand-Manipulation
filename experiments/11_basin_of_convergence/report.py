"""Tables and figures for experiment 11 (called by `run.py report`).

  summary.csv                one row per trial (all slices, models, kappas, postures)
  fractions.csv              per slice x model x kappa: valid / success counts on the
                             coarse grid (uniform sample of the slice domain), Wilson 95 % CI
  heatmap_<slice>.png        category map, rows = model, columns = kappa, identical axes;
                             coarse grid = large squares, refinement points = small squares
  fractions.png              success fraction over valid coarse-grid starts vs kappa
  trajectories_<slice>.png   representative Drake success / failure trajectories
  postures.png               C: nominal hand posture comparison
"""
import json
import os

import numpy as np

import run as R

FIG = R.OUT
MODEL_NAME = {"drake": "Drake physics + contact ctrl (primary)", "exact": "exact CQDC (unsmoothed)",
              "planning": "smoothed planning model (diagnostic)"}
SLICE_TITLE = {
    "A1": "A1  initial object offset (dx, dy), grasp carried (fingers re-IK'd, tips touching)",
    "A1f": "A1f initial object offset (dx, dy), hand joints fixed at the nominal grasp",
    "A2": "A2  initial tilt (roll, pitch), R0 = R_rp R*; hand fixed",
    "A3": "A3  initial yaw error x symmetric finger opening (gap > 3 mm: capture test)",
    "B1": "B1  TARGET offset (dx, dy) from the nominal grasp start: reachable-goal map (not an ROA)",
    "A4": "A4  initial object velocity (vx, vz) [mm/s] from the nominal grasp; Drake only",
    "A4w": "A4w initial object velocity (vx, vz) [mm/s], wide range; Drake only",
    "A1j": "A1j = A1 shifted by dx + 0.25 mm (classification robustness)",
    "A2j": "A2j = A2 shifted by roll + 0.5 deg (classification robustness)",
}


def slice_models(name):
    return [m for m in R.MODELS if m in R.SLICES[name].get("models", R.MODELS)]


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def by_slice(recs):
    """slice -> list of (record, is_coarse) for posture 'grasp'; a trial shared by
    several slices (the nominal start) is attributed to every slice whose grid holds it."""
    by_id = {r["id"]: r for r in recs}
    out = {}
    for name in R.SLICES:
        pts = R.grid_points(name)
        coarse = {json.dumps(p, sort_keys=True) for p in pts}
        extra = [r["params"] for r in recs if r["slice"] == name and r["posture"] == "grasp"
                 and json.dumps(r["params"], sort_keys=True) not in coarse]
        uniq = {json.dumps(p, sort_keys=True): p for p in pts + extra}
        rows = []
        for key, p in uniq.items():
            for s in R.trial_specs(name, [p], R.MODELS, R.KAPPAS):
                if s["id"] in by_id:
                    rows.append((dict(by_id[s["id"]], slice=name, params=p), key in coarse))
        out[name] = rows
    return out


def flat(r):
    a = r.get("admissibility") or {}
    keep = ["id", "study", "slice", "posture", "model", "controller", "kappa", "T", "seed", "category",
            "subcategory", "invalid_reason", "failure", "conv_time", "drop_time", "final_pos_mm", "final_ang_deg",
            "final_vel_mm_s", "final_angvel", "peak_pos_mm", "peak_disp_from_start_mm", "frac_inside",
            "plan_failures", "n_mu_max", "solve_ms_mean", "solve_ms_max", "n_solves", "torque_sat_frac",
            "max_torque", "joint_limit_violation", "faad_planned_N_on_gap_fingers", "faad_N_on_gap_fingers",
            "faad_mean_N", "faad_frac", "max_meas_force_N", "max_force_N", "mean_meas_force_N", "min_tip_gap_mm",
            "n_touch_end", "wall_s"]
    row = {k: r.get(k) for k in keep}
    row.update({f"p_{k}": v for k, v in r["params"].items()})
    row.update(start_support=a.get("support"), start_min_phi_mm=a.get("min_phi_mm"),
               start_n_touch=a.get("n_touch"), start_tip_gaps_mm=a.get("tip_gaps_mm"),
               solver_reasons=json.dumps(r.get("solver_reasons")) if r.get("solver_reasons") else None,
               x0=json.dumps(np.round(r["x0"], 6).tolist()) if r.get("x0") else None,
               target=json.dumps(np.round(r["target"], 6).tolist()),
               q_r_nom=json.dumps(np.round(r["q_r_nom"], 6).tolist()) if r.get("q_r_nom") else None)
    return row


def heatmap(name, rows, plt):
    a, b = R.SLICES[name]["axes"]
    ga, gb = R.SLICES[name]["grid"]
    da = np.min(np.diff(ga)) if len(ga) > 1 else 1
    db = np.min(np.diff(gb)) if len(gb) > 1 else 1
    models = slice_models(name)
    fig, axs = plt.subplots(len(models), len(R.KAPPAS), figsize=(2.3 * len(R.KAPPAS) + 1.5, 2.3 * len(models) + 1.6),
                            sharex=True, sharey=True, squeeze=False)
    for i, m in enumerate(models):
        for j, k in enumerate(R.KAPPAS):
            ax = axs[i, j]
            for r, coarse in rows:
                if r["model"] != m or r["kappa"] != k:
                    continue
                u, v = r["params"][a], r["params"][b]
                yv = gb.index(v) if (name == "A3" and v in gb) else v
                if name == "A3" and v not in gb:  # refinement between log-spaced gaps
                    lo = max(g for g in gb if g < v)
                    hi = min(g for g in gb if g > v)
                    yv = gb.index(lo) + (v - lo) / (hi - lo)
                c = r["category"]
                w, hgt = (0.92 * da, 0.92 * (1 if name == "A3" else db)) if coarse else \
                    (0.45 * da, 0.45 * (1 if name == "A3" else db))
                ax.add_patch(plt.Rectangle((u - w / 2, yv - hgt / 2), w, hgt, color=R.CAT_COLOR[c],
                                           ec="white", lw=0.5, hatch="xx" if c == "invalid_start" else None))
                if c == "success" and coarse and r.get("conv_time") is not None:
                    ax.text(u, yv, f"{r['conv_time']:.1f}", ha="center", va="center", fontsize=5.5, color="white")
            ax.set_xlim(ga[0] - da * 0.6, ga[-1] + da * 0.6)
            if name == "A3":
                ax.set_ylim(-0.6, len(gb) - 0.4)
                ax.set_yticks(range(len(gb)), [f"{g:g}" for g in gb])
            else:
                ax.set_ylim(gb[0] - db * 0.6, gb[-1] + db * 0.6)
            ax.set_aspect("auto")
            if i == 0:
                ax.set_title(f"κ = {k:g}", fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{MODEL_NAME[m].split(' (')[0]}\n{b}", fontsize=7.5)
            if i == len(models) - 1:
                ax.set_xlabel(a, fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=R.CAT_COLOR[c], hatch="xx" if c == "invalid_start" else None)
               for c in R.CAT_ORDER]
    fig.legend(handles, [c.replace("_", " ") for c in R.CAT_ORDER], loc="lower center", ncol=len(R.CAT_ORDER),
               fontsize=8, frameon=False)
    fig.suptitle(f"{SLICE_TITLE[name]}\nEmpirical finite-time ({R.T_SIM:g} s) convergence to the fixed target; "
                 f"numbers = convergence time [s]; small squares = refinement points", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    p = os.path.join(FIG, f"heatmap_{name}.png")
    fig.savefig(p, dpi=140)
    plt.close(fig)
    print("saved", p)


def fractions(sl):
    out = []
    for name, rows in sl.items():
        for m in R.MODELS:
            for k in R.KAPPAS:
                rr = [r for r, coarse in rows if coarse and r["model"] == m and r["kappa"] == k]
                if not rr:
                    continue
                n_all = len(R.grid_points(name))
                valid = [r for r in rr if r["category"] != "invalid_start"]
                cats = {c: sum(r["category"] == c for r in rr) for c in R.CAT_ORDER}
                ns = cats["success"]
                lo, hi = wilson(ns, len(valid))
                out.append(dict(slice=name, model=m, kappa=k, grid_points=n_all, completed=len(rr),
                                valid=len(valid), success=ns, frac_of_valid=ns / len(valid) if valid else np.nan,
                                ci95_lo=lo, ci95_hi=hi, frac_of_domain=ns / n_all, **{f"n_{c}": v for c, v in cats.items()},
                                mean_conv_time=float(np.mean([r["conv_time"] for r in rr if r["category"] == "success"]))
                                if ns else np.nan))
    return out


def plot_fractions(fr, plt):
    """Main slices only; the jittered A1 / A2 grids dashed on their parent panel."""
    names = [n for n in ("A1", "A2", "A3", "B1", "A4w") if any(f["slice"] == n for f in fr)]
    fig, axs = plt.subplots(1, len(names), figsize=(3.4 * len(names), 3.4), squeeze=False, sharey=True)
    col = {"drake": "#d64545", "exact": "#2a78d4", "planning": "#9aa0a6"}

    def line(ax, f, label, color, ls="-"):
        k = [x["kappa"] for x in f]
        y = np.array([x["frac_of_valid"] for x in f])
        ax.errorbar(k, y, yerr=[y - [x["ci95_lo"] for x in f], np.array([x["ci95_hi"] for x in f]) - y],
                    marker="o", capsize=2, lw=1.2, ls=ls, color=color, label=label, alpha=0.9 if ls == "-" else 0.6)
    for ax, n in zip(axs[0], names):
        for m in R.MODELS:
            f = [x for x in fr if x["slice"] == n and x["model"] == m]
            if f:
                line(ax, f, MODEL_NAME[m].split(" (")[0] if m != "drake" else "Drake physics", col[m])
        jn = {"A1": "A1j", "A2": "A2j"}.get(n)
        f = [x for x in fr if x["slice"] == jn and x["model"] == "drake"]
        if f:
            line(ax, f, "Drake, start jittered", col["drake"], "--")
        ax.set_xscale("log")
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(n + ": " + {"A1": "object offset", "A2": "object tilt",
                     "A3": "yaw x opening", "B1": "target offset (goal map)", "A4w": "initial velocity"}[n], fontsize=9)
        ax.set_xlabel("planner κ")
        ax.legend(fontsize=6.5, loc="lower left")
    axs[0][0].set_ylabel("success / valid coarse-grid starts")
    fig.suptitle("Sampled success fraction on each coarse grid (Wilson 95 % CI). Empirical finite-time (5 s) basin, "
                 "not a certified ROA", fontsize=9)
    fig.tight_layout()
    p = os.path.join(FIG, "fractions.png")
    fig.savefig(p, dpi=140)
    plt.close(fig)
    print("saved", p)


def plot_trajectories(name, rows, plt):
    """Drake runs of one slice: the success and failures closest in parameter space at
    the same kappa, plus the same start in every model."""
    dr = [r for r, _ in rows if r["model"] == "drake" and r["category"] != "invalid_start"]
    if not dr:
        return
    picks = []
    for k in R.KAPPAS:
        rk = [r for r in dr if r["kappa"] == k]
        s = [r for r in rk if r["category"] == "success"]
        f = [r for r in rk if r["category"] in ("dropped", "not_converged")]
        if s and f:
            picks = [s[0]] + [min(f, key=lambda r: sum((r["params"][a] - s[0]["params"][a]) ** 2 for a in r["params"]))]
            picks += [x for x in f if x["category"] != picks[1]["category"]][:1]
            break
    if not picks:
        picks = dr[:2]
    fig, axs = plt.subplots(len(picks), 4, figsize=(15, 2.6 * len(picks)), squeeze=False)
    for i, r in enumerate(picks):
        path = os.path.join(R.TRIALS, r["id"] + ".npz")
        if not os.path.exists(path):
            continue
        o = np.load(path)
        t = o["t"]
        ax = axs[i]
        ax[0].plot(t, o["e_p"], color="#2a78d4")
        ax[0].axhline(R.CONV["pos_mm"], color="#9aa0a6", ls="--", lw=1)
        ax[0].set_ylabel("‖p − p*‖ [mm]")
        ax[0].set_ylim(0, max(15, min(60, o["e_p"].max() * 1.1)))
        ax[1].plot(t, o["e_R"], color="#e8613c")
        ax[1].axhline(R.CONV["ang_deg"], color="#9aa0a6", ls="--", lw=1)
        ax[1].set_ylabel("angle(R, R*) [deg]")
        tl = t[1:] if len(o["phi"]) == len(t) - 1 else t[:len(o["phi"])]
        for f in range(o["phi"].shape[1]):
            ax[2].plot(tl, o["phi"][:, f], lw=1, label=f"finger {f + 1}")
            ax[3].plot(tl, o["Fn"][:, f], lw=1)
        ax[2].axhline(R.TOUCH_MM, color="#9aa0a6", ls="--", lw=1)
        ax[2].set_ylim(-2, 30)
        ax[2].set_ylabel("tip gap [mm] (measured)")
        ax[3].set_ylabel("measured contact force [N]")
        ax[2].legend(fontsize=6)
        ax[0].set_title(f"{r['params']}  κ={r['kappa']:g}: {r['category'].upper()}"
                        + (f" (t_c = {r['conv_time']:.1f} s)" if r.get("conv_time") is not None else "")
                        + (f" (drop at {r['drop_time']:.2f} s)" if r.get("drop_time") is not None else ""),
                        fontsize=8, loc="left")
        for a_ in ax:
            a_.set_xlabel("t [s]")
            if r.get("conv_time") is not None:
                a_.axvline(r["conv_time"], color="#1aa37a", lw=0.8)
    fig.suptitle(f"{SLICE_TITLE[name]}: representative Drake trajectories (contact controller)", fontsize=9)
    fig.tight_layout()
    p = os.path.join(FIG, f"trajectories_{name}.png")
    fig.savefig(p, dpi=120)
    plt.close(fig)
    print("saved", p)


def postures(recs, plt):
    by_id = {r["id"]: r for r in recs}
    rows = []
    for pname in R.POSTURES:
        for sl, p in R.C_STARTS:
            for s in R.trial_specs(sl, [p], R.C_MODELS, R.C_KAPPAS, posture_name=pname):
                if s["id"] in by_id:
                    rows.append(dict(by_id[s["id"]], posture=pname, slice=sl, params=p))
    if not rows:
        return []
    starts = [f"{sl} " + ",".join(f"{k.split('_')[0]}={v:g}" for k, v in p.items()) for sl, p in R.C_STARTS]
    fig, axs = plt.subplots(len(R.C_MODELS), len(R.POSTURES), figsize=(3.0 * len(R.POSTURES), 3.2 * len(R.C_MODELS)),
                            sharey=True, squeeze=False)
    for i, m in enumerate(R.C_MODELS):
        for j, pn in enumerate(R.POSTURES):
            ax = axs[i, j]
            for r in rows:
                if r["model"] != m or r["posture"] != pn:
                    continue
                y = [s for s in R.C_STARTS].index((r["slice"], r["params"]))
                x = R.C_KAPPAS.index(r["kappa"])
                ax.add_patch(plt.Rectangle((x - 0.45, y - 0.45), 0.9, 0.9, color=R.CAT_COLOR[r["category"]],
                                           hatch="xx" if r["category"] == "invalid_start" else None))
            ax.set_xlim(-0.6, len(R.C_KAPPAS) - 0.4)
            ax.set_ylim(-0.6, len(R.C_STARTS) - 0.4)
            ax.set_xticks(range(len(R.C_KAPPAS)), [f"{k:g}" for k in R.C_KAPPAS], fontsize=7)
            ax.set_yticks(range(len(starts)), starts, fontsize=7)
            ax.set_title(f"q_r,nom = {pn}" + (f"\n{m}" if True else ""), fontsize=8)
            ax.set_xlabel("planner κ", fontsize=8)
            ax.grid(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=R.CAT_COLOR[c]) for c in R.CAT_ORDER]
    fig.legend(handles, [c.replace("_", " ") for c in R.CAT_ORDER], loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.suptitle("C: nominal hand posture (homing reference only) vs initial state; object target fixed at nominal.\n"
                 "grasp = touching grasp at the target; start = the trial's own initial hand joints; open5/open15 = grasp "
                 "IK'd 5/15 mm outside; squeeze2 = 2 mm inside the ball", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    p = os.path.join(FIG, "postures.png")
    fig.savefig(p, dpi=140)
    plt.close(fig)
    print("saved", p)
    return rows


def jitter_table(sl):
    """Per kappa: how often the category of an A1 / A2 coarse point changes when the start
    is shifted by a tiny amount (A1j: dx + 0.25 mm, A2j: roll + 0.5 deg). Drake only."""
    out = []
    for jn, (ax_name, dv) in R.JITTER.items():
        base = R.SLICES[jn]["base"]
        b = {(json.dumps({k: (v + dv if k == ax_name else v) for k, v in r["params"].items()}, sort_keys=True),
              r["kappa"]): r["category"] for r, coarse in sl.get(base, []) if coarse and r["model"] == "drake"}
        j = {(json.dumps(r["params"], sort_keys=True), r["kappa"]): r["category"] for r, _ in sl.get(jn, [])}
        for k in R.KAPPAS:
            pairs = [(b[key], j[key]) for key in j if key[1] == k and key in b and "invalid_start" not in (b[key], j[key])]
            if not pairs:
                continue
            flips = sum((x == "success") != (y == "success") for x, y in pairs)
            out.append(dict(slice=base, jitter=f"{ax_name} + {dv:g}", kappa=k, pairs=len(pairs), success_flips=flips,
                            flip_frac=flips / len(pairs), base_success=sum(x == "success" for x, _ in pairs),
                            jitter_success=sum(y == "success" for _, y in pairs)))
    return out


def main(recs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import lab
    sl = by_slice(recs)
    lab.save_csv(os.path.join(FIG, "summary.csv"), [flat(r) for r in recs])
    fr = fractions(sl)
    if fr:
        lab.save_csv(os.path.join(FIG, "fractions.csv"), fr)
        plot_fractions(fr, plt)
    for name, rows in sl.items():
        if rows:
            heatmap(name, rows, plt)
            plot_trajectories(name, rows, plt)
    jt = jitter_table(sl)
    if jt:
        lab.save_csv(os.path.join(FIG, "jitter.csv"), jt)
    pr = postures(recs, plt)
    if pr:
        lab.save_csv(os.path.join(FIG, "postures.csv"), [flat(r) for r in pr])
    cats = {}
    for r in recs:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    print("trials:", len(recs), cats)
