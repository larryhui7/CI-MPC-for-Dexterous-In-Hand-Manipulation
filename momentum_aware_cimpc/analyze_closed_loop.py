"""Closed-loop analysis (Phases 12, 14, 16): tables, paired statistics, one-step prediction error of the
planner inside the loop (Part B: does the executed CI-MPC ever enter regimes where momentum matters?).

Paired design: for every (system, task, b, controller[, seed]) the planners share the start state, task and
plant; differences are paired. Statistics: median paired difference with a bootstrap 95% CI (10k resamples) and
the Wilcoxon signed-rank p-value; "noise floor" = |A - Ab| at b = 0.5, where both planners have identical
dynamics (only the LM regularisation acts on the extra state).
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

import common as C


def load(kind="rotz"):
    d = os.path.join(C.RESULTS, "closed_loop" if kind == "rotz" else "closed_loop_free")
    rows = []
    for f in glob.glob(os.path.join(d, "*.json")):
        r = json.load(open(f))
        if "error" in r:
            rows.append({**r["spec"], "error": r["error"][:120]})
            continue
        row = {**r["spec"], **r["metrics"], "wall": r["wall"], "hash": os.path.basename(f)[:-5]}
        tf = os.path.join(C.TRAJ, "closed_loop" if kind == "rotz" else "closed_loop_free", row["hash"] + ".npz")
        if kind == "rotz" and os.path.exists(tf):
            z = np.load(tf)
            t, yaw = z["t"], z["yaw"]
            k = np.arange(len(z["pred_yaw1"]))
            idx = np.searchsorted(t, 0.1 * (k + 1) - 1e-9)
            ok = idx < len(t)
            e1 = np.degrees(z["pred_yaw1"][ok] - yaw[idx[ok]])
            row["pred1_rms_deg"] = float(np.sqrt(np.mean(e1 ** 2)))
            row["pred1_p95_deg"] = float(np.percentile(np.abs(e1), 95))
        rows.append(row)
    d = pd.DataFrame(rows)
    if "seed" not in d:
        d["seed"] = 0
    d["seed"] = d["seed"].fillna(0).astype(int)
    d["inertia_scale"] = d["inertia_scale"].fillna(1.0) if "inertia_scale" in d else 1.0
    if "error" not in d:
        d["error"] = np.nan
    return d


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(x, (n, len(x))), axis=1)
    return float(np.median(x)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def paired(d, a, b, metric, keys):
    pa = d[d.planner == a].set_index(keys)[metric]
    pb = d[d.planner == b].set_index(keys)[metric]
    j = pd.concat([pa.rename("a"), pb.rename("b")], axis=1).dropna()
    diff = j.b - j.a
    med, lo, hi = boot_ci(diff)
    try:
        from scipy.stats import wilcoxon
        p = float(wilcoxon(diff).pvalue) if (diff != 0).any() and len(diff) > 5 else np.nan
    except Exception:  # noqa: BLE001
        p = np.nan
    return dict(n=int(len(j)), median_diff=med, ci_lo=lo, ci_hi=hi, p_wilcoxon=p,
                frac_b_better=float(np.mean(diff < 0)) if len(diff) else np.nan,
                median_a=float(j.a.median()) if len(j) else np.nan, median_b=float(j.b.median()) if len(j) else np.nan)


def summary_rotz():
    d = load("rotz")
    out = {}
    err = d[d.error.notna()]
    out["errors"] = err[["system", "task", "b", "planner", "controller", "error"]].to_dict("records") if len(err) else []
    d = d[d.error.isna()]
    keys = ["system", "task", "b", "controller", "seed", "inertia_scale"]
    main = d[(d.seed == 0) & (d.inertia_scale == 1.0) & d.planner.isin(["A", "Ab", "Q0", "F"])]
    out["tables"] = {}
    for (system, ctrl), g in main.groupby(["system", "controller"]):
        tb = g.pivot_table(index=["task", "b"], columns="planner", values="rms_err_deg")
        out["tables"][f"{system}/{ctrl}/rms_err_deg"] = tb.round(2).reset_index().to_dict("records")
    # noise floor (identical dynamics)
    nf = main[main.b == 0.5].pivot_table(index=["system", "task", "controller"], columns="planner",
                                         values="rms_err_deg")
    nf = (nf["A"] - nf["Ab"]).abs()
    out["noise_floor_A_vs_Ab_b0.5"] = dict(median=float(nf.median()), max=float(nf.max()), n=int(len(nf)))
    # paired comparisons, all main conditions, and the low-damping subset
    out["paired"] = {}
    for sub, mk in (("all", main.b > 0), ("low_b", main.b <= 5e-4), ("b0.5", main.b == 0.5)):
        for ctrl in ("contact", "pd"):
            s = main[mk & (main.controller == ctrl)]
            for a, b in (("A", "F"), ("Ab", "F"), ("Q0", "F"), ("A", "Ab")):
                out["paired"][f"{sub}/{ctrl}/{a}->{b}/rms"] = paired(s, a, b, "rms_err_deg", keys)
    # seeds
    sd = d[(d.seed > 0)]
    if len(sd):
        out["seeds"] = {}
        for (task, b), g in sd.groupby(["task", "b"]):
            for a, bb in (("A", "F"), ("Ab", "F"), ("Q0", "F"), ("A", "Ab")):
                out["seeds"][f"{task}/b{b:g}/{a}->{bb}"] = paired(g, a, bb, "rms_err_deg", keys)
        allseed = sd
        for a, bb in (("A", "F"), ("Ab", "F"), ("Q0", "F"), ("A", "Ab")):
            out["seeds"][f"ALL/{a}->{bb}"] = paired(allseed, a, bb, "rms_err_deg", keys)
            out["seeds"][f"lowb/{a}->{bb}"] = paired(allseed[allseed.b <= 5e-4], a, bb, "rms_err_deg", keys)
        out["seed_spread"] = sd.groupby(["task", "b", "planner"]).rms_err_deg.agg(["median", "min", "max"]).round(2) \
            .reset_index().to_dict("records")
    # one-step prediction in the loop
    if "pred1_rms_deg" in main:
        out["pred1"] = main.groupby(["system", "controller", "planner"]).pred1_rms_deg.median().round(3) \
            .reset_index().to_dict("records")
        out["pred1_lowb"] = main[main.b <= 5e-4].groupby(["system", "controller", "planner"]).pred1_rms_deg \
            .median().round(3).reset_index().to_dict("records")
    out["contact_free_frac"] = main.groupby(["system", "controller"]).contact_free_frac.describe() \
        .round(4).reset_index().to_dict("records")
    out["timing"] = main.groupby(["system", "planner"]).solve_med.median().round(3).reset_index().to_dict("records")
    sec = d[d.planner.isin(["Fk", "Fv"]) | (d.inertia_scale != 1.0) | (d.task == "fast30")]
    if len(sec):
        out["secondary"] = sec.pivot_table(index=["task", "b", "inertia_scale"], columns="planner",
                                           values="rms_err_deg").round(2).reset_index().to_dict("records")
    C.save_json(os.path.join(C.RESULTS, "closed_loop_summary.json"), out)
    return d, out


def summary_free():
    d = load("free")
    out = {}
    if not len(d):
        return d, out
    if "error" in d:
        out["errors"] = d[d.error.notna()][["system", "task", "beta", "planner", "controller", "error"]] \
            .to_dict("records")
        d = d[d.error.isna()]
    keys = ["system", "task", "beta", "controller", "seed"]
    main = d[d.seed == 0]
    out["tables"] = {}
    for (system, ctrl), g in main.groupby(["system", "controller"]):
        for met in ("rms_orient_err_deg", "max_pos_err_mm", "t_end"):
            tb = g.pivot_table(index=["task", "beta"], columns="planner", values=met)
            out["tables"][f"{system}/{ctrl}/{met}"] = tb.round(2).reset_index().to_dict("records")
    out["drops"] = main.groupby(["system", "controller", "planner"]).dropped.sum().reset_index().to_dict("records")
    out["paired"] = {}
    for system in main.system.unique():
        s = main[main.system == system]
        for a, b in (("A", "F"), ("Q0", "F")):
            out["paired"][f"{system}/{a}->{b}/orient"] = paired(s, a, b, "rms_orient_err_deg", keys)
            out["paired"][f"{system}/{a}->{b}/pos"] = paired(s, a, b, "max_pos_err_mm", keys)
    sd = d[d.seed > 0]
    if len(sd):
        out["seeds"] = {}
        for system in sd.system.unique():
            for a, b in (("A", "F"), ("Q0", "F")):
                out["seeds"][f"{system}/{a}->{b}/orient"] = paired(sd[sd.system == system], a, b,
                                                                   "rms_orient_err_deg", keys)
    out["timing"] = main.groupby(["system", "planner"]).solve_med.median().round(3).reset_index().to_dict("records")
    C.save_json(os.path.join(C.RESULTS, "closed_loop_free_summary.json"), out)
    return d, out


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "rotz"
    d, out = summary_rotz() if which == "rotz" else summary_free()
    for k, v in out.items():
        if k in ("tables", "seed_spread", "secondary"):
            continue
        if isinstance(v, dict):
            for kk, vv in v.items():
                print(k, kk, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in vv.items()}
                      if isinstance(vv, dict) else vv)
        else:
            print(k, v)
