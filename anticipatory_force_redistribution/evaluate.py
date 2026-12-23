"""Statistics for Experiments A-C, stress and relocation: success rates with Wilson 95 % intervals, paired
(matched-transition) differences with bootstrap 95 % intervals, correlations, and the Prop. 4 transient
prediction vs Drake. Writes results/summary.json and results/summary.txt.

  ../.venv/bin/python evaluate.py
"""
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from scipy.stats import spearmanr

import static_feasibility as sf

RES = os.path.join(HERE, "results")
LINES = []


def say(*a):
    s = " ".join(str(x) for x in a)
    LINES.append(s)
    print(s)


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0, c - h), min(1, c + h))


def fmt_rate(k, n):
    p, lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * p:.1f} % [{100 * lo:.1f}, {100 * hi:.1f}]"


def boot_median(x, n=4000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    b = np.median(rng.choice(x, size=(n, len(x))), axis=1)
    return (float(np.median(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))


def fmt_med(x, scale=1.0, unit=""):
    m, lo, hi = boot_median(np.asarray(x, float) * scale)
    return f"{m:.3g} [{lo:.3g}, {hi:.3g}]{unit}"


def tkey(sp):
    p = sp["plant"]
    return (p.get("obj_mass_scale"), p.get("mu"), p.get("effort_limit"), p.get("contact_stiffness"),
            tuple(sp["release"]))


def released_force(r):
    f = r["spec"]["release"]
    return float(sum(np.linalg.norm(np.array(r["F_p"])[i]) for i in f)) if "F_p" in r else np.nan


def mass(r):
    return r["spec"]["plant"].get("obj_mass_scale", 1.0) * 1.0


# ---------------------------------------------------------------- Experiment B
def exp_B(out):
    rows = load("dataset.json")
    if rows is None:
        return
    say("\n=== Experiment B: reactive controllers on every (mass, mu, effort, finger), T_prep = 0 ===")
    errs = [r for r in rows if "error" in r]
    say(f"trials {len(rows)}, solver/sim errors {len(errs)}")
    base = {}
    for r in rows:
        if "error" in r or r["spec"]["release"]:
            continue
        base[(tkey(r["spec"])[:3], r["spec"]["label"])] = r["held"]
    labels = sorted({r["spec"]["label"] for r in rows if "error" not in r})
    res = {}
    for lab in labels:
        b = [v for (k, l), v in base.items() if l == lab]
        say(f"{lab:11s} baseline 4-finger hold: {fmt_rate(sum(b), len(b))}")
    say("success by end-state static class (class measured at t_p on the controller's own grasp):")
    for lab in labels:
        cnt = collections.defaultdict(lambda: [0, 0])
        for r in rows:
            if "error" in r or not r["spec"]["release"] or r["spec"]["label"] != lab:
                continue
            if not base.get((tkey(r["spec"])[:3], lab), False):
                cl = "start_fails"
            else:
                cl = sf.margin_class(r["margin_keep"]["s"])
            cnt[cl][0] += r["success"]
            cnt[cl][1] += 1
        res[lab] = {k: dict(ok=v[0], n=v[1], rate=wilson(*v)) for k, v in cnt.items()}
        say(f"  {lab:11s} " + "; ".join(f"{c}: {fmt_rate(*cnt[c])}" for c in
                                       ("strict", "small", "marginal", "infeasible", "start_fails") if cnt[c][1]))
    out["B"] = res
    # transients of the feasible set under each controller, and correlates
    say("transients on statically feasible transitions that succeeded (median [95 % CI]):")
    feas = collections.defaultdict(list)
    for r in rows:
        if "error" in r or not r["spec"]["release"] or "margin_keep" not in r:
            continue
        if sf.margin_class(r["margin_keep"]["s"]) == "infeasible" or not base.get((tkey(r["spec"])[:3], r["spec"]["label"]), False):
            continue
        feas[r["spec"]["label"]].append(r)
    for lab, rs in feas.items():
        ok = [r for r in rs if r["success"]]
        say(f"  {lab:11s} n={len(ok)} dev_post {fmt_med([r['dev_post'] for r in ok], 1e3, ' mm')}, "
            f"v_max {fmt_med([r['vmax'] for r in ok], 1e3, ' mm/s')}, p95 v_max "
            f"{1e3 * np.percentile([r['vmax'] for r in ok], 95):.1f} mm/s, slip {fmt_med([r['slip_dist'] for r in ok], 1e3, ' mm')}, "
            f"phys. release after {fmt_med([r['released_phys_at'] for r in ok if r['released_phys_at'] is not None], 1e3, ' ms')}")
    # correlates of the reactive transient (C_gc)
    rs = [r for r in feas.get("C_gc", []) if r["success"]]
    if rs:
        y = np.array([r["vmax"] for r in rs])
        feats = dict(released_force=[released_force(r) for r in rs],
                     released_force_over_m=[released_force(r) / mass(r) for r in rs],
                     load_margin_keep=[r["margin_keep"]["s"] for r in rs],
                     mu_star_keep=[r["margin_keep"]["mu_star"] for r in rs],
                     mass=[mass(r) for r in rs], mu=[r["spec"]["plant"]["mu"] for r in rs],
                     effort=[r["spec"]["plant"]["effort_limit"] for r in rs],
                     sat_frac=[r["sat_frac"] for r in rs])
        say("  Spearman rho of C_gc peak object speed with:")
        cor = {}
        for k, v in feats.items():
            rho, p = spearmanr(v, y)
            cor[k] = (rho, p)
            say(f"    {k:24s} rho {rho:+.2f} (p {p:.1g})")
        out["B_correlates"] = cor
        # Prop. 4 prediction: dv = |F_i|/m (d + tau), with tau + d from Experiment A (base: ~5 ms incl. ZOH avg)
        fits = load(os.path.join("ident", "fits.json"))
        tau_d = 0.0
        if fits and "base" in fits and "fit" in fits["base"]:
            tau_d = fits["base"]["fit"]["fopdt"]["tau"] + fits["base"]["fit"]["fopdt"]["d"] + 0.005
        pred = np.array(feats["released_force_over_m"]) * tau_d
        rho, p = spearmanr(pred, y)
        ratio = y / np.maximum(pred, 1e-9)
        say(f"  Prop. 4 with tau + d = {1e3 * tau_d:.1f} ms (A: base fit + 5 ms mean ZOH): Spearman rho {rho:.2f}, "
            f"measured/predicted v_max median {np.median(ratio):.2f} (IQR {np.percentile(ratio, 25):.2f}-{np.percentile(ratio, 75):.2f}); "
            f"bound violated in {np.mean(ratio > 1) * 100:.0f} % of trials")
        out["B_prop4"] = dict(tau_d=tau_d, rho=rho, ratio_median=float(np.median(ratio)),
                              frac_above_bound=float(np.mean(ratio > 1)))
    # PD failures on feasible transitions: what they look like
    pdf = [r for r in feas.get("A_pd", []) if not r["success"]]
    if pdf:
        say(f"  A_pd failures on feasible transitions: {len(pdf)}; by finger "
            f"{dict(collections.Counter(FINGER[r['spec']['release'][0]] for r in pdf))}; dropped {sum(r['dropped'] for r in pdf)}")


FINGER = ["index", "middle", "ring", "thumb"]


# ---------------------------------------------------------------- Experiment C
def exp_C(out):
    rows = load("ablation.json")
    if rows is None:
        return
    say("\n=== Experiment C: anticipation ablation on statically feasible transitions ===")
    errs = [r for r in rows if "error" in r]
    say(f"trials {len(rows)}, errors {len(errs)}")
    rows = [r for r in rows if "error" not in r]
    by = collections.defaultdict(dict)
    for r in rows:
        by[(r["spec"]["label"], r["spec"]["T_prep"])][tkey(r["spec"])] = r
    labels = sorted({k[0] for k in by})
    Ts = sorted({k[1] for k in by})
    tab = {}
    say("success rate and transients per controller/schedule vs preparation time T_prep:")
    for lab in labels:
        for T in Ts:
            d = by.get((lab, T))
            if not d:
                continue
            rs = list(d.values())
            k = sum(r["success"] for r in rs)
            ok = [r for r in rs if r["success"]]
            tab[(lab, T)] = dict(ok=k, n=len(rs),
                                 vmax=float(np.median([r["vmax"] for r in ok])) if ok else np.nan,
                                 dev=float(np.median([r["dev_post"] for r in ok])) if ok else np.nan,
                                 fcm=float(np.median([r["fc_margin_min"] for r in ok if r["fc_margin_min"] is not None])) if ok else np.nan,
                                 lp_fail=int(sum(r["lp_fail"] for r in rs)))
            say(f"  {lab:9s} T={1e3 * T:5.0f} ms  {fmt_rate(k, len(rs)):32s} v_max med {1e3 * tab[(lab, T)]['vmax']:6.2f} mm/s"
                f"  dev_post med {1e3 * tab[(lab, T)]['dev']:5.3f} mm  min fc margin med {tab[(lab, T)]['fcm']:.3f}"
                f"  LP fallbacks {tab[(lab, T)]['lp_fail']}")
    out["C_table"] = {f"{k[0]}|{k[1]}": v for k, v in tab.items()}
    # matched comparisons: time vs redistribution, at equal T
    say("matched (same transition) paired differences, median [bootstrap 95 % CI]:")
    pairs = {}
    for T in Ts:
        if T == 0:
            continue
        for a, b in (("gc_ramp", "gc_react"), ("gc_opt", "gc_react"), ("gc_opt", "gc_ramp"),
                     ("gc1k_ramp", "gc1k_react"), ("gc1k_opt", "gc1k_react"), ("gc1k_opt", "gc1k_ramp"),
                     ("pd_ramp", "pd_wait"), ("ffr_ramp", "ffr_wait")):
            da, db = by.get((a, T), {}), by.get((b, T), {})
            ks = sorted(set(da) & set(db))
            if not ks:
                continue
            dv = [da[k]["vmax"] - db[k]["vmax"] for k in ks if da[k]["success"] and db[k]["success"]]
            ds = sum(da[k]["success"] for k in ks) - sum(db[k]["success"] for k in ks)
            rescued = sum((da[k]["success"] and not db[k]["success"]) for k in ks)
            broken = sum((db[k]["success"] and not da[k]["success"]) for k in ks)
            pairs[f"{a}-{b}|{T}"] = dict(n=len(ks), d_success=ds, rescued=rescued, broken=broken,
                                        dvmax=boot_median(dv))
            if T in (0.01, 0.05, 0.1, 0.3):
                say(f"  T={1e3 * T:4.0f} ms {a:8s} - {b:8s}: success +{rescued}/-{broken} of {len(ks)}; "
                    f"Δv_max {fmt_med(dv, 1e3, ' mm/s')}")
    out["C_pairs"] = pairs
    # time alone: gc_react at T vs at 0
    for lab in ("gc_react", "gc1k_react"):
        d0 = by.get((lab, 0.0), {})
        for T in (0.05, 0.3):
            dT = by.get((lab, T), {})
            ks = sorted(set(d0) & set(dT))
            dv = [dT[k]["vmax"] - d0[k]["vmax"] for k in ks if dT[k]["success"] and d0[k]["success"]]
            say(f"  waiting alone, {lab} T={1e3 * T:.0f} ms minus T=0: Δv_max {fmt_med(dv, 1e3, ' mm/s')}")
    # the strongest reactive vs the best anticipatory (1 kHz reactive vs 100 Hz ramp at 100 ms)
    for a, Ta, b, Tb in (("gc_ramp", 0.1, "gc1k_react", 0.0), ("gc1k_ramp", 0.1, "gc1k_react", 0.0)):
        da, db = by.get((a, Ta), {}), by.get((b, Tb), {})
        ks = sorted(set(da) & set(db))
        dv = [da[k]["vmax"] - db[k]["vmax"] for k in ks if da[k]["success"] and db[k]["success"]]
        dd = [da[k]["dev_post"] - db[k]["dev_post"] for k in ks if da[k]["success"] and db[k]["success"]]
        say(f"  {a}@{1e3 * Ta:.0f}ms - {b}@{1e3 * Tb:.0f}ms: success {sum(da[k]['success'] for k in ks)} vs "
            f"{sum(db[k]['success'] for k in ks)} of {len(ks)}; Δv_max {fmt_med(dv, 1e3, ' mm/s')}; Δdev {fmt_med(dd, 1e3, ' mm')}")
    # minimum successful preparation time per transition for the PD family
    for lab in ("pd_wait", "pd_ramp", "ffr_wait", "ffr_ramp"):
        ks = set()
        for T in Ts:
            ks |= set(by.get((lab, T), {}))
        mins, never = [], 0
        for k in ks:
            ok = [T for T in Ts if by.get((lab, T), {}).get(k, {}).get("success")]
            if ok:
                mins.append(min(ok))
            else:
                never += 1
        if mins or never:
            say(f"  {lab:9s}: transitions never successful at any T_prep: {never}/{len(ks)}; "
                f"successful-at-T=0: {sum(m == 0 for m in mins)}; needing T>0: {sum(m > 0 for m in mins)}")


# ---------------------------------------------------------------- stress
def exp_stress(out):
    rows = load("stress.json")
    if rows is None:
        return
    say("\n=== Stress: hardware-like actuator limits and adverse conditions (feasible transitions) ===")
    errs = [r for r in rows if "error" in r]
    say(f"trials {len(rows)}, errors {len(errs)}")
    rows = [r for r in rows if "error" not in r]
    by = collections.defaultdict(dict)
    for r in rows:
        by[(r["spec"]["stress"], r["spec"]["label"], r["spec"]["T_prep"])][tkey(r["spec"])] = r
    conds = list(dict.fromkeys(r["spec"]["stress"] for r in rows))
    res = {}
    for c in conds:
        parts = []
        for lab, T in (("ffr", 0.0), ("gc_sense", 0.0), ("gc_wait", 0.0), ("gc_wait", 0.1), ("gc_ramp", 0.02),
                       ("gc_ramp", 0.05), ("gc_ramp", 0.1), ("gc_ramp", 0.2), ("gc_opt", 0.1)):
            d = by.get((c, lab, T), {})
            if not d:
                continue
            k, n = sum(r["success"] for r in d.values()), len(d)
            vm = np.median([r["vmax"] for r in d.values() if r["success"]]) if k else np.nan
            res[f"{c}|{lab}|{T}"] = dict(ok=k, n=n, vmax=vm)
            parts.append(f"{lab}@{1e3 * T:.0f}: {k}/{n} (v {1e3 * vm:.0f})")
        say(f"  {c:14s} " + "  ".join(parts))
    out["stress"] = res
    # rescues by anticipation, per condition (ramp at best T vs reactive T=0, matched)
    say("matched rescues: transitions failing reactively (gc_wait T=0) that a ramp/opt at some T_prep <= 200 ms saves:")
    for c in conds:
        d0 = by.get((c, "gc_wait", 0.0), {})
        fail = [k for k, r in d0.items() if not r["success"]]
        saved_any, saved_ramp, saved_wait = 0, 0, 0
        for k in fail:
            if any(by.get((c, lab, T), {}).get(k, {}).get("success") for lab in ("gc_ramp", "gc_opt")
                   for T in (0.02, 0.05, 0.1, 0.2)):
                saved_any += 1
            if any(by.get((c, "gc_wait", T), {}).get(k, {}).get("success") for T in (0.02, 0.05, 0.1, 0.2)):
                saved_wait += 1
        say(f"  {c:14s} reactive failures {len(fail)}/{len(d0)}; saved by ramp/opt {saved_any}; saved by waiting alone {saved_wait}")
        res[f"{c}|rescue"] = dict(fail=len(fail), n=len(d0), saved_anticip=saved_any, saved_wait=saved_wait)


# ---------------------------------------------------------------- relocation
def exp_relocate(out):
    rows = load("relocate.json")
    if rows is None:
        return
    say("\n=== Temporary release + relocation (25 deg along the equator) + recontact ===")
    errs = [r for r in rows if "error" in r]
    say(f"trials {len(rows)}, errors {len(errs)}")
    rows = [r for r in rows if "error" not in r]
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["spec"]["label"], r["spec"]["T_prep"])].append(r)
    res = {}
    for (lab, T), rs in sorted(by.items()):
        k = sum(r["success"] for r in rs)
        rel = sum(r["released_phys_at"] is not None for r in rs)
        back = sum(r["contact_back_at"] is not None for r in rs)
        held = sum(r["held"] for r in rs)
        res[f"{lab}|{T}"] = dict(ok=k, n=len(rs), released=rel, recontact=back, held=held)
        say(f"  {lab:8s} T={1e3 * T:4.0f} ms  success {fmt_rate(k, len(rs)):30s} physical release {rel}, recontact {back}, held {held}")
    out["relocate"] = res


def main():
    out = {}
    fits = load(os.path.join("ident", "fits.json"))
    if fits:
        say("=== Experiment A (see results/ident/ident_log.txt) ===")
        say(open(os.path.join(RES, "ident", "ident_log.txt")).read().rstrip())
    exp_B(out)
    exp_C(out)
    exp_stress(out)
    exp_relocate(out)
    json.dump(out, open(os.path.join(RES, "summary.json"), "w"), indent=1, default=float)
    open(os.path.join(RES, "summary.txt"), "w").write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
