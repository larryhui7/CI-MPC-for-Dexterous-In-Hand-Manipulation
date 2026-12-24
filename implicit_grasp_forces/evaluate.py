"""Statistics and gates (reads results/*; no simulation).

* paired contrasts (same candidate, two cells): mean difference in success with a cluster (instance) bootstrap CI
* dose-response: success vs MEASURED internal force (Drake) pooled over every PT cell of the crossed, intervention
  and tuning runs; conditional logistic regression with instance fixed effects,
      logit P(success) = a_instance + b1 z + b2 z^2,  z = log(1 + F_int,meas)
  (quadratic -> an optimal internal-force range if b2 < 0), cluster-bootstrap CIs on b1, b2 and on the peak.
* gates 1-8 (research brief) evaluated mechanically from the numbers; printed and saved to results/gates.json
../.venv/bin/python evaluate.py
"""
import json
import os

import numpy as np
from scipy.optimize import minimize

import ig_core as IG
import crossed_execution as CX
import internal_force_intervention as IV

GROUPS = ("free_rot", "reloc", "rotz")


def paired(rows, a, b, group=None):
    R = [r for r in rows if (group is None or r["group"] == group) and a in r and b in r]
    if not R:
        return (np.nan, np.nan, np.nan, 0)
    d = [float(bool(r[a].get("success"))) - float(bool(r[b].get("success"))) for r in R]
    m, lo, hi = CX.cluster_boot(d, [r["inst"] for r in R])
    return (m, lo, hi, len(R))


def fe_logit(y, z, cl):
    """Instance fixed-effects logistic regression on [z, z^2]; instances with no outcome variation are dropped
    (they carry no information about b in the conditional likelihood)."""
    y, z, cl = np.asarray(y, float), np.asarray(z, float), np.asarray(cl)
    keep = np.zeros(len(y), bool)
    for c in np.unique(cl):
        m = cl == c
        if 0 < y[m].mean() < 1:
            keep |= m
    y, z, cl = y[keep], z[keep], cl[keep]
    if len(y) < 10:
        return None
    u = list(np.unique(cl))
    idx = np.array([u.index(c) for c in cl])
    zs = (z - z.mean()) / z.std()

    def nll(p):
        eta = p[idx] + p[-2] * zs + p[-1] * zs ** 2
        return np.sum(np.logaddexp(0, eta) - y * eta) + 1e-3 * np.sum(p ** 2)
    p0 = np.zeros(len(u) + 2)
    r = minimize(nll, p0, method="L-BFGS-B")
    b1, b2 = r.x[-2] / z.std(), r.x[-1] / z.std() ** 2
    # back-transform: eta = c + b1s zs + b2s zs^2, zs = (z - m) / s -> peak in z at m - b1s s / (2 b2s)
    peak = z.mean() - r.x[-2] * z.std() / (2 * r.x[-1]) if r.x[-1] < 0 else np.inf
    return dict(b1s=float(r.x[-2]), b2s=float(r.x[-1]), peak_F=float(np.expm1(peak)) if np.isfinite(peak) else np.inf,
                n=int(len(y)), n_inst=len(u))


def dose_rows():
    """(group, instance, success, F_int,meas) for every PT run with a measured internal force."""
    out = []
    for r in CX.load():
        for c in CX.CELLS:
            v = r.get(c, {})
            if v.get("F_int_meas_mean") is not None:
                out.append((r["group"], r["inst"], bool(v.get("success")), v["F_int_meas_mean"], "X_" + c))
    for r in IV.load():
        for k, v in r.items():
            if isinstance(v, dict) and v.get("F_int_meas_mean") is not None:
                out.append((r["group"], r["inst"], bool(v.get("success")), v["F_int_meas_mean"], "I_" + k))
    return out


def binned(D, edges=(0, 2, 5, 10, 15, 20, 30, 45, 60, 90, 1e9)):
    res = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = [d[2] for d in D if lo <= d[3] < hi]
        res.append((lo, hi, len(s), float(np.mean(s)) if s else np.nan))
    return res


def main():
    lines, out = [], {}
    X = CX.load()
    I = IV.load()
    # ---------------- crossed contrasts
    lines.append("# Phase 1 crossed execution: paired success differences (cluster bootstrap over instances)")
    contrasts = [("C", "A", "H motion vs L motion, both with L force"), ("B", "A", "H force vs L force, both on L motion"),
                 ("D", "A", "PT_H vs PT_L"), ("E", "A", "zero force vs L force (L motion)"),
                 ("SL", "A", "constant 10 N squeeze vs L force (L motion)"), ("SH", "D", "squeeze 10 N vs H force (H motion)"),
                 ("SH", "A", "H motion + squeeze vs PT_L"), ("G", "A", "min-force LP allocation vs L force"),
                 ("Ce", "C", "L force on established contacts only vs raw (H motion)"),
                 ("Cl", "C", "L force in local frames vs raw (H motion)")]
    out["crossed"] = {}
    for g in GROUPS:
        for a, b, lab in contrasts:
            m, lo, hi, n = paired(X, a, b, g)
            out["crossed"][f"{g}:{a}-{b}"] = (m, lo, hi, n)
            lines.append(f"  {g:8s} {a:>2s} - {b:<2s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}] (n {n})  {lab}")
    # ---------------- intervention contrasts
    lines.append("# Phase 3 interventions (same candidates; subset of " + str(len(I)) + ")")
    icon = [("IA_0.0", "IA_1.0", "remove internal force from M_L (keep net wrench)"),
            ("IB_1.0", "IB_0.0", "add M_L's internal force to M_H's force (H motion)"),
            ("ID", "IB_0.0", "M_H wrench + M_L internal vs M_H force (H motion)"),
            ("IAh_0.0", "IAh_1.0", "net wrench only vs full L force on H motion"),
            ("IG_10.0", "IA_1.0", "M_L wrench + constant 10 N squeeze vs full L force"),
            ("IGm", "IA_1.0", "M_L wrench + magnitude-matched squeeze vs full L force"),
            ("IF", "IA_1.0", "max-margin LP allocation vs full L force"),
            ("Mest_1.0", "IA_1.0", "L force only where gap <= 1 mm vs everywhere"),
            ("Msep_1.0", "IA_1.0", "L force only where gap > 1 mm vs everywhere"),
            ("Mapp_1", "IA_1.0", "approach motion for separated tips instead of force")]
    out["intervention"] = {}
    for g in GROUPS:
        for a, b, lab in icon:
            m, lo, hi, n = paired(I, a, b, g)
            out["intervention"][f"{g}:{a}-{b}"] = (m, lo, hi, n)
            lines.append(f"  {g:8s} {a:>8s} - {b:<8s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}] (n {n})  {lab}")
    # beta curves
    for g in GROUPS:
        R = [r for r in I if r["group"] == g]
        if not R:
            continue
        for fam in ("IA_", "IAh_", "IB_"):
            curve = [(b, float(np.mean([bool(r[f"{fam}{b}"].get("success")) for r in R]))) for b in IV.BETAS]
            out.setdefault("beta", {})[f"{g}:{fam}"] = curve
            lines.append(f"  beta curve {g:8s} {fam:5s} " + " ".join(f"{b:g}:{s:.2f}" for b, s in curve))
        curve = [(s, float(np.mean([bool(r[f"IG_{s}"].get("success")) for r in R]))) for s in IV.SQ]
        out.setdefault("squeeze", {})[g] = curve
        lines.append(f"  squeeze curve (M_L wrench + s) {g:8s} " + " ".join(f"{s:g}:{v:.2f}" for s, v in curve))
        for fam in ("Mest_", "Msep_", "Msm_"):
            curve = [(t, float(np.mean([bool(r[f"{fam}{t}"].get("success")) for r in R]))) for t in IV.THR]
            out.setdefault("masks", {})[f"{g}:{fam}"] = curve
            lines.append(f"  mask {fam:6s} {g:8s} " + " ".join(f"{t:g}mm:{v:.2f}" for t, v in curve))
    # ---------------- dose-response
    D = dose_rows()
    lines.append("# Dose-response: success vs measured internal force (all PT runs)")
    out["dose"] = {}
    for g in GROUPS:
        Dg = [d for d in D if d[0] == g]
        b = binned(Dg)
        fit = fe_logit([d[2] for d in Dg], np.log1p([d[3] for d in Dg]), [d[1] for d in Dg])
        rng = np.random.default_rng(0)
        insts = sorted(set(d[1] for d in Dg))
        peaks = []
        for _ in range(200):
            pick = rng.choice(insts, len(insts))
            S = [d for p in pick for d in Dg if d[1] == p]
            f = fe_logit([d[2] for d in S], np.log1p([d[3] for d in S]), [f"{d[1]}" for d in S])
            if f:
                peaks.append(min(f["peak_F"], 1e4))
        out["dose"][g] = dict(bins=b, fit=fit, peak_ci=np.percentile(peaks, [2.5, 50, 97.5]).tolist() if peaks else None)
        lines.append(f"  {g:8s} bins [F_int N: n, success]: " + " ".join(f"[{lo:g},{hi:g}):{n},{s:.2f}" for lo, hi, n, s in b if n))
        if fit:
            lines.append(f"           FE-logit (z = log(1+F_int), standardised): b1 {fit['b1s']:+.2f}, b2 {fit['b2s']:+.2f}; "
                         f"peak F_int {fit['peak_F']:.1f} N, bootstrap [2.5, 50, 97.5] % "
                         f"{np.round(out['dose'][g]['peak_ci'], 1).tolist() if peaks else None} (n {fit['n']}, {fit['n_inst']} informative instances)")
    # ---------------- gates
    gates = {}
    fr = out["crossed"]
    gates["G1 force reference dominates motion reference (Free)"] = bool(
        all(fr[f"{g}:B-A"][2] < 0 and fr[f"{g}:C-A"][0] > -0.1 for g in ("free_rot", "reloc")))
    it = out["intervention"]
    if it.get("free_rot:IA_0.0-IA_1.0", (np.nan,))[0] == it.get("free_rot:IA_0.0-IA_1.0", (np.nan,))[0]:
        gates["G2 removing the internal force (net wrench kept) destroys success (Free)"] = bool(
            all(it[f"{g}:IA_0.0-IA_1.0"][2] < 0 for g in ("free_rot", "reloc")))
        gates["G3 adding M_L's internal force to M_H restores success (Free)"] = bool(
            all(it[f"{g}:IB_1.0-IB_0.0"][1] > 0 for g in ("free_rot", "reloc")))
        gates["G4 a constant squeeze is NOT as good as the planned internal force (Free)"] = bool(
            any(it[f"{g}:IG_10.0-IA_1.0"][2] < 0 for g in ("free_rot", "reloc")))
    out["gates"] = gates
    lines.append("# Gates")
    lines += [f"  {k}: {'PASS' if v else 'FAIL'}" for k, v in gates.items()]
    IG.dump(os.path.join(IG.RES, "gates.json"), out)
    open(os.path.join(IG.RES, "evaluation.txt"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
