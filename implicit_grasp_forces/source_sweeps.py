"""Phases 6 + 10: where does the planned internal force come from, and what does it do in Drake?

PLANNER / PHYSICS sweeps (consistent planner + Drake, re-planned): for each setting and instance,
  box-DDP on M_L(setting) from U = 0, 100 iterations (repo planner, repo cost) -> Q, X_L, F_L;  M_H(setting)(Q) -> X_H, F_H
  planned-force decomposition (own geometry): sum |F|, |F_i|, |F_w|, force on tips with gap > 1 mm
  Drake PT cells (same gains): A (X_L, F_L), E (X_L, 0), B (X_L, F_H), W (X_L, F_w(F_L) only), S (X_L, squeeze 10 N),
                               C (X_H, F_L), D (X_H, F_H);  CR (Q)
  families: kappa {30, 300, 1000, 3000, 10000} | Kp {50, 200, 400} (planner Kp = Drake joint kp / kp_scale) |
            mu {0.3, 0.6, 1.2} | mass {0.1, 0.25, 0.5, 1.0} | gravity scale {0, .25, .5, .75, 1.25} |
            gravity direction {-x, +y, +z(up)} | gravity mismatch (plan g_p, execute g_e) {(0, 1), (1, 0), (0.5, 1)}
  base = repo setting (kappa 100, Kp 100, mu 1, Free 1 kg / RotZ 0.1 kg, g = -9.81 z) re-run here as 'base'.
EXECUTION sweeps (no re-planning; the multifidelity ddpL final candidate of each instance):
  kp_scale {0.25, 0.5 (tuned), 1, 2, 4}; force feed-forward gain gamma: F = gamma F_L {0 .. 2};
  LQ force weight cc_w_f {0, 0.001, 0.1 (tuned Free), 1, 10}
../.venv/bin/python source_sweeps.py run [family ...] | analyze
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

import ig_core as IG

OUT = os.path.join(IG.RES, "sweeps")
os.makedirs(OUT, exist_ok=True)
G0 = 9.81
CELLS = ("A", "E", "B", "W", "S", "C", "D", "CR")
KEEP = ("J_P", "success", "drop_t", "n_contact_mean", "F_meas_sum_mean", "F_int_meas_mean", "F_cmd_sum_mean",
        "F_cmd_sep_share", "peak_tau", "sat_frac", "error")


def settings():
    S = {"base": {}}
    for k in (30.0, 300.0, 1000.0, 3000.0, 10000.0):
        S[f"kappa_{k:g}"] = dict(kappa=k)
    for k in (50.0, 200.0, 400.0):
        S[f"Kp_{k:g}"] = dict(Kp=k)
    for k in (0.3, 0.6, 1.2):
        S[f"mu_{k:g}"] = dict(mu=k)
    for k in (0.1, 0.25, 0.5, 1.0):
        S[f"mass_{k:g}"] = dict(obj_mass=k)
    for k in (0.0, 0.25, 0.5, 0.75, 1.25):
        S[f"g_{k:g}"] = dict(_g=(0.0, 0.0, -G0 * k))
    S["gdir_-x"] = dict(_g=(-G0, 0.0, 0.0))
    S["gdir_+y"] = dict(_g=(0.0, G0, 0.0))
    S["gdir_+z"] = dict(_g=(0.0, 0.0, G0))
    for gp, ge in ((0.0, 1.0), (1.0, 0.0), (0.5, 1.0)):
        S[f"gmis_{gp:g}_{ge:g}"] = dict(_g=(0.0, 0.0, -G0 * gp), _ge=(0.0, 0.0, -G0 * ge))
    return S


def family(name):
    return name.split("_")[0]


def job(args):
    setting, iname = args
    import executor as E
    import force_policies as FP
    import internal_force_intervention as IV
    import crossed_execution as CX
    path = os.path.join(OUT, f"{setting}__{iname}.json")
    if os.path.exists(path):
        return path
    base = [i for i in IG.instances() if i.name == iname][0]
    over = dict(settings()[setting])
    gp = over.pop("_g", (0.0, 0.0, -G0))
    ge = over.pop("_ge", gp)
    if "obj_mass" in over and abs(over["obj_mass"] - base.cfg["obj_mass"]) < 1e-12:
        over.pop("obj_mass")
    v = IG.variant(base, gravity=gp, **over)
    ve = IG.variant(base, gravity=ge, **over)
    P = v.P
    out = dict(setting=setting, inst=iname, over=over, g_plan=gp, g_exec=ge)
    try:
        X, U, info = IG.mpc.box_ddp(P.m, v.x0, np.zeros((IG.N, IG.NU)), v.cost(), v.cfg, P.q_lim, 100)
    except Exception as ex:      # noqa: BLE001
        out["error"] = repr(ex)[:200]
        IG.dump(path, out)
        return path
    Q = IG.MH.commands(X, U)
    lname = IG.lname(v.cfg["kappa"])
    rL = IG.model_plan(v, lname, Q=Q)
    rH = IG.model_plan(v, "H", Q=Q)
    out["J_plan"] = float(info["costs"][-1])
    out["planL"] = CX.plan_metrics(v, rL)
    out["planL_success"] = bool(v.metrics(rL["X"]).get("success"))
    if rH["ok"]:
        out["planH"] = CX.plan_metrics(v, rH)
    cells = {"A": (rL["X"], FP.plan(rL["F"])), "E": (rL["X"], FP.zero()), "W": (rL["X"], IV.pol_scale(rL["F"], 0.0)),
             "S": (rL["X"], FP.squeeze(10.0))}
    if rH["ok"]:
        cells.update({"B": (rL["X"], FP.plan(rH["F"])), "C": (rH["X"], FP.plan(rL["F"])),
                      "D": (rH["X"], FP.plan(rH["F"]))})
    for c, (Xr, pol) in cells.items():
        e = E.execute(ve, Xr, rL["F"], policy=pol, U=rL["U"], gravity=ge)
        out[c] = {k: e.get(k) for k in KEEP if k in e}
    e = E.execute(ve, executor="CR", Q=Q, gravity=ge)
    out["CR"] = {k: e.get(k) for k in KEEP if k in e}
    IG.dump(path, out)
    return path


# ---------------------------------------------------------------- execution-only sweeps
EXEC = {}
for _k in (0.25, 1.0, 2.0, 4.0):
    EXEC[f"kps_{_k:g}"] = dict(true=dict(kp_scale=_k))
for _k in (0.0, 0.25, 0.5, 0.75, 1.25, 1.5, 2.0):
    EXEC[f"ffgain_{_k:g}"] = dict(gamma=_k)
for _k in (0.0, 0.001, 1.0, 10.0):
    EXEC[f"wf_{_k:g}"] = dict(true=dict(cc_w_f=_k))
EXEC["exec_base"] = {}
for _k in (0.7, 2.0):
    EXEC[f"eff_{_k:g}"] = dict(true=dict(effort_limit=_k))
    EXEC[f"effsq_{_k:g}"] = dict(true=dict(effort_limit=_k), squeeze=10.0)
EXEC["sq_10"] = dict(squeeze=10.0)


def exec_job(args):
    setting, iname = args
    import executor as E
    import force_policies as FP
    path = os.path.join(OUT, f"X_{setting}__{iname}.json")
    if os.path.exists(path):
        return path
    inst = [i for i in IG.instances() if i.name == iname][0]
    Q, meta = IG.candidates(inst)
    sel = [k for k, m in enumerate(meta) if m["source"] in ("ddpL", "ddpL_oracle") and m.get("accepted")]
    sp = EXEC[setting]
    rows = []
    for c in sel:
        rL = IG.model_plan(inst, "L", Q=Q[c])
        g = sp.get("gamma", 1.0)
        pol = FP.squeeze(sp["squeeze"]) if "squeeze" in sp else FP.plan(g * rL["F"])
        e = E.execute(inst, rL["X"], rL["F"], policy=pol, U=rL["U"], true=sp.get("true"))
        rows.append(dict(idx=c, it=meta[c]["it"], final=meta[c]["final"], **{k: e.get(k) for k in KEEP if k in e}))
    IG.dump(path, dict(setting=setting, inst=iname, rows=rows))
    return path


def run(fams=None):
    names = [i.name for i in IG.instances()]
    S = [s for s in settings() if fams is None or family(s) in fams or s in fams]
    jobs = [(s, n) for s in S for n in names]
    X = [s for s in EXEC if fams is None or "exec" in fams or s in fams]
    xjobs = [(s, n) for s in X for n in names]
    with Pool(12) as p:
        for i, r in enumerate(p.imap_unordered(job, jobs)):
            if i % 50 == 0:
                print(i, len(jobs), os.path.basename(r), flush=True)
        for i, r in enumerate(p.imap_unordered(exec_job, xjobs)):
            if i % 50 == 0:
                print("X", i, len(xjobs), flush=True)


def analyze():
    import crossed_execution as CX
    lines, out = [], {}
    names = [i.name for i in IG.instances()]
    for s in settings():
        rows = []
        for n in names:
            p = os.path.join(OUT, f"{s}__{n}.json")
            if os.path.exists(p):
                r = json.load(open(p))
                if "error" not in r:
                    r["group"] = IG.group_of(n)
                    rows.append(r)
        if not rows:
            continue
        out[s] = {}
        for g in ("free_rot", "reloc", "rotz"):
            R = [r for r in rows if r["group"] == g]
            if not R:
                continue
            res = dict(n=len(R))
            for c in CELLS:
                v = [bool(r[c].get("success")) for r in R if c in r]
                res[c] = float(np.mean(v)) if v else np.nan
                res[f"{c}_drop"] = float(np.mean([r[c].get("drop_t") is not None for r in R if c in r])) if v else np.nan
                res[f"{c}_Fint"] = float(np.mean([r[c].get("F_int_meas_mean", np.nan) for r in R if c in r])) if v else np.nan
            for k in ("F_tot", "F_int", "F_w", "F_sep"):
                res[f"L_{k}"] = float(np.mean([r["planL"][k] for r in R]))
                hv = [r["planH"][k] for r in R if "planH" in r]
                res[f"H_{k}"] = float(np.mean(hv)) if hv else np.nan
            res["planL_success"] = float(np.mean([r["planL_success"] for r in R]))
            out[s][g] = res
            lines.append(f"{s:14s} {g:8s} n={len(R):2d} | plan L: sum {res['L_F_tot']:6.1f} int {res['L_F_int']:5.1f} "
                         f"w {res['L_F_w']:5.1f} sep {res['L_F_sep']:5.1f} (model success {res['planL_success']:.2f}) | "
                         f"H: sum {res['H_F_tot']:5.1f} int {res['H_F_int']:5.1f} | Drake success " +
                         " ".join(f"{c} {res[c]:.2f}" for c in CELLS) + f" | A drop {res['A_drop']:.2f}, "
                         f"A meas F_int {res['A_Fint']:.1f}")
    for s in EXEC:
        rows = []
        for n in names:
            p = os.path.join(OUT, f"X_{s}__{n}.json")
            if os.path.exists(p):
                for r in json.load(open(p))["rows"]:
                    r["group"] = IG.group_of(n)
                    rows.append(r)
        if not rows:
            continue
        out[f"X_{s}"] = {}
        for g in ("free_rot", "reloc", "rotz"):
            R = [r for r in rows if r["group"] == g]
            res = dict(n=len(R), success=float(np.mean([bool(r.get("success")) for r in R])),
                       drop=float(np.mean([r.get("drop_t") is not None for r in R])),
                       Fint=float(np.nanmean([r.get("F_int_meas_mean", np.nan) for r in R])),
                       sat=float(np.nanmean([r.get("sat_frac", np.nan) for r in R])))
            out[f"X_{s}"][g] = res
            lines.append(f"EXEC {s:12s} {g:8s} n={res['n']:3d} success {res['success']:.2f} drop {res['drop']:.2f} "
                         f"meas F_int {res['Fint']:.1f} sat {res['sat']:.3f}")
    IG.dump(os.path.join(IG.RES, "sweeps_summary.json"), out)
    open(os.path.join(IG.RES, "sweeps_summary.txt"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    if mode == "run":
        run(sys.argv[2:] or None)
    analyze()
