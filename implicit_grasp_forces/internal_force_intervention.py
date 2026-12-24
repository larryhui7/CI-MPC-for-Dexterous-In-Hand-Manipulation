"""Phase 3: internal-force interventions lambda(beta) = lambda_w + beta lambda_int, and Phase 4 feed-forward masks.

Decomposition at run time (every 10 ms tick) on the MEASURED geometry: contact points p_f = tip-sphere points
facing the object, object centre c (Drake), active set = fingers with a non-zero commanded force (the planned
force is applied there, separated or not), Euclidean pseudoinverse: F_w = G^+ G F, F_i = F - F_w.
(The 'plan geometry' variant -- decomposition on the model's own predicted state -- is reported in
force_decomposition.py; the two differ only by the geometric mismatch.)

Interventions (all on the same command sequence Q; X_L / X_H motion references as in crossed_execution):
  I_A(beta)   X_L, F_wL + beta F_iL                  (remove / scale M_L's internal force)
  I_Ah(beta)  X_H, F_wL + beta F_iL                  (same force on M_H's motion)
  I_B(beta)   X_H, F_H + beta F_iL                   (add M_L's internal force to M_H)
  I_C         X_H, F_wL                              (= I_Ah(0): net wrench of M_L only)
  I_D         X_H, F_wH + F_iL                       (internal force of M_L only)
  I_E         X_L, LP allocation min normal force    (= crossed G)
  I_F         X_L, LP allocation maximum friction margin (normal <= 30 N)
  I_G(s)      X_L, F_wL + s * inward unit normal on fingers with commanded force (constant squeeze)
  I_Gm        X_L, F_wL + squeeze of magnitude |F_iL,f| per finger, along the inward normal (magnitude-matched,
              direction-free: tests whether the *structure* of the planned internal force matters)
Masks (Phase 4, on X_L, F_L): established-only / separated-only / smooth gate at thresholds
  0.1 0.25 0.5 1 2 5 10 mm; approach (separated fingers: joint-reference offset instead of force).
../.venv/bin/python internal_force_intervention.py run [main]
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

import ig_core as IG

OUT = os.path.join(IG.RES, "intervention")
os.makedirs(OUT, exist_ok=True)
BETAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
SQ = [0.0, 2.0, 5.0, 10.0, 20.0, 30.0]
THR = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]   # mm
KEEP = ("J_P", "success", "drop_t", "peak_tau", "sat_frac", "n_contact_mean", "F_meas_sum_mean", "F_cmd_sum_mean",
        "F_cmd_sep_share", "F_int_meas_mean", "F_w_meas_mean", "error")


def split(ctx, F):
    """Runtime decomposition of F (4,3) on the measured geometry."""
    import scene
    geo = ctx.meas.geo
    pts = np.array([g["p"] for g in geo])
    c = scene.object_center(ctx.inst.cfg, IG.sim.get_x(ctx.S))
    act = np.linalg.norm(F, axis=1) > 1e-6
    d = IG.decompose(F, pts, c, act)
    return d["Fw"], d["Fi"]


def pol_scale(Fsrc, beta, add=None, base_w=None):
    """F = Fw(Fsrc) + beta Fi(Fsrc) [+ add(ctx)]; base_w: use Fw of another source instead."""
    def pol(ctx):
        k = min(ctx.k, len(Fsrc) - 1)
        Fw, Fi = split(ctx, Fsrc[k])
        if base_w is not None:
            Fw = split(ctx, base_w[min(ctx.k, len(base_w) - 1)])[0]
        F = Fw + beta * Fi
        if add is not None:
            F = F + add(ctx)
        return F
    return pol


def pol_add_internal(Fbase, Fsrc, beta):
    def pol(ctx):
        k = min(ctx.k, len(Fsrc) - 1)
        return Fbase[min(ctx.k, len(Fbase) - 1)] + beta * split(ctx, Fsrc[k])[1]
    return pol


def pol_squeeze(Fsrc, s=None, matched=False):
    def pol(ctx):
        k = min(ctx.k, len(Fsrc) - 1)
        Fw, Fi = split(ctx, Fsrc[k])
        F = Fw.copy()
        for f, g in enumerate(ctx.meas.geo):
            if np.linalg.norm(Fsrc[k][f]) < 1e-6:
                continue
            mag = np.linalg.norm(Fi[f]) if matched else s
            F[f] += -mag * g["n"]
        return F
    return pol


def specs(rL, rH):
    import force_policies as FP
    FL, FH, XL, XH = rL["F"], rH["F"], rL["X"], rH["X"]
    sp = {}
    for b in BETAS:
        sp[f"IA_{b}"] = (XL, pol_scale(FL, b))
        sp[f"IAh_{b}"] = (XH, pol_scale(FL, b))
        sp[f"IB_{b}"] = (XH, pol_add_internal(FH, FL, b))
    sp["ID"] = (XH, pol_scale(FL, 1.0, base_w=FH))          # Fw(F_H) + Fi(F_L)
    sp["IF"] = (XL, FP.alloc(mode="margin"))
    for s in SQ:
        sp[f"IG_{s}"] = (XL, pol_squeeze(FL, s))
    sp["IGm"] = (XL, pol_squeeze(FL, matched=True))
    for t in THR:
        sp[f"Mest_{t}"] = (XL, FP.masked(FP.plan(FL), "established", t * 1e-3))
        sp[f"Msep_{t}"] = (XL, FP.masked(FP.plan(FL), "separated", t * 1e-3))
        sp[f"Msm_{t}"] = (XL, FP.masked(FP.plan(FL), "smooth", t * 1e-3))
    sp["Mapp_1"] = (XL, FP.approach(FP.plan(FL), 1e-3, 1.0))
    sp["Mapp_sq"] = (XL, FP.approach(FP.squeeze(10.0, only_contact=True, thr=1e-3), 1e-3, 1.0))
    return sp


SUBSET_SOURCES = ("ddpL", "ddpL3k", "ddpH", "oracle", "ddpL_oracle", "pert_ddpL_0.01", "pert_oracle_0.01", "hold")


def subset(meta):
    """Pre-declared candidate subset (compute): accepted DDP iterates / finals of each model, the oracle and its
    refinement, the smallest perturbations, the hold command."""
    return [k for k, m in enumerate(meta) if m["source"] in SUBSET_SOURCES and m.get("accepted") is not False]


def run_instance(name):
    import executor as E
    path = os.path.join(OUT, f"{name}.json")
    done = json.load(open(path)) if os.path.exists(path) else {"rows": {}}
    inst = [i for i in IG.instances("rod" if name.startswith("rod") else "main") if i.name == name][0]
    Q, meta = IG.candidates(inst)
    for c in subset(meta):
        if str(c) in done["rows"]:
            continue
        rL, rH = IG.model_plan(inst, "L", Q=Q[c]), IG.model_plan(inst, "H", Q=Q[c])
        row = dict(meta[c], idx=c)
        if not (rL["ok"] and rH["ok"]):
            row["model_fail"] = True
            done["rows"][str(c)] = row
            continue
        for key, (X, pol) in specs(rL, rH).items():
            e = E.execute(inst, X, rL["F"], policy=pol, U=rL["U"])
            row[key] = {k: e.get(k) for k in KEEP if k in e}
        done["rows"][str(c)] = row
        IG.dump(path, done)
    IG.dump(path, done)
    return name


def run(which="main", procs=14):
    names = [i.name for i in IG.instances(which)]
    with Pool(procs) as p:
        for n in p.imap_unordered(run_instance, names):
            print("done", n, flush=True)


def load(which="main"):
    rows = []
    for i in IG.instances(which):
        p = os.path.join(OUT, f"{i.name}.json")
        if os.path.exists(p):
            sub = set(subset(IG.candidates(i)[1]))
            for r in json.load(open(p))["rows"].values():
                if not r.get("model_fail") and r["idx"] in sub:
                    r["inst"], r["group"] = i.name, IG.group_of(i.name)
                    rows.append(r)
    return rows


def analyze(which="main"):
    import crossed_execution as CX
    rows = load(which)
    cx = {(r["inst"], r["idx"]): r for r in CX.load(which)}
    keys = [k for k in rows[0] if k[:2] in ("IA", "IB", "ID", "IF", "IG", "Ms", "Me", "Ma")] if rows else []
    out, lines = {}, []
    for g in sorted(set(r["group"] for r in rows)) + ["all"]:
        R = [r for r in rows if g == "all" or r["group"] == g]
        cl = [r["inst"] for r in R]
        res = {k: CX.cluster_boot([bool(r[k].get("success")) for r in R], cl) for k in keys}
        res["n"] = len(R)
        # reference cells from the crossed run (same candidates)
        for c in ("A", "D", "C", "G", "SL"):
            v = [bool(cx[(r["inst"], r["idx"])][c].get("success")) for r in R if (r["inst"], r["idx"]) in cx]
            res[f"X_{c}"] = float(np.mean(v)) if v else np.nan
        mech = {k: (float(np.mean([r[k].get("F_int_meas_mean", np.nan) for r in R])),
                    float(np.mean([r[k].get("n_contact_mean", np.nan) for r in R])),
                    float(np.mean([r[k].get("F_meas_sum_mean", np.nan) for r in R]))) for k in keys}
        res["mech"] = mech
        out[g] = res
        lines.append(f"== {g} ({len(R)} candidates; crossed A {res['X_A']:.2f} D {res['X_D']:.2f} C {res['X_C']:.2f} "
                     f"G {res['X_G']:.2f} SL {res['X_SL']:.2f})")
        for fam in ("IA_", "IAh_", "IB_", "IG_", "Mest_", "Msep_", "Msm_"):
            ks = [k for k in keys if k.startswith(fam)]
            lines.append(f"   {fam:6s} " + "  ".join(f"{k.split('_')[1]}: {res[k][0]:.2f}[{res[k][1]:.2f},{res[k][2]:.2f}] "
                                                   f"(Fi {mech[k][0]:.0f} N, nc {mech[k][1]:.1f})" for k in ks))
        for k in ("ID", "IF", "IGm", "Mapp_1", "Mapp_sq"):
            if k in res:
                lines.append(f"   {k:8s} {res[k][0]:.2f} [{res[k][1]:.2f},{res[k][2]:.2f}]  Fi_meas {mech[k][0]:.1f} N, contacts {mech[k][1]:.2f}, sum|F| {mech[k][2]:.1f}")
    IG.dump(os.path.join(IG.RES, f"intervention_summary_{which}.json"), out)
    open(os.path.join(IG.RES, f"intervention_summary_{which}.txt"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    which = sys.argv[2] if len(sys.argv) > 2 else "main"
    if mode == "run":
        run(which)
    analyze(which)
