"""Phase 1b: crossing INDEPENDENTLY optimised plans (each model's own DDP optimum, its own predicted motion and force).

Per instance (36 main), plans from multifidelity_cimpc/trajectories:
  L    ddpL final   (box-DDP on M_L = qsim kappa 100), rolled out in M_L          -> X_L, F_L
  L3k  ddpL3k final (box-DDP on qsim kappa 3000), rolled out in qsim kappa 3000  -> X_3k, F_3k
  H    ddpH final   (box-DDP with the M_H forward model), rolled out in M_H       -> X_H, F_H
Drake PT (tuned gains), motion m in {L, L3k, H} x force f in {L, L3k, H, 0, alloc}; and the L force transferred to
other motions with four mappings: raw world frame, local contact frames, established contacts only, wrench-preserving
redistribution onto measured contacts (net wrench of the source force kept, internal force dropped).
Time-aligned by step index k.  ../.venv/bin/python independent_crossing.py [run|analyze]
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

import ig_core as IG

OUT = os.path.join(IG.RES, "independent")
os.makedirs(OUT, exist_ok=True)
SRC = {"L": ("ddpL", "L"), "L3k": ("ddpL3k", "L3k"), "H": ("ddpH", "H")}
KEEP = ("J_P", "success", "drop_t", "n_contact_mean", "F_meas_sum_mean", "F_int_meas_mean", "F_cmd_sum_mean",
        "F_cmd_sep_share", "peak_tau", "sat_frac", "error")


def plans(inst):
    Q, meta = IG.candidates(inst)
    out = {}
    for key, (src, model) in SRC.items():
        idx = [k for k, m in enumerate(meta) if m["source"] == src and m["final"]]
        if not idx:
            continue
        r = IG.model_plan(inst, model, Q=Q[idx[0]])
        if r["ok"]:
            r["idx"] = idx[0]
            r["model_success"] = bool(inst.metrics(r["X"]).get("success"))
            out[key] = r
    return out


def run_instance(name):
    import executor as E
    import force_policies as FP
    import crossed_execution as CX
    path = os.path.join(OUT, f"{name}.json")
    if os.path.exists(path):
        return name
    inst = [i for i in IG.instances() if i.name == name][0]
    pl = plans(inst)
    res = dict(name=name, plans={k: dict(idx=v["idx"], model_success=v["model_success"], **CX.plan_metrics(inst, v))
                                 for k, v in pl.items()})
    nrm = {k: FP.source_normals(inst, v["X"]) for k, v in pl.items()}
    for m, rm in pl.items():
        for f in list(pl) + ["0", "alloc"]:
            pol = FP.zero() if f == "0" else FP.alloc() if f == "alloc" else FP.plan(pl[f]["F"])
            e = E.execute(inst, rm["X"], rm["F"], policy=pol, U=rm["U"])
            res[f"{m}|{f}"] = {k: e.get(k) for k in KEEP if k in e}
        if "L" in pl and m != "L":
            FL = pl["L"]["F"]
            for tag, pol in (("loc", FP.plan_local(FL, nrm["L"])),
                             ("est", FP.masked(FP.plan(FL), "established", 2e-3)),
                             ("wr", FP.wrench_redistribute(FP.source_wrench(inst, pl["L"]["X"], FL)))):
                e = E.execute(inst, rm["X"], rm["F"], policy=pol, U=rm["U"])
                res[f"{m}|L_{tag}"] = {k: e.get(k) for k in KEEP if k in e}
    IG.dump(path, res)
    return name


def analyze():
    import crossed_execution as CX
    rows = []
    for i in IG.instances():
        p = os.path.join(OUT, f"{i.name}.json")
        if os.path.exists(p):
            r = json.load(open(p))
            r["group"] = IG.group_of(i.name)
            rows.append(r)
    keys = sorted({k for r in rows for k in r if "|" in k})
    lines, out = [], {}
    for g in ("free_rot", "reloc", "rotz", "all"):
        R = [r for r in rows if g == "all" or r["group"] == g]
        res = {}
        for k in keys:
            v = [bool(r[k].get("success")) for r in R if k in r]
            res[k] = (float(np.mean(v)), len(v), float(np.mean([r[k].get("F_int_meas_mean", np.nan) for r in R if k in r])),
                      float(np.mean([r[k].get("drop_t") is not None for r in R if k in r])))
        for p_ in SRC:
            v = [r["plans"][p_] for r in R if p_ in r["plans"]]
            res[f"plan_{p_}"] = dict(n=len(v), model_success=float(np.mean([x["model_success"] for x in v])),
                                     **{q: float(np.mean([x[q] for x in v])) for q in ("F_tot", "F_int", "F_w", "F_sep")})
        out[g] = res
        lines.append(f"== {g} ({len(R)} instances)")
        for p_ in SRC:
            pr = res[f"plan_{p_}"]
            lines.append(f"   plan {p_:4s}: n {pr['n']}, success in own model {pr['model_success']:.2f}, planned sum|F| "
                         f"{pr['F_tot']:.1f}, internal {pr['F_int']:.1f}, wrench {pr['F_w']:.1f}, on separated tips {pr['F_sep']:.1f}")
        for k in keys:
            s, n, fi, dr = res[k]
            lines.append(f"   motion {k.split('|')[0]:4s} force {k.split('|')[1]:6s}: success {s:.2f} (n {n}), dropped {dr:.2f}, measured internal {fi:.1f} N")
    IG.dump(os.path.join(IG.RES, "independent_summary.json"), out)
    open(os.path.join(IG.RES, "independent_summary.txt"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    if (sys.argv[1] if len(sys.argv) > 1 else "run") == "run":
        with Pool(6) as p:
            for n in p.imap_unordered(run_instance, [i.name for i in IG.instances()]):
                print("done", n, flush=True)
    analyze()
