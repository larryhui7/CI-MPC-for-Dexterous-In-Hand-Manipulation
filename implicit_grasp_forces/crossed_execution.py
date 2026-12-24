"""Phase 1: crossed motion x force execution on the multifidelity ranking candidates (same command sequence U).

For every candidate command sequence Q (36 main instances x ~30 candidates, multifidelity_cimpc/trajectories):
  M_L(Q) -> X_L, F_L      M_H(Q) -> X_H, F_H     (open-loop rollouts, multifidelity model_hierarchy)
Drake PT (core/sim.py "contact", tuned gains, identical for every cell); only the references change:
  A  X_L, F_L        (= original PT_L; verified bit-identical in J_P)
  B  X_L, F_H
  C  X_H, F_L        raw world-frame transfer
  D  X_H, F_H        (= original PT_H)
  E  X_L, 0          F  X_H, 0
  G  X_L, alloc      H  X_H, alloc   (independent LP allocation on measured contacts: min normal force, friction
                                      safety 1.5, f_min 1 N, torque limits; force_policies.alloc)
  Cl X_H, F_L in local contact frames (n/t of M_L's state -> measured frame)
  Ce X_H, F_L only on MEASURED established contacts (phi <= 2 mm or |F| > 0.2 N), never on separated tips
  Bl X_L, F_H local                Be X_L, F_H established only
  SL X_L, squeeze 10 N inward on every finger (no plan force)   SH X_H, squeeze 10 N
CR (command replay) is copied from the multifidelity ranking results (same Drake, same Q).
Resumable: one json per instance in results/crossed/.   ../.venv/bin/python crossed_execution.py [run|analyze]
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

import ig_core as IG

OUT = os.path.join(IG.RES, "crossed")
os.makedirs(OUT, exist_ok=True)
CELLS = ["A", "B", "C", "D", "E", "F", "G", "H", "Cl", "Ce", "Bl", "Be", "SL", "SH"]
KEEP = ("J_P", "success", "drop_t", "peak_tau", "sat_frac", "n_contact_mean", "F_meas_sum_mean", "F_cmd_sum_mean",
        "F_cmd_sep_share", "F_int_meas_mean", "F_w_meas_mean", "net_force_z_mean", "error")


def cell_spec(cell, rL, rH, nL, nH):
    import force_policies as FP
    L, H = rL, rH
    return {
        "A": (L["X"], FP.plan(L["F"])), "B": (L["X"], FP.plan(H["F"])),
        "C": (H["X"], FP.plan(L["F"])), "D": (H["X"], FP.plan(H["F"])),
        "E": (L["X"], FP.zero()), "F": (H["X"], FP.zero()),
        "G": (L["X"], FP.alloc()), "H": (H["X"], FP.alloc()),
        "Cl": (H["X"], FP.plan_local(L["F"], nL)), "Ce": (H["X"], FP.masked(FP.plan(L["F"]), "established", 2e-3)),
        "Bl": (L["X"], FP.plan_local(H["F"], nH)), "Be": (L["X"], FP.masked(FP.plan(H["F"]), "established", 2e-3)),
        "SL": (L["X"], FP.squeeze(10.0)), "SH": (H["X"], FP.squeeze(10.0)),
    }[cell]


def plan_metrics(inst, r):
    """Planned-force decomposition on the model's own state (Phase 2 inputs): totals per step."""
    import scene
    S = IG.sim.build(inst.P)
    tot, inn, wr, sep = [], [], [], []
    for k in range(IG.N):
        x = r["X"][k]
        IG.sim.set_x(S, x)
        geo = IG.sim.tip_geometry(S, inst.cfg, x)
        pts = np.array([g["p"] for g in geo])
        c = scene.object_center(inst.cfg, x)
        F = r["F"][k]
        act = np.linalg.norm(F, axis=1) > 0.05
        d = IG.decompose(F, pts, c, act)
        tot.append(np.linalg.norm(F, axis=1).sum())
        inn.append(np.linalg.norm(d["Fi"]))
        wr.append(np.linalg.norm(d["Fw"]))
        sep.append(float(np.sum(np.linalg.norm(F, axis=1) * (np.array([g["phi"] for g in geo]) > 1e-3))))
    return dict(F_tot=float(np.mean(tot)), F_int=float(np.mean(inn)), F_w=float(np.mean(wr)),
                F_sep=float(np.mean(sep)))


def run_instance(name):
    import executor as E
    import force_policies as FP
    path = os.path.join(OUT, f"{name}.json")
    done = json.load(open(path)) if os.path.exists(path) else {"rows": {}}
    inst = [i for i in IG.instances("rod" if name.startswith("rod") else "main") if i.name == name][0]
    Q, meta = IG.candidates(inst)
    orig = {r["idx"]: r for r in json.load(open(os.path.join(IG.MF, "results", "ranking", f"{name}.json")))["rows"]}
    for c in range(len(Q)):
        if str(c) in done["rows"]:
            continue
        rL, rH = IG.model_plan(inst, "L", Q=Q[c]), IG.model_plan(inst, "H", Q=Q[c])
        row = dict(meta[c], idx=c, **{new: {k: orig[c].get(old, {}).get(k) for k in ("J_P", "success")}
                                      for new, old in (("CR", "CR"), ("PT_L0", "PT_L"), ("PT_H0", "PT_H"))})
        if not (rL["ok"] and rH["ok"]):
            row["model_fail"] = [rL["ok"], rH["ok"]]
            done["rows"][str(c)] = row
            continue
        row["planL"], row["planH"] = plan_metrics(inst, rL), plan_metrics(inst, rH)
        nL, nH = FP.source_normals(inst, rL["X"]), FP.source_normals(inst, rH["X"])
        for cell in CELLS:
            X, pol = cell_spec(cell, rL, rH, nL, nH)
            e = E.execute(inst, X, rL["F"], policy=pol, U=rL["U"])
            row[cell] = {k: e.get(k) for k in KEEP if k in e}
            row[cell]["metrics"] = {k: v for k, v in e.get("metrics", {}).items() if not isinstance(v, (list, dict))}
        done["rows"][str(c)] = row
        IG.dump(path, done)
    IG.dump(path, done)
    return name


def run(which="main", procs=12):
    names = [i.name for i in IG.instances(which)]
    with Pool(procs) as p:
        for n in p.imap_unordered(run_instance, names):
            print("done", n, flush=True)


# ---------------------------------------------------------------- analysis
def load(which="main"):
    rows = []
    for i in IG.instances(which):
        p = os.path.join(OUT, f"{i.name}.json")
        if not os.path.exists(p):
            continue
        for r in json.load(open(p))["rows"].values():
            if "model_fail" in r:
                continue
            r["inst"], r["group"] = i.name, IG.group_of(i.name)
            rows.append(r)
    return rows


def cluster_boot(vals, clusters, B=2000, seed=0):
    """Mean with a cluster (instance) bootstrap 95 % CI."""
    vals, clusters = np.asarray(vals, float), np.asarray(clusters)
    u = np.unique(clusters)
    by = {k: vals[clusters == k] for k in u}
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(B):
        pick = rng.choice(u, len(u))
        v = np.concatenate([by[k] for k in pick])
        bs.append(v.mean())
    return float(vals.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def analyze(which="main"):
    rows = load(which)
    out = {}
    lines = []
    groups = sorted(set(r["group"] for r in rows))
    for g in groups + ["all"]:
        R = [r for r in rows if g == "all" or r["group"] == g]
        if not R:
            continue
        cl = [r["inst"] for r in R]
        res = {}
        for cell in CELLS + ["CR"]:
            s = [bool(r[cell].get("success")) for r in R]
            res[cell] = cluster_boot(s, cl)
        # factorial effects on success (2x2: motion L/H x force L/H)
        y = {c: np.array([bool(r[c].get("success")) for r in R], float) for c in "ABCD"}
        force_eff = (y["A"] + y["C"] - y["B"] - y["D"]) / 2      # L force - H force
        motion_eff = (y["A"] + y["B"] - y["C"] - y["D"]) / 2     # L motion - H motion
        inter = (y["A"] - y["B"] - y["C"] + y["D"])
        res["force_main"] = cluster_boot(force_eff, cl)
        res["motion_main"] = cluster_boot(motion_eff, cl)
        res["interaction"] = cluster_boot(inter, cl)
        lJ = {c: np.log10(np.maximum([r[c].get("J_P") or 1e9 for r in R], 1e-6)) for c in "ABCD"}
        res["force_main_logJ"] = cluster_boot((lJ["B"] + lJ["D"] - lJ["A"] - lJ["C"]) / 2, cl)   # >0: L force lowers J
        res["motion_main_logJ"] = cluster_boot((lJ["C"] + lJ["D"] - lJ["A"] - lJ["B"]) / 2, cl)
        # reproduction of the original executors
        def repro(a, b):
            """(success agreement, median and max relative |J_P| difference) vs the original executor."""
            rr = [r for r in R if r[b].get("J_P") is not None and r[a].get("J_P") is not None]
            if not rr:
                return (np.nan, np.nan, np.nan)
            rel = [abs(r[a]["J_P"] - r[b]["J_P"]) / max(1.0, abs(r[b]["J_P"])) for r in rr]
            return (float(np.mean([bool(r[a].get("success")) == bool(r[b].get("success")) for r in rr])),
                    float(np.median(rel)), float(np.max(rel)))
        res["repro_A"], res["repro_D"] = repro("A", "PT_L0"), repro("D", "PT_H0")
        res["n"], res["n_inst"] = len(R), len(set(cl))
        for k in ("F_tot", "F_int", "F_w", "F_sep"):
            res[f"planL_{k}"] = float(np.mean([r["planL"][k] for r in R]))
            res[f"planH_{k}"] = float(np.mean([r["planH"][k] for r in R]))
        out[g] = res
        a_, d_ = res["repro_A"], res["repro_D"]
        lines.append(f"== {g}: {res['n']} candidates / {res['n_inst']} instances; reproduction (success agreement, "
                     f"median / max rel. J diff): A vs PT_L {a_[0]:.3f} {a_[1]:.1e} {a_[2]:.1e}; D vs PT_H {d_[0]:.3f} "
                     f"{d_[1]:.1e} {d_[2]:.1e} (M_H fixed-point tolerance 1e-5)")
        lines.append("   success rate [cluster-bootstrap 95% CI]: " + "  ".join(
            f"{c} {res[c][0]:.2f}[{res[c][1]:.2f},{res[c][2]:.2f}]" for c in CELLS + ["CR"]))
        for k in ("force_main", "motion_main", "interaction", "force_main_logJ", "motion_main_logJ"):
            lines.append(f"   {k:18s} {res[k][0]:+.3f} [{res[k][1]:+.3f}, {res[k][2]:+.3f}]")
        lines.append(f"   planned force (mean over steps, N): L total {res['planL_F_tot']:.1f} internal {res['planL_F_int']:.1f} "
                     f"wrench {res['planL_F_w']:.1f} on separated tips {res['planL_F_sep']:.1f} | H total {res['planH_F_tot']:.1f} "
                     f"internal {res['planH_F_int']:.1f} wrench {res['planH_F_w']:.1f} separated {res['planH_F_sep']:.1f}")
        mech = {c: (np.mean([r[c].get("F_int_meas_mean", np.nan) for r in R]), np.mean([r[c].get("n_contact_mean", np.nan) for r in R]),
                    np.mean([r[c].get("F_cmd_sep_share", np.nan) for r in R])) for c in CELLS}
        lines.append("   measured internal force / mean contacts / commanded share on separated tips: " + "  ".join(
            f"{c} {m[0]:.1f}/{m[1]:.2f}/{m[2]:.2f}" for c, m in mech.items()))
    IG.dump(os.path.join(IG.RES, f"crossed_summary_{which}.json"), out)
    open(os.path.join(IG.RES, f"crossed_summary_{which}.txt"), "w").write("\n".join(lines))
    print("\n".join(lines))
    return out


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    which = sys.argv[2] if len(sys.argv) > 2 else "main"
    if mode == "run":
        run(which)
    analyze(which)
