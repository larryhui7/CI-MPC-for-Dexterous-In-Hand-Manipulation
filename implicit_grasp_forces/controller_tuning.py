"""Phase 8: fair controller tuning (identical budgets, held-out instances).

Plans: the accepted box-DDP iterates on M_L of every main instance (multifidelity candidates 'ddpL', accepted;
<= 8 per instance). Each controller family gets ONE scalar parameter on the SAME 6-point budget:
  T_A  PT, motion X_L, force F_L (M_L's own)             kp_scale     {0.25, 0.5, 1, 2, 4, 8}
  T_B  PT, motion X_H, force F_H (M_H's own, same Q)      kp_scale     {0.25, 0.5, 1, 2, 4, 8}
  T_C  PT, motion X_L, squeeze s (no planned force)       s [N]        {2, 5, 10, 15, 20, 30}
  T_D  PT, motion X_H, F_H + squeeze s (exact model + explicit squeeze)  s {2, 5, 10, 15, 20, 30}
  T_E  PT, motion X_L, LP allocation (min normal force)   safety       {1, 1.5, 2, 3, 4, 6}
  T_F  CR (joint PD to the commands)                      kp_scale     {0.5, 1, 2, 4, 8, 16}
  T_G  PT, motion X_L, gamma * F_L                        gamma        {0.25, 0.5, 0.75, 1, 1.5, 2}
Split: instances alternate train / test within each group (rotz, free_rot, reloc), so both halves cover every
group. The parameter maximising TRAIN success (ties -> lower median J_P) is reported on TEST, with a cluster
bootstrap CI over test instances. Everything else (PT LQ weights, effort limit) = the repo's tuned Free / RotZ gains.
../.venv/bin/python controller_tuning.py [run|analyze]
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

import ig_core as IG

OUT = os.path.join(IG.RES, "tuning")
os.makedirs(OUT, exist_ok=True)
GRID = {"T_A": [0.25, 0.5, 1, 2, 4, 8], "T_B": [0.25, 0.5, 1, 2, 4, 8], "T_C": [2, 5, 10, 15, 20, 30],
        "T_D": [2, 5, 10, 15, 20, 30], "T_E": [1, 1.5, 2, 3, 4, 6], "T_F": [0.5, 1, 2, 4, 8, 16],
        "T_G": [0.25, 0.5, 0.75, 1, 1.5, 2]}


def split():
    names = [i.name for i in IG.instances()]
    tr, te = [], []
    for g in ("rotz", "free_rot", "reloc"):
        G = [n for n in names if IG.group_of(n) == g]
        tr += G[0::2]
        te += G[1::2]
    return tr, te


def job(name):
    import executor as E
    import force_policies as FP
    path = os.path.join(OUT, f"{name}.json")
    if os.path.exists(path):
        return name
    inst = [i for i in IG.instances() if i.name == name][0]
    Q, meta = IG.candidates(inst)
    sel = [k for k, m in enumerate(meta) if m["source"] == "ddpL" and m.get("accepted")]
    rows = []
    for c in sel:
        rL, rH = IG.model_plan(inst, "L", Q=Q[c]), IG.model_plan(inst, "H", Q=Q[c])
        row = dict(idx=c)
        for fam, grid in GRID.items():
            for v in grid:
                if fam in ("T_B", "T_D") and not rH["ok"]:
                    continue
                if fam == "T_A":
                    e = E.execute(inst, rL["X"], rL["F"], policy=None, U=rL["U"], true=dict(kp_scale=v))
                elif fam == "T_B":
                    e = E.execute(inst, rH["X"], rH["F"], policy=None, U=rL["U"], true=dict(kp_scale=v))
                elif fam == "T_C":
                    e = E.execute(inst, rL["X"], rL["F"], policy=FP.squeeze(v), U=rL["U"])
                elif fam == "T_D":
                    e = E.execute(inst, rH["X"], rH["F"], policy=FP.squeeze(v, base=FP.plan(rH["F"])), U=rL["U"])
                elif fam == "T_E":
                    e = E.execute(inst, rL["X"], rL["F"], policy=FP.alloc(safety=v), U=rL["U"])
                elif fam == "T_F":
                    e = E.execute(inst, executor="CR", Q=Q[c], true=dict(kp_scale=v))
                else:
                    e = E.execute(inst, rL["X"], rL["F"], policy=FP.plan(v * rL["F"]), U=rL["U"])
                row[f"{fam}_{v:g}"] = dict(success=bool(e.get("success")), J_P=e.get("J_P"), drop=e.get("drop_t") is not None,
                                           sat=e.get("sat_frac"), Fint=e.get("F_int_meas_mean"))
        rows.append(row)
    IG.dump(path, dict(name=name, rows=rows))
    return name


def analyze():
    import crossed_execution as CX
    tr, te = split()
    data = {}
    for n in tr + te:
        p = os.path.join(OUT, f"{n}.json")
        if os.path.exists(p):
            data[n] = json.load(open(p))["rows"]
    lines, out = [], {}
    for scope in ("free", "rotz", "all"):
        def ok(n):
            g = IG.group_of(n)
            return scope == "all" or (scope == "free" and g in ("free_rot", "reloc")) or (scope == "rotz" and g == "rotz")
        TR = [n for n in tr if n in data and ok(n)]
        TE = [n for n in te if n in data and ok(n)]
        res = {}
        for fam, grid in GRID.items():
            score = []
            for v in grid:
                k = f"{fam}_{v:g}"
                s = [r[k]["success"] for n in TR for r in data[n] if k in r]
                J = [r[k]["J_P"] or 1e9 for n in TR for r in data[n] if k in r]
                score.append((np.mean(s) if s else -1, -np.median(J) if J else -1e18, v))
            best = max(score)[2]
            k = f"{fam}_{best:g}"
            vals = [r[k]["success"] for n in TE for r in data[n] if k in r]
            cl = [n for n in TE for r in data[n] if k in r]
            drops = [r[k]["drop"] for n in TE for r in data[n] if k in r]
            fint = [r[k]["Fint"] for n in TE for r in data[n] if k in r and r[k]["Fint"] is not None]
            ci = CX.cluster_boot(vals, cl) if vals else (np.nan,) * 3
            res[fam] = dict(best=best, train=[(float(s), float(v)) for s, _, v in score], test=ci,
                            test_drop=float(np.mean(drops)) if drops else np.nan,
                            test_Fint=float(np.mean(fint)) if fint else np.nan, n_test=len(vals))
            lines.append(f"{scope:5s} {fam}: train curve " + " ".join(f"{v:g}:{s:.2f}" for s, v in res[fam]["train"]) +
                         f" | chosen {best:g} -> TEST success {ci[0]:.2f} [{ci[1]:.2f}, {ci[2]:.2f}] (n {len(vals)}), "
                         f"dropped {res[fam]['test_drop']:.2f}, measured internal {res[fam]['test_Fint']:.1f} N")
        out[scope] = res
    IG.dump(os.path.join(IG.RES, "tuning_summary.json"), out)
    open(os.path.join(IG.RES, "tuning_summary.txt"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    if (sys.argv[1] if len(sys.argv) > 1 else "run") == "run":
        with Pool(int(os.environ.get("NPROC", "14"))) as p:
            for n in p.imap_unordered(job, [i.name for i in IG.instances()]):
                print("done", n, flush=True)
    analyze()
