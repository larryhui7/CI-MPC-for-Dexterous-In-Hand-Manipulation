"""Phase 4 (sequential relaxed -> corrected optimization) and Phase 5 part 2 (alpha continuation schedules).

Every strategy is a list of phases (model, iterations); each phase is a fresh box-DDP call warm-started with the
previous phase's controls (DDP regularization reset at every switch, recorded). Forward model = the phase model
(model_hierarchy.use_model: replica re-solve), derivatives = qsim CQDC kappa 100 (kappa 3000 for L3k).
Total budget T = 100 DDP iterations; wall-clock recorded for matched-time comparisons.

  A_L        L 100                           B_H        H 100
  C_f        L f T -> H (1 - f) T, f in {0.1, 0.25, 0.5, 0.75, 0.9}
  D_HL       H 50 -> L 50                    E_LL       L 50 -> L 50 (same switch, no physics change)
  G_kap      L 50 -> L3k 50 (kappa continuation)
  MS_L/MS_H  4 relaxed starts (zero + 3 smooth random, sigma 0.03 rad) x 25 iterations of L; pick the best by
             J_L (MS_L) or by an M_H rollout (MS_H, "relaxed search + high-fidelity selection", no H gradients)
  AC_*       alpha continuation on exact models A_alpha (alpha 0 = unsmoothed Anitescu, 1 = De Saxce):
             lin [0 .25 .5 .75 1] x 20, geo [0 .5 .75 .875 1] x 20, late [0 x 80, 1 x 20], early [0 x 20, 1 x 80],
             adapt: advance alpha (0, .25, .5, .75, 1) when DDP stops on its own or after 30 iterations (cap 100)
At every switch: the controls are kept, states / forces recomputed under the new model; logged: J before/after,
load-bearing contacts (|F| > 1 N, finger-steps) that disappear, whether the new rollout fails or drops.
Evaluation of the final plan: J_L, J_H, Drake CR (command replay) and Drake PT (contact controller tracking the
final phase model's plan).
  ../.venv/bin/python sequential_refinement.py run [instance-name-substring]
  ../.venv/bin/python sequential_refinement.py analyze
"""
import json
import os
import sys
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_hierarchy as MH  # noqa: E402
import benchmarks as B  # noqa: E402
import execution as EX  # noqa: E402
import lab  # noqa: E402
import mpc  # noqa: E402

NU, N, T = MH.NU, B.N, 100
OUT = os.path.join(HERE, "results", "sequential")
os.makedirs(OUT, exist_ok=True)
STRATS = {"A_L": [("L", 100)], "B_H": [("H", 100)],
          **{f"C_{f}": [("L", int(f * T)), ("H", T - int(f * T))] for f in (0.1, 0.25, 0.5, 0.75, 0.9)},
          "D_HL": [("H", 50), ("L", 50)], "E_LL": [("L", 50), ("L", 50)], "G_kap": [("L", 50), ("L3k", 50)],
          "AC_lin": [(f"A{a}", 20) for a in (0.0, 0.25, 0.5, 0.75, 1.0)],
          "AC_geo": [(f"A{a}", 20) for a in (0.0, 0.5, 0.75, 0.875, 1.0)],
          "AC_late": [("A0.0", 80), ("A1.0", 20)], "AC_early": [("A0.0", 20), ("A1.0", 80)],
          "AC_adapt": "adapt", "MS": "multistart"}


def _problem(inst, name):
    return B.problem(inst.system, kappa=3000.0) if name == "L3k" else inst.P


def _ddp(inst, name, U0, iters):
    P = _problem(inst, name)
    t = time.perf_counter()
    with MH.use_model(P, name, grad_kappa=3000.0 if name == "L3k" else 100.0):
        try:
            X, U, info = mpc.box_ddp(P.m, inst.x0, U0, inst.cost(), inst.cfg, P.q_lim, iters)
            ok = True
        except RuntimeError:
            X, U, info, ok = None, U0, dict(iters=0, costs=[np.inf], reason="solver error", log=[]), False
    acc = sum(1 for l in info["log"] if l.get("accepted"))
    rej = sum(1 for l in info["log"] if l.get("accepted") is False)
    return U, dict(model=name, iters=info["iters"], J=float(info["costs"][-1]), reason=info["reason"], ok=ok,
                   accepted=acc, rejected=rej, time=time.perf_counter() - t)


def _switch_diag(inst, old, new, U):
    """Keep the controls U (u-sequence of the old model's plan): recompute under the new model."""
    ro = MH.rollout(_problem(inst, old), old, inst.x0, U=U, cfg=inst.cfg)
    rn = MH.rollout(_problem(inst, new), new, inst.x0, U=U, cfg=inst.cfg)
    c = inst.cost()
    lo = np.linalg.norm(ro["F"], axis=-1) > 1.0
    ln = np.linalg.norm(rn["F"], axis=-1) > 1.0
    met = inst.metrics(rn["X"]) if rn["ok"] else dict(failed=True)
    return dict(J_old=MH.J_of(c, ro["X"], ro["U"]), J_new=MH.J_of(c, rn["X"], rn["U"]),
                load_lost=int(np.sum(lo & ~ln)), load_gained=int(np.sum(~lo & ln)), new_ok=rn["ok"],
                new_dropped=bool(met.get("dropped", False)), new_success=bool(met.get("success")))


def run_strategy(inst, sname):
    U = np.zeros((N, NU))
    phases, switches = [], []
    t0 = time.perf_counter()
    spec = STRATS[sname]
    if spec == "multistart":
        rng = np.random.default_rng(sum(map(ord, inst.name)))
        starts = [np.zeros((N, NU))]
        for _ in range(3):
            n = gaussian_filter1d(rng.standard_normal((N, NU)), 2, axis=0)
            starts.append(n * 0.03 / n.std())
        res = []
        for s in starts:
            Uk, inf = _ddp(inst, "L", s, 25)
            r = MH.rollout(inst.P, "L", inst.x0, U=Uk, cfg=inst.cfg)
            Q = MH.commands(r["X"], r["U"])
            rh = MH.rollout(inst.P, "H", inst.x0, Q=Q, cfg=inst.cfg)
            res.append(dict(U=Uk, Q=Q, J_L=MH.J_of(inst.cost(), r["X"], r["U"]),
                            J_H=MH.J_of(inst.cost(), rh["X"], rh["U"]), info=inf))
            phases.append(inf)
        t_all = time.perf_counter() - t0
        out = {}
        for tag, key in (("MS_L", "J_L"), ("MS_H", "J_H")):
            best = min(res, key=lambda d: d[key])
            out[tag] = dict(Q=best["Q"], final_model="L", phases=phases, switches=[], wall=t_all,
                            selected_by=key)
        return out
    if spec == "adapt":
        alphas, used, k = [0.0, 0.25, 0.5, 0.75, 1.0], 0, 0
        prev = None
        while used < T and k < len(alphas):
            nm = f"A{alphas[k]}"
            if prev is not None:
                switches.append(dict(frm=prev, to=nm, **_switch_diag(inst, prev, nm, U)))
            it = min(30, T - used) if k < len(alphas) - 1 else T - used
            U, inf = _ddp(inst, nm, U, it)
            phases.append(inf)
            used += max(inf["iters"], 1)
            prev, k = nm, k + 1
        final = prev
    else:
        prev = None
        for nm, it in spec:
            if prev is not None:
                switches.append(dict(frm=prev, to=nm, **_switch_diag(inst, prev, nm, U)))
            U, inf = _ddp(inst, nm, U, it)
            phases.append(inf)
            prev = nm
        final = prev
    r = MH.rollout(_problem(inst, final), final, inst.x0, U=U, cfg=inst.cfg)
    return {sname: dict(Q=MH.commands(r["X"], r["U"]) if r["ok"] else None, final_model=final, phases=phases,
                        switches=switches, wall=time.perf_counter() - t0)}


def evaluate(inst, res):
    Q = res["Q"]
    out = dict(wall=res["wall"], phases=res["phases"], switches=res["switches"], final_model=res["final_model"],
               iters=int(sum(p["iters"] for p in res["phases"])))
    if Q is None:
        out["error"] = "final rollout failed"
        return out
    c = inst.cost()
    for nm in ("L", "H"):
        r = MH.rollout(inst.P, nm, inst.x0, Q=Q, cfg=inst.cfg)
        met = inst.metrics(r["X"]) if r["ok"] else dict(success=False, failed=True)
        out[f"J_{nm}"] = MH.J_of(c, r["X"], r["U"])
        out[f"pred_{nm}"] = bool(met.get("success"))
    out["CR"] = EX.execute(inst, Q=Q, executor="CR")
    fm = res["final_model"]
    rp = MH.rollout(_problem(inst, fm), fm, inst.x0, Q=Q, cfg=inst.cfg)
    out["PT"] = EX.execute(inst, plan=rp, executor="PT") if rp["ok"] else dict(error="plan rollout failed")
    for k in ("CR", "PT"):
        out[k].pop("Fn_grid", None)
    out["Q"] = Q.tolist()
    return out


def run_instance(i, only=None):
    inst = B.run_set()[i]
    path = os.path.join(OUT, f"{inst.name}.json")
    done = json.load(open(path)) if os.path.exists(path) else {}
    for sname in STRATS:
        if (sname in done) or (sname == "MS" and "MS_L" in done) or (only and sname not in only):
            continue
        for k, v in run_strategy(inst, sname).items():
            done[k] = evaluate(inst, v)
        json.dump(done, open(path, "w"), default=lambda v: v.item() if hasattr(v, "item") else str(v))
    return inst.name


def group_of(name):
    return name.split("_")[0].replace("free", "free_rot")      # rotz / free_rot / reloc / rod


def analyze():
    files = sorted(f for f in os.listdir(OUT) if f.endswith(".json"))
    data = {f[:-5]: json.load(open(os.path.join(OUT, f))) for f in files}
    names = ["A_L", "B_H"] + [f"C_{f}" for f in (0.1, 0.25, 0.5, 0.75, 0.9)] + ["D_HL", "E_LL", "G_kap", "MS_L", "MS_H",
                                                                                 "AC_lin", "AC_geo", "AC_late", "AC_early", "AC_adapt"]
    summ = {}
    for grp in ("rotz", "free_rot", "reloc", "rod"):
        D = {k: v for k, v in data.items() if group_of(k) == grp}
        if not D:
            continue
        print(f"\n== {grp}: {len(D)} instances")
        print("strategy  | CR succ | PT succ | paired PT vs A_L (+/-) | J_L med | J_H med | J_P(CR) med | J_P(PT) med | wall med s | switch: load lost / new drops")
        summ[grp] = {}
        for s in names:
            rr = [(k, v[s]) for k, v in D.items() if s in v and "error" not in v[s]]
            if not rr:
                continue
            g = lambda key, ex=None: [(r[ex][key] if ex else r[key]) for _, r in rr if (ex is None or "error" not in r[ex])]  # noqa: E731
            crs, pts = sum(g("success", "CR")), sum(g("success", "PT"))
            base = {k: v["A_L"]["PT"].get("success", False) for k, v in D.items() if "A_L" in v and "PT" in v["A_L"]}
            win = sum(1 for k, r in rr if r["PT"].get("success", False) and not base.get(k, False))
            loss = sum(1 for k, r in rr if not r["PT"].get("success", False) and base.get(k, False))
            sw = [x for _, r in rr for x in r["switches"]]
            row = dict(n=len(rr), CR=int(crs), PT=int(pts), win=win, loss=loss,
                       J_L=float(np.median(g("J_L"))), J_H=float(np.median(g("J_H"))),
                       JP_CR=float(np.median(g("J_P", "CR"))), JP_PT=float(np.median(g("J_P", "PT"))),
                       wall=float(np.median(g("wall"))), lost=int(sum(x["load_lost"] for x in sw)),
                       drops=int(sum(x["new_dropped"] for x in sw)))
            summ[grp][s] = row
            print(f"{s:9s} | {crs:3d}/{len(rr)} | {pts:3d}/{len(rr)} | +{win} / -{loss} | {row['J_L']:9.3g} | {row['J_H']:9.3g} | "
                  f"{row['JP_CR']:9.3g} | {row['JP_PT']:9.3g} | {row['wall']:7.1f} | {row['lost']} / {row['drops']}")
    json.dump(summ, open(os.path.join(HERE, "results", "sequential_summary.json"), "w"), indent=1)
    return summ


def main():
    if sys.argv[1:2] == ["run"]:
        sub = sys.argv[2] if len(sys.argv) > 2 else ""
        idx = [i for i, inst in enumerate(B.run_set()) if sub in inst.name]
        t = time.perf_counter()
        lab.pmap(run_instance, idx)
        print(f"{len(idx)} instances in {time.perf_counter() - t:.0f} s")
    else:
        analyze()


if __name__ == "__main__":
    main()
