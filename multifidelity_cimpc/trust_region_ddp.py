"""Phase 6 (reduced; Gate 1 was mixed, see research_assessment.md): offline evaluation of multi-fidelity acceptance
tests on the recorded DDP-L line searches of gradient_alignment.py (12 instances x 3 nominal plans x 6 step sizes).

For every trial step (alpha) with a positive relaxed reduction:
  rho_act  = dJ_H / dJ_L                (actual relaxed reduction)
  rho_pred = -dJ_H / pred               (first-order predicted reduction pred = -g_L' (alpha dU) > 0, g_L the FD
                                         gradient; the box-DDP quadratic dV was not recorded per trial step)
Acceptance rules (trust-region style, eta = 0.1) vs "accept every L-improving step" (plain DDP):
  L      accept if J_L decreases (baseline)
  rhoA   accept if rho_act  > eta       rhoP   accept if rho_pred > eta
  H      accept if J_H decreases (= rho_act > 0)
Outcome: did the Drake cost decrease (CR and PT separately)? Reported: precision (accepted steps that improve
Drake), recall, and how often a rule rejects every step of a line search (stall).
Corrected-surrogate cost: the first-order consistent model needs grad J_H: N*NU*2 = 320 M_H rollouts per iterate by
central FD (no analytic M_H derivatives) -- timed here from the measured rollout times.
  ../.venv/bin/python trust_region_ddp.py
"""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ETA = 0.1


def main():
    grp = lambda n: n.split("_")[0].replace("free", "free_rot")  # noqa: E731
    out = {}
    for g in ("rotz", "free_rot", "reloc"):
        steps, searches = [], []
        for f in glob.glob(os.path.join(HERE, "results", "gradient", "*.json")):
            d = json.load(open(f))
            if grp(d["name"]) != g:
                continue
            for r in d["rows"]:
                ls = r["line_search"]
                if ls:
                    searches.append(ls)
                steps += [s for s in ls]
        res = {}
        for ex in ("CR", "PT"):
            imp = np.array([s[f"dJ_{ex}"] < 0 for s in steps if s["dJ_L"] < 0])
            S = [s for s in steps if s["dJ_L"] < 0]
            rules = {"L": np.ones(len(S), bool),
                     "rhoA": np.array([s["dJ_H"] / s["dJ_L"] > ETA for s in S]),
                     "rhoP": np.array([(s["pred"] > 0) and (-s["dJ_H"] / s["pred"] > ETA) for s in S]),
                     "H": np.array([s["dJ_H"] < 0 for s in S])}
            for k, acc in rules.items():
                tp = int(np.sum(acc & imp))
                res[f"{ex}_{k}"] = dict(n=len(S), accepted=int(acc.sum()), precision=tp / max(acc.sum(), 1),
                                        recall=tp / max(imp.sum(), 1), base_rate=float(imp.mean()) if len(imp) else np.nan)
        # first accepted step per search (what DDP would actually take) under each rule; stall = none accepted
        first = {}
        for k in ("L", "rhoA", "rhoP"):
            cr = pt = stall = 0
            for ls in searches:
                ok = [s for s in ls if s["dJ_L"] < 0 and (k == "L" or (k == "rhoA" and s["dJ_H"] / s["dJ_L"] > ETA)
                                                         or (k == "rhoP" and s["pred"] > 0 and -s["dJ_H"] / s["pred"] > ETA))]
                if not ok:
                    stall += 1
                    continue
                cr += ok[0]["dJ_CR"] < 0
                pt += ok[0]["dJ_PT"] < 0
            first[k] = dict(searches=len(searches), stall=stall, CR_improved=cr, PT_improved=pt)
        rho = np.array([s["dJ_H"] / s["dJ_L"] for s in steps if s["dJ_L"] < -1e-6])
        out[g] = dict(rules=res, first_step=first, rho_quantiles=np.percentile(rho, [10, 25, 50, 75, 90]).tolist()
                      if len(rho) else [])
        print(f"\n== {g}: {len(searches)} line searches, {len(steps)} trial steps; rho_act quantiles (10/25/50/75/90): "
              + " ".join(f"{q:+.3g}" for q in out[g]["rho_quantiles"]))
        for ex in ("CR", "PT"):
            print(f"  Drake {ex}: base rate of improvement among L-improving steps {res[f'{ex}_L']['base_rate']:.2f}")
            for k in ("L", "rhoA", "rhoP", "H"):
                r = res[f"{ex}_{k}"]
                print(f"    rule {k:4s}: accepts {r['accepted']:3d}/{r['n']} | precision {r['precision']:.2f} | recall {r['recall']:.2f}")
        for k, v in first.items():
            print(f"  first accepted step, rule {k:4s}: stall {v['stall']}/{v['searches']}, Drake CR improved {v['CR_improved']}, "
                  f"PT improved {v['PT_improved']}")
    json.dump(out, open(os.path.join(HERE, "results", "trust_region_offline.json"), "w"), indent=1)


if __name__ == "__main__" and len(__import__("sys").argv) == 1:
    main()


# ---------------------------------------------------------------- minimal online test (H-gated DDP-L)
def gated(inst, gate, T=100, eta=ETA):
    """One box-DDP-L iteration per call (warm-started); the step dU it proposes is tried at a in {1, .5, .25, .1}.
    gate=False: accept the first a with J_L decrease (control: same restart structure, no M_H).
    gate=True : accept the first a with J_L decrease and rho = dJ_H / dJ_L > eta (M_H rollout per trial).
    Stops when DDP makes no progress or no trial is accepted. Returns the sequential_refinement result dict."""
    import time
    import model_hierarchy as MH
    import sequential_refinement as SR
    t0 = time.perf_counter()
    c = inst.cost()
    JU = lambda nm, U: MH.J_of(c, *(lambda r: (r["X"], r["U"]))(MH.rollout(inst.P, nm, inst.x0, U=U, cfg=inst.cfg)))  # noqa: E731
    U = np.zeros((SR.N, SR.NU))
    JL, JH = JU("L", U), (JU("H", U) if gate else np.nan)
    it, nH, log = 0, 0, []
    while it < T:
        Un, inf = SR._ddp(inst, "L", U, 1)
        it += 1
        dU = Un - U
        if not inf["ok"] or np.abs(dU).max() < 1e-9:
            log.append("no progress")
            break
        acc = False
        for a in (1.0, 0.5, 0.25, 0.1):
            Uc = U + a * dU
            JLc = JU("L", Uc)
            if not JLc < JL:
                continue
            if gate:
                JHc = JU("H", Uc)
                nH += 1
                if not (np.isfinite(JHc) and (JH - JHc) / (JL - JLc) > eta):
                    continue
                JH = JHc
            U, JL, acc = Uc, JLc, True
            break
        if not acc:
            log.append(f"rejected at it {it}")
            break
    r = MH.rollout(inst.P, "L", inst.x0, U=U, cfg=inst.cfg)
    return dict(Q=MH.commands(r["X"], r["U"]) if r["ok"] else None, final_model="L", wall=time.perf_counter() - t0,
                phases=[dict(model="L", iters=it, J=JL, reason=";".join(log), ok=True, accepted=0, rejected=0, time=0)],
                switches=[], nH=nH)


def online_job(i):
    import benchmarks as B
    import sequential_refinement as SR
    inst = B.run_set()[i]
    path = os.path.join(HERE, "results", "trust_region", f"{inst.name}.json")
    if os.path.exists(path):
        return inst.name
    out = {}
    for tag, gate in (("TR_gate", True), ("TR_nogate", False)):
        res = gated(inst, gate)
        ev = SR.evaluate(inst, res)
        ev["nH"] = res["nH"]
        out[tag] = ev
    json.dump(out, open(path, "w"), default=lambda v: v.item() if hasattr(v, "item") else str(v))
    return inst.name


def online_analyze():
    import ranking_experiment as RK
    grp = lambda n: n.split("_")[0].replace("free", "free_rot")  # noqa: E731
    D = {f[:-5]: json.load(open(os.path.join(HERE, "results", "trust_region", f)))
         for f in sorted(os.listdir(os.path.join(HERE, "results", "trust_region"))) if f.endswith(".json")}
    S = {f[:-5]: json.load(open(os.path.join(HERE, "results", "sequential", f)))
         for f in os.listdir(os.path.join(HERE, "results", "sequential")) if f.endswith(".json")}
    jp = lambda r, ex: r.get(ex, {}).get("J_P", np.inf) if "error" not in r.get(ex, {"error": 1}) else np.inf  # noqa: E731
    summ = {}
    for g in ("rotz", "free_rot", "reloc", "rod"):
        names = [n for n in D if grp(n) == g and n in S]
        if not names:
            continue
        summ[g] = {}
        print(f"\n== {g} ({len(names)} instances)")
        for tag in ("TR_gate", "TR_nogate"):
            for ex in ("CR", "PT"):
                succ = sum(bool(D[n][tag].get(ex, {}).get("success")) for n in names)
                sAL = sum(bool(S[n]["A_L"].get(ex, {}).get("success")) for n in names)
                dl = RK.boot([np.log10(min(jp(D[n][tag], ex), 1e9) + 1e-9) - np.log10(min(jp(S[n]["A_L"], ex), 1e9) + 1e-9) for n in names])
                summ[g][f"{tag}_{ex}"] = dict(succ=succ, succ_AL=sAL, dlog_vs_AL=dl)
                print(f"  {tag:9s} {ex}: success {succ}/{len(names)} (A_L {sAL}) | log10 J_P / J_P(A_L) {dl[0]:+.2f} [{dl[1]:+.2f},{dl[2]:+.2f}]")
        dg = RK.boot([np.log10(min(jp(D[n]["TR_gate"], "PT"), 1e9) + 1e-9) - np.log10(min(jp(D[n]["TR_nogate"], "PT"), 1e9) + 1e-9) for n in names])
        it = [D[n]["TR_gate"]["iters"] for n in names], [D[n]["TR_nogate"]["iters"] for n in names]
        nH = [D[n]["TR_gate"]["nH"] for n in names]
        wall = [D[n]["TR_gate"]["wall"] / max(D[n]["TR_nogate"]["wall"], 1e-9) for n in names]
        summ[g]["gate_vs_nogate_PT"] = dg
        print(f"  gate vs no gate (PT): {dg[0]:+.2f} [{dg[1]:+.2f},{dg[2]:+.2f}] | iterations median {np.median(it[0]):.0f} vs "
              f"{np.median(it[1]):.0f} | M_H rollouts median {np.median(nH):.0f} | wall ratio {np.median(wall):.1f}")
    json.dump(summ, open(os.path.join(HERE, "results", "trust_region_online.json"), "w"), indent=1)


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["online"]:
        import benchmarks as B
        import lab
        os.makedirs(os.path.join(HERE, "results", "trust_region"), exist_ok=True)
        lab.pmap(online_job, list(range(len(B.run_set()))))
        online_analyze()
    elif sys.argv[1:2] == ["online_analyze"]:
        online_analyze()
