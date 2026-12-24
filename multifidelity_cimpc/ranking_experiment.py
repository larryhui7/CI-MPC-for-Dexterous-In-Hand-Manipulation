"""Phase 2 (highest priority): does M_H rank candidate plans by physical execution quality better than M_L?

For every instance and candidate Q (candidate_generation.py):
  J_M(Q) and predicted task metrics for M in MODELS (same x0, decision variables, objective, duration);
  Drake CR (command replay, model-independent) -> J_P^CR, success, physical diagnostics;
  Drake PT-L / PT-H (contact controller tracking the M_L / M_H predicted plan) -> J_P^PT.
Statistics are computed WITHIN each instance and aggregated over instances by a cluster (instance) bootstrap;
RotZ, Free rotation and Free relocation are reported separately (objective scales differ).

  ../.venv/bin/python ranking_experiment.py run        (cached per instance: results/ranking/<name>.json)
  ../.venv/bin/python ranking_experiment.py analyze
"""
import json
import os
import sys
import time

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_hierarchy as MH  # noqa: E402
import benchmarks as B  # noqa: E402
import execution as EX  # noqa: E402
import lab  # noqa: E402

MODELS = ["L", "L3k", "Lx", "Msel", "M1", "Hk", "H"]
OUT = os.path.join(HERE, "results", "ranking")
os.makedirs(OUT, exist_ok=True)
BIG = 1e12


def load_cands(inst):
    z = np.load(os.path.join(HERE, "trajectories", f"cand_{inst.name}.npz"), allow_pickle=True)
    Q, meta = z["Q"], json.loads(str(z["meta"]))["cands"]
    keep, seen = [], []
    for i in range(len(Q)):                     # drop exact duplicates (e.g. DDP iterate 0 = hold)
        if any(np.allclose(Q[i], Q[j], atol=1e-9) for j in seen):
            continue
        seen.append(i)
        keep.append(i)
    return Q[keep], [meta[i] for i in keep]


def run_instance(i):
    inst = B.run_set()[i]
    path = os.path.join(OUT, f"{inst.name}.json")
    if os.path.exists(path):
        return inst.name
    Q, meta = load_cands(inst)
    P, cost = inst.P, inst.cost()
    rows = []
    for c in range(len(Q)):
        row = dict(meta[c], idx=c, model={})
        plans = {}
        for nm in MODELS:
            r = MH.rollout(P, nm, inst.x0, Q=Q[c], cfg=inst.cfg)
            met = inst.metrics(r["X"]) if r["ok"] else dict(success=False, failed=True)
            row["model"][nm] = dict(J=MH.J_of(cost, r["X"], r["U"]), ok=r["ok"], time=r["time"], fp=r["fp_iters"],
                                    success=bool(met.get("success")), metrics=met,
                                    Fn=np.linalg.norm(r["F"], axis=-1).tolist())
            plans[nm] = r
        row["CR"] = EX.execute(inst, Q=Q[c], executor="CR")
        for nm in ("L", "H"):
            if plans[nm]["ok"]:
                row[f"PT_{nm}"] = EX.execute(inst, plan=plans[nm], executor="PT")
        rows.append(row)
    json.dump(dict(name=inst.name, system=inst.system, kind=inst.kind, rows=rows), open(path, "w"),
              default=lambda v: v.item() if hasattr(v, "item") else (v.tolist() if hasattr(v, "tolist") else str(v)))
    return inst.name


# ------------------------------------------------------------------ statistics
def _fin(a):
    a = np.asarray(a, float)
    return np.where(np.isfinite(a), a, BIG)


def pairwise_acc(jm, jp, rel=0.05):
    """Fraction of candidate pairs (with |J_P difference| > rel of the larger) ordered correctly by J_M."""
    jm, jp = _fin(jm), _fin(jp)
    ok = tot = 0
    for a in range(len(jm)):
        for b in range(a + 1, len(jm)):
            if abs(jp[a] - jp[b]) <= rel * max(abs(jp[a]), abs(jp[b])):
                continue
            tot += 1
            ok += (jm[a] - jm[b]) * (jp[a] - jp[b]) > 0
    return ok / tot if tot else np.nan


def group_of(d):
    if d["system"] == "rotz_rod":
        return "rod"
    return "rotz" if d["system"] == "rotz" else ("reloc" if d["kind"] == "relocation" else "free_rot")


def instance_stats(d, target="CR", models=MODELS):
    rows = [r for r in d["rows"] if target in r and "error" not in r[target]]
    jp = np.array([r[target]["J_P"] for r in rows])
    sp = np.array([r[target]["success"] for r in rows])
    out = {}
    for nm in models:
        jm = np.array([r["model"][nm]["J"] for r in rows])
        pm = np.array([r["model"][nm]["success"] for r in rows])
        rho = stats.spearmanr(_fin(jm), _fin(jp))[0]
        tau = stats.kendalltau(_fin(jm), _fin(jp))[0]
        order = np.argsort(_fin(jm), kind="stable")
        best = np.min(_fin(jp))
        pct = lambda i: float(np.mean(_fin(jp) < _fin(jp)[i]))      # noqa: E731  fraction strictly better
        # improvement-sign accuracy along accepted DDP iterate chains
        sg_ok = sg_n = 0
        for src in ("ddpL", "ddpL3k", "ddpH", "ddpL_oracle"):
            ch = sorted([k for k, r in enumerate(rows) if r["source"] == src and r["accepted"]], key=lambda k: rows[k]["it"])
            for a, b in zip(ch[:-1], ch[1:]):
                dm, dp = _fin(jm)[b] - _fin(jm)[a], _fin(jp)[b] - _fin(jp)[a]
                if abs(dp) > 1e-9:
                    sg_n += 1
                    sg_ok += np.sign(dm) == np.sign(dp)
        out[nm] = dict(spearman=rho, kendall=tau, pairwise=pairwise_acc(jm, jp),
                       top1_success=bool(sp[order[0]]), top3_success=bool(sp[order[:3]].any()),
                       top1_pct=pct(order[0]), top1_logregret=float(np.log10(_fin(jp)[order[0]] + 1e-9) - np.log10(best + 1e-9)),
                       fp=int(np.sum(pm & ~sp)), fn=int(np.sum(~pm & sp)), n=len(rows), n_succ=int(sp.sum()),
                       sign_acc=sg_ok / sg_n if sg_n else np.nan, sign_n=sg_n,
                       ms=1e3 * float(np.median([r["model"][nm]["time"] for r in rows])))
    out["_oracle"] = dict(any_success=bool(sp.any()), n=len(rows), n_succ=int(sp.sum()))
    return out


def boot(vals, n=2000, seed=0):
    vals = np.asarray([v for v in vals if np.isfinite(v)], float)
    if len(vals) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    bs = [np.mean(rng.choice(vals, len(vals))) for _ in range(n)]
    return float(np.mean(vals)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def analyze(target="CR"):
    data = [json.load(open(os.path.join(OUT, f))) for f in sorted(os.listdir(OUT)) if f.endswith(".json")]
    res = {}
    for grp in ("rotz", "free_rot", "reloc", "rod"):
        D = [d for d in data if group_of(d) == grp]
        if not D:
            continue
        S = [instance_stats(d, target) for d in D]
        res[grp] = {}
        print(f"\n== {grp}: {len(D)} instances, target {target}; candidates/instance {np.mean([s['_oracle']['n'] for s in S]):.0f}, "
              f"Drake successes/instance {np.mean([s['_oracle']['n_succ'] for s in S]):.1f}, "
              f"instances with any success {sum(s['_oracle']['any_success'] for s in S)}")
        print("model | Spearman [95% CI] | Kendall | pairwise | top1 succ | top3 succ | top1 pct-better | sign acc | FP | FN | ms/rollout")
        for nm in MODELS:
            g = lambda k: [s[nm][k] for s in S]   # noqa: E731
            sp, kd, pw = boot(g("spearman")), boot(g("kendall")), boot(g("pairwise"))
            row = dict(spearman=sp, kendall=kd, pairwise=pw, top1=int(sum(g("top1_success"))), top3=int(sum(g("top3_success"))),
                       top1_pct=float(np.mean(g("top1_pct"))), sign=boot(g("sign_acc")), fp=int(sum(g("fp"))),
                       fn=int(sum(g("fn"))), ms=float(np.median(g("ms"))))
            res[grp][nm] = row
            print(f"{nm:5s} | {sp[0]:+.2f} [{sp[1]:+.2f},{sp[2]:+.2f}] | {kd[0]:+.2f} | {pw[0]:.2f} | {row['top1']:2d}/{len(D)} | "
                  f"{row['top3']:2d}/{len(D)} | {row['top1_pct']:.2f} | {row['sign'][0]:.2f} | {row['fp']:3d} | {row['fn']:3d} | {row['ms']:.1f}")
        # paired difference H - L (and Msel - L) per instance
        for a, b in (("H", "L"), ("Hk", "L"), ("Msel", "L"), ("L3k", "L")):
            for k in ("spearman", "pairwise"):
                dlt = [s[a][k] - s[b][k] for s in S]
                m, lo, hi = boot(dlt)
                res[grp][f"d_{k}_{a}-{b}"] = (m, lo, hi)
                print(f"   paired {k:8s} {a}-{b}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    json.dump(res, open(os.path.join(HERE, "results", f"ranking_summary_{target}.json"), "w"), indent=1)
    return res


def main():
    if sys.argv[1:2] == ["run"]:
        n = len(B.run_set())
        t = time.perf_counter()
        done = lab.pmap(run_instance, list(range(n)))
        print(f"{len(done)} instances in {time.perf_counter() - t:.0f} s")
    else:
        for tgt in (sys.argv[2:] or ["CR"]):
            analyze(tgt)


if __name__ == "__main__":
    main()
