"""Paired per-instance comparisons of sequential strategies vs A_L (log10 J_P ratio, cluster bootstrap over
instances) and matched-wall-clock comparison (best of strategies whose wall time <= that of the comparator).
  ../.venv/bin/python paired_sequential.py"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ranking_experiment as RK  # noqa: E402

OUT = os.path.join(HERE, "results", "sequential")
grp = lambda n: n.split("_")[0].replace("free", "free_rot")  # noqa: E731
data = {f[:-5]: json.load(open(os.path.join(OUT, f))) for f in sorted(os.listdir(OUT)) if f.endswith(".json")}
names = ["B_H", "C_0.1", "C_0.25", "C_0.5", "C_0.75", "C_0.9", "D_HL", "E_LL", "G_kap", "MS_L", "MS_H", "AC_lin",
         "AC_geo", "AC_late", "AC_early", "AC_adapt"]
summ = {}


def jp(r, ex):
    e = r.get(ex, {})
    return e.get("J_P", np.inf) if "error" not in e and "error" not in r else np.inf


for g in ("rotz", "free_rot", "reloc", "rod"):
    D = {k: v for k, v in data.items() if grp(k) == g}
    if not D:
        continue
    summ[g] = {}
    print(f"\n== {g} ({len(D)} instances): paired log10(J_P(s) / J_P(A_L)) [95% CI], negative = better than A_L;"
          " success counts s vs A_L")
    for ex in ("CR", "PT"):
        print(f"  executor {ex}")
        for s in names:
            d = [np.log10(min(jp(v[s], ex), 1e9) + 1e-9) - np.log10(min(jp(v["A_L"], ex), 1e9) + 1e-9)
                 for v in D.values() if s in v and "A_L" in v]
            m = RK.boot(d)
            wall = np.median([v[s]["wall"] / max(v["A_L"]["wall"], 1e-9) for v in D.values() if s in v])
            ss = sum(bool(v[s].get(ex, {}).get("success")) for v in D.values() if s in v)
            sa = sum(bool(v["A_L"].get(ex, {}).get("success")) for v in D.values() if s in v)
            summ[g][f"{ex}_{s}"] = dict(dlog=m, wall_ratio=float(wall), succ=ss, succ_AL=sa)
            print(f"    {s:9s} {m[0]:+.2f} [{m[1]:+.2f},{m[2]:+.2f}]  succ {ss}/{len(D)} vs {sa}  wall x{wall:.1f}")
    # matched wall-clock: for every instance, the best J_P among pure-L strategies (A_L, E_LL, MS_L) whose wall time
    # is <= the strategy's wall time, vs the strategy
    print("  matched wall-clock (PT): strategy vs best pure-L strategy (A_L / E_LL / MS_L) affordable in the same time")
    for s in ("C_0.1", "C_0.5", "C_0.9", "AC_lin", "AC_late", "MS_H", "B_H"):
        d, wins, losses = [], 0, 0
        for v in D.values():
            if s not in v:
                continue
            pool = [jp(v[b], "PT") for b in ("A_L", "E_LL", "MS_L") if b in v and v[b]["wall"] <= v[s]["wall"]]
            if not pool:
                continue
            best = min(pool)
            d.append(np.log10(min(jp(v[s], "PT"), 1e9) + 1e-9) - np.log10(min(best, 1e9) + 1e-9))
            sl = any(v[b].get("PT", {}).get("success") for b in ("A_L", "E_LL", "MS_L") if b in v and v[b]["wall"] <= v[s]["wall"])
            wins += bool(v[s].get("PT", {}).get("success")) and not sl
            losses += (not v[s].get("PT", {}).get("success")) and sl
        m = RK.boot(d)
        summ[g][f"tm_{s}"] = dict(dlog=m, wins=wins, losses=losses)
        print(f"    {s:9s} {m[0]:+.2f} [{m[1]:+.2f},{m[2]:+.2f}]  success +{wins} / -{losses}")
    # best executor per method: min over {CR, PT} of J_P, strategy vs A_L; and MS_H vs MS_L (does M_H selection help?)
    print("  best executor per method (min over CR, PT) vs A_L's best executor; MS_H vs MS_L (PT)")
    for s in ("C_0.5", "AC_late", "B_H", "MS_H"):
        d = [np.log10(min(jp(v[s], "CR"), jp(v[s], "PT"), 1e9) + 1e-9) - np.log10(min(jp(v["A_L"], "CR"), jp(v["A_L"], "PT"), 1e9) + 1e-9)
             for v in D.values() if s in v]
        m = RK.boot(d)
        summ[g][f"best_{s}"] = m
        print(f"    {s:9s} {m[0]:+.2f} [{m[1]:+.2f},{m[2]:+.2f}]")
    print("  strictest: strategy's best executor vs best (pure-L strategy x executor) affordable in the same wall time")
    for s in ("C_0.1", "C_0.5", "C_0.75", "AC_late", "AC_geo", "B_H", "MS_H"):
        d = []
        for v in D.values():
            if s not in v:
                continue
            pool = [min(jp(v[b], "CR"), jp(v[b], "PT")) for b in ("A_L", "E_LL", "MS_L") if b in v and v[b]["wall"] <= v[s]["wall"]]
            if pool:
                d.append(np.log10(min(jp(v[s], "CR"), jp(v[s], "PT"), 1e9) + 1e-9) - np.log10(min(min(pool), 1e9) + 1e-9))
        m = RK.boot(d)
        summ[g][f"strict_{s}"] = dict(dlog=m, n=len(d))
        print(f"    {s:9s} {m[0]:+.2f} [{m[1]:+.2f},{m[2]:+.2f}]  (n = {len(d)})")
    d = [np.log10(min(jp(v["MS_H"], "PT"), 1e9) + 1e-9) - np.log10(min(jp(v["MS_L"], "PT"), 1e9) + 1e-9) for v in D.values() if "MS_H" in v]
    m = RK.boot(d)
    same = sum(np.allclose(v["MS_H"]["Q"], v["MS_L"]["Q"]) for v in D.values() if "MS_H" in v and v["MS_H"].get("Q") and v["MS_L"].get("Q"))
    summ[g]["MSH_vs_MSL"] = dict(dlog=m, same_selection=int(same))
    print(f"    MS_H vs MS_L (PT): {m[0]:+.2f} [{m[1]:+.2f},{m[2]:+.2f}], same start selected in {same}/{len(D)}")
json.dump(summ, open(os.path.join(HERE, "results", "sequential_paired.json"), "w"), indent=1)

# pooled RotZ (sphere + rod), strictest comparison
print("\n== pooled RotZ sphere + rod (16 instances): strictest matched wall-clock, best executor")
for s in ("C_0.1", "C_0.5", "C_0.75", "C_0.9", "AC_late", "B_H", "MS_H"):
    d = []
    for k, v in data.items():
        if grp(k) not in ("rotz", "rod") or s not in v:
            continue
        pool = [min(jp(v[b], "CR"), jp(v[b], "PT")) for b in ("A_L", "E_LL", "MS_L") if b in v and v[b]["wall"] <= v[s]["wall"]]
        if pool:
            d.append(np.log10(min(jp(v[s], "CR"), jp(v[s], "PT"), 1e9) + 1e-9) - np.log10(min(min(pool), 1e9) + 1e-9))
    m = RK.boot(d)
    summ.setdefault("rotz_pooled", {})[f"strict_{s}"] = dict(dlog=m, n=len(d), frac_better=float(np.mean(np.array(d) < 0)))
    print(f"    {s:9s} {m[0]:+.2f} [{m[1]:+.2f},{m[2]:+.2f}]  (n = {len(d)}, better in {np.mean(np.array(d) < 0):.2f})")
json.dump(summ, open(os.path.join(HERE, "results", "sequential_paired.json"), "w"), indent=1)
