"""Summarize Phase 7: per formulation and model, task success with and without a gait.
Task success = held (pos <= C.POS_OK, rot <= C.ROT_OK, not dropped) and signed contact shift >= 50 % of the target
azimuth change. A gait additionally needs a release and recontact of the gaiting finger (drake_exec.summarize).

  ../.venv/bin/python phase7_summary.py
"""
import glob
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def table():
    rows = []
    for f in sorted(glob.glob(os.path.join(HERE, "results", "phase7", "*.json"))):
        r = json.load(open(f))
        d = r["drake"]
        if "error" in d:
            rows.append(dict(form=r["form"], model=r["model"], error=True))
            continue
        tgt = float(re.search(r"d([+-]\d+)", r["name"]).group(1))
        frac = d["contact_shift_deg"] / tgt
        rows.append(dict(form=r["form"], model=r["model"], held=bool(d["held"]), gait=bool(d["gait"]), frac=frac,
                         success=bool(d["held"] and frac >= 0.5), plan_fail=d["plan_fail"],
                         planned_release=any(p["t_release"] is not None for p in r["replans"]),
                         solve=float(np.median([p["time"] for p in r["replans"]]))))
    return rows


def main():
    rows = table()
    out = {}
    for model in sorted({r["model"] for r in rows}):
        for form in sorted({r["form"] for r in rows if r["model"] == model}):
            rr = [r for r in rows if r["model"] == model and r["form"] == form and not r.get("error")]
            s = dict(n=len(rr), held=sum(r["held"] for r in rr), success=sum(r["success"] for r in rr),
                     success_gait=sum(r["success"] and r["gait"] for r in rr),
                     success_sliding=sum(r["success"] and not r["gait"] for r in rr),
                     any_planned_release=sum(r["planned_release"] for r in rr),
                     frac_med=float(np.median([r["frac"] for r in rr])), plan_fail=sum(r["plan_fail"] for r in rr),
                     solve_med_s=float(np.median([r["solve"] for r in rr])))
            out[f"{model}/{form}"] = s
            print(f"{model:4s} {form}: held {s['held']:2d} | task done {s['success']:2d} (by gait {s['success_gait']:2d}, "
                  f"by sliding {s['success_sliding']:2d}) / {s['n']} | shift/target med {s['frac_med']:.2f} | tasks with a "
                  f"planned release {s['any_planned_release']:2d} | plan fails {s['plan_fail']:3d} | solve {s['solve_med_s']:.2f} s")
    json.dump(out, open(os.path.join(HERE, "results", "phase7_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
