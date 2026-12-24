"""Candidate D: how wrong are qsim's CQDC derivatives as derivatives of the corrected forward model?

On 24 states of the 36 oracle demos (every lifted step of 6 demos + 2 contact steps each), compare
B_model = d x_next / d u by central finite differences (eps 1e-4 rad) of each forward model with qsim's analytic
B (kappa 100 or 3000). Reported: relative Frobenius error ||B_fd - B_qsim|| / ||B_fd|| over the object rows (the
rows the objective cares about), and the same for the replica's own CQDC (sanity: should be ~0).

  ../.venv/bin/python gradient_mismatch.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "contact_discovery_diagnosis"))
import common as C  # noqa: E402
import ccp  # noqa: E402

import allegro  # noqa: E402

NU = C.NU
MODELS = {"cqdc_k100": (dict(model="cqdc", kappa=100.0), 100.0), "selective_k100": (dict(model="selective", kappa=100.0), 100.0),
          "desaxce_exact": (dict(model="desaxce", exact=True), 100.0), "selective_exact": (dict(model="selective", exact=True), 100.0),
          "cqdc_k3000": (dict(model="cqdc", kappa=3000.0), 3000.0), "selective_k3000": (dict(model="selective", kappa=3000.0), 3000.0)}


def fd_B(R, x, u, kw, eps=1e-4):
    B = np.zeros((len(x), NU))
    for j in range(NU):
        d = np.zeros(NU)
        d[j] = eps
        B[:, j] = (R.step(x, u + d, **kw) - R.step(x, u - d, **kw)) / (2 * eps)
    return B


def main():
    P = C.problem()
    R = allegro.Replica(P)
    rows = json.load(open(os.path.join(HERE, "results", "allegro_boundary_layer.json")))["step"]
    demos = sorted({r["demo"] for r in rows})[::6]
    pick = []
    for dm in demos:
        rr = [r for r in rows if r["demo"] == dm]
        pick += [r for r in rr if r["lifted"]][:2] + [r for r in rr if not r["lifted"]][:2]
    out = []
    for r in pick:
        d = C.load_demo(r["demo"])
        x = d["R_x"][d["grid"]][r["k"]]
        u = C.abs_targets(d, d["grid"])[r["k"]] - x[:NU]
        row = dict(demo=r["demo"], k=r["k"], lifted=r["lifted"])
        for name, (kw, kq) in MODELS.items():
            try:
                B = fd_B(R, x, u, kw)
                _, _, Bq = ccp.step(P.m, x, u, grad=True, kappa=kq)
                o = slice(NU, None)
                row[name] = dict(rel_obj=float(np.linalg.norm(B[o] - Bq[o]) / max(np.linalg.norm(B[o]), 1e-9)),
                                 rel_all=float(np.linalg.norm(B - Bq) / np.linalg.norm(B)),
                                 cos_obj=float(np.sum(B[o] * Bq[o]) / max(np.linalg.norm(B[o]) * np.linalg.norm(Bq[o]), 1e-12)))
            except Exception as ex:  # noqa: BLE001
                row[name] = dict(error=str(ex)[:100])
        out.append(row)
    json.dump(out, open(os.path.join(HERE, "results", "gradient_mismatch.json"), "w"), indent=1)
    print(f"{len(out)} states ({sum(r['lifted'] for r in out)} lifted)")
    for name in MODELS:
        for lifted in (True, False):
            s = [r[name] for r in out if r["lifted"] == lifted and "rel_obj" in r[name]]
            print(f"  {name:16s} {'lifted' if lifted else 'contact':7s}: object-row rel. error med {np.median([x['rel_obj'] for x in s]):.3f} "
                  f"max {np.max([x['rel_obj'] for x in s]):.3f} | cosine med {np.median([x['cos_obj'] for x in s]):.3f} | "
                  f"all rows rel med {np.median([x['rel_all'] for x in s]):.3f}")


if __name__ == "__main__":
    main()
