"""Solver robustness at measured-like states: is a closed-loop plan failure the contact MODEL or our Python
solver?  For 60 perturbed grasp states (object shifted 0-2 mm into the hand, rotated up to 5 deg, random joint
targets), solve one step with qsim (C++), the replica's CQDC (same model, Python solver), and the corrected models.

  ../.venv/bin/python robustness_check.py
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


def main():
    out = {}
    for kappa in (100.0, 3000.0):
        P = C.problem(kappa=kappa)
        R = allegro.Replica(P)
        rng = np.random.default_rng(0)
        cnt = {k: 0 for k in ("qsim", "replica_cqdc", "replica_selective", "replica_desaxce", "qsim_exact",
                              "replica_exact", "replica_desaxce_exact")}
        n = 60
        for _ in range(n):
            x = P.x0.copy()
            x[NU + 4:] += rng.normal(0, 0.001, 3)
            ax = rng.normal(0, 1, 3)
            ax /= np.linalg.norm(ax)
            th = np.radians(rng.uniform(0, 5))
            dq = np.r_[np.cos(th / 2), np.sin(th / 2) * ax]
            q = x[NU:NU + 4]
            w1, v1, w2, v2 = dq[0], dq[1:], q[0], q[1:]
            x[NU:NU + 4] = np.r_[w1 * w2 - v1 @ v2, w1 * v2 + w2 * v1 + np.cross(v1, v2)]
            u = rng.uniform(-0.2, 0.2, NU)
            tries = {"qsim": lambda: ccp.step(P.m, x, u), "qsim_exact": lambda: ccp.step(P.m, x, u, exact=True),
                     "replica_cqdc": lambda: R.step(x, u, "cqdc"), "replica_selective": lambda: R.step(x, u, "selective"),
                     "replica_desaxce": lambda: R.step(x, u, "desaxce"), "replica_exact": lambda: R.step(x, u, "exact"),
                     "replica_desaxce_exact": lambda: R.step(x, u, "desaxce", exact=True)}
            for k, fn in tries.items():
                try:
                    fn()
                except Exception:  # noqa: BLE001
                    cnt[k] += 1
        out[f"kappa{kappa:g}"] = cnt
        print(f"kappa {kappa:g}: failures out of {n}: {cnt}")
    json.dump(out, open(os.path.join(HERE, "results", "robustness_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
