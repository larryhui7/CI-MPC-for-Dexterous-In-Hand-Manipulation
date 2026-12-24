"""Validate allegro.Replica against qsim (ccp.step) on states from the 36 oracle demos of the previous study and
random commands around the initial grasp. Reports next-state error (hand joints [rad], object pos [mm], rot [deg])
for the smoothed (kappa 100) and exact SOCP, and contact force agreement for lifted fingers.

  ../.venv/bin/python validate_replica.py
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "contact_discovery_diagnosis"))
import common as C  # noqa: E402
import ccp  # noqa: E402

import allegro  # noqa: E402


def quat_err_deg(a, b):
    return float(np.degrees(2 * np.arccos(min(1.0, abs(a @ b)))))


def compare(P, R, x, u, exact):
    t0 = time.perf_counter()
    xq, _, _, cl = ccp.step(P.m, x, u, grad=True, contacts=True, exact=exact)
    tq = time.perf_counter() - t0
    t0 = time.perf_counter()
    xr, inf = R.step(x, u, "exact" if exact else "cqdc", full=True)
    tr = time.perf_counter() - t0
    NU = C.NU
    e = dict(hand=float(np.abs(xq[:NU] - xr[:NU]).max()), pos_mm=1e3 * float(np.linalg.norm(xq[NU + 4:] - xr[NU + 4:])),
             rot_deg=quat_err_deg(xq[NU:NU + 4], xr[NU:NU + 4]), t_qsim=tq, t_rep=tr)
    # force on object per hand body
    fq = {}
    for c in cl:
        fq[c["body"]] = fq.get(c["body"], 0) + c["f"]
    fr = {}
    for (a, b), F in zip(inf["names"], inf["F"]):
        if "object" in (a, b):
            body = b if a == "object" else a
            f_obj = F if a == "object" else -F   # inf F is the force on body A
            fr[body] = fr.get(body, 0) + f_obj
    keys = set(fq) | set(fr)
    e["force_err_N"] = max([float(np.linalg.norm(np.asarray(fq.get(k, 0)) - np.asarray(fr.get(k, 0)))) for k in keys] or [0])
    e["force_max_N"] = max([float(np.linalg.norm(np.asarray(fq.get(k, 0)))) for k in keys] or [0])
    e["n_contacts"] = len(inf["phi"])
    return e


def main():
    P = C.problem()
    R = allegro.Replica(P)
    rng = np.random.default_rng(0)
    cases = []
    for f in sorted(glob.glob(os.path.join(C.TRAJ, "recon_demo_*_cmd_end.npz")))[::6]:
        d = np.load(f)
        X, U = d["X"], d["U"]
        for k in rng.choice(len(U), 3, replace=False):
            cases.append((os.path.basename(f), X[k], U[k]))
    for _ in range(12):
        cases.append(("random", P.x0, rng.uniform(-0.2, 0.2, C.NU)))
    out = []
    for exact in (False, True):
        for name, x, u in cases:
            try:
                e = compare(P, R, x, u, exact)
            except Exception as ex:  # noqa: BLE001
                e = dict(error=str(ex)[:200])
            e.update(case=name, exact=exact)
            out.append(e)
    ok = [o for o in out if "error" not in o]
    for exact in (False, True):
        s = [o for o in ok if o["exact"] == exact]
        print(f"{'exact' if exact else 'kappa 100'}: n={len(s)} errors={sum(1 for o in out if o['exact']==exact and 'error' in o)} | "
              f"hand max {max(o['hand'] for o in s):.2e} rad | pos max {max(o['pos_mm'] for o in s):.3f} mm "
              f"(median {np.median([o['pos_mm'] for o in s]):.2e}) | rot max {max(o['rot_deg'] for o in s):.3f} deg | "
              f"force err max {max(o['force_err_N'] for o in s):.3f} N (forces up to {max(o['force_max_N'] for o in s):.1f} N) | "
              f"time qsim {1e3*np.median([o['t_qsim'] for o in s]):.1f} ms replica {1e3*np.median([o['t_rep'] for o in s]):.1f} ms")
    for o in out:
        if "error" in o:
            print("ERROR", o)
    json.dump(out, open(os.path.join(HERE, "results", "validate_replica.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
