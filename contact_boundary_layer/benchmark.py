"""Phase 3: minimal planar benchmark (toy.py). Sweeps one factor at a time around a nominal point that mimics
the Allegro relocation step (h 0.1 s, mu 1, 10 mm clearance, 13.6 mm tangential travel per step, fingertip
stiffness 1e4 N/m, object held by a grasp stiffness k_s = k_r/R^2 = 1e4 N/m, object damping b = 0.5).

Models: cqdc (kappa 100), cqdc3000, exact (Anitescu), ref (400 exact sub-steps), desaxce (exact, fixed point),
desaxce_k (kappa 100 + fixed point), oneshot / oneshot_k (shift from the contact-free motion, no iteration),
selective_k (fixed point only on contacts separated at the start).
Metrics: normal / tangential force [N], impulse, object pose error vs ref, activation error (|F| > 0.05 N where
ref has none or vice versa), d(object)/d(q_cmd) by central FD vs ref, runtime, iterations, Hessian condition.
Plus the boundary-layer law, and a phase diagram over (gap, tangential travel).

  ../.venv/bin/python benchmark.py
"""
import json
import os
import time

import numpy as np

import socp
import toy

HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
NOM = dict(g=0.010, D=0.0136, Dn=0.0, mu=1.0, h=0.1, kappa=100.0, K=1e4, b=0.5, k_s=1e4, k_r=1e4 * toy.R ** 2)
MODELS = ["cqdc", "cqdc3000", "exact", "desaxce", "desaxce_k", "oneshot", "oneshot_k", "selective_k"]
SWEEPS = dict(g=[-0.0005, 0.0, 0.002, 0.005, 0.010, 0.015, 0.020, 0.024],
              D=[0.0, 0.002, 0.005, 0.0091, 0.0136, 0.0182, 0.0227, 0.03],
              Dn=[-0.015, -0.0105, -0.008, -0.005, 0.0, 0.005],
              mu=[0.25, 0.5, 1.0, 1.5],
              h=[0.2, 0.1, 0.05, 0.025, 0.01],          # fixed tangential SPEED: D = 0.136 m/s * h
              kappa=[30.0, 100.0, 300.0, 1000.0, 3000.0, 1e4],
              K=[1e3, 3e3, 1e4, 3e4, 1e5],
              k_s=[0.0, 1e3, 1e4, 1e5])


def run(p, model):
    x = toy.start(p["g"])
    qc = x[:2] + np.array([p["D"], p["Dn"]])
    kap = 3000.0 if model == "cqdc3000" else p["kappa"]
    m = "cqdc" if model == "cqdc3000" else model
    xn, inf, v = toy.one_step(x, qc, p["h"], p["K"], p["b"], p["k_s"], p["mu"], m, kap, p["k_r"])
    return x, qc, xn, inf


def obj_map(p, model, qc):
    x = toy.start(p["g"])
    kap = 3000.0 if model == "cqdc3000" else p["kappa"]
    m = "cqdc" if model == "cqdc3000" else model
    if model == "ref":
        return toy.reference(x, qc, p["h"], p["K"], p["b"], p["k_s"], p["mu"], 200, p["k_r"])[0][2:]
    return toy.one_step(x, qc, p["h"], p["K"], p["b"], p["k_s"], p["mu"], m, kap, p["k_r"])[0][2:]


def fd(p, model, qc, eps=1e-5):
    J = np.zeros((3, 2))
    for j in range(2):
        d = np.zeros(2)
        d[j] = eps
        J[:, j] = (obj_map(p, model, qc + d) - obj_map(p, model, qc - d)) / (2 * eps)
    return J


def point(p, grad=False):
    x = toy.start(p["g"])
    qc = x[:2] + np.array([p["D"], p["Dn"]])
    xr, ir = toy.reference(x, qc, p["h"], p["K"], p["b"], p["k_s"], p["mu"], 400, p["k_r"])
    row = dict(params={k: float(v) for k, v in p.items()},
               ref=dict(Fn=ir["Fn"], Ft=ir["Ft"], Fn_avg=ir["Fn_avg"], obj=xr[2:].tolist()),
               law=toy.law(p["g"], p["D"], p["Dn"], p["mu"], p["K"], p["b"], p["k_s"], p["h"], p["k_r"]))
    Jr = fd(p, "ref", qc) if grad else None
    for m in MODELS:
        try:
            _, _, xn, inf = run(p, m)
            e_pos = 1e3 * float(np.linalg.norm(xn[2:4] - xr[2:4]))
            e_rot = float(np.degrees(abs(xn[4] - xr[4])))
            act = (abs(inf["Fn"]) > 0.05) != (abs(ir["Fn"]) > 0.05)
            r = dict(Fn=inf["Fn"], Ft=inf["Ft"], impulse=float(np.hypot(inf["Fn"], inf["Ft"]) * p["h"]),
                     pos_err_mm=e_pos, rot_err_deg=e_rot, act_err=bool(act), time_ms=1e3 * inf["time"],
                     iters=int(inf["iters"]))
            if grad:
                Jm = fd(p, m, qc)
                # object Jacobian d(x, z, theta)/d(q_cmd): rows in m/m, m/m, rad/m; error in Frobenius norm
                r["grad_err"] = float(np.linalg.norm(Jm - Jr))
        except socp.SolveError as ex:
            r = dict(error=str(ex))
        row[m] = r
    return row


def main():
    out = dict(nominal=NOM, sweeps={}, phase=[])
    t0 = time.perf_counter()
    for k, vals in SWEEPS.items():
        rows = []
        for v in vals:
            p = dict(NOM)
            p[k] = v
            if k == "h":
                p["D"] = 0.136 * v
            rows.append(point(p, grad=True))
        out["sweeps"][k] = rows
        print(f"sweep {k} done ({time.perf_counter() - t0:.0f} s)")
    for g in np.linspace(0, 0.02, 11):
        for D in np.linspace(0, 0.03, 13):
            p = dict(NOM, g=float(g), D=float(D))
            out["phase"].append(point(p))
    json.dump(out, open(os.path.join(HERE, "results", "benchmark.json"), "w"), indent=1)
    # summary
    print("\nnominal-point sweeps: normal force [N] / object rot error vs ref [deg]")
    for k, rows in out["sweeps"].items():
        print(f"== {k}")
        for r in rows:
            val = r["params"][k]
            cells = " ".join(f"{m}:{r[m]['Fn']:6.2f}/{r[m]['rot_err_deg']:5.2f}" if "Fn" in r[m] else f"{m}:ERR"
                             for m in MODELS)
            print(f"  {k}={val:<8g} ref {r['ref']['Fn']:6.2f} law {r['law']:6.2f} | {cells}")
    print("\nobject-Jacobian error ||dobj/dq_cmd (model) - (ref)||_F [m/m, rad/m] (over all sweep points):")
    for m in MODELS:
        e = [r[m]["grad_err"] for rows in out["sweeps"].values() for r in rows if "grad_err" in r[m]]
        tms = [r[m]["time_ms"] for rows in out["sweeps"].values() for r in rows if "time_ms" in r[m]]
        it = [r[m]["iters"] for rows in out["sweeps"].values() for r in rows if "iters" in r[m]]
        ae = sum(r[m].get("act_err", False) for rows in out["sweeps"].values() for r in rows)
        n = sum(1 for rows in out["sweeps"].values() for r in rows)
        print(f"  {m:12s} grad err med {np.median(e):.3g} max {np.max(e):.3g} | activation errors {ae}/{n} | "
              f"time med {np.median(tms):.1f} ms | iters med {np.median(it):.0f} max {np.max(it)}")
    lawerr = [abs(r["law"] - r["exact"]["Fn"]) for rows in out["sweeps"].values() for r in rows
              if "Fn" in r["exact"] and r["params"]["Dn"] == 0 and r["params"]["g"] >= 0]
    print(f"\nboundary-layer law vs exact SOCP: max |err| {max(lawerr):.3g} N over {len(lawerr)} points")


if __name__ == "__main__":
    main()
