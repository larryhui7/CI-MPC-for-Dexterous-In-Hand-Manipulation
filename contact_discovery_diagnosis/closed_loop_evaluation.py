"""Simplest diagnostic corrections, tested on PHYSICAL (Drake) outcome, Task A family.

16 relocation tasks: 4 fingers x destinations {-25, +15, +25, +35} deg (the oracle demos' relocated finger
posture is the posture reference, O1). Planner: box-DDP from ZERO inputs (no oracle), 100 iterations, 1 s
horizon. Variants (one change at a time, then combined):
  V0  baseline         kappa 100, h 0.1
  V1  kappa            kappa 3000, h 0.1                (removes force-at-a-distance; Exp. 6/7)
  V2  h                kappa 100, h 0.05 (rescaled)     (halves the Anitescu boundary layer; Exp. 7b/8)
  V3  kappa + h        kappa 3000, h 0.05
  V4  kappa + h + term kappa 3000, h 0.05, terminal posture weight x100 (the objective must ask for the
                       relocated finger to be back on the ball at the end; recontact is otherwise unrewarded)
  V5  term only        kappa 100, h 0.1, terminal posture weight x100
Outcome: Drake (repo contact controller tracking the plan open loop, + 0.5 s hold) -> held (pos < 10 mm,
rot < 10 deg), physical release, recontact (F > 1 N), contact shift >= 15 deg, gait = all of these.
Plus planning cost (iterations, time), qsim gait.
Closed loop (re-planning every MPC step in Drake, 15 steps, warm-started from the previous plan as in the repo)
for V0 and V6 = kappa 3000, h 0.1, terminal posture x100 (the h = 0.05 variants need the rescaled cost, which
the repo's closed-loop runner does not take), on the 16 tasks.

  ../.venv/bin/python closed_loop_evaluation.py
"""
import time

import numpy as np

import common as C
import discretization_analysis as DA
import drake_exec as D
import lab
import mpc
import oracle_reconstruction as O
from common import NU

VARIANTS = dict(V0=dict(kappa=100.0, h=0.1, term=1.0), V1=dict(kappa=3000.0, h=0.1, term=1.0),
                V2=dict(kappa=100.0, h=0.05, term=1.0), V3=dict(kappa=3000.0, h=0.05, term=1.0),
                V4=dict(kappa=3000.0, h=0.05, term=100.0), V5=dict(kappa=100.0, h=0.1, term=100.0),
                V6=dict(kappa=3000.0, h=0.1, term=100.0))
DESTS = ["-25", "+15", "+25", "+35"]


def task(nm, h):
    d = C.load_demo(nm)
    f = d["meta"].item()["finger"]
    idx = O.demo_grid(d, h)
    Xd = d["R_x"][idx]
    x0 = Xd[0]
    q_reloc = x0[:NU].copy()
    q_reloc[4 * f:4 * f + 4] = Xd[-1, 4 * f:4 * f + 4]
    return f, x0, q_reloc


def run_one(args):
    nm, vn = args
    v = VARIANTS[vn]
    h = v["h"]
    P = C.problem(kappa=v["kappa"], h=h)
    f, x0, q_reloc = task(nm, h)
    N = int(round(1.0 / h))
    cfg = C.hold_cfg(P, u_max=0.2 * h / 0.1, w_posture_terminal_scale=v["term"])
    cost = DA.scaled_cost(cfg, x0, q_reloc, N, h)
    t = time.perf_counter()
    try:
        X, U, info = mpc.box_ddp(P.m, x0, np.zeros((N, NU)), cost, cfg, P.q_lim, 100)
    except RuntimeError as ex:
        return dict(name=nm, variant=vn, error=repr(ex))
    el = time.perf_counter() - t
    ro = C.rollout_diag(P, x0, U, cfg)
    g = C.qsim_gait(P, ro, f, x0)
    plant = None if abs(h / 0.01 - round(h / 0.01)) < 1e-9 else dict(ctrl_dt=0.005)
    try:
        dr = D.run_ll(x0, ro["X"], ro["F"], "contact", f, plant=plant, P0=P)
        dr.pop("X_grid", None)
    except Exception as ex:          # noqa: BLE001
        dr = dict(error=repr(ex))
    return dict(name=nm, finger=f, variant=vn, J=info["costs"][-1], iters=info["iters"], time=el, qsim=g, drake=dr)


def closed_job(args):
    nm, vn = args
    v = VARIANTS[vn]
    P = C.problem(kappa=v["kappa"])
    f, x0, q_reloc = task(nm, 0.1)
    cfg = C.hold_cfg(P, w_posture_terminal_scale=v["term"])
    try:
        out = D.closed_loop(x0, None, cfg, q_reloc, 15, f, "contact", P0=P)
    except Exception as ex:          # noqa: BLE001
        out = dict(error=repr(ex))
    return dict(name=nm, variant=vn, closed_loop=True, drake=out)


def main():
    names = [f"demo_{n}_d{dz}_t200_g10" for n in C.FINGERS for dz in DESTS]
    rows = lab.pmap(run_one, [(n, v) for v in VARIANTS for n in names])
    cl = lab.pmap(closed_job, [(n, v) for v in ("V0", "V6") for n in names])
    C.save_json("closed_loop_evaluation.json", rows + cl)
    for vn in ("V0", "V6"):
        dd = [r["drake"] for r in cl if r["variant"] == vn and "error" not in r["drake"]]
        print(f"  CLOSED LOOP {vn}: errors {16 - len(dd)} | held {sum(x['held'] for x in dd)} release "
              f"{sum(x['released'] for x in dd)} recontact {sum(x['recontact'] for x in dd)} GAIT {sum(x['gait'] for x in dd)}"
              f" / 16 | plan failures {sum(x['plan_fail'] for x in dd)}; solve {np.mean([x['solve_ms'] for x in dd]):.0f} ms/step")
    print("Corrections, Task A family (16 tasks, DDP from zero inputs, open-loop Drake execution, contact ctrl)")
    for vn, v in VARIANTS.items():
        rr = [r for r in rows if r["variant"] == vn]
        ok = [r for r in rr if "error" not in r and "error" not in r["drake"]]
        dd = [r["drake"] for r in ok]
        print(f"  {vn} kappa {v['kappa']:6g} h {v['h']:4g} term x{v['term']:<5g}: errors {len(rr) - len(ok):2d} | "
              f"Drake held {sum(x['held'] for x in dd):2d} release {sum(x['released'] for x in dd):2d} "
              f"recontact {sum(x['recontact'] for x in dd):2d} shift>=15 {sum(abs(x['contact_shift_deg']) >= 15 for x in dd):2d} "
              f"GAIT {sum(x['gait'] for x in dd):2d} / {len(rr)} | qsim gait {sum(r['qsim']['gait'] for r in ok):2d} | "
              f"solve med {np.median([r['time'] for r in ok]):.1f} s, {np.median([r['iters'] for r in ok]):.0f} it")
        for fn in C.FINGERS:
            s = [r for r in ok if r["name"].startswith(f"demo_{fn}_")]
            print(f"      {fn:6s}: gait {[int(r['drake']['gait']) for r in s]}  held {[int(r['drake']['held']) for r in s]}")


if __name__ == "__main__":
    main()
