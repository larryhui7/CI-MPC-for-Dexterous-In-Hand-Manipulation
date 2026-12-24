"""Phase 5 (+ Phase 6 Task A): optimization-level validation of the boundary-layer corrections.

Task A family of the previous study (closed_loop_evaluation.py): 16 relocation tasks (4 fingers x destinations
-25/+15/+25/+35 deg, demos t200 g10), horizon N = 10, h = 0.1, objective = repo CI-MPC objective with the
relocated finger posture as reference (O1), terminal posture scale 1 or 100.  Same box-DDP (core/mpc.py), same
100-iteration budget, same Drake execution (repo contact controller, free gains, open loop + 0.5 s hold).

Forward/backward models (forward.py; '/' = forward model / derivative model):
  B0  qsim k100 / qsim k100                (baseline)          B1  qsim k3000 / qsim k3000
  F1  selective De Saxce k100 / qsim k100  (candidate F+D)     F2  full De Saxce, exact / qsim k100 (candidate A+D)
  F3  selective De Saxce k3000 / qsim k3000                   F4  selective De Saxce, exact / qsim k100
each with terminal posture x1 and x100 (suffix t).
Initialisations: zero; oracle (demo targets re-applied in the variant's own forward model); oracle + smooth noise
(0.03 rad, seed 0); pinned gait (oracle finger joints pinned, w 1e4, then the pin is removed and DDP continues
for the rest of the budget from the pinned solution: 'pin->free').
Recorded per solve: J (variant's own model and objective), J of the oracle without optimisation, iterations,
wall time, forward-model calls, mean fixed-point iterations, qsim-side gait metrics, Drake outcome.

  ../.venv/bin/python phase5_ddp.py
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DIAG = os.path.join(os.path.dirname(HERE), "contact_discovery_diagnosis")
sys.path.insert(0, DIAG)
import common as C  # noqa: E402
import discretization_analysis as DA  # noqa: E402
import drake_exec as D  # noqa: E402
import lab  # noqa: E402
import mpc  # noqa: E402
import oracle_reconstruction as O  # noqa: E402
from ddp_tools import pinned_cost  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

sys.path.insert(0, HERE)
import forward  # noqa: E402

NU, N, ITERS = C.NU, 10, 100
DESTS = ["-25", "+15", "+25", "+35"]
BASE = dict(B0=(100.0, None), B1=(3000.0, None),
            F1=(100.0, dict(model="selective", kappa=100.0, grad_kappa=100.0)),
            F2=(100.0, dict(model="desaxce", exact=True, grad_kappa=100.0)),
            F3=(3000.0, dict(model="selective", kappa=3000.0, grad_kappa=3000.0)),
            F4=(100.0, dict(model="selective", exact=True, grad_kappa=100.0)))
BASE.update(K0=(100.0, None), K1=(3000.0, None),
            G3=(3000.0, dict(model="selective", kappa=3000.0, grad_kappa=3000.0, grad="fd_u")),
            G4=(100.0, dict(model="selective", exact=True, grad_kappa=100.0, grad="fd_u")))           # joint-tuning knob: planner Kp 30 instead of 100
OVER = dict(K0=dict(Kp=30.0), K1=dict(Kp=30.0))
VARIANTS = {**{k: (*v, 1.0) for k, v in BASE.items()}, **{k + "t": (*v, 100.0) for k, v in BASE.items()}}
OUT = os.path.join(HERE, "results", "phase5")
os.makedirs(OUT, exist_ok=True)


def task(nm):
    d = C.load_demo(nm)
    f = d["meta"].item()["finger"]
    idx = O.demo_grid(d, 0.1)
    Xd = d["R_x"][idx]
    x0 = Xd[0]
    q_reloc = x0[:NU].copy()
    q_reloc[4 * f:4 * f + 4] = Xd[-1, 4 * f:4 * f + 4]
    return d, f, idx, x0, q_reloc


def J_of(cost, X, U):
    return DA.J_of(cost, X, U)


def evaluate(P, cfg, x0, U, f, drake=True):
    ro = C.rollout_diag(P, x0, U, cfg)
    g = C.qsim_gait(P, ro, f, x0)
    out = dict(qsim=g)
    if drake and ro["ok"]:
        try:
            dr = D.run_ll(x0, ro["X"], ro["F"], "contact", f, P0=P)
            dr.pop("X_grid", None)
        except Exception as ex:      # noqa: BLE001
            dr = dict(error=repr(ex)[:200])
        out["drake"] = dr
    return out, ro


def solve(P, x0, U0, cost, cfg, iters):
    t = time.perf_counter()
    X, U, info = mpc.box_ddp(P.m, x0, U0, cost, cfg, P.q_lim, iters)
    return X, U, info, time.perf_counter() - t


def run_one(args):
    nm, vn = args[:2]
    only_inits = args[2] if len(args) > 2 else None
    path = os.path.join(OUT, f"{nm}_{vn}.json")
    if os.path.exists(path):
        return json.load(open(path))
    kappa, spec, term = VARIANTS[vn]
    P = C.problem(kappa=kappa, **OVER.get(vn.rstrip("t"), {}))
    d, f, idx, x0, q_reloc = task(nm)
    cfg = C.hold_cfg(P, w_posture_terminal_scale=term)
    cost = DA.scaled_cost(cfg, x0, q_reloc, N, 0.1)
    rows = []
    with forward.use_forward(P, spec) as st:
        try:
            U_or = C.oracle_U(P, x0, C.abs_targets(d, idx), cfg)[:N]
            X_or = mpc.rollout(P.m, x0, U_or, cost, cfg, P.q_lim)[0]
            J_or = J_of(cost, X_or, U_or)
            ev_or, _ = evaluate(P, cfg, x0, U_or, f)
            rows.append(dict(init="oracle_raw", J=J_or, iters=0, time=0.0, **ev_or))
        except RuntimeError as ex:
            U_or, J_or = None, None
            rows.append(dict(init="oracle_raw", error=repr(ex)[:200]))
        rng = np.random.default_rng(0)
        inits = [("zero", np.zeros((N, NU)))]
        if U_or is not None:
            noise = gaussian_filter1d(rng.standard_normal((N, NU)), 2, axis=0)
            noise *= 0.03 / max(noise.std(), 1e-12)
            inits += [("oracle", U_or), ("oracle_noise", U_or + noise), ("pin", U_or)]
        if only_inits:
            inits = [i for i in inits if i[0] in only_inits]
        for name, U0 in inits:
            c0 = dict(calls=st["calls"], fp=st["fp_iters"]) if st else None
            try:
                if name == "pin":
                    Xp, Up, i1, t1 = solve(P, x0, U0, pinned_cost(cost, X_or, f), cfg, ITERS // 2)
                    X, U, info, t2 = solve(P, x0, Up, cost, cfg, ITERS - i1["iters"])
                    el, it = t1 + t2, i1["iters"] + info["iters"]
                    J_pin = J_of(cost, mpc.rollout(P.m, x0, Up, cost, cfg, P.q_lim)[0], Up)
                else:
                    X, U, info, el = solve(P, x0, U0, cost, cfg, ITERS)
                    it, J_pin = info["iters"], None
                ev, ro = evaluate(P, cfg, x0, U, f)
                np.savez_compressed(os.path.join(OUT, f"{nm}_{vn}_{name}.npz"), X=ro["X"], U=ro["U"], F=ro["F"],
                                    phi_end=ro["phi_end"])
                calls = (st["calls"] - c0["calls"]) if st else None
                fp = ((st["fp_iters"] - c0["fp"]) / max(calls, 1)) if st else 1.0
                rows.append(dict(init=name, J=info["costs"][-1], J_pinned_stage=J_pin, iters=it, time=el,
                                 reason=info["reason"], calls=calls, fp_mean=fp, **ev))
            except RuntimeError as ex:
                rows.append(dict(init=name, error=repr(ex)[:200]))
    res = dict(name=nm, finger=int(f), variant=vn, kappa=kappa, spec=spec, term=term, J_oracle=J_or, rows=rows)
    json.dump(res, open(path, "w"), default=float)
    return res


def main():
    names = [f"demo_{n}_d{dz}_t200_g10" for n in C.FINGERS for dz in DESTS]
    only = sys.argv[1:] or list(VARIANTS)
    if "--inits" in sys.argv:
        k = sys.argv.index("--inits")
        sel = tuple(sys.argv[k + 1].split(","))
        only = [o for o in only if o not in ("--inits", sys.argv[k + 1])]
        jobs = [(n, v, sel) for v in only for n in names]
    else:
        jobs = [(n, v) for v in only for n in names]
    t0 = time.perf_counter()
    res = lab.pmap(run_one, jobs)
    print(f"{len(jobs)} jobs in {time.perf_counter() - t0:.0f} s")
    report(res)


def report(res):
    print("variant | init: Drake gait / held / release / recontact (n=16) | qsim gait | J med | J/J_oracle med | iters | time med")
    for vn in VARIANTS:
        rr = [r for r in res if r["variant"] == vn]
        if not rr:
            continue
        for init in ("oracle_raw", "zero", "oracle", "oracle_noise", "pin"):
            rows = [x for r in rr for x in r["rows"] if x["init"] == init]
            ok = [x for x in rows if "error" not in x and "drake" in x and "error" not in x["drake"]]
            dd = [x["drake"] for x in ok]
            ratio = [x["J"] / r["J_oracle"] for r in rr for x in r["rows"] if x["init"] == init and "J" in x and r["J_oracle"]]
            cnt = lambda k: int(sum(bool(x[k]) for x in dd))  # noqa: E731
            print(f"  {vn:4s} {init:12s}: gait {cnt('gait'):2d} held {cnt('held'):2d} "
                  f"rel {cnt('released'):2d} rec {cnt('recontact'):2d} / {len(rows)} "
                  f"(err {len(rows) - len(ok)}) | qsim gait {sum(bool(x['qsim'].get('gait')) for x in ok):2d} | "
                  f"J med {np.median([x['J'] for x in ok]) if ok else np.nan:9.2f} | J/Jor {np.median(ratio) if ratio else np.nan:.3f} | "
                  f"it {np.median([x['iters'] for x in ok]) if ok else 0:.0f} | {np.median([x['time'] for x in ok]) if ok else 0:.1f} s")


if __name__ == "__main__":
    main()
