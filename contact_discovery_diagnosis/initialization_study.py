"""Experiment 3: initialisation and basin of attraction (Task A, horizon N = 10, 100 DDP iterations).

Objectives: O1 (relocation posture reference, the only objective under which relocation lowers the cost on
this task) and O0 (original; reported for completeness: relocation can only raise it). kappa 100 and 3000.
Initialisations (fixed seeds, identical solver settings):
  A zero            zero inputs (the paper's / repo's trivial warm start)
  B warm            the O0 hold solution (what a running MPC would warm-start from before the task changes)
  C random          i.i.d. uniform in [-u_max/2, u_max/2] (5 seeds)
  D smooth          smooth random (Gaussian-filtered, sigma 2 steps, scaled to u_max/2) (5 seeds)
  E oracle          U_abs
  F oracle+noise    U_abs + smooth noise of std s in {0.003, 0.01, 0.03, 0.1} rad (3 seeds each)
  G timing          U_abs of the demos with release at 0.1 / 0.3 / 0.4 s
  H destination     U_abs of the demos relocating -25 / 15 / 35 deg
  I heuristic       geometric lift-move-recontact: absolute targets through the IK waypoints of the gait
                    (no force offsets), on the demo's timing
  J multistart      best (lowest J) of 8 smooth-random starts, 12 iterations each (~ the same number of
                    iterations as one 100-iteration solve)
Outcome per solve: cost, iterations, time, reason; qsim gait metrics; Drake execution (repo contact
controller, free gains) -> physical release / relocation / recontact / held.

  ../.venv/bin/python initialization_study.py
"""
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d

import common as C
import drake_exec as D
import lab
import mpc
import oracle_generation as G
import oracle_reconstruction as O
from common import NU

N = 10
KAPPAS = [100.0, 3000.0]


def smooth_noise(rng, scale, n=N):
    z = gaussian_filter1d(rng.normal(size=(n, NU)), 2.0, axis=0)
    return scale * z / max(z.std(), 1e-12)


def demo_U(P, cfg, x0, nm):
    d = C.load_demo(nm)
    return C.oracle_U(P, x0, C.abs_targets(d, O.demo_grid(d)), cfg)[:N]


def heuristic_U(P, cfg, x0, d, f):
    meta = d["meta"].item()
    q_hold, wps, wt, _ = G.segments(f, meta["daz"], meta["gap_out"], meta["squeeze"], meta["t_rel"], meta["n_trav"])
    sl = slice(4 * f, 4 * f + 4)
    tg = np.repeat(q_hold[None], N, 0)
    for k in range(N):
        t = (k + 1) * 0.1
        if t >= wt[0]:
            if t >= wt[-1]:
                tg[k, sl] = wps[-1]
            else:
                s = int(np.searchsorted(wt, t, side="right")) - 1
                a = (t - wt[s]) / (wt[s + 1] - wt[s])
                tg[k, sl] = (1 - a) * wps[s] + a * wps[s + 1]
    return C.oracle_U(P, x0, tg, cfg)


def _safe(fn):
    try:
        return fn()
    except RuntimeError as ex:       # qsim's interior-point solver failed while building this init
        return ex


def inits(P, cfg, x0, U_abs, d, f, cost0):
    I = _inits(P, cfg, x0, U_abs, d, f, cost0)
    return [(n, _safe(u) if callable(u) else u) for n, u in I]


def _inits(P, cfg, x0, U_abs, d, f, cost0):
    um = cfg["u_max"]
    rng = np.random.default_rng(0)
    I = [("A_zero", np.zeros((N, NU)))]
    I.append(("B_warm", lambda: mpc.box_ddp(P.m, x0, np.zeros((N, NU)), cost0, cfg, P.q_lim, cfg["max_iter_first"])[1]))
    for s in range(5):
        I.append((f"C_random_{s}", rng.uniform(-um / 2, um / 2, (N, NU))))
    for s in range(5):
        I.append((f"D_smooth_{s}", smooth_noise(rng, um / 2)))
    I.append(("E_oracle", U_abs[:N]))
    for sig in (0.003, 0.01, 0.03, 0.1):
        for s in range(3):
            I.append((f"F_oracle_s{sig}_{s}", U_abs[:N] + smooth_noise(rng, sig)))
    fn = C.FINGERS[f]
    for tr in (100, 300, 400):
        I.append((f"G_timing_{tr}", lambda tr=tr: demo_U(P, cfg, x0, f"demo_{fn}_d+25_t{tr}_g10")))
    for dz in (-25, 15, 35):
        I.append((f"H_dest_{dz:+d}", lambda dz=dz: demo_U(P, cfg, x0, f"demo_{fn}_d{dz:+d}_t200_g10")))
    I.append(("I_heuristic", lambda: heuristic_U(P, cfg, x0, d, f)))
    return I


def evaluate(P, cfg, x0, U, f, q_r_ref, drake=True):
    ro = C.rollout_diag(P, x0, U, cfg)
    g = C.qsim_gait(P, ro, f, x0)
    out = dict(qsim=g, cost=C.cost_terms(P, cfg, ro["X"], ro["U"], q_r_ref, x_ref0=x0) if ro["ok"] else None)
    if drake and ro["ok"]:
        try:
            dr = D.run_ll(x0, ro["X"], ro["F"], "contact", f)
            dr.pop("X_grid", None)
        except Exception as ex:      # noqa: BLE001
            dr = dict(error=repr(ex))
        out["drake"] = dr
    return out


def run_one(args):
    nm, kappa, objn = args
    P = C.problem(kappa=kappa)
    d = C.load_demo(nm)
    f = d["meta"].item()["finger"]
    idx = O.demo_grid(d)
    Xd = d["R_x"][idx]
    x0 = Xd[0]
    cfg = C.hold_cfg(P)
    U_abs = C.oracle_U(P, x0, C.abs_targets(d, idx), cfg)
    q_reloc = x0[:NU].copy()
    q_reloc[4 * f:4 * f + 4] = Xd[-1, 4 * f:4 * f + 4]
    q_ref = q_reloc if objn == "O1" else x0[:NU]
    cost = lab.make_cost(cfg, x0, 0, q_ref, N=N)
    cost0 = lab.make_cost(cfg, x0, 0, x0[:NU], N=N)
    rows = []
    U_oracle_opt = None
    for name, U0 in inits(P, cfg, x0, U_abs, d, f, cost0):
        if isinstance(U0, Exception):
            rows.append(dict(name=nm, kappa=kappa, obj=objn, init=name, error="init: " + repr(U0)))
            continue
        t = time.perf_counter()
        try:
            X, U, info = mpc.box_ddp(P.m, x0, U0, cost, cfg, P.q_lim, cfg["max_iter_first"])
            el = time.perf_counter() - t
            ev = evaluate(P, cfg, x0, U, f, q_ref)
            ev0 = evaluate(P, cfg, x0, U0, f, q_ref, drake=False)
        except RuntimeError as ex:
            rows.append(dict(name=nm, kappa=kappa, obj=objn, init=name, error="solve: " + repr(ex)))
            continue
        if name == "E_oracle":
            U_oracle_opt = U
        rows.append(dict(name=nm, kappa=kappa, obj=objn, init=name, J=info["costs"][-1], J0=info["costs"][0],
                         iters=info["iters"], reason=info["reason"], time=el, init_gait=ev0["qsim"]["gait"],
                         dU_from_oracle_opt=None, **ev))
    # J multistart with a matched iteration budget
    rng = np.random.default_rng(1)
    t = time.perf_counter()
    best = None
    for s in range(8):
        try:
            X, U, info = mpc.box_ddp(P.m, x0, smooth_noise(rng, cfg["u_max"] / 2), cost, cfg, P.q_lim, 12)
        except RuntimeError:
            continue
        if best is None or info["costs"][-1] < best[0]:
            best = (info["costs"][-1], U, info)
    el = time.perf_counter() - t
    if best is not None:
        try:
            ev = evaluate(P, cfg, x0, best[1], f, q_ref)
        except RuntimeError as ex:
            ev = dict(qsim=dict(ok=False, gait=False, lifted=False), cost=None, error=repr(ex))
        rows.append(dict(name=nm, kappa=kappa, obj=objn, init="J_multistart", J=best[0], J0=None, iters=8 * 12,
                         reason=best[2]["reason"], time=el, init_gait=False, **ev))
    return rows


def main():
    names = [f"demo_{n}_d+25_t200_g10" for n in C.FINGERS]
    jobs = [(n, k, o) for k in KAPPAS for o in ("O1", "O0") for n in names]
    rows = [r for rr in lab.pmap(run_one, jobs) for r in rr]
    C.save_json("initialization_study.json", rows)
    groups = ["A_zero", "B_warm", "C_random", "D_smooth", "E_oracle", "F_oracle_s0.003", "F_oracle_s0.01",
              "F_oracle_s0.03", "F_oracle_s0.1", "G_timing", "H_dest", "I_heuristic", "J_multistart"]
    print("Experiment 3: initialisation study (Task A, N = 10). Per group: n solves; qsim gait (lift > 3 mm, "
          "shift >= 15 deg, recontact, held); Drake (contact ctrl): physical release / gait; held; median J")
    for kappa in KAPPAS:
        for objn in ("O1", "O0"):
            print(f"== kappa {kappa:g}, objective {objn}")
            for gname in groups:
                rr = [r for r in rows if r["kappa"] == kappa and r["obj"] == objn and r["init"].startswith(gname)
                      and "error" not in r]
                err = [r for r in rows if r["kappa"] == kappa and r["obj"] == objn and r["init"].startswith(gname)
                       and "error" in r]
                if not rr:
                    continue
                dr = [r.get("drake", {}) for r in rr]
                print(f"   {gname:16s} n {len(rr):2d} (+{len(err)} solver errors)  init gait {sum(r['init_gait'] for r in rr):2d}"
                      f"  qsim gait {sum(r['qsim']['gait'] for r in rr):2d}  qsim lift {sum(r['qsim'].get('lifted', False) for r in rr):2d}"
                      f"  Drake release {sum(bool(x.get('released')) for x in dr):2d}  Drake gait {sum(bool(x.get('gait')) for x in dr):2d}"
                      f"  Drake held {sum(bool(x.get('held')) for x in dr):2d}  J med {np.median([r['J'] for r in rr]):.4f}"
                      f"  iters med {np.median([r['iters'] for r in rr]):.0f}  time med {np.median([r['time'] for r in rr]):.1f} s")


if __name__ == "__main__":
    main()
