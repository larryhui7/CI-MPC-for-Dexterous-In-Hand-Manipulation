"""Execution reference M_P: Drake (core/sim.py, 1 ms plant, 100 Hz low-level control) for candidate plans.

Two executors, kept separate everywhere:
  CR  command replay (model-INDEPENDENT): the candidate's absolute joint commands Q_k, first-order hold over
      each 0.1 s step, Drake joint PD (kp = planner Kp, gravity compensated, no force feed-forward)
      = sim.run(controller "pd", replan=False) with plan states whose hand rows are the commands.
  PT  plan tracking (model-DEPENDENT): the repo's contact controller tracking a model's predicted states and
      planned contact forces (sim.run(controller "contact", replan=False)), gains as in the earlier studies
      (Free: experiment 05 tuned free gains; RotZ: experiment 06 tuned Allegro gains).
Both run the N = 10 plan steps followed by HOLD = 5 steps holding the last command / plan state (0.5 s), so a
plan that ends in an unstable grasp is caught. J_P = the candidate's objective evaluated on the Drake states at
t = 0, h, ..., N h (u_k = Q_k - q_k measured, clipped like the planner); task metrics use the end of the hold.
"""
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_hierarchy as MH  # noqa: E402
import drake_exec as D  # noqa: E402
import mpc  # noqa: E402
import sim  # noqa: E402

NU = MH.NU
ROOT = MH.ROOT
HOLD = 5
GAINS = dict(free=D.GAINS_FREE, rotz=json.load(open(os.path.join(
    ROOT, "experiments", "06_low_level_controller", "results", "tuned_gains.json")))["allegro"])


def _gains(system, controller):
    g = GAINS["rotz" if system.startswith("rotz") else system]
    return dict(g.get(controller, {}))


def execute(inst, Q=None, plan=None, executor="CR"):
    """Run a candidate in Drake. CR needs Q (N, 16); PT needs plan = dict(X (N+1, nx), F (N, 4, 3)).
    Returns dict(J_P, metrics, physical diagnostics, wall time)."""
    P0 = inst.P
    P = SimpleNamespace(**{**vars(P0), "x0": inst.x0, "cfg": inst.cfg})
    N = len(Q) if Q is not None else len(plan["F"])
    if executor == "CR":
        X = np.zeros((N + HOLD + 3, len(inst.x0)))
        X[:] = inst.x0
        X[1:N + 1, :NU] = Q
        X[N + 1:, :NU] = Q[-1]
        F = np.zeros((N + HOLD + 3, 4, 3))
        ctrl, true = "pd", {}
    else:
        X = np.vstack([plan["X"], np.repeat(plan["X"][-1:], HOLD + 2, 0)])
        F = np.vstack([plan["F"], np.repeat(plan["F"][-1:], HOLD + 2, 0)])
        ctrl, true = "contact", _gains(inst.system, "contact")
    t0 = time.perf_counter()
    try:
        o = sim.run(P, ctrl, steps=N + HOLD, true=true, replan=False, plan=dict(X=X, F=F))
    except Exception as ex:      # noqa: BLE001
        return dict(error=repr(ex)[:200], wall=time.perf_counter() - t0)
    xs = np.array(o["x"])                       # states at t = 0, h, ..., (N + HOLD) h
    Xg = xs[:N + 1]
    Qc = Q if Q is not None else MH.commands(plan["X"], plan["U"])
    Ug = np.array([np.clip(Qc[k] - Xg[k, :NU], *mpc.input_bounds(inst.cfg, Xg[k], *P0.q_lim)) for k in range(N)])
    J = MH.J_of(inst.cost(), Xg, Ug)
    met = inst.metrics(xs)
    met_T = inst.metrics(Xg)                    # at the end of the plan (before the hold)
    Fm = np.linalg.norm(np.asarray(o["ll_F"]), axis=-1)       # (ticks, 4) measured finger force
    phi = np.asarray(o["ll_phi"])
    tau = np.asarray(o["ll_tau_cmd"])
    S = sim.build(P, true)
    eff = np.asarray(S["effort"])
    lo, hi = P0.q_lim
    qh = np.asarray(o["ll_x"])[:, :NU]
    n_sub = int(round(inst.cfg["h"] / 0.01))
    # release / recontact per finger (|F| < 0.05 N and gap > 1 mm for >= 50 ms, then |F| > 1 N)
    rel = []
    for f in range(4):
        ev = D._events(np.asarray(o["ll_F"]), phi, f, 0.01, 5)
        rel.append(int(ev["released"]) + int(ev["recontact"]))
    out = dict(J_P=J, success=bool(met.get("success")), metrics=met, metrics_T=met_T,
               releases=[int(r >= 1) for r in rel], recontacts=[int(r >= 2) for r in rel],
               slip=float(np.nansum(o["ll_slip"]) * 0.01),
               peak_tau=float(np.max(np.abs(tau))) if len(tau) else 0.0,
               sat_frac=float(np.mean(np.abs(tau) >= 0.98 * eff)) if len(tau) else 0.0,
               limit_margin=float(np.min(np.minimum(qh - lo, hi - qh))),
               Fn_grid=Fm[n_sub - 1::n_sub][:N].tolist(), wall=time.perf_counter() - t0)
    return out
