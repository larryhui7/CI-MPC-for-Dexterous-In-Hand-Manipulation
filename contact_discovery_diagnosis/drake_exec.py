"""Execute planner trajectories in the Drake physics plant (Stages B, F, G).

cmd       the planner's own actuation model replayed open loop: Drake joint PD (kp = Kp = 100, gravity
          compensated, no force feed-forward) to the absolute targets q_cmd,k = X_plan,k[:16] + U_k,
          first-order hold between consecutive targets (qsim holds q_cmd over the step and returns the
          end-of-step equilibrium; Drake's PD then realises the same joint-space impedance).
contact / osc / ff_torque
          the repo's low-level controllers (core/sim.py) with the free-sphere tuned gains of experiment 05,
          tracking the plan's states and planned forces open loop (sim.run(replan=False)).
closed    closed-loop CI-MPC in Drake (sim.run(replan=True)): the original box-DDP re-solved every 0.1 s from
          the measured state, warm-started from U0 (contact controller, free gains).
"""
import json
import os
from types import SimpleNamespace

import numpy as np

import common as C
import ccp
import engine as E
import lab
import sim
from common import NU, ROOT

GAINS_FREE = {c: v["gains"] for c, v in json.load(open(os.path.join(
    ROOT, "experiments", "05_planning_execution_gap", "results", "controller_tracking",
    "tuned_gains_free.json"))).items()}


def _events(F, phi, finger, dt, n_sep):
    """Physical release (|F| < 0.05 N and gap > 1 mm for n_sep samples), first time, later recontact
    (|F| > 1 N after the release), max gap."""
    Fn = np.linalg.norm(F[:, finger], axis=1)
    ph = phi[:, finger]
    run, rel_at = 0, None
    for i in range(len(Fn)):
        run = run + 1 if (Fn[i] < 0.05 and ph[i] > 1e-3) else 0
        if run >= n_sep and rel_at is None:
            rel_at = i - n_sep + 1
    back = None
    if rel_at is not None:
        later = np.nonzero((np.arange(len(Fn)) > rel_at + n_sep) & (Fn > C.F_LOAD))[0]
        back = int(later[0]) if len(later) else None
    return dict(released=rel_at is not None, release_t=None if rel_at is None else rel_at * dt,
                recontact=back is not None, recontact_t=None if back is None else back * dt,
                max_gap_mm=1e3 * float(np.nanmax(ph)), fn_end=float(Fn[-1]))


def _azimuth_obj(p_obj):
    return np.arctan2(p_obj[1], p_obj[0])


def summarize(P, x0, xs, F, phi, p_obj, finger, dt, n_sep, x_ref=None):
    x_ref = x0 if x_ref is None else x_ref
    dropped = bool(np.any(x0[NU + 6] - xs[:, NU + 6] > E.DROP_Z) or np.any(
        np.linalg.norm(xs[:, NU + 4:] - x0[NU + 4:], axis=1) > 0.05))
    pe = float(np.linalg.norm(xs[-1, NU + 4:] - x_ref[NU + 4:]))
    re = float(np.linalg.norm(C.quat_err(x_ref[NU:NU + 4], xs[-1, NU:NU + 4])))
    out = dict(dropped=dropped, pos_end_mm=1e3 * pe, rot_end_deg=float(np.degrees(re)),
               pos_max_mm=1e3 * float(np.linalg.norm(xs[:, NU + 4:] - x0[NU + 4:], axis=1).max()),
               held=(not dropped) and pe <= C.POS_OK and re <= C.ROT_OK)
    if finger is not None:
        ev = _events(F, phi, finger, dt, n_sep)
        sh = float(np.degrees((_azimuth_obj(p_obj[-1][finger]) - _azimuth_obj(p_obj[0][finger]) + np.pi)
                              % (2 * np.pi) - np.pi))
        out.update(ev, contact_shift_deg=sh)
        out["gait"] = bool(out["held"] and ev["released"] and ev["recontact"] and abs(sh) >= 15.0
                           and ev["fn_end"] > C.F_LOAD)
    return out


def replay_cmd(x0, X, U, finger=None, plant=None, T_extra=0.5, h=0.1, log=False):
    tr = E.Trial(dict(release=(finger if finger is not None else 3,), plant=plant or {}, ctrl="pd"))
    S, P = tr.S, tr.P
    sim.set_x(S, x0)
    S["sim"].get_mutable_context().SetTime(0.0)
    S["sim"].Initialize()
    tr.act.FixValue(S["pctx"], np.zeros(NU))
    qc = X[:len(U), :NU] + U
    qc_prev = np.vstack([x0[:NU] + U[0], qc[:-1]])
    dt = 1e-3
    n_plan = int(round(len(U) * h / dt))
    n = n_plan + int(round(T_extra / dt))
    xs, F, phi, p_obj, grid = [], [], [], [], []
    for i in range(n):
        t = i * dt
        M = tr.measure()
        k = min(int(t / h), len(U) - 1)
        if i < n_plan:
            a = (t - k * h) / h
            q_d = (1 - a) * qc_prev[k] + a * qc[k]
        else:
            q_d = qc[-1]
        if i % int(round(h / dt)) == 0:
            grid.append(M["x"])
        tr.des.FixValue(S["pctx"], np.r_[np.clip(q_d, *P.q_lim), np.zeros(NU)])
        tr.act.FixValue(S["pctx"], np.clip(M["gc"], -tr.effort, tr.effort))
        xs.append(M["x"]); F.append(M["F"]); phi.append([g["phi"] for g in M["geo"]])
        Rm = C.quat_rot(M["quat"])
        p_obj.append([Rm.T @ (g["p"] - M["c"]) for g in M["geo"]])
        S["sim"].AdvanceTo(t + dt)
        if M["c"][2] < x0[NU + 6] - 0.08:      # fell far below the hand: stop early
            break
    xs, F, phi = np.array(xs), np.array(F), np.array(phi)
    out = summarize(P, x0, xs, F, phi, p_obj, finger, dt, 50)
    out["X_grid"] = np.array(grid)
    if log:
        out.update(xs=xs, F=F, phi=phi)
    return out


def run_ll(x0, X, F_plan, controller="contact", finger=None, plant=None, steps=None, P0=None):
    """Repo low-level controller tracking the plan (X, planned forces F_plan (N, 4, 3)) open loop.
    P0: the planning problem whose cfg (step h) the plan was made with (default: the h = 0.1 baseline)."""
    P0 = P0 or C.problem()
    P = SimpleNamespace(**{**vars(P0), "x0": x0})
    steps = steps or len(F_plan)
    true = dict(GAINS_FREE[controller], **(plant or {}))
    o = sim.run(P, controller, steps=steps, true=true, replan=False, plan=dict(X=X, F=F_plan))
    xs = o["ll_x"]
    Fm = o["ll_F"]
    ph = o["ll_phi"]
    S = sim.build(P, true)
    p_obj = []
    for x in (xs[0], xs[-1]):
        sim.set_x(S, x)
        geo = sim.tip_geometry(S, P.cfg, x)
        c = lab.scene.object_center(P.cfg, x)
        Rm = C.quat_rot(x[NU:NU + 4])
        p_obj.append([Rm.T @ (g["p"] - c) for g in geo])
    out = summarize(P, x0, np.vstack([x0[None], xs]), np.vstack([Fm[:1], Fm]), np.vstack([ph[:1], ph]),
                    p_obj, finger, 0.01, 5)
    out["X_grid"] = np.array(o["x"])
    return out


def closed_loop(x0, U0, cfg, q_r_ref, steps, finger=None, controller="contact", plant=None, P0=None):
    P0 = P0 or C.problem()
    P = SimpleNamespace(**{**vars(P0), "x0": x0, "cfg": cfg})
    true = dict(GAINS_FREE[controller], **(plant or {}))
    o = sim.run(P, controller, steps=steps, true=true, replan=True, q_r_ref=q_r_ref, U0=U0)
    xs, Fm, ph = o["ll_x"], o["ll_F"], o["ll_phi"]
    S = sim.build(P, true)
    p_obj = []
    for x in (xs[0], xs[-1]):
        sim.set_x(S, x)
        geo = sim.tip_geometry(S, P.cfg, x)
        c = lab.scene.object_center(P.cfg, x)
        Rm = C.quat_rot(x[NU:NU + 4])
        p_obj.append([Rm.T @ (g["p"] - c) for g in geo])
    out = summarize(P, x0, np.vstack([x0[None], xs]), np.vstack([Fm[:1], Fm]), np.vstack([ph[:1], ph]),
                    p_obj, finger, 0.01, 5)
    out.update(solve_ms=float(1e3 * np.nanmean(o["time"])), plan_fail=int(np.sum(o["fail"])),
               rotation_deg=float(np.degrees(o["yaw"][-1] - o["yaw"][0])))
    return out
