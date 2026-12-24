"""Phase 7: closed-loop failure diagnosis, separate from the contact model.

V6 of the previous study (kappa 3000, h 0.1, terminal posture x100) found 9/16 gaits open loop but 2/16 closed
loop. This script keeps the planning MODEL fixed (qsim CQDC, kappa 3000; and, separately, the corrected forward
model of the best Phase-5 variant) and changes only the receding-horizon formulation. 16 relocation tasks,
15 MPC steps (1.5 s) in Drake with the repo contact controller, warm start = shifted previous plan.

Formulations (same weights as V6 unless stated; relocation posture reference q_reloc for the gaiting finger):
  R0 receding     standard receding horizon, N = 10, terminal posture x100 (= V6)
  R1 deadline     N = 10, the x100 posture weight applies to every stage at or after the absolute deadline
                  T = 1.0 s (stage i >= 10 - k), so the task has a fixed absolute end time
  R2 shrinking    N_k = max(10 - k, 2): the horizon ends at the absolute deadline, terminal x100
  R3 time-ref     posture reference of the gaiting finger indexed by ABSOLUTE time: q_r(t) = demo finger joints
                  at t (the oracle's timing), stage weight x10, terminal x100
  R4 progress     running posture cost: every stage x100 (not only the terminal)
  R5 terminal     terminal-only posture cost: stage posture weight 0, terminal x100
  R6 commit       R0 + commitment to the previous plan: w_c |x_i - X_prev,i+1|^2 on the gaiting finger
                  (w_c = 1e3), i < N - 1
Logged per replan: plan (X, U), planned release / recontact (absolute time: first planned step with gaiting-tip
gap > 3 mm and force < 0.5 N; first later step with gap < 1.5 mm and force > 1 N), remaining finger joint
travel |q_f - q_reloc,f|, planned terminal posture error, first action norm, plan failure (sim.run fallback).

  ../.venv/bin/python phase7_closed_loop.py [R0 R1 ...] [--model F3]
"""
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "contact_discovery_diagnosis"))
import common as C  # noqa: E402
import drake_exec as D  # noqa: E402
import lab  # noqa: E402
import mpc  # noqa: E402
import oracle_reconstruction as O  # noqa: E402
import sim  # noqa: E402

sys.path.insert(0, HERE)
import forward  # noqa: E402
import phase5_ddp as F5  # noqa: E402

NU, N, STEPS, H = C.NU, 10, 15, 0.1
FORMS = ["R0", "R1", "R2", "R3", "R4", "R5", "R6"]
OUT = os.path.join(HERE, "results", "phase7")
os.makedirs(OUT, exist_ok=True)


def make_stage_cost(cfg, x0, n, w_r_stage, r_stage, commit=None, finger=None, w_c=1e3):
    """cost(x, u, i, terminal): object hold + per-stage posture weights w_r_stage[i] (vector over joints,
    i = 0..n) and references r_stage[i]; effort W_u; optional commitment on the finger joints."""
    W_o = np.asarray(cfg["w_obj"], float)
    W_u = cfg["w_u"]
    ref = lab.q_o_ref(cfg, x0, np.zeros(n + 1))           # hold: omega_ref = 0
    sl = slice(4 * finger, 4 * finger + 4) if finger is not None else None

    def stage(x, u, i, terminal=False):
        e_r, e_o = x[:NU] - r_stage[i], x[NU:] - ref[i]
        wr = w_r_stage[i]
        l = e_o @ (W_o * e_o) + e_r @ (wr * e_r)
        l_x = np.concatenate([2 * wr * e_r, 2 * W_o * e_o])
        l_xx = np.diag(np.concatenate([2 * wr, 2 * W_o * np.ones(len(e_o))]))
        if commit is not None and i < len(commit) and not terminal:
            e_c = x[sl] - commit[i][sl]
            l = l + w_c * e_c @ e_c
            l_x[sl] += 2 * w_c * e_c
            l_xx[sl, sl] += 2 * w_c * np.eye(4)
        if terminal:
            return l, l_x, l_xx
        return l + W_u * u @ u, l_x, l_xx, 2 * W_u * u, 2 * W_u * np.eye(NU)
    return stage


def formulation(form, cfg, x0, q_reloc, finger, k, q_time, X_prev):
    """(n, cost) of formulation `form` at MPC step k."""
    w = cfg["w_posture"]
    ones = np.ones(NU)
    n = max(N - k, 2) if form == "R2" else N
    W = [w * ones for _ in range(n + 1)]
    W[-1] = 100 * w * ones
    R = [q_reloc for _ in range(n + 1)]
    commit = None
    if form == "R1":
        i_d = max(N - k, 0)
        for i in range(i_d, n + 1):
            W[i] = 100 * w * ones
    elif form == "R3":
        for i in range(n + 1):
            t = (k + i) * H
            R[i] = q_time(t)
            W[i] = 10 * w * ones
        W[-1] = 100 * w * ones
    elif form == "R4":
        W = [100 * w * ones for _ in range(n + 1)]
    elif form == "R5":
        W = [0 * ones for _ in range(n)] + [100 * w * ones]
    elif form == "R6" and X_prev is not None:
        commit = X_prev[1:]
    return n, make_stage_cost(cfg, x0, n, W, R, commit, finger)


def planned_events(P, cfg, x, U, finger):
    ro = C.rollout_diag(P, x, U, cfg)
    if not ro["ok"]:
        return None, None, ro
    gap = ro["phi_end"][1:, finger]
    Fn = np.linalg.norm(ro["F"][:, finger], axis=1)
    rel = np.nonzero((gap > C.GAP_REL) & (Fn < C.F_REL))[0]
    i_rel = int(rel[0]) if len(rel) else None
    i_rec = None
    if i_rel is not None:
        rec = np.nonzero((gap[i_rel:] < 0.0015) & (Fn[i_rel:] > C.F_LOAD))[0]
        i_rec = int(i_rel + rec[0]) if len(rec) else None
    return i_rel, i_rec, ro


def run_one(args):
    nm, form, model = args
    path = os.path.join(OUT, f"{nm}_{form}_{model}.json")
    if os.path.exists(path):
        return json.load(open(path))
    kappa, spec, _ = F5.VARIANTS[model]
    P0 = C.problem(kappa=kappa, **F5.OVER.get(model.rstrip("t"), {}))
    d, f, idx, x0, q_reloc = F5.task(nm)
    cfg = C.hold_cfg(P0, w_posture_terminal_scale=100.0)
    P = SimpleNamespace(**{**vars(P0), "x0": x0, "cfg": cfg})
    Xd = d["R_x"][idx]
    t_grid = H * np.arange(len(Xd))

    def q_time(t):
        q = x0[:NU].copy()
        for j in range(4 * f, 4 * f + 4):
            q[j] = np.interp(t, t_grid, Xd[:, j])
        return q

    log, state = [], dict(k=0, X_prev=None)

    def solver(P_, x, U_init, cost_unused, iters):
        k = state["k"]
        n, cost = formulation(form, cfg, x0, q_reloc, f, k, q_time, state["X_prev"])
        U0 = np.asarray(U_init)[:n]
        t = time.perf_counter()
        X, U, info = mpc.box_ddp(P0.m, x, U0, cost, cfg, P0.q_lim, iters)
        info["time"] = time.perf_counter() - t
        i_rel, i_rec, ro = planned_events(P0, cfg, x, U, f)
        sl = slice(4 * f, 4 * f + 4)
        log.append(dict(k=k, n=n, iters=info["iters"], time=info["time"], J=info["costs"][-1],
                        t_release=None if i_rel is None else (k + i_rel) * H,
                        t_recontact=None if i_rec is None else (k + i_rec + 1) * H,
                        remaining_travel=float(np.linalg.norm(x[sl] - q_reloc[sl])),
                        terminal_posture_err=float(np.linalg.norm(X[-1, sl] - q_reloc[sl])),
                        first_action=float(np.linalg.norm(U[0])), gap_now=float(lab.tip_phi(P0, x[None])[0, f])))
        state["k"] += 1
        state["X_prev"] = X
        Xp = np.vstack([X, np.repeat(X[-1:], N - n, 0)]) if n < N else X
        Up = np.vstack([U, np.repeat(U[-1:], N - n, 0)]) if n < N else U
        return Xp, Up, info

    true = dict(D.GAINS_FREE["contact"])
    try:
        with forward.use_forward(P0, spec):
            o = sim.run(P, "contact", steps=STEPS, true=true, replan=True, q_r_ref=q_reloc, U0=None, solver=solver)
        xs, Fm, ph = o["ll_x"], o["ll_F"], o["ll_phi"]
        S = sim.build(P, true)
        p_obj = []
        for xx in (xs[0], xs[-1]):
            sim.set_x(S, xx)
            geo = sim.tip_geometry(S, P.cfg, xx)
            c = lab.scene.object_center(P.cfg, xx)
            Rm = C.quat_rot(xx[NU:NU + 4])
            p_obj.append([Rm.T @ (g["p"] - c) for g in geo])
        out = D.summarize(P, x0, np.vstack([x0[None], xs]), np.vstack([Fm[:1], Fm]), np.vstack([ph[:1], ph]),
                          p_obj, f, 0.01, 5)
        out.update(plan_fail=int(np.sum(o["fail"])), fail_steps=[int(i) for i in np.nonzero(o["fail"])[0]])
    except Exception as ex:      # noqa: BLE001
        out = dict(error=repr(ex)[:300])
    res = dict(name=nm, form=form, model=model, finger=int(f), drake=out, replans=log)
    json.dump(res, open(path, "w"), default=lambda v: v.item() if hasattr(v, "item") else float(v))
    return res


def report(res):
    for model in sorted({r["model"] for r in res}):
        print(f"model {model}")
        for form in FORMS:
            rr = [r for r in res if r["form"] == form and r["model"] == model]
            if not rr:
                continue
            dd = [r["drake"] for r in rr if "error" not in r["drake"]]
            cnt = lambda k: int(sum(bool(x[k]) for x in dd))  # noqa: E731
            # procrastination: planned release time keeps moving later
            slips = []
            for r in rr:
                tr = [p["t_release"] for p in r["replans"] if p["t_release"] is not None]
                if len(tr) >= 2:
                    slips.append(tr[-1] - tr[0])
            plans_rel = np.mean([np.mean([p["t_release"] is not None for p in r["replans"]]) for r in rr if r["replans"]])
            print(f"  {form}: gait {cnt('gait'):2d} held {cnt('held'):2d} rel {cnt('released'):2d} rec {cnt('recontact'):2d} "
                  f"/ {len(rr)} (err {len(rr) - len(dd)}) | plan fails {sum(x['plan_fail'] for x in dd)} | "
                  f"plans with a release {plans_rel:.2f} | planned-release drift med {np.median(slips) if slips else np.nan:+.2f} s | "
                  f"solve {np.median([p['time'] for r in rr for p in r['replans']]):.2f} s")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    model = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else "B1t"
    args = [a for a in args if a != model]
    forms = args or FORMS
    names = [f"demo_{n}_d{dz}_t200_g10" for n in C.FINGERS for dz in F5.DESTS]
    res = lab.pmap(run_one, [(n, fm, model) for fm in forms for n in names])
    report(res)


if __name__ == "__main__":
    main()
