"""Experiment 2: separate representation, optimisation and execution (Stages A-G) for the oracle gaits.

For each nominal demo (one per finger: release, 25 deg relocation, recontact; Task A = hold the object):
  A  Drake demo (scripted ffr controller)                                   [oracle_generation]
  B  U_abs (demo's absolute joint targets in planner form) replayed in Drake with the planner's actuation
     model (joint PD to q_cmd = q + u, no feed-forward)                    [drake_exec.replay_cmd]
  C  U_abs rolled out through qsim (no optimisation)
  D  after one box-DDP iteration, E after the full solve (100 iterations, the planner's first-solve budget),
     from U_abs, horizon N = 10 (1 s: the gait ends at 0.6-0.8 s)
  F  E executed in Drake without replanning: planner actuation replay, and the repo's contact controller
     (free-sphere gains) tracking states + planned forces
  G  closed-loop CI-MPC in Drake (contact controller), warm-started from U_abs, 19 steps
Objectives: O0 = the original objective for this task (hold pose, posture reference = start posture);
O1 = explicit relocation objective (posture reference of the released finger = its relocated posture at the
end of the demo), a diagnostic upper bound, not a proposed method. Baseline (zero init) solved alongside.

  ../.venv/bin/python stages.py
"""
import numpy as np

import common as C
import ddp_tools as T
import drake_exec as D
import lab
import mpc
import oracle_reconstruction as O
from common import NU

NOMINAL = [f"demo_{n}_d+25_t200_g10" for n in C.FINGERS]
N = 10


def setup_demo(nm):
    d = C.load_demo(nm)
    meta = d["meta"].item()
    f = meta["finger"]
    P = C.problem()
    idx = O.demo_grid(d)
    Xd = d["R_x"][idx]
    x0 = Xd[0]
    cfg = C.hold_cfg(P)
    U_abs = C.oracle_U(P, x0, C.abs_targets(d, idx), cfg)
    q_reloc = x0[:NU].copy()
    q_reloc[4 * f:4 * f + 4] = Xd[-1, 4 * f:4 * f + 4]
    return d, meta, f, P, x0, cfg, U_abs, q_reloc


def evaluate_plan(P, cfg, x0, U, f, q_r_ref):
    ro = C.rollout_diag(P, x0, U, cfg)
    g = C.qsim_gait(P, ro, f, x0)
    terms = C.cost_terms(P, cfg, ro["X"], ro["U"], q_r_ref, x_ref0=x0) if ro["ok"] else None
    return ro, g, terms


def run_one(nm):
    d, meta, f, P, x0, cfg, U_abs, q_reloc = setup_demo(nm)
    out = dict(name=nm, finger=f, A=dict((k, meta[k]) for k in ("success", "held", "released_at", "recontact_at",
                                                                 "dev_max", "ang_max", "contact_shift_deg",
                                                                 "fn_end")))
    roB = C.rollout_diag(P, x0, U_abs, cfg)
    out["B"] = {k: v for k, v in D.replay_cmd(x0, roB["X"], U_abs, f).items() if k != "X_grid"}
    for obj_name, q_r_ref in (("O0", x0[:NU]), ("O1", q_reloc)):
        cost = lab.make_cost(cfg, x0, 0, q_r_ref, N=N)
        res = {}
        ro, g, terms = evaluate_plan(P, cfg, x0, U_abs[:N], f, q_r_ref)
        res["C"] = dict(gait=g, cost=terms)
        X, U, info = T.box_ddp_logged(P.m, x0, U_abs[:N], cost, cfg, P.q_lim, cfg["max_iter_first"],
                                      terms=lambda X_, U_: C.cost_terms(P, cfg, X_, U_, q_r_ref, x_ref0=x0))
        # per-iteration gait flag; first iteration that destroys the gait
        traj = []
        first_loss = None
        for e in info["log"]:
            if e.get("U") is None:
                continue
            _, ge, te = evaluate_plan(P, cfg, x0, e["U"], f, q_r_ref)
            traj.append(dict(it=e["it"], J=e["J"], gait=ge["gait"], lifted=ge["lifted"], shift=ge["shift_deg"],
                             max_gap_mm=ge["max_gap_mm"], recontact=ge["recontact"], terms=te,
                             predicted=e.get("predicted"), actual=e.get("actual"), alpha=e.get("alpha"),
                             mu=e.get("mu")))
            if first_loss is None and g["gait"] and not ge["gait"]:
                first_loss = e["it"]
        res["iters"] = traj
        res["first_gait_loss_iter"] = first_loss
        U1 = next((e["U"] for e in info["log"] if e["it"] == 1 and e.get("U") is not None), U_abs[:N])
        ro1, g1, t1 = evaluate_plan(P, cfg, x0, U1, f, q_r_ref)
        res["D"] = dict(gait=g1, cost=t1)
        roE, gE, tE = evaluate_plan(P, cfg, x0, U, f, q_r_ref)
        res["E"] = dict(gait=gE, cost=tE, iters=info["iters"], reason=info["reason"], time=info["time"])
        # F: Drake, no replanning
        Fcmd = D.replay_cmd(x0, roE["X"], U, f)
        try:
            Fll = D.run_ll(x0, roE["X"], roE["F"], "contact", f)
        except Exception as ex:      # noqa: BLE001  (recorded, not hidden)
            Fll = dict(error=repr(ex))
        res["F"] = dict(cmd={k: v for k, v in Fcmd.items() if k != "X_grid"}, contact=Fll)
        # Drake replay of the one-iteration plan too (needed for Exp 9)
        res["D_drake"] = {k: v for k, v in D.replay_cmd(x0, ro1["X"], U1, f).items() if k != "X_grid"}
        # G: closed-loop CI-MPC in Drake, oracle warm start
        try:
            res["G"] = D.closed_loop(x0, U_abs[:N], cfg, q_r_ref, steps=19, finger=f)
        except Exception as ex:      # noqa: BLE001
            res["G"] = dict(error=repr(ex))
        # reference: the same objective from zero inputs
        Xz, Uz, iz = mpc.box_ddp(P.m, x0, np.zeros((N, NU)), cost, cfg, P.q_lim, cfg["max_iter_first"])
        roz, gz, tz = evaluate_plan(P, cfg, x0, Uz, f, q_r_ref)
        res["zero"] = dict(gait=gz, cost=tz, iters=iz["iters"], reason=iz["reason"],
                           drake={k: v for k, v in D.replay_cmd(x0, roz["X"], Uz, f).items() if k != "X_grid"})
        np.savez_compressed(f"{C.TRAJ}/stages_{nm}_{obj_name}.npz", U_abs=U_abs, U1=U1, U_E=U, U_zero=Uz,
                            X_E=roE["X"], X_C=ro["X"], X_zero=roz["X"])
        out[obj_name] = res
    return out


def fmt_gait(g):
    if not g.get("ok", True):
        return "qsim fail"
    return (f"gait {g['gait']!s:5s} lift {g['max_gap_mm']:5.1f}mm shift {g['shift_deg']:+5.1f} recon {g['recontact']!s:5s} "
            f"Frel_lift {g['force_when_lifted'] if g['force_when_lifted'] is not None else float('nan'):5.2f}N "
            f"pos {g['pos_end_mm']:5.2f}mm rot {g['rot_end_deg']:5.2f}")


def fmt_drake(o):
    if "error" in o:
        return "ERROR " + o["error"][:60]
    return (f"gait {o.get('gait')!s:5s} held {o['held']!s:5s} rel {o.get('released')!s:5s} recon {o.get('recontact')!s:5s} "
            f"shift {o.get('contact_shift_deg', float('nan')):+5.1f} pos {o['pos_end_mm']:5.1f}mm rot {o['rot_end_deg']:5.1f}")


def main():
    res = lab.pmap(run_one, NOMINAL)
    C.save_json("stages.json", res)
    print("Experiment 2: stages A-G for the four nominal oracle gaits (Task A: hold the object, relocate one finger)")
    for r in res:
        print(f"== {r['name']}  A demo: success {r['A']['success']}  B Drake replay of U_abs: {fmt_drake(r['B'])}")
        for o in ("O0", "O1"):
            s = r[o]
            print(f"  [{o}] C qsim(U_abs): {fmt_gait(s['C']['gait'])}  J {s['C']['cost']['total']:.3f}")
            print(f"       D 1 iter     : {fmt_gait(s['D']['gait'])}  J {s['D']['cost']['total']:.3f}   Drake {fmt_drake(s['D_drake'])}")
            print(f"       E full ({s['E']['iters']:3d} it, {s['E']['reason']}): {fmt_gait(s['E']['gait'])}  J {s['E']['cost']['total']:.3f}"
                  f"  first gait loss at iteration {s['first_gait_loss_iter']}")
            print(f"       F Drake cmd   : {fmt_drake(s['F']['cmd'])}")
            print(f"       F Drake contact: {fmt_drake(s['F']['contact'])}")
            print(f"       G closed loop : {fmt_drake(s['G'])}")
            print(f"       zero init    : {fmt_gait(s['zero']['gait'])}  J {s['zero']['cost']['total']:.3f}  Drake {fmt_drake(s['zero']['drake'])}")


if __name__ == "__main__":
    main()
