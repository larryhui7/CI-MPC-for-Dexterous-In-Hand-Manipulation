"""Experiment 4: objective autopsy (and the kappa contrast of Experiment 7).

Task A (hold the object; one finger relocates 25 deg), horizon N = 10, from the demo's start state.
Trajectories (all as planner inputs U, rolled out through qsim):
  oracle        U_abs (the Drake demo's absolute targets in planner form)
  oracle_opt    box-DDP (100 it) under O1 from U_abs
  base_O0       box-DDP from zero inputs under O0 (the planner's solution of the hold task)
  base_O1       box-DDP from zero inputs under O1
  hold          the demo's start targets held (no motion)
  slide         the finger moved to its relocated targets with no lift (absolute targets interpolated over
                the demo's lift-traverse-approach steps), others as the demo
  hover         the 5 mm-lift demo (U_abs of demo g5)
  pinned_O1     box-DDP under O1 + w_pin |q_f - q_f,oracle|^2 (finger f forced along the oracle's qsim joint
                path, the other 12 joints optimised), from U_abs; evaluated WITHOUT the pin
  pinned_O0     same under O0
Objectives evaluated on every trajectory: O0 (original), O1 (relocation posture reference), and O1 with
W_u x 0.1, W_r x 10, posture only at the terminal state (W_r 1e-3, terminal scale 1000).
Execution: the repo's contact controller (free-sphere gains) tracking states + planned forces in Drake.
Contrast: kappa = 100 (baseline) and kappa = 3000 (a lifted finger carries < 0.5 N beyond 2 mm, Exp. 6).

  ../.venv/bin/python objective_analysis.py
"""
import numpy as np
from scipy.stats import spearmanr

import common as C
import ddp_tools as T
import drake_exec as D
import lab
import mpc
import oracle_reconstruction as O
from common import NU

N = 10
KAPPAS = [100.0, 3000.0]
OBJ = dict(O0=dict(), O1=dict(), O1_wu01=dict(w_u=0.1), O1_wr10=dict(w_r=1.0),
           O1_term=dict(w_r=1e-3, w_r_term=1000.0))


def trajectories(P, cfg, d, x0, U_abs, f, q_reloc, d_hover):
    idx = O.demo_grid(d)
    tg = C.abs_targets(d, idx)[:N]
    cost0 = lab.make_cost(cfg, x0, 0, x0[:NU], N=N)
    cost1 = lab.make_cost(cfg, x0, 0, q_reloc, N=N)
    it = cfg["max_iter_first"]
    Tr = dict(oracle=U_abs[:N])
    Tr["oracle_opt"] = mpc.box_ddp(P.m, x0, U_abs[:N], cost1, cfg, P.q_lim, it)[1]
    Tr["base_O0"] = mpc.box_ddp(P.m, x0, np.zeros((N, NU)), cost0, cfg, P.q_lim, it)[1]
    Tr["base_O1"] = mpc.box_ddp(P.m, x0, np.zeros((N, NU)), cost1, cfg, P.q_lim, it)[1]
    Tr["hold"] = C.oracle_U(P, x0, np.repeat(tg[:1], N, 0), cfg)
    sl = slice(4 * f, 4 * f + 4)
    meta = d["meta"].item()
    k0 = int(round(meta["t_rel"] / 0.1))
    k1 = int(round(meta["waypoint_times"][-1] / 0.1))
    ts = np.repeat(tg[:1], N, 0).copy()
    for k in range(N):
        a = np.clip((k + 1 - k0) / max(k1 - k0, 1), 0, 1)
        ts[k, sl] = (1 - a) * tg[0, sl] + a * tg[-1, sl]
    Tr["slide"] = C.oracle_U(P, x0, ts, cfg)
    idx_h = O.demo_grid(d_hover)
    Tr["hover"] = C.oracle_U(P, x0, C.abs_targets(d_hover, idx_h)[:N], cfg)
    ro = C.rollout_diag(P, x0, U_abs[:N], cfg)
    for nm, cb in (("pinned_O1", cost1), ("pinned_O0", cost0)):
        Tr[nm] = mpc.box_ddp(P.m, x0, U_abs[:N], T.pinned_cost(cb, ro["X"], f), cfg, P.q_lim, it)[1]
    return Tr


def joint_margin(P, x):
    lo, hi = P.q_lim
    q = x[:NU]
    return float(np.min(np.minimum(q - lo, hi - q) / (hi - lo)))


def run_one(args):
    nm, kappa = args
    P = C.problem(kappa=kappa)
    d = C.load_demo(nm)
    d_hover = C.load_demo(nm.replace("_g10", "_g5"))
    f = d["meta"].item()["finger"]
    idx = O.demo_grid(d)
    Xd = d["R_x"][idx]
    x0 = Xd[0]
    cfg = C.hold_cfg(P)
    U_abs = C.oracle_U(P, x0, C.abs_targets(d, idx), cfg)
    q_reloc = x0[:NU].copy()
    q_reloc[4 * f:4 * f + 4] = Xd[-1, 4 * f:4 * f + 4]
    Tr = trajectories(P, cfg, d, x0, U_abs, f, q_reloc, d_hover)
    rows = []
    for tn, U in Tr.items():
        ro = C.rollout_diag(P, x0, U, cfg)
        g = C.qsim_gait(P, ro, f, x0)
        costs = {}
        for on, ov in OBJ.items():
            q_ref = x0[:NU] if on == "O0" else q_reloc
            c = dict(cfg)
            if "w_u" in ov:
                c["w_u"] = ov["w_u"]
            if "w_r" in ov:
                c["w_posture"] = ov["w_r"]
            if "w_r_term" in ov:
                c["w_posture_terminal_scale"] = ov["w_r_term"]
            costs[on] = C.cost_terms(P, c, ro["X"], ro["U"], q_ref, x_ref0=x0) if ro["ok"] else None
        try:
            dr = D.run_ll(x0, ro["X"], ro["F"], "contact", f, plant=None if kappa == 100 else None)
            Xg = dr.pop("X_grid")
            nX = min(len(Xg), N + 1)
            JD = C.cost_terms(P, cfg, Xg[:nX], ro["U"][:nX - 1], q_reloc, x_ref0=x0)
        except Exception as ex:       # noqa: BLE001
            dr, JD = dict(error=repr(ex)), None
        rows.append(dict(name=nm, finger=f, kappa=kappa, traj=tn, qsim=g, costs=costs, drake=dr, J_drake_O1=JD,
                         joint_margin_end=joint_margin(P, ro["X"][-1]) if ro["ok"] else None))
        np.savez_compressed(f"{C.TRAJ}/objective_{nm}_k{int(kappa)}_{tn}.npz", U=U, X=ro["X"], F=ro["F"],
                            phi_end=ro["phi_end"])
    return rows


def main():
    names = [f"demo_{n}_d+25_t200_g10" for n in C.FINGERS]
    rows = [r for rr in lab.pmap(run_one, [(n, k) for k in KAPPAS for n in names]) for r in rr]
    C.save_json("objective_analysis.json", rows)
    print("Experiment 4: objective autopsy (Task A). Costs are the qsim rollout under each objective.")
    for kappa in KAPPAS:
        print(f"\n=== kappa {kappa:g} ===")
        for nm in names:
            print(f"-- {nm}")
            for r in [r for r in rows if r["kappa"] == kappa and r["name"] == nm]:
                g, c, dr = r["qsim"], r["costs"], r["drake"]
                if not g.get("ok"):
                    print(f"   {r['traj']:11s} qsim failed")
                    continue
                print(f"   {r['traj']:11s} J_O0 {c['O0']['total']:8.3f} J_O1 {c['O1']['total']:8.3f} "
                      f"(quat {c['O1']['C_quat']:7.3f} pos {c['O1']['C_pos']:6.3f} r {c['O1']['C_r']:6.3f} u {c['O1']['C_u']:6.3f}) "
                      f"wu.1 {c['O1_wu01']['total']:7.3f} wr10 {c['O1_wr10']['total']:7.3f} term {c['O1_term']['total']:7.3f} | "
                      f"qsim gait {g['gait']!s:5s} lift {g['max_gap_mm']:5.1f} shift {g['shift_deg']:+5.1f} "
                      f"F_lift {g['force_when_lifted'] if g['force_when_lifted'] is not None else float('nan'):5.2f} "
                      f"rot {g['rot_end_deg']:5.2f} | Drake " +
                      ("ERR" if "error" in dr else f"held {dr['held']!s:5s} gait {dr['gait']!s:5s} rel {dr['released']!s:5s} "
                       f"shift {dr['contact_shift_deg']:+6.1f} pos {dr['pos_end_mm']:5.1f} rot {dr['rot_end_deg']:5.1f}"))
        rr = [r for r in rows if r["kappa"] == kappa and r["qsim"].get("ok") and "error" not in r["drake"]]
        jq = [r["costs"]["O1"]["total"] for r in rr]
        jd = [r["J_drake_O1"]["total"] for r in rr if r["J_drake_O1"]]
        qual = [r["drake"]["pos_end_mm"] / 10 + r["drake"]["rot_end_deg"] / 10 for r in rr]
        print(f"  Spearman(J_qsim O1, J_Drake O1) = {spearmanr(jq, jd)[0]:+.2f}; "
              f"Spearman(J_qsim O1, Drake pose error) = {spearmanr(jq, qual)[0]:+.2f}  (n = {len(rr)})")


if __name__ == "__main__":
    main()
