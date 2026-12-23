"""Experiment 8: discretisation (planner step h) with correct rescaling, Task A (one finger relocates 25 deg).

h in {0.1, 0.05, 0.025, 0.02, 0.01} s, horizon fixed at 1.0 s (N = 1 / h).
Rescaling so that every h approximates the SAME continuous-time problem:
  stage weights W_o, W_r x (h / 0.1)       (Riemann sum of the running cost)
  terminal weights unchanged               (terminal W_o, terminal W_r = W_r * terminal_scale at h = 0.1)
  W_u x (0.1 / h)                          (u ~ joint speed x h, so sum W_u |u|^2 ~ int |qdot|^2 dt unchanged)
  u_max x (h / 0.1)                        (same maximal joint speed 2 rad/s)
  hinge_damping (physical) unchanged; qsim's unactuated_mass_scale = Kp h / b scales with h as defined.
  kappa unchanged (Exp. 6: the force-distance curve of the log barrier does not depend on h).
Also the naive variant (per-step weights, u_max unchanged) for h = 0.025, to show what not rescaling does.
For each h: oracle gait (U_abs at that h), DDP from zero and from the oracle (100 iterations = fixed iteration
budget), the pinned-gait optimum; qsim metrics; spurious push during the traverse; Drake (contact controller,
ctrl_dt 10 ms, 5 ms where h is not a multiple of 10 ms). kappa 100 and 3000.

  ../.venv/bin/python discretization_analysis.py
"""
import time

import numpy as np

import common as C
import ddp_tools as T
import drake_exec as D
import lab
import mpc
import oracle_reconstruction as O
from common import NU

HS = [0.1, 0.05, 0.025, 0.02, 0.01]
T_HOR = 1.0


def scaled_cost(cfg, x0, q_r_ref, N, h, rescale=True):
    s = h / 0.1 if rescale else 1.0
    W_o = np.asarray(cfg["w_obj"], float)
    W_r = cfg["w_posture"]
    W_rf = W_r * cfg["w_posture_terminal_scale"]
    W_u = cfg["w_u"] * (0.1 / h if rescale else 1.0)
    ref = lab.q_o_ref(cfg, x0, h * np.arange(N + 1))

    def stage(x, u, i, terminal=False):
        e_r, e_o = x[:NU] - q_r_ref, x[NU:] - ref[i]
        wo = W_o if terminal else s * W_o
        wr = W_rf if terminal else s * W_r
        l = e_o @ (wo * e_o) + wr * e_r @ e_r
        l_x = np.concatenate([2 * wr * e_r, 2 * wo * e_o])
        l_xx = np.diag(np.concatenate([2 * wr * np.ones(NU), 2 * wo * np.ones(len(e_o))]))
        if terminal:
            return l, l_x, l_xx
        return l + W_u * u @ u, l_x, l_xx, 2 * W_u * u, 2 * W_u * np.eye(NU)
    return stage


def J_of(cost, X, U):
    return float(sum(cost(X[i], U[i], i)[0] for i in range(len(U))) + cost(X[-1], None, len(U), True)[0])


def run_one(args):
    nm, kappa, h, rescale = args
    P = C.problem(kappa=kappa, h=h)
    d = C.load_demo(nm)
    f = d["meta"].item()["finger"]
    N = int(round(T_HOR / h))
    idx = O.demo_grid(d, h)
    Xd = d["R_x"][idx]
    x0 = Xd[0]
    cfg = C.hold_cfg(P, u_max=0.2 * h / 0.1 if rescale else 0.2)
    U_abs = C.oracle_U(P, x0, C.abs_targets(d, idx)[:N], cfg)
    q_reloc = x0[:NU].copy()
    q_reloc[4 * f:4 * f + 4] = Xd[-1, 4 * f:4 * f + 4]
    cost = scaled_cost(cfg, x0, q_reloc, N, h, rescale)
    it = 100
    sols = dict(oracle=(U_abs, None))
    for nm_, U0, cst in (("zero", np.zeros((N, NU)), cost), ("from_oracle", U_abs, cost)):
        t = time.perf_counter()
        X, U, info = mpc.box_ddp(P.m, x0, U0, cst, cfg, P.q_lim, it)
        sols[nm_] = (U, dict(iters=info["iters"], time=time.perf_counter() - t, reason=info["reason"]))
    ro_o = C.rollout_diag(P, x0, U_abs, cfg)
    t = time.perf_counter()
    X, U, info = mpc.box_ddp(P.m, x0, U_abs, T.pinned_cost(cost, ro_o["X"], f), cfg, P.q_lim, it)
    sols["pinned"] = (U, dict(iters=info["iters"], time=time.perf_counter() - t, reason=info["reason"]))
    rows = []
    plant = None if abs((h / 0.01) - round(h / 0.01)) < 1e-9 else dict(ctrl_dt=0.005)
    for sn, (U, inf) in sols.items():
        ro = C.rollout_diag(P, x0, U, cfg)
        g = C.qsim_gait(P, ro, f, x0)
        J = J_of(cost, ro["X"], ro["U"]) if ro["ok"] else None
        # per-term breakdown with the scaled weights
        try:
            dr = D.run_ll(x0, ro["X"], ro["F"], "contact", f, plant=plant, P0=P)
            dr.pop("X_grid", None)
        except Exception as ex:      # noqa: BLE001
            dr = dict(error=repr(ex))
        rows.append(dict(name=nm, finger=f, kappa=kappa, h=h, rescale=rescale, N=N, sol=sn, J=J, info=inf,
                         qsim=g, drake=dr, rot_end_qsim_deg=g.get("rot_end_deg")))
        np.savez_compressed(f"{C.TRAJ}/discr_{nm}_k{int(kappa)}_h{int(1e3 * h)}_{'r' if rescale else 'n'}_{sn}.npz",
                            U=U, X=ro["X"], F=ro["F"], phi_end=ro["phi_end"])
    return rows


def main():
    names = [f"demo_{n}_d+25_t200_g10" for n in C.FINGERS]
    jobs = [(n, k, h, True) for k in (100.0, 3000.0) for h in HS for n in names]
    jobs += [(n, k, 0.025, False) for k in (100.0, 3000.0) for n in names]
    rows = [r for rr in lab.pmap(run_one, jobs) for r in rr]
    C.save_json("discretization_analysis.json", rows)
    print("Experiment 8: discretisation, Task A, 1 s horizon. J = rescaled objective (O1, relocation posture ref).")
    for kappa in (100.0, 3000.0):
        for rescale in (True, False):
            for h in HS:
                rr = [r for r in rows if r["kappa"] == kappa and r["h"] == h and r["rescale"] == rescale]
                if not rr:
                    continue
                print(f"== kappa {kappa:g}, h {h:g} s (N {rr[0]['N']}){'' if rescale else ' NOT rescaled'}")
                for sn in ("oracle", "zero", "from_oracle", "pinned"):
                    s = [r for r in rr if r["sol"] == sn]
                    J = [r["J"] for r in s if r["J"] is not None]
                    q = [r["qsim"] for r in s if r["qsim"].get("ok")]
                    dd = [r["drake"] for r in s if "error" not in r["drake"]]
                    fl = [x["force_when_lifted"] for x in q if x.get("force_when_lifted") is not None]
                    print(f"   {sn:12s} J {' '.join(f'{j:7.3f}' for j in J)} | qsim gait {sum(x['gait'] for x in q)}/{len(s)}"
                          f" lift {sum(x['lifted'] for x in q)} F_sep med {np.median(fl) if fl else float('nan'):6.2f} N"
                          f" rot med {np.median([x['rot_end_deg'] for x in q]):5.2f} | Drake held {sum(x['held'] for x in dd)}"
                          f" release {sum(x['released'] for x in dd)} recontact {sum(x['recontact'] for x in dd)}"
                          f" gait {sum(x['gait'] for x in dd)}/{len(s)}"
                          + (f" | iters {np.median([r['info']['iters'] for r in s]):.0f} time {np.median([r['info']['time'] for r in s]):.1f} s"
                             if s[0]["info"] else ""))


if __name__ == "__main__":
    main()
