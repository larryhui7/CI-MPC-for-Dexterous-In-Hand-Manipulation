"""Experiment 9: what does box-DDP do to an oracle gait, iteration by iteration, and is it DDP-specific?

Task A, objective O1 (relocation posture reference), N = 10, h = 0.1, kappa 100 and 3000, 4 fingers.
1. Logged box-DDP (ddp_tools.box_ddp_logged, verified identical to mpc.box_ddp) from the oracle U_abs.
   For iterations 0, 1, 2, 3, 5, 10 and the last: cost terms, qsim gait metrics (lift, separated-step force,
   recontact), and Drake execution (repo contact controller, free gains) -> does the step that lowers
   J_qsim also degrade physical execution? Which term pays for the change?
2. Independent optimiser on the same problem: L-BFGS-B over U (box |u| <= u_max; joint-limit clipping of
   the planner's input_bounds is left out here, reported if active), exact adjoint gradient of J through
   qsim's f_x, f_u. From U_abs and from zero inputs. If L-BFGS-B reaches the same non-gait optimum, the
   failure is a property of the problem, not of DDP.

  ../.venv/bin/python ddp_diagnostics.py
"""
import numpy as np
from scipy.optimize import minimize

import common as C  # noqa: I001  (sets sys.path first)
import ccp
import ddp_tools as T
import drake_exec as D
import lab
import mpc
import oracle_reconstruction as O
from common import NU

N = 10
KEEP = (0, 1, 2, 3, 5, 10)


def setup(nm, kappa):
    P = C.problem(kappa=kappa)
    d = C.load_demo(nm)
    f = d["meta"].item()["finger"]
    idx = O.demo_grid(d)
    Xd = d["R_x"][idx]
    x0 = Xd[0]
    cfg = C.hold_cfg(P)
    U_abs = C.oracle_U(P, x0, C.abs_targets(d, idx)[:N], cfg)
    q_reloc = x0[:NU].copy()
    q_reloc[4 * f:4 * f + 4] = Xd[-1, 4 * f:4 * f + 4]
    return P, f, x0, cfg, U_abs, q_reloc, lab.make_cost(cfg, x0, 0, q_reloc, N=N)


def J_and_grad(P, x0, U, cost):
    X = [x0]
    A, B = [], []
    for k in range(N):
        xn, fx, fu = ccp.step(P.m, X[-1], U[k], grad=True)
        X.append(xn)
        A.append(fx)
        B.append(fu)
    J = 0.0
    lam = cost(X[N], None, N, True)[1]
    J += cost(X[N], None, N, True)[0]
    g = np.zeros((N, NU))
    for k in range(N - 1, -1, -1):
        l, l_x, _, l_u, _ = cost(X[k], U[k], k)
        J += l
        g[k] = l_u + B[k].T @ lam
        lam = l_x + A[k].T @ lam
    return J, g, np.array(X)


def lbfgs(P, x0, U0, cost, cfg):
    um = cfg["u_max"]
    hist = []

    def fun(z):
        try:
            J, g, _ = J_and_grad(P, x0, z.reshape(N, NU), cost)
        except RuntimeError:
            return 1e6, np.zeros_like(z)
        hist.append(J)
        return J, g.ravel()
    r = minimize(fun, np.clip(U0, -um, um).ravel(), jac=True, method="L-BFGS-B",
                 bounds=[(-um, um)] * (N * NU), options=dict(maxiter=300, maxfun=600))
    return r.x.reshape(N, NU), dict(J=float(r.fun), nit=int(r.nit), nfev=int(r.nfev), msg=str(r.message))


def evaluate(P, f, x0, cfg, U, q_reloc, drake=True):
    ro = C.rollout_diag(P, x0, U, cfg)
    out = dict(qsim=C.qsim_gait(P, ro, f, x0))
    if not ro["ok"]:
        return out
    out["terms"] = C.cost_terms(P, cfg, ro["X"], ro["U"], q_reloc, x_ref0=x0)
    lo, hi = P.q_lim
    out["joint_limit_violation"] = float(np.max(np.maximum(lo - ro["X"][:, :NU], ro["X"][:, :NU] - hi)))
    if drake:
        try:
            dr = D.run_ll(x0, ro["X"], ro["F"], "contact", f)
            dr.pop("X_grid", None)
        except Exception as ex:      # noqa: BLE001
            dr = dict(error=repr(ex))
        out["drake"] = dr
    return out


def run_one(args):
    nm, kappa = args
    P, f, x0, cfg, U_abs, q_reloc, cost = setup(nm, kappa)
    X, U, info = T.box_ddp_logged(P.m, x0, U_abs, cost, cfg, P.q_lim, 100, keep_traj=True)
    acc = [l for l in info["log"] if l.get("U") is not None]
    its = sorted(set([i for i in KEEP if i < len(acc)] + [len(acc) - 1]))
    rows = []
    for i in its:
        e = evaluate(P, f, x0, cfg, acc[i]["U"], q_reloc)
        rows.append(dict(name=nm, finger=f, kappa=kappa, kind="ddp", it=i, J=acc[i]["J"], alpha=acc[i].get("alpha"),
                         ratio=acc[i].get("ratio"), **e))
    for start, U0 in (("oracle", U_abs), ("zero", np.zeros((N, NU)))):
        Ul, inf = lbfgs(P, x0, U0, cost, cfg)
        e = evaluate(P, f, x0, cfg, Ul, q_reloc)
        rows.append(dict(name=nm, finger=f, kappa=kappa, kind=f"lbfgs_{start}", it=inf["nit"], J=inf["J"], info=inf, **e))
    return rows


def main():
    names = [f"demo_{n}_d+25_t200_g10" for n in C.FINGERS]
    rows = [r for rr in lab.pmap(run_one, [(n, k) for k in (100.0, 3000.0) for n in names]) for r in rr]
    C.save_json("ddp_diagnostics.json", rows)
    print("Experiment 9: box-DDP iterations from the oracle (Task A, O1) + an independent optimiser (L-BFGS-B, adjoint)")
    for kappa in (100.0, 3000.0):
        for nm in names:
            print(f"== kappa {kappa:g}, {nm}")
            for r in [r for r in rows if r["kappa"] == kappa and r["name"] == nm]:
                g, t, dr = r["qsim"], r.get("terms", {}), r.get("drake", {})
                if not g.get("ok"):
                    print(f"   {r['kind']:13s} it {r['it']:3d}: qsim failed")
                    continue
                print(f"   {r['kind']:13s} it {r['it']:3d}: J {r['J']:8.3f} (quat {t['C_quat']:7.3f} pos {t['C_pos']:6.3f} "
                      f"r {t['C_r']:6.3f} u {t['C_u']:6.3f}) alpha {r.get('alpha') if r.get('alpha') is None else round(r['alpha'], 3)} | "
                      f"qsim lift {g['max_gap_mm']:5.1f} mm F_sep {g['force_when_lifted'] if g['force_when_lifted'] is not None else float('nan'):6.2f} N "
                      f"gait {g['gait']!s:5s} | Drake held {dr.get('held')!s:5s} rel {dr.get('released')!s:5s} "
                      f"recon {dr.get('recontact')!s:5s} gait {dr.get('gait')!s:5s}"
                      + (f" | jl viol {r['joint_limit_violation']:.3f}" if r["kind"].startswith("lbfgs") else ""))


if __name__ == "__main__":
    main()
