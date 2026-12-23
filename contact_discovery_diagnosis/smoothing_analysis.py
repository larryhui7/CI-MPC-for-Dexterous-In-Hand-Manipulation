"""Experiment 7: contact smoothing (log-barrier kappa) vs physical execution, Task A, objective O1, N = 10.

kappa in {100 (baseline), 300, 1000, 3000, 10000}: box-DDP from zero inputs (100 iterations) and
kappa continuation (solve at 100, warm-start each larger kappa from the previous solution).
Per solution:
  smoothing residual  r = sum_k sum_contacts max(phi, 0) * |lambda|  [N m] (complementarity violation of the
                      smoothed model along the plan; exact model: 0)
  sep_support         fraction of the object-supporting force carried by contacts with gap > 3 mm
  exact replay        the same inputs in the unsmoothed CQDC SOCP (object pose error vs the smoothed rollout)
  Drake               repo contact controller (free gains): release / recontact / gait / held
  rank correlation    Spearman(J_qsim, J_Drake) and (J_qsim, Drake pose error) over all solutions
(The Anitescu boundary-layer test, which exists in the exact model too, is anitescu_test.py.)

  ../.venv/bin/python smoothing_analysis.py
"""
import numpy as np
from scipy.stats import spearmanr

import common as C
import drake_exec as D
import lab
import mpc
import oracle_reconstruction as O
from common import NU

KAPPAS = [100.0, 300.0, 1000.0, 3000.0, 10000.0]
N = 10


def setup(nm, kappa):
    P = C.problem(kappa=kappa)
    d = C.load_demo(nm)
    f = d["meta"].item()["finger"]
    Xd = d["R_x"][O.demo_grid(d)]
    x0 = Xd[0]
    q_reloc = x0[:NU].copy()
    q_reloc[4 * f:4 * f + 4] = Xd[-1, 4 * f:4 * f + 4]
    cfg = C.hold_cfg(P)
    return P, f, x0, q_reloc, cfg, lab.make_cost(cfg, x0, 0, q_reloc, N=N)


def evaluate(P, f, x0, q_reloc, cfg, U, tag):
    ro = C.rollout_diag(P, x0, U, cfg)
    g = C.qsim_gait(P, ro, f, x0)
    out = dict(tag=tag, qsim=g)
    if not ro["ok"]:
        return out
    out["J"] = C.cost_terms(P, cfg, ro["X"], ro["U"], q_reloc, x_ref0=x0)["total"]
    ex = C.rollout_diag(P, x0, U, cfg, exact=True)
    if ex["ok"]:
        e_p, e_r = C.obj_err(P, ex["X"][-1], ro["X"][-1])
        out["exact"] = dict(pos_vs_smoothed_mm=1e3 * e_p, rot_vs_smoothed_deg=float(np.degrees(e_r)),
                            gait=C.qsim_gait(P, ex, f, x0)["gait"],
                            J=C.cost_terms(P, cfg, ex["X"], ex["U"], q_reloc, x_ref0=x0)["total"])
    try:
        dr = D.run_ll(x0, ro["X"], ro["F"], "contact", f)
        Xg = dr.pop("X_grid")
        n = min(len(Xg), N + 1)
        out["J_drake"] = C.cost_terms(P, cfg, Xg[:n], ro["U"][:n - 1], q_reloc, x_ref0=x0)["total"]
        out["drake"] = dr
    except Exception as ex_:         # noqa: BLE001
        out["drake"] = dict(error=repr(ex_))
    return out


def run_one(nm):
    rows = []
    U_prev = None
    for kappa in KAPPAS:
        P, f, x0, q_reloc, cfg, cost = setup(nm, kappa)
        for mode, U0 in (("zero", np.zeros((N, NU))), ("continuation", U_prev)):
            if U0 is None:
                continue
            try:
                X, U, info = mpc.box_ddp(P.m, x0, U0, cost, cfg, P.q_lim, 100)
            except RuntimeError as ex:
                rows.append(dict(name=nm, kappa=kappa, mode=mode, error=repr(ex)))
                continue
            r = evaluate(P, f, x0, q_reloc, cfg, U, mode)
            rows.append(dict(name=nm, finger=f, kappa=kappa, mode=mode, iters=info["iters"], **r))
            if mode == "continuation" or kappa == KAPPAS[0]:
                U_next = U
        U_prev = U_next
    return rows


def main():
    names = [f"demo_{n}_d+25_t200_g10" for n in C.FINGERS]
    rows = [r for rr in lab.pmap(run_one, names) for r in rr]
    C.save_json("smoothing_analysis.json", rows)
    print("Experiment 7: kappa sweep (Task A, O1). Per kappa and mode, over the 4 fingers:")
    for kappa in KAPPAS:
        for mode in ("zero", "continuation"):
            rr = [r for r in rows if r["kappa"] == kappa and r["mode"] == mode]
            if not rr:
                continue
            ok = [r for r in rr if "error" not in r and r["qsim"].get("ok")]
            dd = [r["drake"] for r in ok if "error" not in r.get("drake", {"error": 1})]
            q = [r["qsim"] for r in ok]
            print(f"  kappa {kappa:7g} {mode:12s} solver errors {len(rr) - len(ok)} | qsim gait {sum(x['gait'] for x in q)}"
                  f" resid med {np.median([x['resid_Nm'] for x in q]) if q else float('nan'):.3f} N m"
                  f" sep_support med {np.median([x['sep_support'] for x in q]) if q else float('nan'):.3f}"
                  f" | exact replay rot dev med {np.median([r['exact']['rot_vs_smoothed_deg'] for r in ok if 'exact' in r]) if ok else float('nan'):.2f} deg"
                  f" | Drake release {sum(x['released'] for x in dd)} recontact {sum(x['recontact'] for x in dd)}"
                  f" gait {sum(x['gait'] for x in dd)} held {sum(x['held'] for x in dd)} / {len(rr)}"
                  f" | J med {np.median([r['J'] for r in ok]) if ok else float('nan'):.4f}")
    ok = [r for r in rows if "J_drake" in r]
    print(f"  Spearman(J_qsim, J_Drake) = {spearmanr([r['J'] for r in ok], [r['J_drake'] for r in ok])[0]:+.2f}, "
          f"Spearman(J_qsim, Drake pos+rot error) = "
          f"{spearmanr([r['J'] for r in ok], [r['drake']['pos_end_mm'] / 10 + r['drake']['rot_end_deg'] / 10 for r in ok])[0]:+.2f}"
          f" (n = {len(ok)})")


if __name__ == "__main__":
    main()
