"""Experiment 6: what the smoothed contact model and its derivatives say as a fingertip moves from
penetration to beyond the detection tolerance.

Controlled setup: the planner's free-sphere grasp; finger f's IK is placed at signed gap g (others touching,
g = 0), object at rest, one qsim step. Swept: g in [-1, 30] mm, kappa in {100 (baseline), 300, 1e3, 3e3, 1e4},
h in {0.1 (baseline), 0.05, 0.025, 0.01}, detection tolerance {25 mm (baseline), 50 mm}.
Measured per point:
  F       smoothed contact force of finger f on the object (one step, u = 0)
  S_obj   ||d x_obj+ / d u_f||_2 (object rows of qsim's B, the 4 joints of f) and its singular values
  FD      central (1e-4 rad) and one-sided (1e-3 rad) finite differences of x_obj+ wrt u_f vs the analytic B
  pred    for a 0.05 rad step of finger f's squeeze joint toward the object: gradient-predicted object
          displacement |B du| vs the realised |f(x, u + du) - f(x, u)| (object position)
Drake reference: point contact, F = k max(-phi, 0) (k = 3e4 N/m): zero at any positive gap.

  ../.venv/bin/python gradient_analysis.py
"""
import numpy as np

import common as C
import ccp
import engine as E
import lab
import scene
from common import NU

GAPS = np.r_[-0.001, -0.0005, 0.0, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.0125, 0.015, 0.0175,
             0.02, 0.0225, 0.024, 0.0249, 0.0251, 0.026, 0.03]
KAPPAS = [100.0, 300.0, 1000.0, 3000.0, 1e4]
HS = [0.1, 0.05, 0.025, 0.01]
TOLS = [0.025, 0.05]


def state_at(P, finger, g):
    q = E.grasp(np.where(np.arange(4) == finger, g, 0.0))
    x = P.x0.copy()
    x[:NU] = q
    return x


def probe(P, x, finger, kappa):
    sl = slice(4 * finger, 4 * finger + 4)
    u = np.zeros(NU)
    try:
        xn, fx, fu, cl = ccp.step(P.m, x, u, grad=True, contacts=True, kappa=kappa)
    except RuntimeError:
        return None
    _, F, _ = lab.finger_contacts(P.cfg, x, cl)
    Bo = fu[NU:, sl]
    sv = np.linalg.svd(Bo, compute_uv=False)
    # finite differences of the object rows
    fd_c, fd_o = np.zeros_like(Bo), np.zeros_like(Bo)
    for j in range(4):
        e = np.zeros(NU)
        e[4 * finger + j] = 1.0
        try:
            xp = ccp.step(P.m, x, 1e-4 * e, kappa=kappa)
            xm = ccp.step(P.m, x, -1e-4 * e, kappa=kappa)
            xo = ccp.step(P.m, x, 1e-3 * e, kappa=kappa)
            fd_c[:, j] = (xp - xm)[NU:] / 2e-4
            fd_o[:, j] = (xo - xn)[NU:] / 1e-3
        except RuntimeError:
            fd_c[:, j] = fd_o[:, j] = np.nan
    nb = np.linalg.norm(Bo)
    # gradient-predicted vs realised object displacement for a squeeze step toward the object
    du = np.zeros(NU)
    du[scene.joint_index(finger, scene.HAND["squeeze"][finger])] = 0.05
    pred = fu[NU + 4:, :] @ du
    try:
        real = (ccp.step(P.m, x, du, kappa=kappa) - xn)[NU + 4:]
    except RuntimeError:
        real = np.full(3, np.nan)
    return dict(F=float(np.linalg.norm(F[finger])), S=float(sv[0]), sv=sv.tolist(),
                rank=int((sv > 1e-6 * max(sv[0], 1e-300)).sum()) if sv[0] > 0 else 0,
                fd_central_relerr=float(np.linalg.norm(fd_c - Bo) / max(nb, 1e-12)),
                fd_onesided_relerr=float(np.linalg.norm(fd_o - Bo) / max(nb, 1e-12)),
                pred_mm=1e3 * float(np.linalg.norm(pred)), real_mm=1e3 * float(np.linalg.norm(real)),
                pred_dot=float(pred @ real / max(np.linalg.norm(pred) * np.linalg.norm(real), 1e-15)))


def job(args):
    h, tol, finger = args
    P = C.problem(h=h, contact_detection_tolerance=tol)
    rows = []
    for kappa in KAPPAS:
        for g in GAPS:
            r = probe(P, state_at(P, finger, g), finger, kappa)
            rows.append(dict(h=h, tol=tol, finger=finger, kappa=kappa, gap=g, **(r or dict(fail=True))))
    return rows


def main():
    jobs = [(h, 0.025, f) for h in HS for f in (0, 3)] + [(0.1, 0.05, f) for f in (0, 3)]
    rows = [r for rr in lab.pmap(job, jobs) for r in rr]
    C.save_json("gradient_analysis.json", rows)
    print("Experiment 6: smoothed force F [N] and object sensitivity |B_obj,f| vs gap (finger index, u = 0)")
    for h, tol in [(0.1, 0.025), (0.05, 0.025), (0.025, 0.025), (0.01, 0.025), (0.1, 0.05)]:
        for kappa in KAPPAS:
            rr = [r for r in rows if r["h"] == h and r["tol"] == tol and r["kappa"] == kappa and r["finger"] == 0
                  and not r.get("fail")]
            print(f" h {h:5.3f} tol {1e3 * tol:2.0f} mm kappa {kappa:6.0f}: " + " ".join(
                f"{1e3 * r['gap']:+.1f}:{r['F']:.2f}/{r['S']:.1e}" for r in rr if r['gap'] in
                (-0.001, 0.0, 0.001, 0.003, 0.005, 0.01, 0.02, 0.0249, 0.0251, 0.03)))
    for kappa in KAPPAS:
        rr = [r for r in rows if r["h"] == 0.1 and r["tol"] == 0.025 and r["kappa"] == kappa and not r.get("fail")]
        g_rel = [r["gap"] for r in rr if r["F"] < C.F_REL and r["gap"] > 0]
        print(f" kappa {kappa:6.0f} (h 0.1): smallest gap with F < 0.5 N: "
              f"{(1e3 * min(g_rel)) if g_rel else float('nan'):.1f} mm; FD central rel. err median "
              f"{np.nanmedian([r['fd_central_relerr'] for r in rr]):.1e}, one-sided "
              f"{np.nanmedian([r['fd_onesided_relerr'] for r in rr]):.1e}; pred/real cos median "
              f"{np.nanmedian([r['pred_dot'] for r in rr if r['real_mm'] > 1e-6]):.2f}")


if __name__ == "__main__":
    main()
