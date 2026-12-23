"""Experiment 5: objective landscape over a two-parameter gait family + straight-line interpolation.

Family (Task A, index and thumb, N = 10, h = 0.1): the scripted lift-traverse-approach of the oracle with
lift height g in {0, 1, 2, 3, 5, 7, 10, 15, 20} mm and relocation daz in {0, 5, 10, 15, 20, 25, 30} deg,
timing of the nominal demo (release at 0.2 s). Absolute joint targets: the other three fingers use the nominal
demo's q_cmd (their force offsets included); the moving finger follows its geometric IK waypoints, with the
demo's pre-release force offset added while it is meant to be in contact (before lift-off, after the
approach). Planner inputs U = targets applied along qsim's own rollout (C.oracle_U).
Per grid point: J under O1 (posture reference = the 25 deg relocated posture) at kappa 100 and 3000, terms,
qsim gait; Drake (contact controller tracking the kappa-100 qsim plan): held / release / recontact / gait.
Interpolation: U(alpha) = (1 - alpha) U_opt + alpha U_oracle, alpha in [0, 1], U_opt = box-DDP optimum
from zero inputs (O1), J at both kappas, qsim gait, Drake outcome.

  ../.venv/bin/python landscape_analysis.py
"""
import numpy as np

import common as C
import drake_exec as D
import lab
import mpc
import oracle_generation as G
import oracle_reconstruction as O
from common import NU

GAPS = [0.0, 0.001, 0.002, 0.003, 0.005, 0.007, 0.010, 0.015, 0.020]
DAZ = [0, 5, 10, 15, 20, 25, 30]
ALPHAS = np.linspace(0, 1, 11)
N = 10


def base(nm):
    d = C.load_demo(nm)
    f = d["meta"].item()["finger"]
    idx = O.demo_grid(d)
    Xd = d["R_x"][idx]
    x0 = Xd[0]
    tg0 = C.abs_targets(d, idx)[:N]
    q_reloc = x0[:NU].copy()
    q_reloc[4 * f:4 * f + 4] = Xd[-1, 4 * f:4 * f + 4]
    return d, f, x0, tg0, q_reloc


def family_targets(d, f, tg0, g, daz_deg):
    meta = d["meta"].item()
    q_hold, wps, wt, _ = G.segments(f, np.radians(daz_deg), g, meta["squeeze"], meta["t_rel"], meta["n_trav"])
    sl = slice(4 * f, 4 * f + 4)
    off = tg0[0, sl] - q_hold[sl]                 # the demo's pre-release force offset of this finger
    tg = tg0.copy()
    for k in range(N):
        t = (k + 1) * 0.1
        if t < wt[0]:
            tg[k, sl] = q_hold[sl] + off
        elif t >= wt[-1]:
            tg[k, sl] = wps[-1] + off
        else:
            s = int(np.searchsorted(wt, t, side="right")) - 1
            a = (t - wt[s]) / (wt[s + 1] - wt[s])
            tg[k, sl] = (1 - a) * wps[s] + a * wps[s + 1] + (off if s == len(wt) - 2 else 0.0) * a
    return tg


def score(P, cfg, x0, U, f, q_reloc, drake):
    ro = C.rollout_diag(P, x0, U, cfg)
    out = dict(qsim=C.qsim_gait(P, ro, f, x0))
    if ro["ok"]:
        out["cost"] = C.cost_terms(P, cfg, ro["X"], ro["U"], q_reloc, x_ref0=x0)
        if drake:
            try:
                dr = D.run_ll(x0, ro["X"], ro["F"], "contact", f)
                dr.pop("X_grid", None)
            except Exception as ex:      # noqa: BLE001
                dr = dict(error=repr(ex))
            out["drake"] = dr
    return out


def grid_job(args):
    nm, g, dz = args
    d, f, x0, tg0, q_reloc = base(nm)
    tg = family_targets(d, f, tg0, g, dz)
    row = dict(name=nm, finger=f, gap_mm=1e3 * g, daz_deg=dz)
    for kappa in (100.0, 3000.0):
        P = C.problem(kappa=kappa)
        cfg = C.hold_cfg(P)
        try:
            U = C.oracle_U(P, x0, tg, cfg)
        except RuntimeError as ex:
            row[f"k{int(kappa)}"] = dict(error=repr(ex))
            continue
        row[f"k{int(kappa)}"] = score(P, cfg, x0, U, f, q_reloc, drake=True)
    return row


def interp_job(nm):
    d, f, x0, tg0, q_reloc = base(nm)
    rows = []
    for kappa in (100.0, 3000.0):
        P = C.problem(kappa=kappa)
        cfg = C.hold_cfg(P)
        U_or = C.oracle_U(P, x0, C.abs_targets(d, O.demo_grid(d))[:N], cfg)
        cost = lab.make_cost(cfg, x0, 0, q_reloc, N=N)
        U_opt = mpc.box_ddp(P.m, x0, np.zeros((N, NU)), cost, cfg, P.q_lim, 100)[1]
        for a in ALPHAS:
            r = score(P, cfg, x0, (1 - a) * U_opt + a * U_or, f, q_reloc, drake=True)
            rows.append(dict(name=nm, finger=f, kappa=kappa, alpha=float(a), **r))
    return rows


def main():
    names = ["demo_index_d+25_t200_g10", "demo_thumb_d+25_t200_g10"]
    grid = lab.pmap(grid_job, [(n, g, dz) for n in names for g in GAPS for dz in DAZ])
    interp = [r for rr in lab.pmap(interp_job, names) for r in rr]
    C.save_json("landscape_analysis.json", dict(grid=grid, interp=interp))
    for nm in names:
        for kk in ("k100", "k3000"):
            print(f"\n{nm}, {kk}: J_O1 over lift gap (rows, mm) x relocation (cols, deg); "
                  f"marks: G = Drake gait, r = Drake release w/o gait, x = Drake not held, q = qsim gait")
            print("        " + " ".join(f"{dz:>9d}" for dz in DAZ))
            for g in GAPS:
                cells = []
                for dz in DAZ:
                    r = next(r for r in grid if r["name"] == nm and r["gap_mm"] == 1e3 * g and r["daz_deg"] == dz)
                    s = r[kk]
                    if "cost" not in s:
                        cells.append(f"{'ERR':>9s}")
                        continue
                    dr = r["k100"].get("drake", {}) if kk == "k100" else s.get("drake", {})
                    m = ("G" if dr.get("gait") else "r" if dr.get("released") else " ") + \
                        ("x" if not dr.get("held", False) else " ") + ("q" if s["qsim"]["gait"] else " ")
                    cells.append(f"{s['cost']['total']:6.2f}{m}")
                print(f"  {1e3 * g:4.0f}  " + " ".join(cells))
        for kappa in (100.0, 3000.0):
            print(f"  interpolation U(alpha) = (1-alpha) U_opt + alpha U_oracle, kappa {kappa:g}:")
            for r in [r for r in interp if r["name"] == nm and r["kappa"] == kappa]:
                dr = r.get("drake", {})
                print(f"    alpha {r['alpha']:.1f}: J {r['cost']['total'] if 'cost' in r else float('nan'):7.3f} "
                      f"qsim gait {r['qsim']['gait']!s:5s} lift {r['qsim'].get('max_gap_mm', float('nan')):5.1f} mm | Drake held "
                      f"{dr.get('held')!s:5s} release {dr.get('released')!s:5s} gait {dr.get('gait')!s:5s}")


if __name__ == "__main__":
    main()
