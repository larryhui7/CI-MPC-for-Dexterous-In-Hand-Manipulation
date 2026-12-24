"""Phase 2/3 on the real model: the boundary layer on the 36 Drake-executed oracle gaits of the previous study.

(A) one-step prediction from TRUE Drake states: for every planner step k of every demo, start each contact model at
    the Drake state x_k with the demo's absolute joint target, and compare the predicted object motion with what
    Drake did over the same 0.1 s (R_x[grid[k+1]]).  Steps where the gaiting finger is lifted in Drake (gap > 3 mm
    at both ends) give the artificial force directly (Drake force there is 0).
(B) law check: for lifted gaiting-tip contacts, the single-contact boundary-layer law (allegro.law) with
    (i) a priori free motion and (ii) leave-one-out motion, vs. the exact Anitescu SOCP force.
(C) open-loop rollout of the demo's targets in each model from x_0; object error vs Drake at the end; lifted
    steps (gaiting-tip gap > 3 mm, force < 0.5 N in the model).

  ../.venv/bin/python allegro_boundary_layer.py
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "contact_discovery_diagnosis"))
import common as C  # noqa: E402

import allegro  # noqa: E402
import socp  # noqa: E402

MODELS = {"cqdc": dict(model="cqdc"), "cqdc3000": dict(model="cqdc", kappa=3000.0), "exact": dict(model="exact"),
          "desaxce": dict(model="desaxce"), "selective": dict(model="selective"),
          "desaxce_exact": dict(model="desaxce", exact=True), "selective_exact": dict(model="selective", exact=True)}
NU = C.NU


def finger_force(inf, finger):
    """Total force magnitude on the object from finger `finger` and the min gap of its contacts with the object."""
    F, gap = np.zeros(3), np.inf
    for (a, b), f, p in zip(inf["names"], inf["F"], inf["phi"]):
        if "object" not in (a, b):
            continue
        body = b if a == "object" else a
        if allegro.finger_of(body) == finger:
            F += f
            gap = min(gap, p)
    return float(np.linalg.norm(F)), gap


def obj_delta(x0, x1):
    p = 1e3 * (x1[NU + 4:] - x0[NU + 4:])
    q0, q1 = x0[NU:NU + 4], x1[NU:NU + 4]
    ang = np.degrees(2 * np.arccos(min(1.0, abs(q0 @ q1))))
    return p, ang


def quat_ang(a, b):
    return float(np.degrees(2 * np.arccos(min(1.0, abs(a @ b)))))


def main():
    P = C.problem()
    R = allegro.Replica(P)
    rows_step, rows_law, rows_roll = [], [], []
    names = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(C.TRAJ, "demo_*.npz")))
    t_all = time.perf_counter()
    for name in names:
        d = C.load_demo(name)
        meta = d["meta"].item()
        fi = int(meta["finger"])
        grid = d["grid"]
        targets = C.abs_targets(d, grid)
        Xd = d["R_x"][grid]
        phid = d["R_phi"][grid][:, fi]
        # ---------------- (A) one-step from Drake states
        for k in range(len(targets)):
            x = Xd[k]
            u = targets[k] - x[:NU]
            lifted = bool(phid[k] > C.GAP_REL and phid[k + 1] > C.GAP_REL)
            dp_true, da_true = obj_delta(x, Xd[k + 1])
            row = dict(demo=name, k=k, finger=fi, lifted=lifted, gap0=float(phid[k]), gap1=float(phid[k + 1]),
                       success=bool(meta["success"]))
            for mname, kw in MODELS.items():
                try:
                    t0 = time.perf_counter()
                    xn, inf = R.step(x, u, full=True, **kw)
                    dt = time.perf_counter() - t0
                    f, g = finger_force(inf, fi)
                    dp, da = obj_delta(x, xn)
                    row[mname] = dict(F=f, gap=g, pos_err_mm=float(np.linalg.norm(dp - dp_true)),
                                      rot_err_deg=quat_ang(xn[NU:NU + 4], Xd[k + 1][NU:NU + 4]),
                                      tip_err_mm=None, time_ms=1e3 * dt, iters=int(inf["iters"]))
                except (socp.SolveError, np.linalg.LinAlgError) as ex:
                    row[mname] = dict(error=str(ex)[:120])
            rows_step.append(row)
            # ---------------- (B) law on lifted gaiting-tip contacts (exact Anitescu as ground truth)
            if lifted:
                q_cmd = x[:NU] + u
                Q, tau, G, phi, mu, info = R.data(x, q_cmd)
                v_ex, lam_ex, _ = socp.solve(Q, tau, G, phi, mu, R.h, None)
                for i, c in enumerate(info):
                    if "object" not in (c["A"], c["B"]):
                        continue
                    body = c["B"] if c["A"] == "object" else c["A"]
                    if allegro.finger_of(body) != fi or not body.endswith("tip"):
                        continue
                    Fn_ex = lam_ex[i, 0] / mu[i] / R.h
                    Fa, ia = allegro.law(Q, tau, G, phi, mu, R.h, i)
                    keep = np.ones(len(phi), bool)
                    keep[i] = False
                    idx = np.repeat(keep, 3)
                    v_loo, _, _ = socp.solve(Q, tau, G[idx], phi[keep], mu[keep], R.h, None)
                    Fl, il = allegro.law(Q, tau, G, phi, mu, R.h, i, v_ref=v_loo)
                    rows_law.append(dict(demo=name, k=k, phi=float(phi[i]), Fn_exact=float(Fn_ex), law_free=float(Fa),
                                         law_loo=float(Fl), margin_free=float(ia["margin"]),
                                         margin_loo=float(il["margin"]), c_eff=float(il["c_eff"]),
                                         D_t=float(il["D_t"]), D_n=float(il["D_n"])))
        # ---------------- (C) open-loop rollouts
        for mname, kw in MODELS.items():
            x = Xd[0].copy()
            lifted_n, ok, fs = 0, True, []
            try:
                for k in range(len(targets)):
                    xn, inf = R.step(x, targets[k] - x[:NU], full=True, **kw)
                    f, g = finger_force(inf, fi)
                    fs.append(f)
                    if g > C.GAP_REL and f < C.F_REL:
                        lifted_n += 1
                    x = xn
            except (socp.SolveError, np.linalg.LinAlgError):
                ok = False
            pe = 1e3 * float(np.linalg.norm(x[NU + 4:] - Xd[-1][NU + 4:])) if ok else None
            re = quat_ang(x[NU:NU + 4], Xd[-1][NU:NU + 4]) if ok else None
            rows_roll.append(dict(demo=name, model=mname, ok=ok, pos_err_mm=pe, rot_err_deg=re, lifted_steps=lifted_n,
                                  F=fs))
        print(f"{name}: done ({time.perf_counter() - t_all:.0f} s)", flush=True)
    json.dump(dict(step=rows_step, law=rows_law, roll=rows_roll), open(os.path.join(HERE, "results", "allegro_boundary_layer.json"), "w"))
    summarize(rows_step, rows_law, rows_roll)


def summarize(rows_step, rows_law, rows_roll):
    print("\n(A) one-step predictions from Drake states")
    lifted = [r for r in rows_step if r["lifted"]]
    print(f"  steps {len(rows_step)}, lifted gaiting-finger steps {len(lifted)} (Drake force there = 0)")
    for m in MODELS:
        F = [r[m]["F"] for r in lifted if "F" in r[m]]
        pe = [r[m]["pos_err_mm"] for r in rows_step if "F" in r[m]]
        re = [r[m]["rot_err_deg"] for r in rows_step if "F" in r[m]]
        pel = [r[m]["pos_err_mm"] for r in lifted if "F" in r[m]]
        rel = [r[m]["rot_err_deg"] for r in lifted if "F" in r[m]]
        t = [r[m]["time_ms"] for r in rows_step if "F" in r[m]]
        it = [r[m]["iters"] for r in rows_step if "F" in r[m]]
        ne = sum(1 for r in rows_step if "error" in r[m])
        print(f"  {m:16s} lifted F med {np.median(F):6.2f} p90 {np.percentile(F, 90):6.2f} max {np.max(F):6.2f} N | "
              f"obj err all: pos med {np.median(pe):.2f} mm rot med {np.median(re):.2f} deg | lifted: pos med {np.median(pel):.2f} "
              f"rot med {np.median(rel):.2f} deg (p90 {np.percentile(rel, 90):.2f}) | {np.median(t):.1f} ms, iters med {np.median(it):.0f} max {np.max(it)} | solve errors {ne}")
    print("\n(B) law vs exact Anitescu force on lifted gaiting-tip contacts")
    if rows_law:
        ex = np.array([r["Fn_exact"] for r in rows_law])
        for key in ("law_free", "law_loo"):
            pr = np.array([r[key] for r in rows_law])
            act = ex > 0.05
            print(f"  {key}: n={len(ex)}, active exact {act.sum()}, activation agreement {np.mean((pr > 0.05) == act):.3f}, "
                  f"median |err| {np.median(np.abs(pr - ex)):.2f} N, median rel err (active) "
                  f"{np.median(np.abs(pr[act] - ex[act]) / ex[act]):.3f}, corr {np.corrcoef(pr, ex)[0, 1]:.3f}")
    print("\n(C) open-loop rollouts of the Drake demos' targets")
    for m in MODELS:
        rr = [r for r in rows_roll if r["model"] == m]
        ok = [r for r in rr if r["ok"]]
        print(f"  {m:16s} ok {len(ok)}/{len(rr)} | end pos err med {np.median([r['pos_err_mm'] for r in ok]):.1f} mm, "
              f"rot err med {np.median([r['rot_err_deg'] for r in ok]):.1f} deg (max {np.max([r['rot_err_deg'] for r in ok]):.1f}) | "
              f"demos with >= 1 lifted step {sum(r['lifted_steps'] > 0 for r in ok)}/{len(ok)}")


if __name__ == "__main__":
    main()
