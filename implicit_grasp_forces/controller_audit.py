"""Phase 0: audit of the planned-force -> torque data path (core/sim.py "contact", multifidelity PT executor).

Numerical checks (results/audit.json, printed):
  A1 sign / frame: planned per-finger force (qsim, force ON the object, world frame) has a positive inward
     component (towards the object centre) at contacting fingers.
  A2 link mapping: share of the planned per-finger force that comes from NON-tip links (proximal phalanges /
     thumb links) -- the controller applies the whole per-finger force at the fingertip contact point.
  A3 position reference: planned gap phi of fingers carrying |F| > 1 N in the plan (PD target = planned state,
     i.e. at the surface: no squeeze encoded in the PT position reference).
  A4 command-offset equivalence: qsim's hand equilibrium Kp (Q_k - q_{k+1}) = sum J^T F (CR encodes the planned
     squeeze as a position offset; PT does not -- it uses tau_ff).
  A5 Jacobian / virtual work: J_f dq vs finite-difference motion of the tip contact point (body-fixed).
  A6 timing: F[k] is the force of the step x_k -> x_{k+1} (start-of-step geometry), applied in the ticks of step k;
     during the hold the last planned force is held.
  A7 static transmission: Drake, initial grasp, PD target = grasp, constant inward commanded force s per finger:
     steady measured normal force vs s (kp_scale 0.5 = Free PT gains, 1.0).
  ../.venv/bin/python controller_audit.py
"""
import os

import numpy as np

import ig_core as IG
from ig_core import MH, NU, sim, scene, lab
import executor as E


def plan_stats(inst, Q, name):
    P = inst.P
    r = IG.model_plan(inst, name, Q=Q)
    if not r["ok"]:
        return None
    S = sim.build(P)
    rows = []
    for k in range(IG.N):
        x = r["X"][k]
        # per-contact list with bodies (recompute the step to get link-level forces)
        if name == "L":
            _, cl = MH._CCP_STEP(P.m, x, r["U"][k], contacts=True, kappa=100.0)
        else:
            _, cl, _ = MH.step(P, name, x, r["U"][k])
        sim.set_x(S, x)
        geo = sim.tip_geometry(S, inst.cfg, x)
        c = scene.object_center(inst.cfg, x)
        tipF, allF = np.zeros((4, 3)), np.zeros((4, 3))
        for cc in cl:
            j = scene.LINK_INFO.get(cc["body"], (None,))[0]
            if j is None:
                continue
            allF[j] += cc["f"]
            if cc["body"] in scene.TIP_FRAMES:
                tipF[j] += cc["f"]
        for f in range(4):
            Fn = np.linalg.norm(allF[f])
            if Fn < 1.0:
                continue
            inward = (c - geo[f]["p"]) / np.linalg.norm(c - geo[f]["p"])
            rows.append(dict(F=Fn, inward=float(allF[f] @ inward / Fn), nontip=float(np.linalg.norm(allF[f] - tipF[f]) / Fn),
                             phi=float(geo[f]["phi"])))
        # A4: Kp (Q_k - q_{k+1}) vs sum_f J_f(x_{k+1})^T F_f (tip Jacobians; exact only for tip-only forces)
    eq = []
    Kp = inst.cfg["Kp"]
    for k in range(IG.N):
        x1 = r["X"][k + 1]
        sim.set_x(S, x1)
        geo = sim.tip_geometry(S, inst.cfg, x1)
        lhs = Kp * (r["X"][k, :NU] + r["U"][k] - x1[:NU])
        rhs = sum(g["J"].T @ r["F"][k][f] for f, g in enumerate(geo))
        if np.linalg.norm(lhs) > 0.05:
            eq.append(float(np.linalg.norm(lhs - rhs) / np.linalg.norm(lhs)))
    return rows, eq


def jacobian_check(inst):
    S = sim.build(inst.P)
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(5):
        x = inst.x0.copy()
        x[:NU] += rng.normal(0, 0.05, NU)
        sim.set_x(S, x)
        g0 = sim.tip_geometry(S, inst.cfg, x)
        dq = rng.normal(0, 1e-5, NU)
        x2 = x.copy()
        x2[:NU] += dq
        sim.set_x(S, x2)
        pl = S["plant"]
        for f, g in enumerate(g0):
            p2 = pl.CalcPointsPositions(S["pctx"], g["frame"], g["p_B"].reshape(3, 1), pl.world_frame()).ravel()
            errs.append(float(np.linalg.norm((p2 - g["p"]) - g["J"] @ dq) / max(np.linalg.norm(g["J"] @ dq), 1e-12)))
    return errs


def transmission(inst, kp_scale, levels=(0.0, 2.0, 5.0, 10.0, 20.0)):
    """Hold the grasp (PD target = x0 hand), command constant inward force s on every finger; measured steady
    normal force per finger (mean over 0.3-0.5 s)."""
    out = []
    X = np.repeat(inst.x0[None], IG.N + 1, 0)
    for s in levels:
        def pol(ctx, s=s):
            F = np.zeros((4, 3))
            for f, g in enumerate(ctx.meas.geo):
                F[f] = -s * g["n"]        # force on the object along -n (into the object)
            return F
        e = E.execute(inst, X, np.zeros((IG.N, 4, 3)), policy=pol, true=dict(kp_scale=kp_scale), hold=0,
                      keep_log=True)
        if "error" in e:
            out.append(dict(s=s, error=e["error"]))
            continue
        Fm = e["log"]["F_meas"][30:50]
        nrm = e["log"]["n"][30:50]
        Fn = -np.einsum("tfi,tfi->tf", Fm, nrm).mean(0)
        out.append(dict(s=s, Fn=Fn.tolist(), dropped=bool(e["metrics"].get("dropped", False))))
    return out


def main():
    I = {i.name: i for i in IG.instances()}
    names = ["free_z_grasp", "free_x_index", "reloc_index_d+25_t200_g10", "reloc_thumb_d-25_t200_g10", "rotz_+_k0",
             "rotz_-_k20"]
    res = {}
    for nm in names:
        inst = I[nm]
        Q, meta = IG.candidates(inst)
        sel = [k for k, m in enumerate(meta) if m["source"] in ("ddpL", "ddpH") and m.get("accepted")][-6:]
        for model in ("L", "H"):
            rows, eqs = [], []
            for c in sel:
                ps = plan_stats(inst, Q[c], model)
                if ps:
                    rows += ps[0]
                    eqs += ps[1]
            res[f"{nm}_{model}"] = dict(n=len(rows),
                                        inward_pos=float(np.mean([r["inward"] > 0 for r in rows])) if rows else np.nan,
                                        inward_med=float(np.median([r["inward"] for r in rows])) if rows else np.nan,
                                        nontip_share=float(np.sum([r["nontip"] * r["F"] for r in rows]) / max(np.sum([r["F"] for r in rows]), 1e-9)),
                                        phi_med_mm=1e3 * float(np.median([r["phi"] for r in rows])) if rows else np.nan,
                                        phi_sep_frac=float(np.mean([r["phi"] > 1e-3 for r in rows])) if rows else np.nan,
                                        A4_rel_resid_med=float(np.median(eqs)) if eqs else np.nan)
            r = res[f"{nm}_{model}"]
            print(f"{nm:28s} {model}: {r['n']:3d} loaded finger-steps | inward-positive {r['inward_pos']:.2f} (median cos "
                  f"{r['inward_med']:+.2f}) | non-tip share {r['nontip_share']:.2f} | planned gap median {r['phi_med_mm']:+.2f} mm, "
                  f"> 1 mm {r['phi_sep_frac']:.2f} | Kp(Q-q') vs J'F rel. residual {r['A4_rel_resid_med']:.2f}")
    je = jacobian_check(I["free_z_grasp"])
    res["A5_jacobian_rel_err_max"] = max(je)
    print(f"A5 tip Jacobian vs FD point motion: max rel. error {max(je):.1e}")
    for nm in ("free_z_grasp", "rotz_+_k0"):
        for ks in (0.5, 1.0):
            tr = transmission(I[nm], ks)
            res[f"A7_{nm}_kp{ks}"] = tr
            print(f"A7 {nm} kp_scale {ks}: " + " | ".join(
                f"s={t['s']:g}: " + (" ".join(f"{v:5.1f}" for v in t["Fn"]) + (" DROP" if t.get("dropped") else "")
                                     if "Fn" in t else t["error"][:40]) for t in tr))
    IG.dump(os.path.join(IG.RES, "audit.json"), res)


if __name__ == "__main__":
    main()
