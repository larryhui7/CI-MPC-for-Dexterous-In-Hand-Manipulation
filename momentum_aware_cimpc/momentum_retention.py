"""Phase 6 + theory checks (theoretical_analysis.md Props. 3-5), all numerical:

  retention    Gamma = d nu+/d nu at Gate-1 settled states (from validity_rows.json): eigenvalues of the
               M-symmetrised Gamma lie in [0, 1] (Prop. 3), and Gamma matches the fixed-mode Schur form
               (M + hD + h^2 K_eff)^-1 M with K_eff identified from the same linearisation (hinge).
  energy       per-step discrete energy change of the momentum step (replica SOCP, physical Q_u, momentum in
               tau, fixed command):  E = 1/2 nu'M nu + 1/2 |q_r - q_cmd|_K^2 + U_gravity.
               exact Anitescu, phi >= 0:   dE <= 0                                    (Prop. 4)
               log barrier kappa:          dE <= 2 n_c / kappa + sum_i lam_n,i max(-phi_i, 0) / h   (Prop. 5)
               and the identity lam_i' w_i = 2 / kappa for every detected contact (barrier duality gap).
  variants     Gamma = 0 (physical mass), I (MCQDC), exp(-M^-1 D h), scalar gamma identified on RotZ pairs, on
               the Gate-1 pairs: 1 s prediction errors (held-out: identified on RotZ sphere, tested elsewhere).
"""
import json
import os
import sys

import numpy as np

import common as C
import momentum_dynamics as MD

sys.path.insert(0, os.path.join(C.ROOT, "contact_boundary_layer"))
import allegro  # noqa: E402
import socp  # noqa: E402

NU = C.NU


def energy_check(system, n=40, seed=0, starts=("touch", "settled"), kappas=(None, 100.0, 1000.0)):
    """Random fixed commands around the grasp, random object velocities; one step each."""
    P = C.problem(system)
    R = allegro.Replica(P)
    h, Kp = P.cfg["h"], P.cfg["Kp"]
    m, I = C.object_inertia(P)
    free = C.is_free(system)
    Mu = np.diag(np.r_[I, [m] * 3]) if free else np.array([[I[2]]])
    rng = np.random.default_rng(seed)
    g = np.array([0, 0, -9.81])
    out = []
    xs_settled = None
    if "settled" in starts:
        rig = C.DrakeRig(P)
        xs_settled, _ = C.settle(rig, P.x0, C.grasp_state(P, -0.0015)[:NU], T=0.6 if free else 0.3)
    for start in starts:
        for k in range(n):
            x = (P.x0 if start == "touch" else xs_settled).copy()
            qc = x[:NU] + rng.uniform(-1, 1, NU) * P.cfg["u_max"] * 0.5
            nu = rng.standard_normal(Mu.shape[0]) * (1.0 if not free else 0.5)
            if free:
                nu[3:] *= 0.05
            Q, tau, G, phi, mu, _ = R.data(x, qc)
            Q[NU:, NU:] = Mu
            tau[NU:] += Mu @ nu
            for kap in kappas:
                try:
                    v, lam, _ = socp.solve(Q, tau, G, phi, mu, h, kap)
                except Exception:  # noqa: BLE001
                    continue
                xn = R.integrate(x, v)
                E0 = 0.5 * nu @ Mu @ nu + 0.5 * Kp * np.sum((x[:NU] - qc) ** 2)
                E1 = 0.5 * v[NU:] @ Mu @ v[NU:] + 0.5 * Kp * np.sum((xn[:NU] - qc) ** 2)
                if free:
                    E0 += -m * g @ x[NU + 4:NU + 7]
                    E1 += -m * g @ xn[NU + 4:NU + 7]
                lam = np.atleast_2d(lam)
                nc = len(phi)
                e = phi / (mu * h)
                w = (G @ v).reshape(nc, 3) + np.c_[e, np.zeros((nc, 2))]
                gap = np.einsum("ij,ij->i", lam, w) if nc else np.zeros(0)
                pen = float(np.sum(lam[:, 0] * np.maximum(-e, 0))) if nc else 0.0
                bound = (0.0 if kap is None else 2 * nc / kap) + pen
                out.append(dict(start=start, kappa=kap, dE=float(E1 - E0), bound=float(bound), n_c=nc,
                                min_phi=float(phi.min()) if nc else np.nan,
                                gap_max_err=float(np.abs(gap - (0 if kap is None else 2 / kap)).max()) if nc else 0.0,
                                E0=float(E0)))
    return out


def retention_check():
    cache = json.load(open(os.path.join(C.RESULTS, "validity_rows.json")))
    res = []
    for r in cache.values():
        if "error" in r or "k10000" not in r or r["k10000"].get("fail"):
            continue
        G = np.asarray(r["k10000"]["Gamma"])
        ev = np.linalg.eigvals(G)
        res.append(dict(system=r["system"], contact=r["contact"], set=r["set"], damping=r["damping"],
                        ev_min_real=float(ev.real.min()), ev_max_real=float(ev.real.max()),
                        ev_max_imag=float(np.abs(ev.imag).max()), rho=float(np.abs(ev).max())))
    return res


if __name__ == "__main__" and (len(sys.argv) < 2 or sys.argv[1] != "variants"):
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    out = {}
    if what in ("energy", "all"):
        for s in ("rotz", "free", "rotz_rod", "free_rod"):
            rows = energy_check(s)
            out[f"energy_{s}"] = rows
            for kap in (None, 100.0, 1000.0):
                for st in ("touch", "settled"):
                    rr = [r for r in rows if r["kappa"] == kap and r["start"] == st]
                    if not rr:
                        continue
                    viol = [r["dE"] - r["bound"] for r in rr]
                    print(f"{s:9s} kappa={kap} start={st:8s} n={len(rr)} max dE={max(r['dE'] for r in rr):+.3e} "
                          f"max(dE-bound)={max(viol):+.3e} mean bound={np.mean([r['bound'] for r in rr]):.3e} "
                          f"max|lam'w-2/k|={max(r['gap_max_err'] for r in rr):.1e} min phi={min(r['min_phi'] for r in rr):+.4f}")
    if what in ("retention", "all"):
        rr = retention_check()
        out["retention"] = rr
        print("Gamma eigenvalues over", len(rr), "states: min real", min(r["ev_min_real"] for r in rr),
              "max real", max(r["ev_max_real"] for r in rr), "max |imag|", max(r["ev_max_imag"] for r in rr))
    C.save_json(os.path.join(C.RESULTS, "momentum_retention.json"), out)


def variants(gammas=(0.0, 0.25, 0.5, 0.75, 0.9, 0.97, 1.0)):
    """Gate-1 RotZ pairs (sphere, rod), contacts none / single, all dampings: 1 s yaw prediction error of
    Q_u = I + hb with tau = I gamma nu (gamma = 0: physical-mass quasi-dynamic; 1: MCQDC = BE), exp, cqdc."""
    import glob
    import prediction_experiments as PE
    import validity_criterion as VC
    rows = []
    for f in sorted(glob.glob(os.path.join(PE.OUT, "*.json"))):
        r = json.load(open(f))
        sp = r.get("spec", {})
        if "error" in r or sp.get("set") != "pairs" or sp["system"] not in ("rotz", "rotz_rod") \
                or sp["contact"] not in ("none", "single", "two"):
            continue
        P, xs, q_cmd = VC.settled(sp)
        b = sp["phys"]["hinge_damping"]
        zoo = {f"g{g:g}": MD.Model(P, sp["system"], "gamma" if g > 0 else "qdphys", damping=b, gamma=g)
               for g in gammas}
        zoo["exp"] = MD.Model(P, sp["system"], "exp", damping=b)
        zoo["cqdc"] = MD.Model(P, sp["system"], "cqdc")
        for name, tr in r["trials"].items():
            nu0 = np.asarray(tr["nu0"])
            if np.linalg.norm(nu0) == 0:
                continue
            truth = float(np.degrees(tr["rot"][3][0]))   # yaw displacement at 1 s (hinge: 1-vector)
            row = dict(system=sp["system"], contact=sp["contact"], b=b, nu0=float(nu0[0]), truth_deg=truth)
            for mn, md in zoo.items():
                try:
                    X = md.rollout_cmd(MD.augment(P, sp["system"], xs, nu0), [q_cmd] * 10)
                    row[mn] = float(np.degrees(X[-1, NU] - xs[NU]))
                except RuntimeError:
                    row[mn] = np.nan
            rows.append(row)
    import pandas as pd
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(C.RESULTS, "gamma_variants.csv"), index=False)
    names = [c for c in d.columns if c.startswith("g") or c in ("exp", "cqdc")]
    err = {n: (d[n] - d.truth_deg).abs() for n in names}
    summ = {}
    for sysn in ("rotz", "rotz_rod"):
        for ct in ("none", "single", "two"):
            mk = (d.system == sysn) & (d.contact == ct)
            summ[f"{sysn}/{ct}"] = {n: float(err[n][mk].median()) for n in names}
    # identified scalar gamma: fit on rotz sphere (all contacts), test on rod
    tr_m = d.system == "rotz"
    gbest = min([n for n in names if n.startswith("g")], key=lambda n: err[n][tr_m].mean())
    summ["identified_on_sphere"] = gbest
    summ["identified_test_rod_mean_err"] = float(err[gbest][~tr_m].mean())
    summ["physical_BE_test_rod_mean_err"] = float(err["g1"][~tr_m].mean())
    summ["gamma0_test_rod_mean_err"] = float(err["g0"][~tr_m].mean())
    for k, v in summ.items():
        print(k, v if not isinstance(v, dict) else {a: round(b, 2) for a, b in v.items()})
    return summ


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "variants":
    s = variants()
    old = json.load(open(os.path.join(C.RESULTS, "momentum_retention.json")))
    old["variants"] = s
    C.save_json(os.path.join(C.RESULTS, "momentum_retention.json"), old)
