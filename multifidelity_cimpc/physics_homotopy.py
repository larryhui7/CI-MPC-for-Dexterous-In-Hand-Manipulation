"""Phase 5 (part 1): the alpha physics homotopy between Anitescu (alpha 0) and De Saxce (alpha 1).

Model: per contact, gap shift s_i = alpha mu_i h |T_i' Jc v| at the fixed point, i.e. the cone constraint
    phi_i + h v_n,i + alpha mu_i h |v_t,i| >= mu_i h |v_t,i|           (mathematical_formulation.md Sec. 2)
Predictions (derived there, single contact, planar, diagonal relative compliance c_n, c_t):
  (P1) an inactive fixed point exists iff phi + D_n >= (1 - alpha) mu |D_t|   (D = contact-free displacement)
  (P2) F_n(alpha) = ((1 - alpha) mu |D_t| - phi - D_n)_+ / (c_n + (1 - alpha) mu^2 c_t)  in the sliding regime
Checked here:
  planar  sweep (gap g, tangential travel D) x alpha in {0, .25, .5, .75, .9, 1}: force vs (P2), activation vs
          (P1), fixed-point iterations, uniqueness (fixed point from s0 = 0 and from s0 = 5 mm), continuity in alpha
  Allegro the lifted steps of the 36 oracle demos (contact_boundary_layer): lifted-tip force vs alpha
  ../.venv/bin/python physics_homotopy.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_hierarchy as MH  # noqa: E402
import socp  # noqa: E402
import toy  # noqa: E402

ALPHAS = [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]
NOM = dict(D=0.0136, Dn=0.0, mu=1.0, h=0.1, K=1e4, b=0.5, k_s=1e4, k_r=1e4 * toy.R ** 2)


def planar_force(g, D, alpha, s0=0.0, p=NOM):
    x = toy.start(g)
    q_cmd = x[:2] + np.array([D, p["Dn"]])
    Q, tau, G, phi, muv, n3, t3 = toy.matrices(x, q_cmd, p["h"], p["K"], p["b"], p["k_s"], p["mu"], p["k_r"])
    # fixed point with a chosen start s0 (plain iteration from s0, then Anderson as in model_hierarchy)
    s = np.array([s0])
    hist = []
    for it in range(200):
        v, lam, _ = socp.solve(Q, tau, G, phi, muv, p["h"], None, s)
        g_ = alpha * muv * socp.tangential_disp(G, muv, p["h"], v)
        r = float(np.max(np.abs(g_ - s)))
        hist.append(r)
        if r < 1e-9:
            break
        s = 0.5 * s + 0.5 * g_                   # damped iteration: robust for a scalar fixed point
    lam = np.atleast_2d(lam)
    F = (n3 * lam[0, 0] / muv[0] + t3 * lam[0, 1] + np.array([0, 1.0, 0]) * lam[0, 2]) / p["h"]
    return float(F @ n3), dict(iters=len(hist), res=hist[-1], s=float(s[0]))


def planar_law(g, D, alpha, p=NOM):
    Mo = np.diag([toy.M_OBJ, toy.M_OBJ, toy.I_OBJ])
    Co = np.linalg.inv(p["b"] / p["h"] * Mo / Mo.diagonal().max() + np.diag([p["k_s"], p["k_s"], p["k_r"]]))
    c_n = 1 / p["K"] + Co[1, 1]
    jt = np.array([1.0, 0.0, toy.R])
    c_t = 1 / p["K"] + jt @ Co @ jt
    mu = p["mu"]
    return max((1 - alpha) * mu * abs(D) - g - p["Dn"], 0.0) / (c_n + (1 - alpha) * mu ** 2 * c_t)


def planar():
    rows = []
    for a in ALPHAS:
        for g in np.linspace(0.0, 0.02, 9):
            for D in np.linspace(0.0, 0.03, 7):
                F0, i0 = planar_force(g, D, a, 0.0)
                F5, i5 = planar_force(g, D, a, 0.005)
                rows.append(dict(alpha=a, g=g, D=D, F=F0, F_s5=F5, law=planar_law(g, D, a), iters=i0["iters"],
                                 res=i0["res"], active_pred=bool(g < (1 - a) * NOM["mu"] * D)))
    err = np.array([abs(r["F"] - r["law"]) for r in rows])
    act = np.array([(r["F"] > 0.05) == r["active_pred"] for r in rows])   # 0.05 N: solver tolerance (boundary points give ~0.003 N)
    uniq = np.array([abs(r["F"] - r["F_s5"]) for r in rows])
    print(f"planar: {len(rows)} points | |F - law (P2)| max {err.max():.2e} N, median {np.median(err):.2e} N | "
          f"activation agrees with (P1): {act.mean():.3f} | two starts differ by max {uniq.max():.2e} N | "
          f"fixed-point iters median {np.median([r['iters'] for r in rows]):.0f} max {max(r['iters'] for r in rows)}")
    for a in ALPHAS:
        rr = [r for r in rows if r["alpha"] == a]
        print(f"  alpha {a:4.2f}: mean artificial force {np.mean([r['F'] for r in rr]):6.2f} N | active points "
              f"{sum(r['F'] > 0.05 for r in rr):2d}/{len(rr)} (predicted {sum(r['active_pred'] for r in rr):2d}) | "
              f"iters median {np.median([r['iters'] for r in rr]):.0f}")
    # continuity in alpha at the nominal point
    al = np.linspace(0, 1, 41)
    Fa = [planar_force(0.010, 0.0136, a)[0] for a in al]
    return rows, dict(alpha=al.tolist(), F=Fa, law=[planar_law(0.010, 0.0136, a) for a in al])


def allegro():
    """Lifted-tip force vs alpha on the lifted steps of the oracle demos (states/commands as in
    contact_boundary_layer/allegro_boundary_layer.py)."""
    import common as C
    P = C.problem()
    R = MH.rep(P)
    rows = json.load(open(os.path.join(MH.ROOT, "contact_boundary_layer", "results", "allegro_boundary_layer.json")))["step"]
    lifted = [r for r in rows if r["lifted"]]
    out = {a: [] for a in ALPHAS}
    iters = {a: [] for a in ALPHAS}
    for r in lifted:
        d = C.load_demo(r["demo"])
        x = d["R_x"][d["grid"]][r["k"]]
        u = C.abs_targets(d, d["grid"])[r["k"]] - x[:MH.NU]
        f = r["finger"]
        for a in ALPHAS:
            xn, info = R.step(x, u, model="alpha", alpha=a, exact=True, full=True)
            Fl = sum(np.linalg.norm(F) for F, (A, Bn) in zip(info["F"], info["names"])
                     if any(MH.allegro.finger_of(nm) == f for nm in (A, Bn)))
            out[a].append(float(Fl))
            iters[a].append(info["iters"])
    print(f"Allegro lifted steps: {len(lifted)}")
    for a in ALPHAS:
        print(f"  alpha {a:4.2f}: lifted-finger force median {np.median(out[a]):6.2f} N, p90 {np.percentile(out[a], 90):6.2f} N"
              f" | fixed-point iters median {np.median(iters[a]):.0f} max {max(iters[a])}")
    return dict(F={str(a): v for a, v in out.items()}, iters={str(a): v for a, v in iters.items()})


def main():
    rows, cont = planar()
    al = allegro()
    json.dump(dict(planar=rows, continuity=cont, allegro=al), open(os.path.join(HERE, "results", "homotopy.json"), "w"),
              default=float)


if __name__ == "__main__":
    main()
