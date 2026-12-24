"""Boundary-layer law on the Allegro (Prop. 2-3 of derivation.md), lifted gaiting-tip contacts of the 36 Drake demos.

For each lifted step (Drake gap > 3 mm at both ends) and the gaiting tip contact i, with the exact Anitescu SOCP:
  margin_loo = phi_i + D_n - mu |D_t| from the solve WITHOUT contact i (exact activation test, Prop. 1)
  law_finger = (-margin_loo)_+ / (w' C_finger w)   C_finger: compliance of the finger's 4 joints only (object fixed)
  k_fd       = -dF_n/dphi_i by central finite differences of the exact solve (local effective stiffness)
  law_fd     = k_fd (-margin_loo)_+
Claim tested: F_exact <= law_finger (conjectured upper bound, finger compliance in series with a held object).

  ../.venv/bin/python law_check.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "contact_discovery_diagnosis"))
import common as C  # noqa: E402

import allegro  # noqa: E402
import socp  # noqa: E402

NU = C.NU


def fn_exact(Q, tau, G, phi, mu, h, i):
    v, lam, _ = socp.solve(Q, tau, G, phi, mu, h, None)
    return lam[i, 0] / mu[i] / h


def main():
    P = C.problem()
    R = allegro.Replica(P)
    rows = json.load(open(os.path.join(HERE, "results", "allegro_boundary_layer.json")))["step"]
    out = []
    for r in rows:
        if not r["lifted"]:
            continue
        d = C.load_demo(r["demo"])
        grid, fi, k = d["grid"], r["finger"], r["k"]
        x = d["R_x"][grid][k]
        q_cmd = C.abs_targets(d, grid)[k]
        Q, tau, G, phi, mu, info = R.data(x, q_cmd)
        for i, c in enumerate(info):
            body = c["B"] if c["A"] == "object" else c["A"]
            if "object" not in (c["A"], c["B"]) or allegro.finger_of(body) != fi or not body.endswith("tip"):
                continue
            F = fn_exact(Q, tau, G, phi, mu, R.h, i)
            keep = np.ones(len(phi), bool)
            keep[i] = False
            v_loo, _, _ = socp.solve(Q, tau, G[np.repeat(keep, 3)], phi[keep], mu[keep], R.h, None)
            dofs = np.arange(4 * fi, 4 * fi + 4)
            Lf, inf = allegro.law(Q, tau, G, phi, mu, R.h, i, v_ref=v_loo, dofs=dofs)
            eps = 2e-4
            pp, pm = phi.copy(), phi.copy()
            pp[i] += eps
            pm[i] -= eps
            k_fd = -(fn_exact(Q, tau, G, pp, mu, R.h, i) - fn_exact(Q, tau, G, pm, mu, R.h, i)) / (2 * eps)
            out.append(dict(demo=r["demo"], k=k, phi=float(phi[i]), F=float(F), margin=float(inf["margin"]),
                            law_finger=float(Lf), k_finger=float(1 / inf["c_eff"]), k_fd=float(k_fd),
                            law_fd=float(k_fd * max(-inf["margin"], 0)), D_t=float(inf["D_t"]), D_n=float(inf["D_n"])))
    json.dump(out, open(os.path.join(HERE, "results", "law_check.json"), "w"), indent=1)
    F = np.array([o["F"] for o in out])
    m = np.array([o["margin"] for o in out])
    Lf = np.array([o["law_finger"] for o in out])
    Ld = np.array([o["law_fd"] for o in out])
    act = F > 1e-3
    print(f"n = {len(out)} lifted gaiting-tip contacts; exact Anitescu active in {act.sum()}")
    print(f"activation test (margin_loo < 0) vs exact: agreement {np.mean((m < 0) == act):.3f}")
    print(f"upper bound F <= law_finger holds in {np.mean(F <= Lf * 1.0001 + 1e-6):.3f}; median ratio F/law_finger "
          f"(active) {np.median(F[act] / Lf[act]):.3f}, range {np.min(F[act] / Lf[act]):.3f}-{np.max(F[act] / Lf[act]):.3f}")
    print(f"law_fd (local stiffness): median rel err (active) {np.median(np.abs(Ld[act] - F[act]) / F[act]):.3f}")
    print(f"k_finger median {np.median([o['k_finger'] for o in out]):.0f} N/m, k_fd median "
          f"{np.median([o['k_fd'] for o in out if o['k_fd'] > 0]):.0f} N/m; "
          f"mu|D_t| median {1e3 * np.median([o['D_t'] for o in out]):.1f} mm, phi median {1e3 * np.median([o['phi'] for o in out]):.1f} mm")


if __name__ == "__main__":
    main()
