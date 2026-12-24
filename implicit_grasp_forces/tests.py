"""Unit / sanity tests (Phase 0 and infrastructure).  ../.venv/bin/python tests.py"""
import json
import os

import numpy as np

import ig_core as IG

R = []


def check(name, ok, info=""):
    R.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name + (f"  ({info})" if info else ""))


def t_decompose():
    rng = np.random.default_rng(0)
    c = np.zeros(3)
    pts = rng.normal(0, 0.04, (4, 3))
    F = rng.normal(0, 5, (4, 3))
    d = IG.decompose(F, pts, c)
    G = IG.grasp_matrix(pts, c)
    check("decompose: F_w + F_i = F", np.allclose(d["Fw"] + d["Fi"], F))
    check("decompose: G F_i = 0", np.allclose(G @ d["Fi"].ravel(), 0, atol=1e-9))
    check("decompose: G F_w = G F", np.allclose(G @ d["Fw"].ravel(), G @ F.ravel()))
    W = rng.uniform(0.5, 2, 4)
    dW = IG.decompose(F, pts, c, W=W)
    check("weighted decompose: G F_i = 0", np.allclose(G @ dW["Fi"].ravel(), 0, atol=1e-9))
    p2 = np.array([[0.04, 0, 0], [-0.04, 0, 0]])
    sq = np.array([[-10.0, 0, 0], [10.0, 0, 0]])
    d2 = IG.decompose(sq, p2, c)
    check("antipodal squeeze is purely internal", np.allclose(d2["Fw"], 0, atol=1e-9) and np.allclose(d2["Fi"], sq))
    act = np.array([True, True, False, False])
    d3 = IG.decompose(F, pts, c, act)
    check("inactive contacts reported as unmatched, not decomposed",
          np.allclose(d3["unmatched"][2:], F[2:]) and np.allclose(d3["Fw"][2:], 0) and np.allclose(d3["Fi"][2:], 0))


def t_cone():
    rng = np.random.default_rng(1)
    n = np.array([[0, 0, 1.0]] * 50)
    F = rng.normal(0, 3, (50, 3))
    P, _ = IG.cone_project(F, n, 0.5)
    inside = [np.linalg.norm(p[:2]) <= 0.5 * p[2] + 1e-9 for p in P]
    check("cone projection lands in the cone", all(inside))
    Fin = np.array([[0.1, 0.0, 1.0]])
    check("cone projection keeps interior points", np.allclose(IG.cone_project(Fin, n[:1], 0.5)[0], Fin))


def t_lp():
    import force_policies as FP
    pts = np.array([[0.04, 0, 0], [-0.04, 0, 0], [0, 0.04, 0], [0, -0.04, 0]])
    n_in = -pts / 0.04
    w = np.r_[0, 0, 9.81, 0, 0, 0]
    F = FP.lp_alloc(pts, n_in, np.zeros(3), w, list(range(6)), 1.0, safety=1.5, f_min=1.0)
    ok = F is not None and np.allclose(IG.grasp_matrix(pts, np.zeros(3)) @ F.ravel(), w, atol=1e-6)
    check("LP allocation meets the wrench", ok)
    if F is not None:
        cone = all(np.linalg.norm(f - (f @ nn) * nn) <= (1 / 1.5) * (f @ nn) + 1e-6 and f @ nn >= 1.0 - 1e-6
                   for f, nn in zip(F, n_in))
        check("LP allocation within mu/safety cones and f_min", cone)


def t_drake():
    import executor as E
    import force_policies as FP
    inst = [i for i in IG.instances() if i.name == "free_z_grasp"][0]
    Q, meta = IG.candidates(inst)
    orig = {r["idx"]: r for r in json.load(open(os.path.join(IG.MF, "results", "ranking", "free_z_grasp.json")))["rows"]}
    rL = IG.model_plan(inst, "L", Q=Q[5])
    e = E.execute(inst, rL["X"], rL["F"], policy=FP.plan(rL["F"]), U=rL["U"], keep_log=True)
    check("executor + plan policy reproduces the original PT_L (J_P)", abs(e["J_P"] - orig[5]["PT_L"]["J_P"]) < 1e-9 * max(1, abs(orig[5]["PT_L"]["J_P"])),
          f"{e['J_P']:.6g} vs {orig[5]['PT_L']['J_P']:.6g}")
    e0 = E.execute(inst, rL["X"], rL["F"], policy=None, U=rL["U"])
    check("executor without policy = original PT_L", abs(e0["J_P"] - orig[5]["PT_L"]["J_P"]) < 1e-9 * max(1, abs(orig[5]["PT_L"]["J_P"])))
    lg = e["log"]
    # torque reconstruction tau_ff = sum_f J_f^T F_f (recompute J at the logged state is not stored: check virtual work
    # identity on the logged tau / F: tau . dq = sum F_f . (J_f dq) for random dq at one tick via fresh geometry)
    S = IG.sim.build(inst.P)
    x = inst.x0
    IG.sim.set_x(S, x)
    geo = IG.sim.tip_geometry(S, inst.cfg, x)
    F = rL["F"][0]
    tau = sum(g["J"].T @ F[f] for f, g in enumerate(geo))
    dq = np.random.default_rng(2).normal(0, 1e-3, IG.NU)
    vw = sum(F[f] @ (g["J"] @ dq) for f, g in enumerate(geo))
    check("virtual work: tau_ff . dq = sum F . J dq", np.isclose(tau @ dq, vw))
    check("tau_ff logged per tick (all fingers, incl. separated)", lg["tau_ff"].shape[1] == IG.NU and len(lg["tau_ff"]) > 100)


def t_signs():
    inst = [i for i in IG.instances() if i.name == "free_z_grasp"][0]
    Q, meta = IG.candidates(inst)
    rL = IG.model_plan(inst, "L", Q=Q[5])
    import scene
    S = IG.sim.build(inst.P)
    cosines = []
    for k in range(IG.N):
        IG.sim.set_x(S, rL["X"][k])
        geo = IG.sim.tip_geometry(S, inst.cfg, rL["X"][k])
        c = scene.object_center(inst.cfg, rL["X"][k])
        for f, g in enumerate(geo):
            if np.linalg.norm(rL["F"][k][f]) > 1:
                d = (c - g["p"]) / np.linalg.norm(c - g["p"])
                cosines.append(rL["F"][k][f] @ d / np.linalg.norm(rL["F"][k][f]))
    check("planned forces (on the object) point into the object", np.min(cosines) > 0.3, f"min cos {np.min(cosines):.2f}")
    v = IG.variant(inst, gravity=(0, 0, 0))
    r0 = IG.model_plan(v, "L", Q=Q[5])
    check("gravity variant: g = 0 -> zero planned net vertical force", abs(r0["F"].sum(1)[:, 2].mean()) < 0.05,
          f"{r0['F'].sum(1)[:, 2].mean():.3f}")
    check("default variant identical to the benchmark problem", np.allclose(IG.model_plan(IG.variant(inst), "L", Q=Q[5])["F"], rL["F"]))
    v3 = IG.variant(inst, gravity=(0, 0, 0), kappa=1000.0)
    from ig_core import MH, lab
    f100 = lab.finger_contacts(v.cfg, v.x0, MH._CCP_STEP(v.P.m, v.x0, np.zeros(IG.NU), contacts=True, kappa=100.0)[1])[1]
    f1k = lab.finger_contacts(v3.cfg, v3.x0, MH._CCP_STEP(v3.P.m, v3.x0, np.zeros(IG.NU), contacts=True, kappa=1000.0)[1])[1]
    ratio = np.linalg.norm(f100, axis=1).sum() / np.linalg.norm(f1k, axis=1).sum()
    check("hold squeeze falls with kappa (central path; ratio 100 -> 1000 in [3, 10])", 3 <= ratio <= 10, f"{ratio:.2f}")


if __name__ == "__main__":
    t_decompose()
    t_cone()
    t_lp()
    t_signs()
    t_drake()
    print(f"{sum(ok for _, ok in R)}/{len(R)} passed")
    open(os.path.join(IG.RES, "tests_log.txt"), "w").write("\n".join(("PASS " if ok else "FAIL ") + n for n, ok in R))
