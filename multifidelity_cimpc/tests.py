"""Unit tests (plain asserts; pytest is not installed in the repo venv).   ../.venv/bin/python tests.py"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_hierarchy as MH  # noqa: E402
import physics_homotopy as PH  # noqa: E402
import benchmarks as B  # noqa: E402
import ranking_experiment as RK  # noqa: E402
import value_sensitivity as VS  # noqa: E402


def test_spec_parsing():
    assert MH.spec("A0.5") == dict(kind="rep", model="alpha", alpha=0.5, exact=True)
    assert MH.spec("Ak0.25") == dict(kind="rep", model="alpha", alpha=0.25, kappa=100.0)
    assert MH.spec("L")["kind"] == "qsim"


def test_P1_P2_planar():
    """Activation strip (P1) and force law (P2) against the damped fixed point, planar toy."""
    for a in (0.0, 0.5, 0.9, 1.0):
        for g, D in ((0.0, 0.02), (0.005, 0.0136), (0.012, 0.0136), (0.004, 0.03)):
            F, info = PH.planar_force(g, D, a)
            law = PH.planar_law(g, D, a)
            pred_active = g < (1 - a) * PH.NOM["mu"] * D
            assert abs(F - law) < 0.05, (a, g, D, F, law)
            if abs(g - (1 - a) * PH.NOM["mu"] * D) > 1e-3:          # away from the strip boundary
                assert (F > 0.05) == pred_active, (a, g, D, F)


def test_strip_monotone_in_alpha():
    F = [PH.planar_law(0.005, 0.0136, a) for a in np.linspace(0, 1, 11)]
    assert all(f1 >= f2 - 1e-12 for f1, f2 in zip(F[:-1], F[1:])) and F[-1] == 0.0 and F[0] > 0


def test_alpha_endpoints_allegro():
    """A0 == exact Anitescu (Lx) and A1 == De Saxce exact (H) on lifted-finger Allegro states."""
    inst = B.all_instances()[0]
    P = inst.P
    Q, _ = RK.load_cands(inst)
    r = MH.rollout(P, "L", inst.x0, Q=Q[5], cfg=inst.cfg)
    for k in (0, 4, 8):
        x, u = r["X"][k], r["U"][k]
        a0, lx = MH.step(P, "A0.0", x, u)[0], MH.step(P, "Lx", x, u)[0]
        a1, hh = MH.step(P, "A1.0", x, u)[0], MH.step(P, "H", x, u)[0]
        assert np.max(np.abs(a0 - lx)) < 1e-4, np.max(np.abs(a0 - lx))
        assert np.max(np.abs(a1 - hh)) < 1e-3, np.max(np.abs(a1 - hh))


def test_hybrid_limits():
    """Hybrid rollout with S = {} reproduces J_L, S = all stages reproduces the M_H rollout cost."""
    for i in (0, 8):
        inst = B.all_instances()[i]
        Q, _ = RK.load_cands(inst)
        rL = MH.rollout(inst.P, "L", inst.x0, Q=Q[3], cfg=inst.cfg)
        JL = MH.J_of(inst.cost(), rL["X"], rL["U"])
        assert abs(VS.hybrid(inst, rL["U"], set()) - JL) < 1e-8 * max(1, abs(JL))
        rH = MH.rollout(inst.P, "H", inst.x0, U=rL["U"], cfg=inst.cfg)
        JH = MH.J_of(inst.cost(), rH["X"], rH["U"])
        assert abs(VS.hybrid(inst, rL["U"], set(range(B.N))) - JH) < 1e-6 * max(1, abs(JH)), (JH,)


def test_adjoint_P3_smooth():
    """P3 on a smooth nonlinear system: sum lam' df matches J_H - J_L to first order in the perturbation."""
    rng = np.random.default_rng(1)
    n, m, N = 4, 2, 8
    A0, B0 = 0.3 * rng.standard_normal((n, n)) + np.eye(n), rng.standard_normal((n, m))
    W = rng.standard_normal((n, n))
    fL = lambda x, u: A0 @ x + B0 @ u + 0.1 * np.tanh(x)                     # noqa: E731
    U = rng.standard_normal((N, m))
    x0 = rng.standard_normal(n)
    cost = lambda X: sum(0.5 * x @ x for x in X)                              # noqa: E731
    for eps in (1e-2, 1e-3):
        fH = lambda x, u: fL(x, u) + eps * np.sin(W @ x)                      # noqa: E731
        X = [x0]
        for k in range(N):
            X.append(fL(X[-1], U[k]))
        XH = [x0]
        for k in range(N):
            XH.append(fH(XH[-1], U[k]))
        lam = [None] * (N + 1)
        lam[N] = X[N]
        for k in range(N - 1, -1, -1):
            Ak = A0 + 0.1 * np.diag(1 - np.tanh(X[k]) ** 2)
            lam[k] = X[k] + Ak.T @ lam[k + 1]
        pred = sum(lam[k + 1] @ (fH(X[k], U[k]) - fL(X[k], U[k])) for k in range(N))
        true = cost(XH) - cost(X)
        assert abs(pred - true) < 50 * eps ** 2 * max(1, abs(true) / eps), (eps, pred, true)


def test_value_terms_shapes_and_sign():
    """Adjoint from value_terms predicts J_H - J_L for a small artificial discrepancy on a real instance."""
    inst = B.all_instances()[0]
    Q, _ = RK.load_cands(inst)
    rL = MH.rollout(inst.P, "L", inst.x0, Q=Q[5], cfg=inst.cfg)
    X, U = rL["X"], rL["U"]
    lam, S, Vx = VS.value_terms(inst, X, U)
    assert len(lam) == B.N + 1 and lam[0].shape == X[0].shape and Vx[0].shape == X[0].shape
    # small object-yaw perturbation injected at stage 4 under M_L dynamics
    d = np.zeros_like(X[0])
    d[-1] = 1e-4
    Xp = X.copy()
    Xp[5] = X[5] + d
    for k in range(5, B.N):
        Xp[k + 1] = MH.step(inst.P, "L", Xp[k], U[k])[0]
    true = MH.J_of(inst.cost(), Xp, U) - MH.J_of(inst.cost(), X, U)
    pred = lam[5] @ d
    assert abs(pred - true) < 0.2 * abs(true) + 1e-7, (pred, true)


def test_stats_helpers():
    m, lo, hi = RK.boot([1.0, 2.0, 3.0, 4.0])
    assert lo <= m <= hi and abs(m - 2.5) < 1e-12
    a = np.arange(10.0)
    assert RK.pairwise_acc(a, a) == 1.0 and RK.pairwise_acc(a, -a) == 0.0


def test_rollout_deterministic():
    inst = B.all_instances()[12]
    Q, _ = RK.load_cands(inst)
    r1 = MH.rollout(inst.P, "H", inst.x0, Q=Q[2], cfg=inst.cfg)
    r2 = MH.rollout(inst.P, "H", inst.x0, Q=Q[2], cfg=inst.cfg)
    assert np.array_equal(r1["X"], r2["X"])


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    fails = 0
    for t in tests:
        t0 = time.perf_counter()
        try:
            t()
            print(f"PASS {t.__name__} ({time.perf_counter() - t0:.1f}s)")
        except Exception as e:      # noqa: BLE001
            fails += 1
            print(f"FAIL {t.__name__}: {type(e).__name__} {e}")
    print(f"{len(tests) - fails}/{len(tests)} passed")
    sys.exit(fails > 0)
