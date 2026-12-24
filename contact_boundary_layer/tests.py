"""Unit tests (plain asserts; pytest is not installed in the repo venv).   ../.venv/bin/python tests.py"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "contact_discovery_diagnosis"))
import socp  # noqa: E402
import toy  # noqa: E402


def random_problem(rng, n_v=6, n_c=3, sep=True):
    A = rng.standard_normal((n_v, n_v))
    Q = A @ A.T + n_v * np.eye(n_v)
    tau = rng.standard_normal(n_v)
    G = rng.standard_normal((3 * n_c, n_v))
    phi = rng.uniform(0.001, 0.02, n_c) if sep else rng.uniform(-0.002, 0.02, n_c)
    mu = rng.uniform(0.5, 1.2, n_c)
    return Q, tau, G, phi, mu, 0.1


def test_barrier_derivatives():
    rng = np.random.default_rng(0)
    Q, tau, G, phi, mu, h = random_problem(rng)
    e = phi / (mu * h)
    v = np.zeros(len(tau))
    Df, H = socp._grad_hess(Q, -tau, G, e, 50.0, v)
    eps = 1e-6
    g_fd = np.array([(socp._f(Q, -tau, G, e, 50.0, v + eps * d) - socp._f(Q, -tau, G, e, 50.0, v - eps * d)) / (2 * eps)
                     for d in np.eye(len(v))])
    H_fd = np.array([(socp._grad_hess(Q, -tau, G, e, 50.0, v + eps * d)[0] - socp._grad_hess(Q, -tau, G, e, 50.0, v - eps * d)[0])
                     / (2 * eps) for d in np.eye(len(v))])
    assert np.allclose(Df, g_fd, rtol=1e-5, atol=1e-5), "barrier gradient"
    assert np.allclose(H, H_fd, rtol=1e-4, atol=1e-3), "barrier Hessian"


def test_logbarrier_to_exact():
    rng = np.random.default_rng(1)
    Q, tau, G, phi, mu, h = random_problem(rng)
    v_ex, _, _ = socp.solve(Q, tau, G, phi, mu, h, None)
    v_k, _, _ = socp.solve(Q, tau, G, phi, mu, h, 1e7)
    assert np.linalg.norm(v_k - v_ex) < 1e-3 * max(1, np.linalg.norm(v_ex)), "kappa -> inf limit"


def test_prop1_activation():
    """Contact i active iff the solve without contact i violates its cone constraint."""
    rng = np.random.default_rng(2)
    n_checked = 0
    for trial in range(40):
        Q, tau, G, phi, mu, h = random_problem(rng, n_c=3)
        tau *= 0.05
        v, lam, _ = socp.solve(Q, tau, G, phi, mu, h, None)
        for i in range(len(phi)):
            keep = np.ones(len(phi), bool)
            keep[i] = False
            v_l, _, _ = socp.solve(Q, tau, G[np.repeat(keep, 3)], phi[keep], mu[keep], h, None)
            w = G.reshape(-1, 3, len(v))[i] @ v_l + np.array([phi[i] / (mu[i] * h), 0, 0])
            violated = w[0] < np.linalg.norm(w[1:]) - 1e-6
            active = lam[i, 0] > 1e-6
            if abs(w[0] - np.linalg.norm(w[1:])) > 1e-4:       # skip numerically degenerate cases
                assert violated == active, f"Prop. 1 failed (trial {trial}, contact {i})"
                n_checked += 1
    assert n_checked > 50


def test_planar_law():
    """Eq. (6) equals the exact Anitescu SOCP for the planar single contact."""
    for g in (0.0, 0.003, 0.008):
        for D in (0.01, 0.02):
            for Dn in (-0.004, 0.0):
                x = toy.start(g)
                p = dict(h=0.1, K=1e4, b=0.5, k_s=1e4, mu=1.0, k_r=1e4 * toy.R ** 2)
                _, inf, _ = toy.one_step(x, x[:2] + [D, Dn], p["h"], p["K"], p["b"], p["k_s"], p["mu"], "exact", k_r=p["k_r"])
                law = toy.law(g, D, Dn, p["mu"], p["K"], p["b"], p["k_s"], p["h"], p["k_r"])
                assert abs(inf["Fn"] - law) < 1e-3, (g, D, Dn, inf["Fn"], law)


def test_desaxce_fixed_point_is_coulomb():
    """At the fixed point: phi + Delta_n >= 0 for every contact (Signorini), force on/in the cone, and a
    separated non-closing traversal carries no force (planar)."""
    x = toy.start(0.01)
    _, inf, _ = toy.one_step(x, x[:2] + [0.02, 0.0], 0.1, 1e4, 0.5, 1e4, 1.0, "desaxce", k_r=16.0)
    assert abs(inf["Fn"]) < 1e-6
    rng = np.random.default_rng(3)
    for _ in range(10):
        Q, tau, G, phi, mu, h = random_problem(rng, sep=False)
        v, lam, info = socp.solve_desaxce(Q, tau, G, phi, mu, h, None, iters=200, tol=1e-9)
        if not info["converged"]:
            continue
        dn = socp.normal_disp(G, mu, h, v)
        assert np.all(phi + dn >= -1e-6), "Signorini violated at fixed point"
        assert np.all(lam[:, 0] >= np.linalg.norm(lam[:, 1:], axis=1) / 1.0 - 1e-6), "impulse outside dual cone"


def test_barrier_force_formula():
    """Eq. (7) at Delta = 0: F_n = 2/(kappa phi) for a contact whose free motion is zero."""
    Q = np.eye(3)
    tau = np.zeros(3)
    G = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    phi, mu, h, kappa = np.array([0.02]), np.array([1.0]), 0.1, 100.0
    v, lam, _ = socp.solve(Q * 1e6, tau, G, phi, mu, h, kappa)    # very stiff: Delta ~ 0
    Fn = lam[0, 0] / mu[0] / h
    assert abs(Fn - 2 / (kappa * phi[0])) / (2 / (kappa * phi[0])) < 1e-3, Fn


def test_replica_matches_qsim():
    import common as C
    import ccp
    import allegro
    P = C.problem()
    R = allegro.Replica(P)
    rng = np.random.default_rng(4)
    for _ in range(3):
        u = rng.uniform(-0.2, 0.2, C.NU)
        for exact in (False, True):
            xq = ccp.step(P.m, P.x0, u, exact=exact)
            xr = R.step(P.x0, u, "exact" if exact else "cqdc")
            assert np.abs(xq - xr).max() < 1e-4, np.abs(xq - xr).max()


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} tests passed")
