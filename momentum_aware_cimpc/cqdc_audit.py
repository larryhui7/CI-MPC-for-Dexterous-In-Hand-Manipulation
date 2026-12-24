"""Phase 1: numerical audit of the CQDC model as used by the repository, against the published formulation.

Checks (all numerical, written to results/cqdc_audit.json):
  1. qsim parameters per system (is_quasi_dynamic, unactuated_mass_scale, h, kappa, Kp, b, M_u) and the
     implied object block Q_u = Kp h^2 M_u / (max diag M_u * ums) = b h M_u / max diag(M_u);
     published form (Pang et al. T-RO 2023 Eq. 27c): Q_u = (eps / h) M_u  ->  implied eps = b h^2 / max diag(M_u).
  2. An independent Python replica (contact_boundary_layer/allegro.py: Q, tau_h, G, phi built from pydrake,
     solved with an own log-barrier Newton solver) reproduces qsim's next state at random states/commands.
  3. The momentum patch: calc_dynamics_with_tau_u(tau_u = 0) == calc_dynamics, and the MCQDC step equals the
     replica SOCP with Q_u = M_u + h D, tau_u = M_u nu (+ h g), i.e. Anitescu's dynamic time step with
     massless impedance-controlled fingers (no gyroscopic term for spheres, hinges).
  4. Drake plant vs planning model: object mass / inertia in the plant equals the qsim model's.
"""
import os
import sys

import numpy as np

import common as C
import momentum_dynamics as MD

sys.path.insert(0, os.path.join(C.ROOT, "contact_boundary_layer"))
import allegro  # noqa: E402
import socp  # noqa: E402
import ccp  # noqa: E402

NU = C.NU


def params(system):
    P = C.problem(system)
    p = P.m.params
    m, I = C.object_inertia(P)
    Mdiag = np.r_[I, [m] * 3] if C.is_free(system) else np.array([I[2]])
    b = P.cfg["hinge_damping"]
    Qu = P.cfg["Kp"] * p.h ** 2 * Mdiag / (Mdiag.max() * p.unactuated_mass_scale)
    return dict(system=system, is_quasi_dynamic=bool(p.is_quasi_dynamic), h=p.h, kappa=p.log_barrier_weight,
                Kp=P.cfg["Kp"], hinge_damping_cfg=b, unactuated_mass_scale=p.unactuated_mass_scale,
                contact_detection_tolerance=p.contact_detection_tolerance, gravity=list(p.gravity),
                M_u_diag=Mdiag.tolist(), Q_u_diag=Qu.tolist(), Q_u_over_M_u=float(Qu[0] / Mdiag[0]),
                implied_eps=float(b * p.h ** 2 / Mdiag.max()),
                physical_M_over_Q_u=(Mdiag / Qu).tolist(),
                chi_equiv=float(Qu[0] / Mdiag[0]),    # (Q_u - 0)/M: CQDC damper relative to physical inertia
                obj_mass_cfg=P.cfg.get("obj_mass"), obj_radius=P.cfg.get("obj_radius"))


def replica_vs_qsim(system, n=15, seed=0):
    P = C.problem(system)
    R = allegro.Replica(P)
    rng = np.random.default_rng(seed)
    errs = []
    for _ in range(n):
        x = P.x0.copy()
        x[:NU] += 0.02 * rng.standard_normal(NU)
        x[:NU] = np.clip(x[:NU], *P.q_lim)
        u = rng.uniform(-1, 1, NU) * P.cfg["u_max"]
        try:
            xq = ccp.step(P.m, x, u)
        except RuntimeError:
            continue
        xr = R.step(x, u, "cqdc")
        errs.append(float(np.abs(xq - xr).max()))
    return dict(n=len(errs), max_abs_err=max(errs), median=float(np.median(errs)))


def momentum_vs_replica(system, n=10, seed=1, damping=0.0):
    """MCQDC (qsim + patch) vs replica SOCP with physical Q_u and momentum in tau."""
    P = C.problem(system)
    R = allegro.Replica(P)
    md = MD.Model(P, system, "mcqdc", damping=damping, gyro="none")
    rng = np.random.default_rng(seed)
    m, I = C.object_inertia(P)
    h = P.cfg["h"]
    if C.is_free(system):
        Mu = np.diag(np.r_[I, [m] * 3])
        D = damping * Mu if np.isscalar(damping) else np.zeros((6, 6))
    else:
        Mu = np.array([[I[2]]])
        D = np.array([[damping]])
    out = []
    for _ in range(n):
        x = P.x0.copy()
        x[:NU] += 0.01 * rng.standard_normal(NU)
        x[:NU] = np.clip(x[:NU], *P.q_lim)
        u = rng.uniform(-1, 1, NU) * P.cfg["u_max"]
        nu = rng.standard_normal(Mu.shape[0]) * (0.5 if C.is_free(system) else 2.0)
        if C.is_free(system):
            nu[3:] *= 0.02
        xa = np.r_[x, nu]
        try:
            xn = md.step(xa, u)
        except RuntimeError:
            continue
        Q, tau, G, phi, mu, _ = R.data(x, x[:NU] + u)
        Q[NU:, NU:] = Mu + h * D
        tau[NU:] += Mu @ nu
        v, _, _ = socp.solve(Q, tau, G, phi, mu, h, P.cfg["kappa"])
        out.append(dict(dv=float(np.abs(v[NU:] - xn[md.nq:]).max()), dq=float(np.abs(R.integrate(x, v) - xn[:md.nq]).max()),
                        nu_scale=float(np.abs(nu).max())))
    return dict(n=len(out), max_dv=max(o["dv"] for o in out), max_dq=max(o["dq"] for o in out))


def patch_regression(system, n=10, seed=2):
    P = C.problem(system)
    sim, p = P.m.sim, P.m.params
    rng = np.random.default_rng(seed)
    errs = []
    for _ in range(n):
        x = P.x0.copy()
        x[:NU] += 0.01 * rng.standard_normal(NU)
        q = ccp.to_qsim(P.m, x)
        qc = x[:NU] + rng.uniform(-1, 1, NU) * P.cfg["u_max"]
        try:
            a = sim.calc_dynamics(q, qc, p)
        except RuntimeError:
            continue
        b = sim.calc_dynamics_with_tau_u(q, qc, np.zeros(C.n_vo(system)), p)
        errs.append(float(np.abs(a - b).max()))
    return dict(n=len(errs), max_abs_err=max(errs))


def plant_vs_model(system):
    P = C.problem(system)
    rig = C.DrakeRig(P)
    pl = rig.S["plant"]
    body = pl.GetBodyByName("object", rig.S["obj"])
    ctx = rig.S["pctx"]
    Mb = body.CalcSpatialInertiaInBodyFrame(ctx)
    m, I = C.object_inertia(P)
    return dict(drake_mass=float(Mb.get_mass()), model_mass=float(m),
                drake_I=np.diag(Mb.CalcRotationalInertia().CopyToFullMatrix3()).tolist(), model_I=list(I))


if __name__ == "__main__":
    out = {}
    for s in ("rotz", "rotz_rod", "free", "free_rod", "supported"):
        r = dict(params=params(s))
        for name, f in (("patch_regression", patch_regression), ("replica_vs_qsim", replica_vs_qsim),
                        ("momentum_vs_replica", momentum_vs_replica), ("plant_vs_model", plant_vs_model)):
            try:
                r[name] = f(s)
            except Exception as ex:  # noqa: BLE001
                r[name] = dict(error=repr(ex)[:200])
        out[s] = r
        print(s, {k: v for k, v in r.items() if k != "params"})
        print("   ", {k: r["params"][k] for k in ("is_quasi_dynamic", "unactuated_mass_scale", "Q_u_diag", "M_u_diag",
                                                   "implied_eps")})
    C.save_json(os.path.join(C.RESULTS, "cqdc_audit.json"), out)
