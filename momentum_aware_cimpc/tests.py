"""Phase 4 validation tests of the momentum-augmented CQDC (MCQDC) against analytical solutions, plus the
analytic Jacobians against finite differences (Phase 8). Run:  ../.venv/bin/python tests.py
Writes results/tests.json (every number, not only pass/fail). Tests 9 and 12 (sliding/rolling and timestep
convergence against fine-step Drake) live in prediction_experiments.py (`validate`), because they need Drake.

Contact-free tests move the object out of qsim's detection tolerance (or retract the fingers) so the solve
reduces to the object rows: (M + hD) nu+ = M nu + h (g + w).
"""
import json
import os
import sys

import numpy as np
from scipy.integrate import solve_ivp

import common as C
import momentum_dynamics as MD

NU = C.NU
OUT = {}
G = 9.81


def free_far(system="free", dz=0.5):
    """Free object dz above the hand: no contact pair inside the 25 mm detection tolerance."""
    P = C.problem(system)
    x = P.x0.copy()
    x[NU + 6] += dz
    return P, x


def rotz_open(system="rotz"):
    P = C.problem(system)
    x = C.open_hand(P.x0, amount=1.0)
    return P, x


def n_contacts(model, x):
    _, _, _, cl = model.step(x, np.zeros(NU), grad=True, contacts=True)
    return len(cl)


def record(name, ok, **vals):
    OUT[name] = dict(ok=bool(ok), **vals)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: " + ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else
                                                         f"{k}={v}" for k, v in vals.items()))


def cancel_gravity(m, model):
    model.w_ext = np.r_[0, 0, 0, 0, 0, m * G]


# ----------------------------------------------------------------------------- tests 1-7 (contact-free)
def test1_free_translation():
    P, x = free_far()
    md = MD.Model(P, "free", "mcqdc")
    cancel_gravity(md.m, md)
    v0 = np.array([0.1, -0.05, 0.02])
    X = md.rollout_cmd(MD.augment(P, "free", x, np.r_[0, 0, 0, v0]), [x[:NU]] * 20)
    p_err = np.abs(X[:, NU + 4:NU + 7] - (x[NU + 4:NU + 7] + np.outer(np.arange(21) * md.h, v0))).max()
    v_err = np.abs(X[:, -3:] - v0).max()
    record("T1 free translation (momentum conserved)", v_err < 1e-6 and p_err < 1e-6, v_err=v_err, p_err=p_err,
           contacts=n_contacts(md, X[0]))


def test2_sphere_spin():
    P, x = free_far()
    md = MD.Model(P, "free", "mcqdc")
    cancel_gravity(md.m, md)
    w0 = np.array([1.0, -2.0, 3.0])
    K = 20
    X = md.rollout_cmd(MD.augment(P, "free", x, np.r_[w0, 0, 0, 0]), [x[:NU]] * K)
    w_err = np.abs(X[:, NU + 7:NU + 10] - w0).max()
    # orientation vs exact exp(w t): qsim's first-order quaternion update normalize(Q + h E w)
    ang = np.linalg.norm(w0) * md.h * K
    q_ex = C.quat_mul(np.r_[np.cos(ang / 2), np.sin(ang / 2) * w0 / np.linalg.norm(w0)], x[NU:NU + 4])
    rot_err = np.linalg.norm(C.quat_err(X[-1, NU:NU + 4], q_ex))
    # per-step angle actually applied: 2 atan(|w| h / 2) instead of |w| h
    pred = K * (np.linalg.norm(w0) * md.h - 2 * np.arctan(np.linalg.norm(w0) * md.h / 2))
    record("T2 sphere free spin (omega conserved)", w_err < 1e-6, w_err=w_err,
           orientation_err_deg=float(np.degrees(rot_err)), predicted_quat_update_err_deg=float(np.degrees(pred)),
           total_angle_deg=float(np.degrees(ang)))


def euler_ref(I_B, q0, w0, T):
    """High-accuracy torque-free rigid body: L_W constant, w_W = R I^-1 R' L, Qdot = E(Q) w."""
    R0 = C.quat_rot(q0)
    L = R0 @ np.diag(I_B) @ R0.T @ w0

    def f(t, y):
        Q = y / np.linalg.norm(y)
        R = C.quat_rot(Q)
        w = R @ np.diag(1 / I_B) @ R.T @ L
        return MD.E_of(Q) @ w
    s = solve_ivp(f, (0, T), q0, method="DOP853", rtol=1e-12, atol=1e-12, dense_output=True)
    return s, L


def test3_torque_free_asymmetric():
    P, x = free_far("free_rod")
    q0 = x[NU:NU + 4].copy()
    res = {}
    T = 1.0
    for spin, w0 in (("fast", np.array([0.5, 6.0, 1.5])), ("slow", np.array([0.3, 1.0, 0.3]))):
      ref, L = euler_ref(C.object_inertia(P)[1], q0, w0, T)
      for gyro in ("implicit", "explicit", "none"):
        for h in (0.1, 0.05, 0.025, 0.01):
            md = MD.Model(P, "free_rod", "mcqdc", h=h, gyro=gyro)
            cancel_gravity(md.m, md)
            K = int(round(T / h))
            X = md.rollout_cmd(MD.augment(P, "free_rod", x, np.r_[w0, 0, 0, 0]), [x[:NU]] * K)
            Ls = np.array([md.M_u(xx)[:3, :3] @ xx[NU + 7:NU + 10] for xx in X])
            KE = np.array([0.5 * xx[NU + 7:NU + 10] @ md.M_u(xx)[:3, :3] @ xx[NU + 7:NU + 10] for xx in X])
            qref = ref.sol(T)
            qref /= np.linalg.norm(qref)
            res[f"{spin},gyro={gyro},h={h}"] = dict(
                L_drift_rel=float(np.linalg.norm(Ls[-1] - L) / np.linalg.norm(L)),
                KE_drift_rel=float(abs(KE[-1] - KE[0]) / KE[0]),
                orient_err_deg=float(np.degrees(np.linalg.norm(C.quat_err(X[-1, NU:NU + 4], qref)))))
    for k, v in res.items():
        print("     ", k, {a: round(b, 4) for a, b in v.items()})
    ok = res["fast,gyro=implicit,h=0.1"]["L_drift_rel"] < 1e-8 and res["slow,gyro=implicit,h=0.1"]["L_drift_rel"] < 1e-8
    record("T3 torque-free asymmetric body (rod)", ok, **{f"orient_err_deg[{k}]": v["orient_err_deg"]
                                                          for k, v in res.items() if k.endswith("h=0.1")})
    OUT["T3 torque-free asymmetric body (rod)"]["table"] = res


def test4_damped_rotz():
    P, x = rotz_open()
    I = C.object_inertia(P)[1][2]
    w0, T = 3.0, 1.0
    rows = {}
    for b in (5e-5, 5e-4, 5e-3, 0.5):
        for kind in ("mcqdc", "exp", "cqdc"):
            md = MD.Model(P, "rotz", kind, damping=b, b_cfg=b)
            K = int(round(T / md.h))
            X = md.rollout_cmd(MD.augment(P, "rotz", x, [w0]), [x[:NU]] * K)
            t = md.h * np.arange(K + 1)
            w_ex = w0 * np.exp(-b * t / I)
            th_ex = x[NU] + I / b * w0 * (1 - np.exp(-b * t / I))
            rows[f"b={b},{kind}"] = dict(w_T=float(X[-1, -1]), w_T_exact=float(w_ex[-1]),
                                         th_T_err_deg=float(np.degrees(X[-1, NU] - th_ex[-1])),
                                         dth_exact_deg=float(np.degrees(th_ex[-1] - x[NU])),
                                         chi=b * md.h / I)
    for k, v in rows.items():
        print("     ", k, {a: round(c, 5) for a, c in v.items()})
    be = rows["b=0.0005,mcqdc"]
    gam = 1 / (1 + 0.1 * 5e-4 / I)
    ok = abs(be["w_T"] - w0 * gam ** 10) < 1e-6 and abs(rows["b=0.0005,exp"]["w_T"] - rows["b=0.0005,exp"]["w_T_exact"]) < 1e-6
    record("T4 damped RotZ (I w' + b w = 0)", ok, BE_matches_1_over_1_plus_chi=bool(abs(be["w_T"] - w0 * gam ** 10) < 1e-6),
           exp_exact=bool(abs(rows["b=0.0005,exp"]["w_T"] - rows["b=0.0005,exp"]["w_T_exact"]) < 1e-6))
    OUT["T4 damped RotZ (I w' + b w = 0)"]["table"] = rows


def test5_constant_torque():
    P, x = rotz_open()
    I = C.object_inertia(P)[1][2]
    tau = 1e-3
    md = MD.Model(P, "rotz", "mcqdc", damping=0.0)
    md.w_ext = np.array([tau])
    K = 10
    X = md.rollout_cmd(MD.augment(P, "rotz", x, [0.0]), [x[:NU]] * K)
    t = md.h * np.arange(K + 1)
    w_err = np.abs(X[:, -1] - tau * t / I).max()
    th_err = X[-1, NU] - x[NU] - 0.5 * tau * t[-1] ** 2 / I
    pred = tau * md.h * t[-1] / (2 * I)        # symplectic-Euler position bias h tau t / (2 I)
    record("T5 constant torque", w_err < 1e-6 and abs(th_err - pred) < 1e-6, w_err=w_err, theta_err_rad=float(th_err),
           predicted_bias_rad=float(pred))


def test6_free_fall():
    P, x = free_far(dz=3.0)
    md = MD.Model(P, "free", "mcqdc")
    K = 5
    X = md.rollout_cmd(MD.augment(P, "free", x), [x[:NU]] * K)
    t = md.h * np.arange(K + 1)
    vz_err = np.abs(X[:, -1] + G * t).max()
    z_err = X[-1, NU + 6] - (x[NU + 6] - 0.5 * G * t[-1] ** 2)
    pred = -0.5 * G * md.h * t[-1]
    record("T6 gravity free fall", vz_err < 1e-6 and abs(z_err - pred) < 1e-6, vz_err=vz_err, z_err_m=float(z_err),
           predicted_bias_m=float(pred))


def test7_impulse():
    P, x = free_far()
    md = MD.Model(P, "free", "mcqdc")
    F = np.array([0.02, 0.0, -0.01, 2.0, 0.0, md.m * G + 1.0])   # torque [N m], force [N] for one step
    md.w_ext = F
    x1 = md.step(MD.augment(P, "free", x), None, q_cmd=x[:NU])
    dnu = x1[-6:] - np.r_[0, 0, 0, 0, 0, 0]
    expect = np.r_[F[:3] / C.object_inertia(P)[1], (F[3:] - [0, 0, md.m * G]) / md.m] * md.h
    record("T7 impulse response (impulse = F h)", np.abs(dnu - expect).max() < 1e-6, err=float(np.abs(dnu - expect).max()))


# ----------------------------------------------------------------------------- tests 8, 10, 11 (contact)
def settled(system, gap):
    P = C.problem(system)
    xg = C.grasp_state(P, gap)
    rig = C.DrakeRig(P)
    xs, res = C.settle(rig, P.x0, xg[:NU], T=0.5)
    return P, xs, xg[:NU]


def test8_resting_contact():
    """Settled Drake grasp, command held, object at rest: MCQDC and CQDC drift, penetration, kinetic energy."""
    res = {}
    for system, gap in (("free", -0.0015), ("rotz", -0.001)):
        P, xs, qc = settled(system, gap)
        for kind in ("cqdc", "mcqdc"):
            md = MD.Model(P, system, kind, damping=0.0 if C.is_free(system) else P.cfg["hinge_damping"])
            X = md.rollout_cmd(MD.augment(P, system, xs), [qc] * 30)
            rot, tr = C.obj_disp(system, X[-1], X[0])
            _, _, _, cl = md.step(X[-1], None, grad=True, contacts=True, q_cmd=qc)
            KE = [0.5 * xx[md.nq:] @ md.M_u(xx) @ xx[md.nq:] for xx in X]
            res[f"{system},{kind}"] = dict(rot_drift_deg=float(np.degrees(np.linalg.norm(rot))),
                                           trans_drift_mm=float(1e3 * np.linalg.norm(tr)),
                                           min_phi_mm=float(1e3 * min(c["phi"] for c in cl)),
                                           KE_max=float(max(KE)), KE_end=float(KE[-1]))
    for k, v in res.items():
        print("     ", k, {a: round(c, 5) for a, c in v.items()})
    ok = all(v["KE_end"] < 1e-4 for v in res.values())
    record("T8 sustained resting contact (3 s)", ok, **{f"drift_mm[{k}]": v["trans_drift_mm"] for k, v in res.items()})
    OUT["T8 sustained resting contact (3 s)"]["table"] = res


def test10_high_damping_limit():
    """RotZ, nominal hinge damping b = 0.5: chi = b h / I = 781; MCQDC must reproduce CQDC (relative difference
    <= I / (I + h b) ~ 1e-3) along a CI-MPC-like rotation command and for any initial velocity."""
    P = C.problem("rotz")
    I = C.object_inertia(P)[1][2]
    cq = MD.Model(P, "rotz", "cqdc")
    mm = MD.Model(P, "rotz", "mcqdc", damping=0.5)
    rng = np.random.default_rng(0)
    errs = []
    for trial in range(4):
        U = rng.uniform(-0.03, 0.03, (10, NU))
        for w0 in (0.0, 3.0):
            xa = MD.augment(P, "rotz", P.x0, [w0])
            xc = xa.copy()
            for k in range(10):
                xa = mm.step(xa, U[k])
                xc = cq.step(xc, U[k])
            errs.append(abs(xa[NU] - xc[NU]))
    bound = I / (I + 0.1 * 0.5)
    record("T10 high-damping limit (RotZ b=0.5)", max(errs) < 0.01, max_yaw_diff_deg=float(np.degrees(max(errs))),
           retention_I_over_I_plus_hb=float(bound))


def test11_energy():
    """Closed system, command held at the start joints (spring relaxed), gravity cancelled:
    E_k = 1/2 nu'M nu + 1/2 |q_r - q_cmd|_K^2 must not increase when every gap is non-negative (Theorem 2,
    exact SOCP). Two starts: the touching grasp P.x0 (phi >= 0, hypothesis holds) and the Drake-settled grasp
    (phi < 0 by up to ~1 mm: Anitescu's phi/h term pushes the bodies apart -> energy injection, a known
    property of the scheme, reported, not a pass/fail criterion). The smoothed model (kappa) is reported too."""
    res = {}
    P = C.problem("free")
    _, xs, _ = settled("free", -0.0015)
    for start, x_start in (("touching", P.x0), ("settled_penetrating", xs)):
        for exact in (True, False):
            md = MD.Model(P, "free", "mcqdc", exact=exact)
            cancel_gravity(md.m, md)
            for w0 in ([0, 0, 3.0], [2.0, 0, 0], [0, 0, 0]):
                x = MD.augment(P, "free", x_start, np.r_[w0, 0, 0, 0])
                qcmd = x[:NU].copy()
                E = []
                for k in range(21):
                    E.append(0.5 * x[md.nq:] @ md.M_u(x) @ x[md.nq:] + 0.5 * md.Kp * np.sum((x[:NU] - qcmd) ** 2))
                    if k < 20:
                        x = md.step(x, None, q_cmd=qcmd)
                E = np.array(E)
                res[f"{start},exact={exact},w0={w0}"] = dict(E0=float(E[0]), max_increase=float(np.max(np.diff(E))),
                                                             E_end=float(E[-1]))
    for k, v in res.items():
        print("     ", k, {a: f"{c:.3g}" for a, c in v.items()})
    ok = all(v["max_increase"] <= 1e-9 for k, v in res.items() if "touching,exact=True" in k)
    record("T11 energy (no artificial generation, exact SOCP, phi >= 0)", ok,
           worst_increase_exact_touching=max(v["max_increase"] for k, v in res.items() if "touching,exact=True" in k),
           worst_increase_kappa_touching=max(v["max_increase"] for k, v in res.items() if "touching,exact=False" in k),
           worst_increase_exact_penetrating=max(v["max_increase"] for k, v in res.items()
                                                if "penetrating,exact=True" in k))
    OUT["T11 energy (no artificial generation, exact SOCP, phi >= 0)"]["table"] = res


# ----------------------------------------------------------------------------- derivatives (Phase 8)
def fd_jac(md, x, u, eps=1e-6, tangent=True):
    """Central differences of the full step. Quaternion columns: perturb along the 3 tangent directions
    (left-multiplied small rotations) and compare A @ dq; other columns raw."""
    f0 = md.step(x, u)
    cols = []
    for j in range(md.nx):
        if md.free and NU <= j < NU + 4:
            continue
        e = np.zeros(md.nx)
        e[j] = eps
        cols.append(((md.step(x + e, u) - md.step(x - e, u)) / (2 * eps), e / eps))
    if md.free and tangent:
        for a in range(3):
            r = np.zeros(3)
            r[a] = eps
            xp, xm = x.copy(), x.copy()
            dq = C.quat_mul(np.r_[np.cos(eps / 2), np.sin(eps / 2) * np.eye(3)[a]], x[NU:NU + 4])
            dqm = C.quat_mul(np.r_[np.cos(eps / 2), -np.sin(eps / 2) * np.eye(3)[a]], x[NU:NU + 4])
            xp[NU:NU + 4], xm[NU:NU + 4] = dq, dqm
            cols.append(((md.step(xp, u) - md.step(xm, u)) / (2 * eps), (xp - xm) / (2 * eps)))
    Fu = np.array([(md.step(x, u + e) - md.step(x, u - e)) / (2 * eps) for e in eps * np.eye(NU)]).T
    return f0, cols, Fu


def test_derivatives():
    rows = {}
    for system, kinds in (("rotz", ("mcqdc", "cqdc")), ("free", ("mcqdc", "cqdc")), ("free_rod", ("mcqdc",))):
        P = C.problem(system)
        rng = np.random.default_rng(1)
        for kind in kinds:
            md = MD.Model(P, system, kind, damping=0.0 if C.is_free(system) else 5e-4)
            for trial in range(2):
                nu = rng.normal(0, 1.0, md.nvo) * (np.r_[1, 1, 1, 0.05, 0.05, 0.05] if md.free else 1)
                x = MD.augment(P, system, P.x0, nu)
                u = rng.uniform(-0.02, 0.02, NU)
                _, fx, fu = md.step(x, u, grad=True)
                _, cols, Fu = fd_jac(md, x, u)
                num = np.array([c for c, _ in cols]).T
                ana = np.array([fx @ d for _, d in cols]).T
                sc = np.abs(num).max()
                ev = np.abs(ana - num).max() / sc
                # the velocity columns alone (new derivatives)
                vcols = [i for i, (_, d) in enumerate(cols) if np.argmax(np.abs(d)) >= md.nq]
                ev_nu = np.abs(ana[:, vcols] - num[:, vcols]).max() / max(np.abs(num[:, vcols]).max(), 1e-12)
                eu = np.abs(fu - Fu).max() / np.abs(Fu).max()
                d = rng.normal(size=NU)
                dirn = float((fu @ d) @ (Fu @ d) / np.linalg.norm(fu @ d) / np.linalg.norm(Fu @ d))
                rows[f"{system},{kind},{trial}"] = dict(rel_err_fx=float(ev), rel_err_fx_nu_cols=float(ev_nu),
                                                        rel_err_fu=float(eu), cos_dir_fu=dirn,
                                                        cond_fx=float(np.linalg.cond(fx)))
    for k, v in rows.items():
        print("     ", k, {a: f"{c:.2e}" for a, c in v.items()})
    ok = all(v["rel_err_fx_nu_cols"] < 1e-3 for v in rows.values())
    record("D1 analytic Jacobians vs central differences", ok,
           worst_rel_err_fx=max(v["rel_err_fx"] for v in rows.values()),
           worst_rel_err_nu_cols=max(v["rel_err_fx_nu_cols"] for v in rows.values()),
           worst_rel_err_fu=max(v["rel_err_fu"] for v in rows.values()))
    OUT["D1 analytic Jacobians vs central differences"]["table"] = rows


def test9_unilateral_vs_drake():
    """Test 9 (sliding / rolling contact vs fine Drake): from the Gate-1 matched pairs, RotZ sphere and rod with a
    single unilateral finger (the object can slide/roll away from it), b <= 5e-3, nu0 != 0: 1 s yaw error of
    each model vs Drake (1 ms, point contact). Pass if MCQDC (exact) median error < 1 deg on both objects."""
    import pandas as pd
    d = pd.read_csv(os.path.join(C.RESULTS, "pairs_rows.csv"))
    d = d[(d.t == 1.0) & (d.set == "pairs") & (d.contact == "single") & (d.nu0_norm > 0) & (d.damping <= 5e-3)]
    vals = {}
    for s in ("rotz", "rotz_rod"):
        g = d[d.system == s]
        for m in ("cqdc", "mcqdc", "mcqdc_x", "mcqdc_h025"):
            vals[f"median_err_deg[{s},{m}]"] = float(g[f"err_rot_{m}"].median())
        vals[f"median_twin_div_deg[{s}]"] = float(g.div_rot_deg.median())
    ok = all(vals[f"median_err_deg[{s},mcqdc_x]"] < 1.0 for s in ("rotz", "rotz_rod"))
    record("T9 unilateral (sliding/rolling) contact vs fine Drake", ok, **vals)


def test12_timestep_convergence():
    """Test 12: RotZ free decay (hand open), b = 5e-5 (I/b = 1.28 s, transient), w0 = 3 rad/s: yaw at 1 s vs exact
    for h = 0.1 .. 0.0125; BE is first order: error ~ h. Pass if the observed order is in [0.8, 1.2].
    (At b = 5e-4 the decay is complete in 1 s and BE's total displacement sum_k h w0 (1+chi)^-k = w0 I/b is
    exact, so the error there is only the tail and converges faster.)"""
    P, x = rotz_open()
    I, b, w0 = C.object_inertia(P)[1][2], 5e-5, 3.0
    th_exact = w0 * I / b * (1 - np.exp(-b / I * 1.0))
    hs, errs = [0.1, 0.05, 0.025, 0.0125], []
    for h in hs:
        md = MD.Model(P, "rotz", "mcqdc", damping=b, h=h, exact=True)
        X = md.rollout_cmd(MD.augment(P, "rotz", x, [w0]), [x[:NU]] * int(round(1.0 / h)))
        errs.append(abs(X[-1, NU] - x[NU] - th_exact))
    order = float(np.polyfit(np.log(hs), np.log(errs), 1)[0])
    record("T12 timestep convergence (BE first order)", 0.8 <= order <= 1.2, order=order,
           **{f"err_deg[h={h}]": float(np.degrees(e)) for h, e in zip(hs, errs)})


if __name__ == "__main__":
    which = sys.argv[1:] or [n for n in dir() if n.startswith("test")]
    for n in sorted(which):
        globals()[n]()
    path = os.path.join(C.RESULTS, "tests.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.pop("T11 energy (no artificial generation, exact SOCP)", None)   # superseded by the phi >= 0 version
    old.update(OUT)
    C.save_json(path, old)
    print(f"{sum(v['ok'] for v in OUT.values())}/{len(OUT)} passed")
