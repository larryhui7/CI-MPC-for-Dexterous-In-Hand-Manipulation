"""Phase 7: minimal models of the planned internal force and its physical realisation.

(1) qsim probe (the real planning model, Allegro + sphere, gravity off): one step from the initial grasp
    (tip clearance 1 mm by construction of scene.initial_grasp) with the hand command retracted / held / pushed
    by d on the flexion joints, kappa in {30 .. 3000}, Kp in {50 .. 400}, three grasps (x0 of free_z_grasp,
    free_z_index, free_z_thumb). Fit  log F = a + b log gap' + c log kappa + e log Kp  on commands that do not
    penetrate (d <= 0): the central-path law of the log barrier, F gap' ~ C / (kappa h).
(2) 1D two-finger model (closed form, no gravity; Anitescu = exact in 1D): hand spring Kp (u - q) = f, barrier
    central path f s = C / (kappa h), command at clearance delta behind the surface:
        s* = (delta + sqrt(delta^2 + 4 C / (kappa h Kp))) / 2,  f* = C / (kappa h s*)  -> C / (kappa h delta) (stiff)
    exact model (kappa -> inf): f = Kp max(0, d - delta) (no force without commanded penetration).
(3) planar disk against gravity, two antipodal fingers, friction mu: hold iff 2 mu f >= m g. With the relaxed
    hold force f*: the relaxed model 'holds' at zero commanded penetration iff kappa <= kappa* = 2 mu C / (m g h delta).
(4) physical map lambda_phys = A lambda_plan + b of the PT executor, measured in Drake (controller_audit A7 and
    here): constant commanded inward force s per finger at the held grasp -> steady measured normal force.
../.venv/bin/python minimal_models.py
"""
import os

import numpy as np

import ig_core as IG
from ig_core import MH, scene, lab

H = 0.1
GR = ("free_z_grasp", "free_z_index", "free_z_thumb")


def probe():
    rows = []
    base = {i.name: i for i in IG.instances()}
    for gname in GR:
        b = base[gname]
        for kp in (50.0, 100.0, 200.0, 400.0):
            for kap in (30.0, 100.0, 300.0, 1000.0, 3000.0):
                v = IG.variant(b, gravity=(0, 0, 0), kappa=kap, Kp=kp)
                for d in (-0.08, -0.05, -0.03, -0.015, -0.005, 0.0, 0.01, 0.03, 0.06, 0.1):
                    u = np.zeros(IG.NU)
                    for f in range(4):
                        for jj in ((1, 2, 3) if f < 3 else (2, 3)):
                            u[4 * f + jj] = d
                    xn, cl = MH._CCP_STEP(v.P.m, v.x0, u, contacts=True, kappa=kap)
                    ph0, F, _ = lab.finger_contacts(v.cfg, v.x0, cl)
                    ph1, _ = scene.tip_contacts(v.P.s, v.cfg, xn)
                    for f in range(4):
                        rows.append((kp, kap, d, f, ph0[f], ph1[f], np.linalg.norm(F[f]), GR.index(gname)))
    return np.array(rows)


def fit(R, sel):
    m = sel & (R[:, 6] > 0.01) & (R[:, 5] > 1e-5)
    X = np.c_[np.ones(m.sum()), np.log(R[m, 5]), np.log(R[m, 1]), np.log(R[m, 0])]
    y = np.log(R[m, 6])
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    r2 = 1 - np.var(y - X @ c) / np.var(y)
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(500):
        i = rng.integers(0, m.sum(), m.sum())
        bs.append(np.linalg.lstsq(X[i], y[i], rcond=None)[0])
    bs = np.array(bs)
    C = R[m, 6] * R[m, 5] * R[m, 1] * H
    return dict(n=int(m.sum()), coef=c.tolist(), ci_lo=np.percentile(bs, 2.5, 0).tolist(),
                ci_hi=np.percentile(bs, 97.5, 0).tolist(), r2=float(r2), C_median=float(np.median(C)),
                C_iqr=np.percentile(C, [25, 75]).tolist())


def lever2(inst):
    """Per finger n' J J' n at x0 [m^2/rad^2]: Cartesian normal stiffness of a joint-space spring Kp is Kp / lever2."""
    S = IG.sim.build(inst.P)
    IG.sim.set_x(S, inst.x0)
    return np.array([g["n"] @ g["J"] @ g["J"].T @ g["n"] for g in IG.sim.tip_geometry(S, inst.cfg, inst.x0)])


def one_d(C, kappa, k_cart, delta):
    """Finger (Cartesian normal stiffness k_cart) commanded at clearance delta; barrier f s = C / (kappa h)."""
    s = (delta + np.sqrt(delta ** 2 + 4 * C / (kappa * H * k_cart))) / 2
    return C / (kappa * H * s), s


def transmission(levels=(0.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0)):
    """Drake, gravity OFF (no net-wrench requirement): constant inward command s per finger at the held grasp,
    steady measured normal force (0.3-0.5 s) -> slope A and offset b per finger by least squares."""
    import executor as E
    b = [i for i in IG.instances() if i.name == "free_z_grasp"][0]
    X = np.repeat(b.x0[None], IG.N + 1, 0)
    xs, ys = [], []
    for s in levels:
        def pol(ctx, s=s):
            return np.array([-s * g["n"] for g in ctx.meas.geo])
        e = E.execute(b, X, np.zeros((IG.N, 4, 3)), policy=pol, hold=0, keep_log=True, gravity=(0, 0, 0))
        Fm, nr = e["log"]["F_meas"][30:50], e["log"]["n"][30:50]
        Fn = -np.einsum("tfi,tfi->tf", Fm, nr).mean(0)
        xs.append(s)
        ys.append(Fn)
    xs, ys = np.array(xs), np.array(ys)
    fits = [np.polyfit(xs, ys[:, f], 1).tolist() for f in range(4)]
    return dict(levels=xs.tolist(), Fn=ys.tolist(), fit_slope_offset=fits)


def main():
    lines = []
    R = probe()
    np.save(os.path.join(IG.RES, "minimal_probe.npy"), R)
    out = {}
    for tag, sel in (("no_penetration", R[:, 2] <= 0), ("retracted", R[:, 2] < 0), ("penetrating", R[:, 2] > 0)):
        out[tag] = fit(R, sel)
        f = out[tag]
        lines.append(f"(1) {tag:15s} n {f['n']}: log F = {f['coef'][0]:+.2f} {f['coef'][1]:+.2f} [{f['ci_lo'][1]:+.2f},{f['ci_hi'][1]:+.2f}] log gap' "
                     f"{f['coef'][2]:+.2f} [{f['ci_lo'][2]:+.2f},{f['ci_hi'][2]:+.2f}] log kappa {f['coef'][3]:+.2f} "
                     f"[{f['ci_lo'][3]:+.2f},{f['ci_hi'][3]:+.2f}] log Kp; R2 {f['r2']:.3f}; F gap' kappa h median {f['C_median']:.3f}")
    hold = {}
    for gi, g in enumerate(GR):
        for kp in (50.0, 100.0, 200.0, 400.0):
            hold[(g, kp)] = [float(R[(R[:, 0] == kp) & (R[:, 1] == k) & (R[:, 2] == 0) & (R[:, 7] == gi)][:, 6].sum())
                             for k in (30.0, 100.0, 300.0, 1000.0, 3000.0)]
            lines.append(f"(1) {g:13s} hold command (d = 0), Kp {kp:g}: total planned force (all links) vs kappa 30/100/300/1000/3000: "
                         + " ".join(f"{v:.1f}" for v in hold[(g, kp)]) + " N")
    hold = {k[1]: v for k, v in hold.items() if k[0] == "free_z_grasp"}
    out["hold"] = hold
    C = out["no_penetration"]["C_median"]
    base = {i.name: i for i in IG.instances()}
    L2 = lever2(base["free_z_grasp"])
    out["lever2"] = L2.tolist()
    tab, err = [], []
    for kp in (50.0, 100.0, 200.0, 400.0):
        pred = [float(sum(one_d(C, kap, kp / l2, 1e-3)[0] for l2 in L2)) for kap in (30.0, 100.0, 300.0, 1000.0, 3000.0)]
        tab.append(pred)
        err += [np.log(p_ / m_) for p_, m_ in zip(pred, hold[kp])]
        lines.append(f"(2) 1D closed form (k = Kp / n'JJ'n, delta 1 mm, C {C:.3f}), Kp {kp:g}: predicted total squeeze "
                     + " ".join(f"{v:.1f}" for v in pred) + " N  (qsim: " + " ".join(f"{v:.1f}" for v in hold[kp]) + ")")
    out["one_d_pred"] = tab
    out["one_d_log_err"] = dict(mean=float(np.mean(err)), max_abs=float(np.max(np.abs(err))))
    lines.append(f"    lever n'JJ'n per finger {np.round(L2, 4).tolist()} m^2 -> k_cart at Kp 100: {np.round(100 / L2).tolist()} N/m; "
                 f"log(pred / qsim) mean {np.mean(err):+.2f}, max |.| {np.max(np.abs(err)):.2f}")
    for m in (0.1, 0.25, 0.5, 1.0):
        for mu in (0.3, 0.6, 1.0):
            ks = 2 * mu * C / (m * 9.81 * H * 1e-3)
            out[f"kappa_star_m{m}_mu{mu}"] = ks
    lines.append("(3) planar antipodal hold threshold kappa* = 2 mu C / (m g h delta) (delta 1 mm): " + "  ".join(
        f"m {m} mu {mu}: {out[f'kappa_star_m{m}_mu{mu}']:.0f}" for m in (0.1, 1.0) for mu in (0.3, 1.0)))
    tr = transmission()
    out["transmission"] = tr
    lines.append("(4) Drake PT, gravity off, commanded inward s -> measured normal (per finger): " + " | ".join(
        f"s={s:g}: " + " ".join(f"{v:.1f}" for v in fn) for s, fn in zip(tr["levels"], tr["Fn"])))
    lines.append("    per-finger fit  F_meas = A s + b: " + "  ".join(f"A {a:.2f} b {b:+.2f}" for a, b in tr["fit_slope_offset"]))
    IG.dump(os.path.join(IG.RES, "minimal_models.json"), out)
    open(os.path.join(IG.RES, "minimal_models.txt"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
