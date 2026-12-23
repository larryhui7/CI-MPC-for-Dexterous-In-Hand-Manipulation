"""Experiment 0 (Task C) + Experiment 10: does the rotation task REQUIRE a contact change, and what does the
unmodified CI-MPC do on long rotations?

Part 1 (Task C, fixed-contact infeasibility, numerical): rotate the ball by theta about the world z axis
through its centre with every fingertip contact point fixed on the ball (sticking; with point contacts of
sphere tips the finger orientation is free, so this is position IK of the four tip-sphere centres), joints
inside their limits (IK residual < 0.5 mm). Sweep theta in both directions, ball centre at the nominal
position and with any centre offset in a 5 mm grid within +-10 mm (the task's position tolerance).
theta_max = the largest |theta| reachable continuously from 0. Rotation beyond theta_max therefore requires
the contact location on the ball to change (sliding, rolling or release/recontact). This is a numerical
reachability statement for this kinematic model, not a proof for all hands or contact models.

Part 2 (Experiment 10): the unmodified free-sphere CI-MPC (omega_ref 0.29 rad/s, the repo baseline),
closed loop for 22 s (= 365 deg commanded), executed in qsim (planner verification), the exact CQDC
plant, and Drake (contact controller, OSC). Unwrapped rotation; time to 90/180/360 deg; releases (Drake:
F < 0.05 N and gap > 1 mm for 50 ms; qsim: gap > 3 mm and F < 0.5 N); contact-location change on the
ball per finger (object-frame azimuth, unwrapped); joint-limit margin; drops.

  ../.venv/bin/python task_definitions.py
"""
import itertools

import numpy as np
from scipy.optimize import least_squares

import common as C
import drake_exec as D
import lab
import scene
import sim
from common import NU

THETAS = np.radians(np.arange(0, 181, 2.0))


def tip_ik(P, f, target, q_guess):
    s, cfg = P.s, P.cfg
    q_lo, q_hi = scene.joint_limits(s)
    x = P.x0.copy()
    lo, hi = q_lo[4 * f:4 * f + 4], q_hi[4 * f:4 * f + 4]

    def res(q):
        x[4 * f:4 * f + 4] = q
        scene.set_x(s, x)
        return np.asarray(scene.tip_sphere_center(s, f, cfg)).ravel() - target
    sol = least_squares(res, np.clip(q_guess, lo, hi), bounds=(lo, hi), xtol=1e-12, ftol=1e-12, gtol=1e-12)
    return sol.x, float(np.linalg.norm(sol.fun))


def fixed_contact_sweep(P, offset, sign):
    """Continuation in theta from the nominal grasp (x0), contact points fixed on the ball."""
    x0 = P.x0
    c0 = scene.object_center(P.cfg, x0)
    p_c = []
    for f in range(4):
        scene.set_x(P.s, x0)
        p_c.append(np.asarray(scene.tip_sphere_center(P.s, f, P.cfg)).ravel() - c0)
    q = x0[:NU].copy()
    out = dict(theta_max_deg=0.0, limit_finger=None, residual_mm=None, margin_min=None)
    q_lo, q_hi = scene.joint_limits(P.s)
    for th in THETAS[1:]:
        a = sign * th
        Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        ok, worst, res_ = True, None, 0.0
        q_new = q.copy()
        for f in range(4):
            qf, r = tip_ik(P, f, c0 + offset + Rz @ p_c[f], q[4 * f:4 * f + 4])
            q_new[4 * f:4 * f + 4] = qf
            if r > 5e-4:
                ok, worst, res_ = False, f, max(res_, r)
        if not ok:
            out.update(limit_finger=C.FINGERS[worst], residual_mm=1e3 * res_)
            break
        q = q_new
        out["theta_max_deg"] = float(np.degrees(th))
        out["margin_min"] = float(np.min(np.minimum(q - q_lo, q_hi - q) / (q_hi - q_lo)))
    return out


def part1():
    P = C.problem()
    rows = []
    offs = [np.array(o) for o in itertools.product([-0.01, -0.005, 0.0, 0.005, 0.01], repeat=3)]
    for sign in (+1, -1):
        for o in offs:
            r = fixed_contact_sweep(P, o, sign)
            rows.append(dict(sign=sign, offset_mm=(1e3 * o).tolist(), **r))
    return rows


# ------------------------------------------------------------------ part 2
STEPS = 220


def qsim_long(plant, over=None):
    P = C.problem(**(over or {}))
    o = lab.closed_loop(P, STEPS, plant=plant, log_pred=False)
    X, phi, f = o["x"], o["phi_tip"], np.linalg.norm(o["f"], axis=2)
    yaw = np.degrees(o["yaw"] - o["yaw"][0])
    rel = [C.release_events(phi, f, j)["released"] for j in range(4)]
    n_rel = [int(np.sum(np.diff(((phi[:, j] > C.GAP_REL) & (f[:, j] < C.F_REL)).astype(int)) > 0)) for j in range(4)]
    az = np.array([[C.contact_azimuth(P, x, j) for j in range(4)] for x in X])
    daz = np.degrees(np.unwrap(az, axis=0) - az[0])
    lo, hi = P.q_lim
    marg = np.min(np.minimum(X[:, :NU] - lo, hi - X[:, :NU]) / (hi - lo), axis=1)
    pos = 1e3 * np.linalg.norm(X[:, NU + 4:] - X[0, NU + 4:], axis=1)
    return dict(plant=(plant or "qsim") + _tag(over), yaw_deg=yaw.tolist(), rotation_deg=float(yaw[-1]),
                max_rotation_deg=float(yaw.max()), t_reach={a: _t_reach(yaw, a, 0.1) for a in (90, 180, 360)},
                released=rel, n_release_events=n_rel, contact_shift_deg=daz[-1].tolist(),
                contact_shift_maxabs_deg=np.abs(daz).max(0).tolist(), joint_margin_min=float(marg.min()),
                joint_margin_end=float(marg[-1]), pos_dev_max_mm=float(pos.max()), dropped=bool(pos.max() > 30))


def _t_reach(yaw, a, h):
    i = np.nonzero(yaw >= a)[0]
    return float(i[0] * h) if len(i) else None


def _tag(over):
    return "" if not over else "_" + "_".join(f"{k}{v:g}" for k, v in sorted(over.items()))


def drake_long(controller, over=None):
    P = C.problem(**(over or {}))
    true = dict(D.GAINS_FREE[controller])
    o = sim.run(P, controller, steps=STEPS, true=true, replan=True)
    yaw = np.degrees(o["yaw"] - o["yaw"][0])
    xs, Fm, ph = o["ll_x"], np.linalg.norm(o["ll_F"], axis=2), o["ll_phi"]
    ev = []
    for j in range(4):
        run, n, cnt = 0, 0, 0
        for i in range(len(Fm)):
            run = run + 1 if (Fm[i, j] < 0.05 and ph[i, j] > 1e-3) else 0
            if run == 5:
                cnt += 1
        ev.append(cnt)
    X = np.array(o["x"])
    az = np.array([[C.contact_azimuth(P, x, j) for j in range(4)] for x in X])
    daz = np.degrees(np.unwrap(az, axis=0) - az[0])
    lo, hi = P.q_lim
    marg = np.min(np.minimum(X[:, :NU] - lo, hi - X[:, :NU]) / (hi - lo), axis=1)
    pos = 1e3 * np.linalg.norm(X[:, NU + 4:] - X[0, NU + 4:], axis=1)
    return dict(plant=f"drake_{controller}" + _tag(over), yaw_deg=yaw.tolist(), rotation_deg=float(yaw[-1]),
                max_rotation_deg=float(yaw.max()), t_reach={a: _t_reach(yaw, a, 0.1) for a in (90, 180, 360)},
                n_release_events=ev, contact_shift_deg=daz[-1].tolist(),
                contact_shift_maxabs_deg=np.abs(daz).max(0).tolist(), joint_margin_min=float(marg.min()),
                joint_margin_end=float(marg[-1]), pos_dev_max_mm=float(pos.max()), dropped=bool(pos.max() > 30),
                plan_fail=int(np.sum(o["fail"])), solve_ms=float(1e3 * np.nanmean(o["time"])))


def part2_job(spec):
    kind, arg, over = spec
    try:
        return qsim_long(arg, over) if kind == "qsim" else drake_long(arg, over)
    except Exception as ex:          # noqa: BLE001
        return dict(plant=f"{kind}_{arg}", error=repr(ex))


def main():
    r1 = part1()
    nom = [r for r in r1 if r["offset_mm"] == [0.0, 0.0, 0.0]]
    print("Task C: fixed-contact (sticking) rotation about world z, joints within limits")
    for r in nom:
        print(f"  nominal centre, direction {r['sign']:+d}: theta_max {r['theta_max_deg']:.0f} deg "
              f"(limited by {r['limit_finger']}, IK residual {r['residual_mm'] and round(r['residual_mm'], 1)} mm), "
              f"min joint margin {r['margin_min']}")
    for sg in (+1, -1):
        b = max([r for r in r1 if r["sign"] == sg], key=lambda r: r["theta_max_deg"])
        print(f"  best centre offset within +-10 mm, direction {sg:+d}: theta_max {b['theta_max_deg']:.0f} deg at "
              f"offset {b['offset_mm']} mm (limited by {b['limit_finger']})")
    specs = [("qsim", None, None), ("qsim", "exact", None), ("drake", "contact", None), ("drake", "osc", None),
             ("qsim", None, dict(kappa=3000.0)), ("drake", "contact", dict(kappa=3000.0))]
    r2 = lab.pmap(part2_job, specs)
    C.save_json("task_definitions.json", dict(fixed_contact=r1, long_rotation=r2))
    print("\nExperiment 10: unmodified CI-MPC, omega_ref 0.29 rad/s, 22 s (365 deg commanded)")
    for r in r2:
        if "error" in r:
            print(f"  {r['plant']}: ERROR {r['error']}")
            continue
        print(f"  {r['plant']:13s} rotation {r['rotation_deg']:7.1f} (max {r['max_rotation_deg']:6.1f}) deg; "
              f"t(90/180/360) {r['t_reach']}; release events {r['n_release_events']}; contact shift on ball "
              f"[{', '.join(f'{v:+.0f}' for v in r['contact_shift_deg'])}] deg; joint margin min {r['joint_margin_min']:.3f}; "
              f"pos dev max {r['pos_dev_max_mm']:.1f} mm; dropped {r['dropped']}")


if __name__ == "__main__":
    main()
