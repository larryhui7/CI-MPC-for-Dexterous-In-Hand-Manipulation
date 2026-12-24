"""Phase 6: baseline preservation on Task B and a non-spherical object, closed loop in Drake.

Task B: continuous rotation of the free sphere about world z, omega_ref 0.29 rad/s, 22 s (365 deg commanded), the
unmodified repo objective, re-planning every 0.1 s (20 DDP iterations, warm start), Drake plant + contact
controller (free gains). Previous study: kappa 100 completes ~365 deg by sliding; kappa 3000 drops the ball at ~95 deg.
Rod: horizontal rod (140 mm, r 20 mm, 0.1 kg) on a vertical hinge (system rotz), 80 steps (8 s), Drake contact
controller with the repo's hinge gains (experiments/10_rod_rotation), where the unmodified planner reached 45 %.

Variants = forward/backward models of phase5_ddp.VARIANTS (B0, B1, F1, F2, F3, F4).

  ../.venv/bin/python phase6_tasks.py
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "contact_discovery_diagnosis"))
import common as C  # noqa: E402
import lab  # noqa: E402
import sim  # noqa: E402
import task_definitions as TD  # noqa: E402

sys.path.insert(0, HERE)
import forward  # noqa: E402
import phase5_ddp as F5  # noqa: E402

OUT = os.path.join(HERE, "results", "phase6")
os.makedirs(OUT, exist_ok=True)
ROD = dict(object="rod", rod_radius=0.02, obj_mass=0.1, rod_axis="y", rod_length=0.14,
           rod_grasp_s=[0.04, 0.0, -0.04, 0.0], finger_azimuth=np.radians([180.0, 180.0, 180.0, 0.0]))
ROD_GAINS = json.load(open(os.path.join(ROOT, "experiments", "06_low_level_controller", "results",
                                        "tuned_gains.json")))["allegro"]["contact"]
VARS = ["B0", "B1", "F1", "F2", "F3", "F4"]
# global knobs for the Pareto comparison (Task B only): h 0.05 with the previous study's consistent rescaling
# (N 20 = same 1 s horizon, u_max 0.1, stage weights x0.5, W_u x2, terminal unchanged), and planner Kp 30
KNOBS = dict(H0=dict(h=0.05), H1=dict(h=0.05, kappa=3000.0), K0=dict(Kp=30.0), K1=dict(Kp=30.0, kappa=3000.0))


def rescaled_solver(cfg, x0):
    """sim.run solver hook for h != 0.1: discretization_analysis.scaled_cost, with the rotation reference
    offset to absolute time k h (k = replan index)."""
    import mpc
    h, N, NU = cfg["h"], cfg["N"], C.NU
    s = h / 0.1
    W_o, W_r, W_u = np.asarray(cfg["w_obj"], float), cfg["w_posture"], cfg["w_u"] * 0.1 / h
    W_rf = W_r * cfg["w_posture_terminal_scale"]
    st = dict(k=0)

    def solver(P_, x, U_init, cost_unused, iters):
        ref = lab.q_o_ref(cfg, x0, h * (st["k"] + np.arange(N + 1)))
        q_r = x0[:NU]

        def stage(xx, u, i, terminal=False):
            e_r, e_o = xx[:NU] - q_r, xx[NU:] - ref[i]
            wo, wr = (W_o, W_rf) if terminal else (s * W_o, s * W_r)
            l = e_o @ (wo * e_o) + wr * e_r @ e_r
            l_x = np.concatenate([2 * wr * e_r, 2 * wo * e_o])
            l_xx = np.diag(np.concatenate([2 * wr * np.ones(NU), 2 * wo * np.ones(len(e_o))]))
            if terminal:
                return l, l_x, l_xx
            return l + W_u * u @ u, l_x, l_xx, 2 * W_u * u, 2 * W_u * np.eye(NU)
        st["k"] += 1
        return mpc.mpc_solve(P_.m, x, U_init, stage, P_.cfg, P_.q_lim, iters)
    return solver


def taskB_knob(kn):
    over = KNOBS[kn]
    h = over.get("h", 0.1)
    extra = dict(N=int(round(1.0 / h)), u_max=0.2 * h / 0.1) if h != 0.1 else {}
    P = C.problem(**over, **extra)
    steps = int(round(22.0 / h))
    true = dict(TD.D.GAINS_FREE["contact"])          # h 0.05 is a multiple of ctrl_dt 0.01
    t = time.perf_counter()
    o = sim.run(P, "contact", steps=steps, true=true, replan=True,
                solver=rescaled_solver(P.cfg, P.x0) if h != 0.1 else None)
    yaw = np.degrees(np.asarray(o["yaw"]) - o["yaw"][0])
    X = np.array(o["x"])
    pos = 1e3 * np.linalg.norm(X[:, C.NU + 4:] - X[0, C.NU + 4:], axis=1)
    return dict(rotation_deg=float(yaw[-1]), max_rotation_deg=float(yaw.max()), dropped=bool(pos.max() > 30),
                t_reach={a: TD._t_reach(yaw, a, h) for a in (90, 180, 360)}, n_release_events=None,
                plan_fail=int(np.sum(o["fail"])), solve_ms=float(1e3 * np.nanmean(o["time"])),
                wall_s=time.perf_counter() - t)


def taskB(vn):
    kappa, spec, _ = F5.VARIANTS[vn]
    over = dict(kappa=kappa) if kappa != 100.0 else None
    P = C.problem(**(over or {}))
    t = time.perf_counter()
    with forward.use_forward(P, spec):
        r = TD.drake_long("contact", over)
    r["wall_s"] = time.perf_counter() - t
    return r


def rod(vn):
    kappa, spec, _ = F5.VARIANTS[vn]
    P = lab.setup(lab.make_cfg("rotz", "allegro", kappa=kappa, **ROD))
    t = time.perf_counter()
    with forward.use_forward(P, spec):
        o = sim.run(P, "contact", 80, true=ROD_GAINS)
    yaw = np.degrees(np.asarray(o["yaw"]) - o["yaw"][0])
    cmd = np.degrees(P.cfg["omega_ref"] * 8.0)
    phi, F = np.asarray(o["ll_phi"]), np.linalg.norm(o["ll_F"], axis=-1)
    rel = 0
    for f in range(phi.shape[1]):
        run = 0
        for i in range(len(phi)):
            run = run + 1 if (phi[i, f] > 0.003 and F[i, f] < 0.5) else 0
            rel += run == 10          # >= 0.1 s at 100 Hz
    return dict(rotation_deg=float(yaw[-1]), commanded_deg=float(cmd), share=float(yaw[-1] / cmd),
                real_releases=int(rel), plan_fail=int(np.sum(o["fail"])), solve_ms=float(1e3 * np.nanmean(o["time"])),
                wall_s=time.perf_counter() - t)


def job(spec):
    task, vn = spec
    path = os.path.join(OUT, f"{task}_{vn}.json")
    if os.path.exists(path):
        return json.load(open(path))
    try:
        r = (taskB_knob(vn) if vn in KNOBS else taskB(vn)) if task == "B" else rod(vn)
    except Exception as ex:      # noqa: BLE001
        r = dict(error=repr(ex)[:300])
    r.update(task=task, variant=vn)
    json.dump(r, open(path, "w"), default=float)
    return r


def main():
    tasks = sys.argv[1:] or ["B", "rod"]
    jobs = [(t, v) for t in tasks for v in VARS] + ([("B", k) for k in KNOBS] if "B" in tasks else [])
    res = lab.pmap(job, jobs)
    for r in res:
        if "error" in r:
            print(r["task"], r["variant"], "ERROR", r["error"])
        elif r["task"] == "B":
            print(f"Task B {r['variant']:3s}: rotation {r['rotation_deg']:7.1f} (max {r['max_rotation_deg']:6.1f}) deg | "
                  f"dropped {r['dropped']} | t(90/180/360) {r['t_reach']} | releases {r['n_release_events']} | "
                  f"plan fails {r['plan_fail']} | solve {r['solve_ms']:.0f} ms/step | wall {r['wall_s'] / 60:.0f} min")
        else:
            print(f"Rod    {r['variant']:3s}: rotation {r['rotation_deg']:7.1f} / {r['commanded_deg']:.0f} deg ({100 * r['share']:.0f} %) | "
                  f"real releases {r['real_releases']} | plan fails {r['plan_fail']} | solve {r['solve_ms']:.0f} ms/step")


if __name__ == "__main__":
    main()
