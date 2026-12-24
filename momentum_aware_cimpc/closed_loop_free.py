"""Phase 11/12 for floating objects: the Free sphere (held by the fingers only), the supported sphere (Jiang et
al.'s "Free" task: sphere on a fixed pad, 1 kg, the case they report as "highly dynamic ... violates the
quasi-dynamic assumption") and the Free rod (non-spherical, gyroscopic terms active in F).

Loop identical to closed_loop_evaluation.py (observe Drake, solve the unchanged Box-DDP, 100 Hz controller,
1 kHz plant); object reference: rotation about world z, position held (repo cost Eqs. 3-5, run_free weights).
Plant object damping beta [1/s]: Drake viscous wrench (beta I, beta m) (0 = none, the Drake default).
Planners: A (repo CQDC, damper b = 0.5 scaling), Q0 (physical mass + beta, no momentum), F (MCQDC, beta),
Fk (F with kappa 1000). Controllers: "contact" and "pd" with the repo's tuned Free gains.
Tasks: track (omega_ref 0.29 rad/s, 6 s), fast (0.8 rad/s, 4 s), catch (start with omega_z = 2 rad/s, hold, 3 s),
impulse (dw_z = 2 rad/s at t = 0.5 s over 20 ms, hold, 3 s), push (lateral dv = 0.1 m/s at 0.5 s, hold, 3 s).
Failure: object centre > 30 mm from its start (dropped / rolled off) -> stop, recorded.
"""
import json
import os
import sys
import time
import traceback

import numpy as np

import common as C
import momentum_ddp as MDDP
import momentum_dynamics as MD

import ccp  # noqa: E402
import lab  # noqa: E402
import mpc  # noqa: E402
import scene  # noqa: E402
import sim  # noqa: E402

NU = C.NU
OUT = os.path.join(C.RESULTS, "closed_loop_free")
TRAJ = os.path.join(C.TRAJ, "closed_loop_free")
os.makedirs(OUT, exist_ok=True)
os.makedirs(TRAJ, exist_ok=True)
GAINS_FREE = {c: v["gains"] for c, v in json.load(open(os.path.join(
    C.ROOT, "experiments", "05_planning_execution_gap", "results", "controller_tracking",
    "tuned_gains_free.json"))).items()}
DROP = 0.03

TASKS = {
    "track": dict(T=6.0, w=0.29),
    "fast": dict(T=4.0, w=0.8),
    "catch": dict(T=3.0, w=0.0, nu0=np.r_[0, 0, 2.0, 0, 0, 0]),
    "impulse": dict(T=3.0, w=0.0, impulse=(0.5, 0.02, np.r_[0, 0, 2.0, 0, 0, 0])),
    "push": dict(T=3.0, w=0.0, impulse=(0.5, 0.02, np.r_[0, 0, 0, 0.1, 0, 0])),
}


def quat_ref(q0, th):
    out = np.zeros((len(th), 4))
    for i, a in enumerate(th):
        out[i] = C.quat_mul(np.r_[np.cos(a / 2), 0, 0, np.sin(a / 2)], q0)
    return out


def make_planner(P, system, name, beta):
    if name == "A":
        return dict(kind="cqdc", model=None)
    if name == "Q0":
        return dict(kind="model", model=MD.Model(P, system, "qdphys", damping=beta))
    if name == "F":
        return dict(kind="model", model=MD.Model(P, system, "mcqdc", damping=beta))
    if name == "Fk":
        return dict(kind="model", model=MD.Model(P, system, "mcqdc", damping=beta, kappa=1000.0))
    raise ValueError(name)


def run(spec):
    path = os.path.join(OUT, C.hashed(spec) + ".json")
    if os.path.exists(path):
        return path
    t_wall = time.time()
    try:
        res = _run(spec)
    except Exception as ex:  # noqa: BLE001
        res = dict(spec=spec, error=repr(ex)[:300], tb=traceback.format_exc()[-2000:])
    res["wall"] = time.time() - t_wall
    C.save_json(path, res)
    return path


def _run(spec):
    system, task, beta, planner_name, controller = (spec[k] for k in ("system", "task", "beta", "planner",
                                                                      "controller"))
    P = C.problem(system)
    cfg = P.cfg
    tk = TASKS[task]
    h, N = cfg["h"], cfg["N"]
    steps = int(round(tk["T"] / h))
    m, I = C.object_inertia(P)
    true = dict(pd=True, **GAINS_FREE[controller])
    if beta > 0:
        true["object_damping"] = (beta * I[0], beta * m)
    if scene.is_rod(cfg):
        true["rod_shape"] = "spheres"
    S = sim.build(P, true)
    plant, tr = S["plant"], S["tr"]
    body = plant.GetBodyByName("object", S["obj"])
    iv = body.floating_velocities_start_in_v()
    n_sub = int(round(h / tr["ctrl_dt"]))
    ctrl = {"pd": sim.ctrl_pd, "contact": sim.ctrl_contact}[controller]
    pl = make_planner(P, system, planner_name, beta)
    x0 = P.x0.copy()
    if spec.get("seed"):
        rng = np.random.default_rng(int(spec["seed"]))
        x0[:NU] = np.clip(x0[:NU] + 0.005 * rng.standard_normal(NU), *P.q_lim)
        a = np.radians(1.0) * rng.standard_normal()
        x0[NU:NU + 4] = C.quat_mul(np.r_[np.cos(a / 2), 0, 0, np.sin(a / 2)], x0[NU:NU + 4])
    sim.set_x(S, x0)
    v = plant.GetVelocities(S["pctx"]).copy()
    v[iv:iv + 6] = tk.get("nu0", np.zeros(6))
    plant.SetVelocities(S["pctx"], v)
    q0, p0 = x0[NU:NU + 4].copy(), x0[NU + 4:NU + 7].copy()
    q_r_ref = P.x0[:NU]
    U = np.zeros((N, NU))
    state = dict(xi_d=x0[:NU].copy())
    des_port = plant.get_desired_state_input_port(S["hand"])
    act_port = plant.get_actuation_input_port()
    gen_port = plant.get_applied_generalized_force_input_port()
    imp = tk.get("impulse")
    Mdiag = np.r_[I, [m] * 3]

    def nu_now():
        return plant.GetVelocities(S["pctx"])[iv:iv + 6].copy()

    L = {k: [] for k in ("t", "x", "nu", "Fn", "tau")}
    Mlog = {k: [] for k in ("time", "iters", "fail", "pred_q1")}
    t = 0.0
    L["t"].append(0.0)
    L["x"].append(sim.get_x(S)[NU:])
    L["nu"].append(nu_now())
    X, dropped = None, False
    for k in range(steps):
        x = sim.get_x(S)
        tt = h * (k + np.arange(N + 1))
        ref = np.c_[quat_ref(q0, tk["w"] * tt), np.tile(p0, (N + 1, 1))]
        cost_pos = mpc.make_costs(cfg, q_r_ref, ref)
        it = cfg["max_iter_first"] if k == 0 else cfg["max_iter_mpc"]
        try:
            if pl["kind"] == "cqdc":
                X, U, info = mpc.mpc_solve(P.m, x, U, cost_pos, cfg, P.q_lim, it)
                _, cl = ccp.step(P.m, X[0], U[0], contacts=True)
            else:
                md = pl["model"]
                cost = MDDP.augment_cost(cost_pos, md.nq, md.nvo)
                X, U, info = MDDP.solve(md, np.r_[x, nu_now()], U, cost, cfg, P.q_lim, it)
                _, _, _, cl = md.step(X[0], U[0], grad=True, contacts=True)
            _, F_p, _ = lab.finger_contacts(cfg, X[0], cl)
            info["fail"] = 0
        except RuntimeError:
            if X is None:
                raise
            X = np.vstack([X[1:], X[-1:]])
            info = dict(time=np.nan, iters=0, fail=1)
        Mlog["time"].append(info["time"])
        Mlog["iters"].append(info["iters"])
        Mlog["fail"].append(info["fail"])
        Mlog["pred_q1"].append(X[1, NU:NU + 7].tolist())
        U = mpc.shift(U)
        if k == 0:
            state["xi_d"] = X[0, :NU].copy()
        for j in range(n_sub):
            r = sim.PlanRef(X, F_p, j, n_sub, h)
            meas = sim.Measurement(S, cfg, F_p)
            g = np.zeros(plant.num_velocities())
            if imp is not None and imp[0] <= t < imp[0] + imp[1] - 1e-9:
                g[iv:iv + 6] = imp[2] * Mdiag / imp[1]
            gen_port.FixValue(S["pctx"], g)
            xd, vd, tau = ctrl(S, cfg, r, meas, state)
            des_port.FixValue(S["pctx"], np.r_[np.clip(xd, *P.q_lim), vd])
            act_port.FixValue(S["pctx"], np.clip(tau, -S["effort"], S["effort"]))
            S["sim"].AdvanceTo(t + tr["ctrl_dt"])
            t += tr["ctrl_dt"]
            xo = sim.get_x(S)[NU:]
            L["t"].append(t)
            L["x"].append(xo)
            L["nu"].append(nu_now())
            L["Fn"].append(np.linalg.norm(meas.F, axis=1).tolist())
            L["tau"].append(float(np.abs(plant.get_net_actuation_output_port().Eval(S["pctx"])).max()))
        if np.linalg.norm(sim.get_x(S)[NU + 4:NU + 7] - p0) > DROP:
            dropped = True
            break
    tl = np.array(L["t"])
    xo = np.array(L["x"])
    nu = np.array(L["nu"])
    Fn = np.array(L["Fn"])
    th = lab.yaw(cfg, np.c_[np.zeros((len(xo), NU)), xo])
    th_ref = tk["w"] * tl + lab.yaw(cfg, np.r_[np.zeros(NU), q0, p0][None])[0]
    qref = quat_ref(q0, tk["w"] * tl)
    ang = np.array([np.linalg.norm(C.quat_err(a, b)) for a, b in zip(xo[:, :4], qref)])
    pos = np.linalg.norm(xo[:, 4:] - p0, axis=1)
    met = dict(dropped=dropped, t_end=float(tl[-1]),
               rms_yaw_err_deg=float(np.degrees(np.sqrt(np.mean((th - th_ref) ** 2)))),
               final_yaw_err_deg=float(np.degrees(th[-1] - th_ref[-1])),
               rms_orient_err_deg=float(np.degrees(np.sqrt(np.mean(ang ** 2)))),
               max_orient_err_deg=float(np.degrees(ang.max())),
               rms_pos_err_mm=float(1e3 * np.sqrt(np.mean(pos ** 2))), max_pos_err_mm=float(1e3 * pos.max()),
               yaw_total_deg=float(np.degrees(th[-1] - th[0])),
               peak_omega=float(np.linalg.norm(nu[:, :3], axis=1).max()),
               peak_tau=float(np.max(L["tau"])), sat_frac=float(np.mean(np.array(L["tau"]) >= 0.98 * S["effort"].max())),
               mean_Fn_total=float(Fn.sum(1).mean()), no_contact_frac=float(np.mean(np.all(Fn < 0.05, axis=1))),
               solve_med=float(np.nanmedian(Mlog["time"])), solve_p95=float(np.nanpercentile(Mlog["time"], 95)),
               fails=int(np.sum(Mlog["fail"])), iters_mean=float(np.mean(Mlog["iters"])))
    np.savez_compressed(os.path.join(TRAJ, C.hashed(spec) + ".npz"), t=tl[::10], x=xo[::10], nu=nu[::10],
                        Fn=Fn[::10], pred_q1=np.array(Mlog["pred_q1"]), time=np.array(Mlog["time"]))
    return dict(spec=spec, metrics=met, n_steps=k + 1)


def specs(which="main"):
    out = []
    if which in ("main", "all"):
        for system in ("supported", "free"):
            for task in ("track", "fast", "catch", "impulse", "push"):
                for beta in (0.0, 1.0):
                    for planner in ("A", "Q0", "F"):
                        for controller in ("contact", "pd"):
                            out.append(dict(system=system, task=task, beta=beta, planner=planner,
                                            controller=controller))
    if which in ("rod", "all"):
        for task in ("track", "catch", "impulse"):
            for planner in ("A", "Q0", "F"):
                out.append(dict(system="free_rod", task=task, beta=0.0, planner=planner, controller="contact"))
    if which in ("seeds", "all"):
        for system in ("supported", "free"):
            for task in ("track", "fast"):
                for planner in ("A", "Q0", "F"):
                    for seed in range(1, 5):
                        out.append(dict(system=system, task=task, beta=0.0, planner=planner, controller="contact",
                                        seed=seed))
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    if what == "run":
        sp = specs(sys.argv[2] if len(sys.argv) > 2 else "main")
        todo = [s for s in sp if not os.path.exists(os.path.join(OUT, C.hashed(s) + ".json"))]
        print(len(sp), "runs,", len(todo), "to do", flush=True)
        t0 = time.time()
        lab.pmap(run, todo, procs=int(os.environ.get("PROCS", 15)))
        print("done", round(time.time() - t0), "s")
    elif what == "pilot":
        s = dict(system=sys.argv[2], task=sys.argv[3], beta=float(sys.argv[4]), planner=sys.argv[5],
                 controller=sys.argv[6] if len(sys.argv) > 6 else "contact")
        r = json.load(open(run(s)))
        print(r.get("error"), r.get("tb", "")[-1500:])
        print(r.get("metrics"), round(r["wall"], 1), "s")
