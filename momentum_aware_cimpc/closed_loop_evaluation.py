"""Phases 11-14: closed-loop CI-MPC in Drake with the CQDC planner (baseline A, unchanged repo pipeline) vs the
momentum-augmented planner (F), identical costs / bounds / iterations / low-level controllers.

Loop (as core/sim.py run): every h = 0.1 s observe the Drake state (positions; the momentum planner also gets
the measured object velocity), solve CI-MPC (warm start = shifted previous plan; the solve takes no simulated
time unless `compute_delay`), then run the low-level controller at 100 Hz on the first plan step, plant at 1 kHz.
Low-level controllers: "contact" (repo contact controller, planned joints + planned forces, tuned Allegro gains)
and "pd" (joint PD to the planned joints only: model-independent, no force reference).

Tasks (RotZ; yaw reference theta_ref(t) from the start yaw):
  track      omega_ref t (0.79 rad/s), 4 s                                 (Experiment H / C)
  fast15/30  1.5 / 3.0 rad/s, 3 s                                           (Experiment F)
  spinstop   90 deg minimum-jerk in 1.5 s, then hold; 3.5 s                 (Experiment A)
  reversal   +0.79 rad/s for 1.5 s, then -0.79 rad/s; 3 s                   (Experiment B)
  catch      start with omega0 = 3 rad/s, hold the start yaw; 2 s           (Experiment D)
  impulse    hold; external torque impulse giving dw = 3 rad/s at t = 0.5 s (20 ms); 2.5 s   (Experiment E)
Planners:
  A    cqdc, damper = repo hinge_damping 0.5 (as the original reproduction; plant damping may differ)
  Ab   cqdc, damper matched to the physical hinge damping (Q_u = b h)
  Q0   physical mass, no momentum: Q_u = I + b h, Gamma = 0   (A->Ab->Q0->F isolates damper, mass, momentum)
  F    mcqdc, kappa 100, physical damping (and inertia)
  Fk   mcqdc, kappa 1000 (less force-at-a-distance; secondary)
  Fv   F + velocity cost w_v |omega - omega_ref|^2 (Phase 10 objective; secondary)
Usage:  closed_loop_evaluation.py run [set]   |   analyze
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
OUT = os.path.join(C.RESULTS, "closed_loop")
TRAJ = os.path.join(C.TRAJ, "closed_loop")
os.makedirs(OUT, exist_ok=True)
os.makedirs(TRAJ, exist_ok=True)
GAINS_ROTZ = json.load(open(os.path.join(C.ROOT, "experiments", "06_low_level_controller", "results",
                                         "tuned_gains.json")))["allegro"]


# ----------------------------------------------------------------------------- tasks
def minjerk(s):
    s = np.clip(s, 0, 1)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def minjerk_d(s):
    s = np.clip(s, 0, 1)
    return 30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4


TASKS = {
    "track": dict(T=4.0, ref=lambda t: 0.79 * t, dref=lambda t: 0.79 + 0 * t),
    "fast15": dict(T=3.0, ref=lambda t: 1.5 * t, dref=lambda t: 1.5 + 0 * t),
    "fast30": dict(T=3.0, ref=lambda t: 3.0 * t, dref=lambda t: 3.0 + 0 * t),
    "spinstop": dict(T=3.5, ref=lambda t: np.pi / 2 * minjerk(t / 1.5), dref=lambda t: np.pi / 2 / 1.5 * minjerk_d(t / 1.5)),
    "reversal": dict(T=3.0, ref=lambda t: 0.79 * np.where(t < 1.5, t, 3.0 - t), dref=lambda t: 0.79 * np.where(t < 1.5, 1.0, -1.0)),
    "catch": dict(T=2.0, ref=lambda t: 0 * t, dref=lambda t: 0 * t, nu0=3.0),
    "impulse": dict(T=2.5, ref=lambda t: 0 * t, dref=lambda t: 0 * t, impulse=(0.5, 0.02, 3.0)),
}


def make_planner(P, system, name, b, kj):
    h = P.cfg["h"]
    if name == "A":
        return dict(kind="cqdc", model=None)
    if name == "Ab":
        return dict(kind="cqdc_model", model=MD.Model(P, system, "cqdc", b_cfg=b))
    if name == "Q0":   # quasi-dynamic with the physical mass in Q (Q_u = I + h b), no momentum term (Gamma = 0)
        return dict(kind="cqdc_model", model=MD.Model(P, system, "qdphys", damping=b,
                                                      **(dict(inertia_scale=kj) if kj != 1.0 else {})))
    ks = dict(inertia_scale=kj) if kj != 1.0 else {}
    if name in ("F", "Fv"):
        return dict(kind="mcqdc", model=MD.Model(P, system, "mcqdc", damping=b, **ks), w_v=1.0 if name == "Fv" else 0.0)
    if name == "Fk":
        return dict(kind="mcqdc", model=MD.Model(P, system, "mcqdc", damping=b, kappa=1000.0, **ks), w_v=0.0)
    raise ValueError(name)


# ----------------------------------------------------------------------------- the loop
def run(spec):
    path = os.path.join(OUT, C.hashed(spec) + ".json")
    if os.path.exists(path):
        return path
    t_wall = time.time()
    system, task, b, planner_name, controller = (spec[k] for k in ("system", "task", "b", "planner", "controller"))
    kj = spec.get("inertia_scale", 1.0)
    try:
        res = _run(spec, system, task, b, planner_name, controller, kj)
    except Exception as ex:  # noqa: BLE001
        res = dict(spec=spec, error=repr(ex)[:300], tb=traceback.format_exc()[-2000:])
    res["wall"] = time.time() - t_wall
    C.save_json(path, res)
    return path


def _run(spec, system, task, b, planner_name, controller, kj):
    P = C.problem(system)
    cfg = P.cfg
    tk = TASKS[task]
    h, N = cfg["h"], cfg["N"]
    steps = int(round(tk["T"] / h))
    true = dict(hinge_damping=b, inertia_scale=kj, pd=controller != "osc")
    if controller == "contact":
        true.update(GAINS_ROTZ["contact"])
    if scene.is_rod(cfg):
        true["rod_shape"] = "spheres"
    S = sim.build(P, true)
    plant, tr = S["plant"], S["tr"]
    obj_v = plant.GetJointByName(scene.OBJECT_JOINT, S["obj"]).velocity_start()
    I_phys = C.object_inertia(P)[1][2] * kj
    n_sub = int(round(h / tr["ctrl_dt"]))
    ctrl = {"pd": sim.ctrl_pd, "contact": sim.ctrl_contact}[controller]
    pl = make_planner(P, system, planner_name, b, kj)
    x0 = P.x0.copy()
    if spec.get("seed"):   # replicate: small random start perturbation (yaw 1 deg, finger joints 5 mrad, 1 sigma)
        rng = np.random.default_rng(int(spec["seed"]))
        x0[NU] += np.radians(1.0) * rng.standard_normal()
        x0[:NU] = np.clip(x0[:NU] + 0.005 * rng.standard_normal(NU), *P.q_lim)
    sim.set_x(S, x0)
    nu0 = tk.get("nu0", 0.0) * spec.get("nu0_sign", 1.0)
    v = plant.GetVelocities(S["pctx"]).copy()
    v[obj_v] = nu0
    plant.SetVelocities(S["pctx"], v)
    th0 = x0[NU]
    q_r_ref = P.x0[:NU]
    U = np.zeros((N, NU))
    state = dict(xi_d=x0[:NU].copy())
    des_port = plant.get_desired_state_input_port(S["hand"])
    act_port = plant.get_actuation_input_port()
    gen_port = plant.get_applied_generalized_force_input_port()
    imp = tk.get("impulse")
    L = {k: [] for k in ("t", "yaw", "omega", "Fn", "tau_cmd")}
    M = {k: [] for k in ("time", "iters", "fail", "pred_yaw1", "pred_omega1", "Fplan")}
    t = 0.0
    L["t"].append(0.0)
    L["yaw"].append(float(sim.get_x(S)[NU]))
    L["omega"].append(float(plant.GetVelocities(S["pctx"])[obj_v]))
    X = None
    for k in range(steps):
        x = sim.get_x(S)
        omega = plant.GetVelocities(S["pctx"])[obj_v]
        tt = h * (k + np.arange(N + 1))
        yref = th0 + tk["ref"](tt)
        cost_pos = mpc.make_costs(cfg, q_r_ref, yref)
        try:
            if pl["kind"] == "cqdc":
                X, U, info = mpc.mpc_solve(P.m, x, U, cost_pos, cfg, P.q_lim,
                                           cfg["max_iter_first"] if k == 0 else cfg["max_iter_mpc"])
                _, cl = ccp.step(P.m, X[0], U[0], contacts=True)
            else:
                md = pl["model"]
                xa = np.r_[x, omega]
                cost = MDDP.augment_cost(cost_pos, md.nq, md.nvo, w_v=pl.get("w_v", 0.0),
                                         nu_ref=tk["dref"](tt)[:, None])
                X, U, info = MDDP.solve(md, xa, U, cost, cfg, P.q_lim,
                                        cfg["max_iter_first"] if k == 0 else cfg["max_iter_mpc"])
                _, _, _, cl = md.step(X[0], U[0], grad=True, contacts=True)
            _, F_p, _ = lab.finger_contacts(cfg, X[0], cl)
            info["fail"] = 0
        except RuntimeError:
            if X is None:
                raise
            X = np.vstack([X[1:], X[-1:]])
            info = dict(time=np.nan, iters=0, fail=1)
        M["time"].append(info["time"])
        M["iters"].append(info["iters"])
        M["fail"].append(info["fail"])
        M["pred_yaw1"].append(float(X[1, NU]))
        M["pred_omega1"].append(float(X[1, -1]) if pl["kind"] != "cqdc" else np.nan)
        M["Fplan"].append(np.linalg.norm(F_p, axis=1).tolist())
        U = mpc.shift(U)
        X_ref = X
        if k == 0:
            state["xi_d"] = X_ref[0, :NU].copy()
        for j in range(n_sub):
            ref = sim.PlanRef(X_ref, F_p, j, n_sub, h)
            meas = sim.Measurement(S, cfg, F_p)
            g = np.zeros(plant.num_velocities())
            if imp is not None and imp[0] <= t < imp[0] + imp[1] - 1e-9:
                g[obj_v] = imp[2] * I_phys / imp[1]
            gen_port.FixValue(S["pctx"], g)
            xd, vd, tau = ctrl(S, cfg, ref, meas, state)
            xd = np.clip(xd, *P.q_lim)
            des_port.FixValue(S["pctx"], np.r_[xd, vd])
            act_port.FixValue(S["pctx"], np.clip(tau, -S["effort"], S["effort"]))
            S["sim"].AdvanceTo(t + tr["ctrl_dt"])
            t += tr["ctrl_dt"]
            L["t"].append(t)
            L["yaw"].append(float(sim.get_x(S)[NU]))
            L["omega"].append(float(plant.GetVelocities(S["pctx"])[obj_v]))
            L["Fn"].append(np.linalg.norm(meas.F, axis=1).tolist())
            L["tau_cmd"].append(float(np.abs(plant.get_net_actuation_output_port().Eval(S["pctx"])).max()))
    out = {k: np.array(v) for k, v in L.items()}
    tl = out["t"]
    yref = th0 + tk["ref"](tl)
    err = out["yaw"] - yref
    met = dict(rms_err_deg=float(np.degrees(np.sqrt(np.mean(err ** 2)))),
               max_err_deg=float(np.degrees(np.abs(err).max())),
               final_err_deg=float(np.degrees(err[-1])),
               final_omega=float(out["omega"][-1]),
               peak_omega=float(np.abs(out["omega"]).max()),
               peak_tau=float(out["tau_cmd"].max()),
               sat_frac=float(np.mean(out["tau_cmd"] >= 0.98 * S["effort"].max())),
               contact_free_frac=float(np.mean(np.all(np.asarray(out["Fn"]) < 0.05, axis=1))),
               mean_Fn_total=float(np.asarray(out["Fn"]).sum(1).mean()),
               solve_med=float(np.nanmedian(M["time"])), solve_p95=float(np.nanpercentile(M["time"], 95)),
               fails=int(np.sum(M["fail"])), iters_mean=float(np.mean(M["iters"])))
    if task == "spinstop":
        hold = tl >= 1.5
        met["overshoot_deg"] = float(np.degrees(max(0.0, (out["yaw"][hold] - th0 - np.pi / 2).max())))
        within = np.abs(err) < np.radians(5)
        bad = np.where(~within & (tl >= 1.5))[0]
        met["settle_s"] = 0.0 if not len(bad) else (float(tl[bad[-1] + 1] - 1.5) if bad[-1] + 1 < len(tl) else np.nan)
    if task in ("catch", "impulse"):
        met["max_excursion_deg"] = float(np.degrees(np.abs(err).max()))
    if task == "reversal":
        met["err_after_reversal_deg"] = float(np.degrees(np.sqrt(np.mean(err[tl > 1.5] ** 2))))
    np.savez_compressed(os.path.join(TRAJ, C.hashed(spec) + ".npz"), t=tl, yaw=out["yaw"], omega=out["omega"],
                        yref=yref, Fn=np.asarray(out["Fn"]), pred_yaw1=np.array(M["pred_yaw1"]),
                        pred_omega1=np.array(M["pred_omega1"]), time=np.array(M["time"]))
    return dict(spec=spec, metrics=met, n_steps=steps)


# ----------------------------------------------------------------------------- experiment sets
def specs(which):
    out = []
    if which in ("main", "all"):
        for system in ("rotz", "rotz_rod"):
            for task in ("track", "spinstop", "reversal", "catch", "impulse", "fast15"):
                for b in (0.5, 5e-3, 5e-4, 5e-5):
                    for planner in ("A", "Ab", "Q0", "F"):
                        for controller in ("contact", "pd"):
                            out.append(dict(system=system, task=task, b=b, planner=planner, controller=controller))
    if which in ("seeds", "all"):        # replicates for paired statistics (RotZ sphere, contact controller)
        for task in ("track", "fast15", "spinstop", "reversal"):
            for b in (0.5, 5e-4, 5e-5):
                for planner in ("A", "Ab", "Q0", "F"):
                    for seed in range(1, 7):
                        out.append(dict(system="rotz", task=task, b=b, planner=planner, controller="contact",
                                        seed=seed))
    if which in ("secondary", "all"):
        for task in ("spinstop", "catch", "impulse", "fast30", "track"):
            for b in (5e-4, 5e-5):
                for planner in ("Fk", "Fv"):
                    out.append(dict(system="rotz", task=task, b=b, planner=planner, controller="contact"))
            for b in (5e-4, 5e-5):
                for planner in ("A", "F"):
                    out.append(dict(system="rotz", task="fast30", b=b, planner=planner, controller="contact"))
        for kj in (10.0, 100.0):
            for task in ("spinstop", "catch", "impulse"):
                for planner in ("A", "F"):
                    out.append(dict(system="rotz", task=task, b=5e-4, planner=planner, controller="contact",
                                    inertia_scale=kj))
    return out


def load():
    import glob
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, "*.json")))]


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "analyze"
    if what == "run":
        sp = specs(sys.argv[2] if len(sys.argv) > 2 else "main")
        todo = [s for s in sp if not os.path.exists(os.path.join(OUT, C.hashed(s) + ".json"))]
        # rods last (slow)
        todo.sort(key=lambda s: (s["system"] != "rotz", s["task"]))
        print(len(sp), "runs,", len(todo), "to do", flush=True)
        t0 = time.time()
        lab.pmap(run, todo, procs=int(os.environ.get("PROCS", 15)))
        print("done", round(time.time() - t0), "s")
    elif what == "pilot":
        s = dict(system=sys.argv[2], task=sys.argv[3], b=float(sys.argv[4]), planner=sys.argv[5],
                 controller=sys.argv[6] if len(sys.argv) > 6 else "contact")
        p = run(s)
        r = json.load(open(p))
        print(r.get("error"), r.get("tb", "")[-800:])
        print(r.get("metrics"), round(r["wall"], 1), "s")
