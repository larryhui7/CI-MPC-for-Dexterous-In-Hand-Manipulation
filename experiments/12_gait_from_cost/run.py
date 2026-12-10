"""12 Gait from the cost: why the hinge gaits and the free sphere doesn't.

Question  The CI-MPC cost (Eqs. 3-5) has no contact term: C_o tracks the object,
          C_r pulls the hand toward its grasp posture, C_u penalizes motion. How does a
          finger gait come out of it, and why does a gait show up on the hinge but not on
          the free sphere?
Hypothesis H1 (geometry, both systems): C_o makes the fingers turn with the object, which
          drives the joints away from q_r,ref; C_r grows and pulls each finger back; going
          back in contact would drag the object backwards (C_o), so the return stroke lifts
          off. H2 (force, differs): on the hinge the hinge carries the ball, so a finger's
          contact is only needed while it pushes, and removing it costs ~nothing; on the free
          sphere every finger carries part of the weight and the squeeze, so removing its
          contact costs C_o (the ball moves), and the optimum keeps it loaded, which at
          kappa = 100 it can do across a gap.
Design    Allegro, kappa 100, N 10, W_r 0.1, 8 s. Hinge vs free sphere at the same task
          speed and input bound (0.29 rad/s, u_max 0.2: the free baseline) and at the hinge
          baseline (0.79 rad/s, u_max 0.05). Each executed in the planning model and the
          exact (unsmoothed) quasi-dynamic plant, and in Drake physics (contact controller
          and OSC; hinge gains from 06, free gains from 05).
          Ghost-finger test (planning-model runs): at every 2nd MPC step, re-solve the
          horizon (50 DDP iterations) in the normal model and in a model where finger j has
          no collision geometry (it can't touch the object for the next 1 s). dJ_j =
          J_ghost - J_full is what the cost loses without finger j's contact, split into
          C_o (rotation / position), C_r and C_u.
Metrics   gap lift-off: fingertip gap > 3 mm (onset); real release: gap > 3 mm and force
          < 0.5 N (quasi-dynamic plants: one 0.1 s step; Drake: >= 0.1 s, as free_physics.py).

  .venv/bin/python experiments/12_gait_from_cost/run.py loop      # planning + exact runs
  .venv/bin/python experiments/12_gait_from_cost/run.py ghost     # counterfactual re-solves
  .venv/bin/python experiments/12_gait_from_cost/run.py physics   # Drake runs
  .venv/bin/python experiments/12_gait_from_cost/run.py report    # tables + figure
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "core"))
import numpy as np

import ccp
import lab
import mpc
import scene

# ============================ PARAMETERS =====================================
HAND = "allegro"
STEPS = 80                                    # 8 s
CASES = {                                     # name -> (system, overrides)
    "hinge_slow": ("rotz", dict(omega_ref=0.29, u_max=0.2)),
    "free_slow": ("free", dict()),            # free baseline: 0.29 rad/s, u_max 0.2
    "hinge_fast": ("rotz", dict()),           # hinge baseline: 0.79 rad/s, u_max 0.05
    "free_fast": ("free", dict(omega_ref=0.79, u_max=0.05)),
}
PLANTS = ["model", "exact"]
CTRLS = ["contact", "osc"]
GAP, F_OFF = 0.003, 0.5                       # lift-off gap [m]; released below this force [N]
GHOST_EVERY, GHOST_ITERS = 2, 50
GAINS_HINGE = json.load(open(os.path.join(HERE, "..", "06_low_level_controller", "results",
                                          "tuned_gains.json")))[HAND]
GAINS_FREE = {c: v["gains"] for c, v in json.load(open(os.path.join(
    HERE, "..", "05_planning_execution_gap", "results", "controller_tracking",
    "tuned_gains_free.json"))).items()}
# =============================================================================
OUT = lab.results_dir(__file__)


def cfg_of(case, **extra):
    system, over = CASES[case]
    return lab.make_cfg(system, HAND, **over, **extra)


def loop_path(case, plant):
    return os.path.join(OUT, f"loop_{case}_{plant}.npz")


# ------------------------------ closed loop (quasi-dynamic) ------------------
def loop_job(args):
    case, plant = args
    P = lab.setup(cfg_of(case))
    try:
        log = lab.closed_loop(P, STEPS, plant=None if plant == "model" else "exact")
    except RuntimeError as e:
        np.savez(loop_path(case, plant), error=str(e)[:200])
        print("error", case, plant, str(e)[:80], flush=True)
        return
    keep = {k: v for k, v in log.items() if k != "reason"}
    np.savez(loop_path(case, plant), x0=P.x0, **keep)
    print("done", case, plant, flush=True)


def onsets(mask):
    """Number of 0 -> 1 transitions (a run already on at t = 0 is not counted)."""
    m = np.asarray(mask, int)
    return int((np.diff(m) > 0).sum())


def loop_metrics(case, plant):
    o = dict(np.load(loop_path(case, plant), allow_pickle=True))
    if "error" in o:
        return dict(case=case, plant=plant, error=str(o["error"]))
    cfg = cfg_of(case)
    gap, F = o["phi_tip"], np.linalg.norm(o["f"], axis=-1)       # (K, nf)
    lift, off = gap > GAP, (gap > GAP) & (F < F_OFF)
    th, ref = o["yaw"], o["yaw_ref"]
    row = dict(case=case, plant=plant, system=CASES[case][0], omega_ref=cfg["omega_ref"],
               u_max=cfg["u_max"], rotation_ratio=round(float((th[-1] - th[0]) / (ref[-1] - ref[0])), 3),
               liftoffs_per_finger=[onsets(lift[:, j]) for j in range(gap.shape[1])],
               releases_per_finger=[onsets(off[:, j]) for j in range(gap.shape[1])],
               liftoff_frac=round(float(lift.mean()), 3),
               min_force_N=round(float(F[1:].min()), 2),
               median_force_lifted_N=round(float(np.median(F[lift])), 2) if lift.any() else None,
               max_gap_mm=round(1e3 * float(gap.max()), 1))
    if scene.is_free(cfg):
        c = np.array([scene.object_center(cfg, x) for x in o["x"]])
        row["max_drift_mm"] = round(1e3 * float(np.linalg.norm(c - c[0], axis=1).max()), 1)
    return row


# ------------------------------ ghost-finger counterfactual ------------------
def terms(cfg, X, U, k, x0):
    """Horizon cost split: C_o rotation part, C_o position part, C_r, C_u (Eqs. 3-5)."""
    nu, N = scene.NU, len(U)
    t = cfg["h"] * (k + np.arange(N + 1))
    q_r_ref = x0[:nu]
    ref = np.asarray(lab.q_o_ref(cfg, x0, t), float).reshape(N + 1, -1)
    e = X[:, nu:] - ref
    w = np.broadcast_to(np.asarray(cfg["w_obj"], float), e.shape[1:])
    is_pos = np.zeros(e.shape[1], bool)
    if scene.is_free(cfg):
        is_pos[4:] = True
    Co = (w * e * e)
    w_r = np.full(N + 1, cfg["w_posture"])
    w_r[-1] *= cfg["w_posture_terminal_scale"]
    return dict(C_o_rot=float(Co[:, ~is_pos].sum()), C_o_pos=float(Co[:, is_pos].sum()),
                C_r=float((w_r * ((X[:, :nu] - q_r_ref) ** 2).sum(1)).sum()),
                C_u=float(cfg["w_u"] * (U ** 2).sum()))


def ghost_job(args):
    case, k = args
    o = dict(np.load(loop_path(case, "model"), allow_pickle=True))
    cfg = cfg_of(case)
    P = lab.setup(cfg, x0=o["x0"])
    nu, nf = scene.NU, len(scene.FINGERS)
    x, U_plan = o["x"][k], o["U_pred"][k]
    cost = lab.make_cost(cfg, o["x0"], k)
    rows = []
    X, U, info = mpc.mpc_solve(P.m, x, U_plan, cost, cfg, P.q_lim, GHOST_ITERS)
    full = dict(J=info["costs"][-1], **terms(cfg, X, U, k, o["x0"]))
    gap_now = o["phi_tip"][k]
    F_now = np.linalg.norm(o["f"][k], axis=-1)
    for j in range(nf):
        cg = cfg_of(case, ghost_fingers=(j,))
        mg = ccp.make_model(cg, lab._write_models(cg))
        best = None
        for warm in ("plan", "zero"):
            U0 = U_plan if warm == "plan" else np.zeros_like(U_plan)
            try:
                Xg, Ug, ig = mpc.mpc_solve(mg, x, U0, cost, cfg, P.q_lim, GHOST_ITERS)
            except RuntimeError:
                continue
            if best is None or ig["costs"][-1] < best[2]:
                best = (Xg, Ug, ig["costs"][-1], warm)
        row = dict(case=case, k=k, finger=j, gap_mm=1e3 * float(gap_now[j]), F_N=float(F_now[j]),
                   lifted=bool(gap_now[j] > GAP), J_full=full["J"])
        row.update({f"{t}_full": v for t, v in full.items() if t != "J"})
        if best is None:
            row.update(J_ghost=np.nan)
        else:
            tg = terms(cfg, best[0], best[1], k, o["x0"])
            row.update(J_ghost=best[2], warm=best[3], **{f"{t}_ghost": v for t, v in tg.items()})
            row["drift_ghost_mm"] = 1e3 * float(np.linalg.norm(
                scene.object_center(cfg, best[0][-1]) - scene.object_center(cfg, X[-1]))) \
                if scene.is_free(cfg) else 0.0
        rows.append(row)
    json.dump(rows, open(os.path.join(OUT, "ghost", f"{case}_{k:03d}.json"), "w"), default=float)
    print("ghost", case, k, [round(r["J_ghost"] - r["J_full"], 3) for r in rows], flush=True)


def ghost_rows(case):
    d = os.path.join(OUT, "ghost")
    out = []
    for f in sorted(os.listdir(d)):
        if f.startswith(case + "_"):
            out += json.load(open(os.path.join(d, f)))
    return out


# ------------------------------ Drake physics --------------------------------
def _free_physics():
    spec = importlib.util.spec_from_file_location("free_physics", os.path.join(HERE, "..", "free_physics.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def phys_path(case, ctrl, gainset="own"):
    tag = "" if gainset == "own" else f"_{gainset}gains"
    return os.path.join(OUT, "physics", f"{case}_{ctrl}{tag}.npz")


def phys_job(args):
    import sim
    case, ctrl, gainset = args
    fp = _free_physics()
    cfg = cfg_of(case)
    P = lab.setup(cfg)
    # own: each system's tuned gains; free: the free-sphere gains on both systems (controls for gains)
    gains = GAINS_FREE[ctrl] if scene.is_free(cfg) or gainset == "free" else GAINS_HINGE[ctrl]
    c0 = np.asarray(scene.object_center(cfg, P.x0))
    stop = lambda t, x: 1e3 * np.linalg.norm(np.asarray(scene.object_center(cfg, x)) - c0) > fp.STOP_MM
    o = sim.run(P, ctrl, STEPS, true=gains, stop=stop)
    o["ll_Fn"] = np.linalg.norm(o["ll_F"], axis=-1)
    keep = {k: o[k] for k in ("ll_t", "ll_x", "ll_phi", "ll_Fn", "x", "t", "yaw", "yaw_ref", "fail", "time")}
    keep["F_plan_n"] = np.linalg.norm(np.asarray(o["F_plan"]), axis=-1)
    keep["phi_plan"] = o["phi_plan"]
    row = dict(case=case, controller=ctrl, gainset=gainset, gains=gains, **fp.summarize(cfg, keep, STEPS))
    np.savez(phys_path(case, ctrl, gainset), row=json.dumps(row, default=float), **keep)
    print("physics", case, ctrl, row["held"], row["releases"], flush=True)


# ------------------------------ drivers --------------------------------------
def run_loop():
    js = [(c, p) for c in CASES for p in PLANTS if not os.path.exists(loop_path(c, p))]
    print(len(js), "closed-loop runs", flush=True)
    if js:
        lab.pmap(loop_job, js)


def run_ghost():
    os.makedirs(os.path.join(OUT, "ghost"), exist_ok=True)
    js = []
    for c in CASES:
        o = np.load(loop_path(c, "model"), allow_pickle=True)
        if "error" in o:
            continue
        for k in range(GHOST_EVERY, STEPS, GHOST_EVERY):
            if not os.path.exists(os.path.join(OUT, "ghost", f"{c}_{k:03d}.json")):
                js.append((c, k))
    print(len(js), "ghost states", flush=True)
    if js:
        lab.pmap(ghost_job, js)


def run_physics():
    os.makedirs(os.path.join(OUT, "physics"), exist_ok=True)
    js = [(c, k, "own") for c in CASES for k in CTRLS]
    js += [(c, k, "free") for c in CASES if c.startswith("hinge") for k in CTRLS]
    js = [j for j in js if not os.path.exists(phys_path(*j))]
    print(len(js), "physics runs", flush=True)
    if js:
        lab.pmap(phys_job, js)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    {"loop": run_loop, "ghost": run_ghost, "physics": run_physics}.get(cmd, lambda: None)()
    if cmd == "report":
        import report
        report.main()
