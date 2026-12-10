"""Shared experiment helpers (used by experiments/*/run.py).

  make_cfg / setup   baseline configuration (run_rotz / run_free) + overrides -> problem
  make_cost          CI-MPC costs (Eqs. 3-5) for the horizon starting at MPC step k
  closed_loop        receding-horizon CI-MPC with full logging (plans, contacts, costs)
  cost_terms         per-stage C_o, C_r, C_u of a trajectory
  gait_stats/summary contact-mode transitions, finger-gaiting and tracking metrics
  pmap               run independent jobs in parallel (one qsim model per process)

Nothing here changes the planner: costs, dynamics and solver are core/mpc.py and
core/ccp.py unchanged. The default plant executes u_0 in the planning model
itself (as run_rotz.py); core/sim.py is the separate second-order physics plant.
"""
import copy
import csv
import fcntl
import hashlib
import multiprocessing as mp
import os
import time
from types import SimpleNamespace

import numpy as np

import ccp
import mpc
import run_free as rf
import run_rotz as rz
import scene
from run_rotz import INK, MUTED, SERIES, GRID, _fig  # shared plot style

ROOT = scene.ROOT
_GEOMETRY_KEYS = ("system", "hand", "obj_radius", "obj_mass", "mu", "obj_center", "hand_spheres",
                  "object", "valve_spokes", "valve_spoke_length", "valve_spoke_width",
                  "valve_height", "valve_spoke_offset", "valve_base_radius", "valve_base_bottom",
                  "support_half_width", "support_bottom", "support_mu",
                  "rod_radius", "rod_length", "rod_axis", "rod_shape", "rod_sphere_spacing")


# ------------------------------ setup ----------------------------------------
def make_cfg(system="rotz", hand="dg3fm", **over):
    """Baseline configuration of run_rotz.py (RotZ) or run_free.py (floating
    object) for `hand`, with overrides. slide / planar use the RotZ settings with
    a diagonal W_o (position W_POS, yaw w_obj)."""
    scene.use_hand(hand)
    cfg = copy.deepcopy(rz.CFG)
    cfg.update(copy.deepcopy(rz.HAND_CFG[hand]))
    if system in ("free", "supported"):
        for k in ("obj_mass", "u_max", "omega_ref", "w_obj", "mpc_steps"):
            cfg[k] = copy.deepcopy(rf.CFG[k])
        # pedestal 3 cm tall under the sphere (DG-3F-M: bottom at z = 0.14 as before)
        cfg.update(support_half_width=0.015, support_mu=0.5,
                   support_bottom=round(float(cfg["obj_center"][2]) - cfg["obj_radius"] - 0.03, 6))
    elif system in ("slide", "planar"):
        n_pos = 1 if system == "slide" else 2
        cfg["w_obj"] = np.r_[rf.W_POS * np.ones(n_pos), cfg["w_obj"]]
    cfg.update(system=system, hand=hand)
    cfg.update(over)
    key = repr([(k, np.asarray(cfg[k]).tolist() if isinstance(cfg.get(k), np.ndarray) else cfg.get(k))
                for k in _GEOMETRY_KEYS + (("ghost_fingers",) if cfg.get("ghost_fingers") else ())])
    cfg["build_dir"] = os.path.join("build", "lab", hashlib.md5(key.encode()).hexdigest()[:12])
    return cfg


def _write_models(cfg):
    """scene.write_model_files once per geometry (file lock: safe for pmap workers)."""
    out = os.path.join(ROOT, cfg["build_dir"])
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, ".lock"), "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        done = os.path.join(out, ".done")
        files = scene.write_model_files(cfg) if not os.path.exists(done) else None
        open(done, "w").close()
    if files is None:
        d = os.path.join(out, "models")
        files = dict(dir=d, hand_planning=f"{d}/hand_planning.urdf", hand_visual=f"{d}/hand_visual.urdf",
                     object=f"{d}/object.sdf", directives=f"{d}/directives.yaml")
        if cfg["system"] == "supported":
            files["support"] = f"{d}/support.sdf"
    return files


def setup(cfg, x0=None, kappa_plant=None):
    """Problem P: cfg, model files, pydrake plant s (inspection), qsim planning
    model m, joint limits q_lim, initial state x0 (default: initial grasp)."""
    scene.use_hand(cfg["hand"])
    files = _write_models(cfg)
    s = scene.build_plant(files)
    if x0 is None:
        x0 = scene.initial_grasp(s, cfg)
    m = ccp.make_model(cfg, files)
    return SimpleNamespace(cfg=cfg, files=files, s=s, m=m, q_lim=scene.joint_limits(s), x0=x0)


def plant_model(P, **over):
    """A second qsim model of the same scene with different parameters (e.g.
    mu, kappa, Kp, hinge_damping): a mismatched quasi-dynamic plant."""
    cfg = make_cfg(**{**P.cfg, **over})
    return ccp.make_model(cfg, _write_models(cfg))


# ------------------------------ costs ----------------------------------------
def yaw_ref(cfg, x0, t):
    return yaw(cfg, x0)[0] + cfg["omega_ref"] * np.asarray(t, float)


def q_o_ref(cfg, x0, t):
    """Object reference over times t: rotate about world z at omega_ref from x0,
    everything else held (RotZ: Sec. IV; floating: run_free.q_o_ref)."""
    t = np.atleast_1d(np.asarray(t, float))
    nu, sysname = scene.NU, cfg["system"]
    if scene.is_free(cfg):
        th = cfg["omega_ref"] * t
        q = np.zeros((len(t), 7))
        q[:, 0], q[:, 3] = np.cos(th / 2), np.sin(th / 2)
        q[:, 4:] = x0[nu + 4:nu + 7]
        return q
    ref = np.tile(x0[nu:], (len(t), 1))
    ref[:, -1] = yaw_ref(cfg, x0, t)  # yaw is the last object joint
    return ref if sysname != "rotz" else ref[:, 0]


def make_cost(cfg, x0, k, q_r_ref=None, N=None):
    """Costs (Eqs. 3-5) for the horizon starting at MPC step k; posture
    reference q_r_ref (default: the hand joints of x0, as in run_rotz)."""
    N = cfg["N"] if N is None else N
    t = cfg["h"] * (k + np.arange(N + 1))
    q_r_ref = x0[:scene.NU] if q_r_ref is None else q_r_ref
    return mpc.make_costs(cfg, q_r_ref, q_o_ref(cfg, x0, t))


def cost_terms(cfg, X, U, q_r_ref, q_o_ref_rows):
    """Per-stage C_o (N + 1), C_r (N + 1), C_u (N) of a trajectory (Eqs. 3-5)."""
    nu = scene.NU
    ref = np.asarray(q_o_ref_rows, float).reshape(len(X), -1)
    e_o = X[:, nu:] - ref
    C_o = np.einsum("ij,ij->i", e_o, np.asarray(cfg["w_obj"]) * e_o)
    w_r = np.full(len(X), cfg["w_posture"])
    w_r[-1] *= cfg["w_posture_terminal_scale"]
    C_r = w_r * ((X[:, :nu] - q_r_ref) ** 2).sum(1)
    C_u = cfg["w_u"] * (U ** 2).sum(1)
    return C_o, C_r, C_u


def yaw(cfg, X):
    """Object rotation about world z [rad], unwrapped, for any system."""
    X = np.atleast_2d(X)
    nu = scene.NU
    if scene.is_free(cfg):
        return np.unwrap(2 * np.arctan2(X[:, nu + 3], X[:, nu]))
    return X[:, -1].copy()


# ------------------------------ contacts -------------------------------------
def finger_contacts(cfg, x, contacts):
    """Per finger, from a qsim contact list (ccp.contact_list): closest signed
    distance phi [m] of any of its links, total force on the object f (3,),
    torque about the object's vertical axis tau [N m]."""
    nf = len(scene.FINGERS)
    phi, f, tau = np.full(nf, np.inf), np.zeros((nf, 3)), np.zeros(nf)
    c0 = scene.object_center(cfg, x)
    for c in contacts:
        j = scene.LINK_INFO.get(c["body"], (None,))[0]
        if j is None:
            continue
        phi[j] = min(phi[j], c["phi"])
        f[j] += c["f"]
        tau[j] += ccp.object_torque(c, c0)
    return phi, f, tau


def tip_phi(P, X):
    """Fingertip-sphere signed distances [m] along states X, shape (len(X), nf)."""
    return np.array([scene.tip_contacts(P.s, P.cfg, x)[0] for x in np.atleast_2d(X)])


# ------------------------------ closed loop ----------------------------------
def closed_loop(P, steps, q_r_ref=None, plant=None, warm=None, solver=None,
                observe=None, perturb=None, log_pred=True, max_iter_first=None, max_iter=None,
                U0=None):
    """Receding-horizon CI-MPC (run_rotz.run_mpc with full logging and hooks).

    plant   None: execute u_0 in the planning model (planner verification);
            "exact": the unsmoothed CQDC SOCP; or another ccp model (plant_model).
    warm    warm(k, x, U_shift) -> initial controls (default: the shifted plan).
    solver  solver(P, x, U_init, cost, max_iter) -> (X, U, info) (default: box DDP).
    observe observe(k, x) -> state given to the planner (noise/delay hooks).
    perturb perturb(k, x) -> true state (external disturbance before step k).
    Returns a dict of arrays; X_pred/U_pred/phi_pred hold every plan."""
    cfg, m, q_lim = P.cfg, P.m, P.q_lim
    N, nu = cfg["N"], scene.NU
    x0 = P.x0
    q_r_ref = x0[:nu] if q_r_ref is None else np.asarray(q_r_ref)
    U = np.zeros((N, nu)) if U0 is None else U0.copy()  # trivial warm start (paper)
    solver = solver or (lambda P_, x_, U_, cost_, it: mpc.mpc_solve(P_.m, x_, U_, cost_, P_.cfg,
                                                                     P_.q_lim, it))
    it_first = cfg["max_iter_first"] if max_iter_first is None else max_iter_first
    it_mpc = cfg["max_iter_mpc"] if max_iter is None else max_iter
    keys = ["x", "u", "cost", "iters", "time", "reason", "phi", "f", "tau", "phi_tip",
            "X_pred", "U_pred", "phi_pred", "C_o", "C_r", "C_u"]
    log = {k: [] for k in keys}
    x = x0.copy()
    for k in range(steps):
        if perturb is not None:
            x = perturb(k, x)
        x_obs = x if observe is None else observe(k, x)
        if warm is not None:
            U = warm(k, x_obs, U)
        cost = make_cost(cfg, x0, k, q_r_ref)
        X, U, info = solver(P, x_obs, U, cost, it_first if k == 0 else it_mpc)
        u0 = U[0]
        if plant is None or plant == "exact":
            x_next, contacts = ccp.step(m, x, u0, contacts=True, exact=(plant == "exact"))
        else:
            x_next, contacts = ccp.step(plant, x, u0, contacts=True)
        phi, f, tau = finger_contacts(cfg, x, contacts)
        t = cfg["h"] * (k + np.arange(N + 1))
        C_o, C_r, C_u = cost_terms(cfg, X, U, q_r_ref, q_o_ref(cfg, x0, t))
        for key, val in (("x", x), ("u", u0), ("cost", info["costs"][-1]), ("iters", info["iters"]),
                         ("time", info["time"]), ("reason", info["reason"]), ("phi", phi), ("f", f),
                         ("tau", tau), ("phi_tip", scene.tip_contacts(P.s, cfg, x)[0]),
                         ("C_o", C_o), ("C_r", C_r), ("C_u", C_u)):
            log[key].append(val)
        if log_pred:
            log["X_pred"].append(X)
            log["U_pred"].append(U.copy())
            log["phi_pred"].append(tip_phi(P, X))
        x = x_next
        U = mpc.shift(U)
    log["x"].append(x)
    out = {k: np.array(v) for k, v in log.items() if len(v)}
    out["t"] = cfg["h"] * np.arange(steps + 1)
    out["yaw"] = yaw(cfg, out["x"])
    out["yaw_ref"] = yaw_ref(cfg, x0, out["t"])
    return out


# ------------------------------ metrics --------------------------------------
def gait_stats(phi, thr):
    """Contact modes c[t, f] = phi < thr. Per finger: releases (1 -> 0),
    re-contacts (0 -> 1), duty cycle, and the step of the first contact."""
    c = np.asarray(phi) < thr
    d = np.diff(c.astype(int), axis=0)
    first = np.array([np.argmax(c[:, j]) if c[:, j].any() else -1 for j in range(c.shape[1])])
    return dict(modes=c, releases=(d < 0).sum(0), recontacts=(d > 0).sum(0),
                duty=c.mean(0), first_contact=first)


def summary(cfg, log, success_frac=0.8):
    """Scalar metrics of a closed-loop run. Success: the object turned at least
    success_frac of the commanded rotation."""
    th, ref, t = log["yaw"], log["yaw_ref"], log["t"]
    g = gait_stats(log["phi_tip"], cfg["contact_phi"])
    turned, cmd = th[-1] - th[0], ref[-1] - ref[0]
    err = th - ref
    out = dict(rotation_deg=np.degrees(turned), commanded_deg=np.degrees(cmd),
               ratio=turned / cmd, success=bool(turned >= success_frac * cmd),
               final_err_deg=np.degrees(err[-1]), mean_abs_err_deg=np.degrees(np.abs(err).mean()),
               min_recontacts=int(g["recontacts"].min()), total_recontacts=int(g["recontacts"].sum()),
               gaiting=bool(g["recontacts"].min() >= 1 and g["releases"].min() >= 1),
               mean_duty=float(g["duty"].mean()), first_contact_step=int(g["first_contact"].max()),
               mean_solve_ms=1e3 * float(np.mean(log["time"][1:])) if len(log["time"]) > 1 else np.nan,
               mean_iters=float(np.mean(log["iters"][1:])) if len(log["iters"]) > 1 else np.nan)
    if "tau" in log:  # share of |object torque| from fingers farther than contact_phi
        far = np.asarray(log["phi"]) > cfg["contact_phi"]
        tot = np.abs(log["tau"]).sum()
        out["torque_far_frac"] = float(np.abs(log["tau"])[far].sum() / tot) if tot > 0 else np.nan
    if scene.is_free(cfg) or cfg["system"] in ("slide", "planar"):
        out.update(object_drift_mm=1e3 * float(np.linalg.norm(
            scene.object_center(cfg, log["x"][-1]) - scene.object_center(cfg, log["x"][0]))))
    return out


def anticipation(log, thr):
    """For each realized contact transition (finger j makes or breaks contact
    at MPC step k), the lead time k - k0 of the earliest plan (made at step k0,
    k - N <= k0 <= k) that already predicted that transition at step k +- 1.
    lead = -1: no plan predicted it (it emerged only from replanning)."""
    c = np.asarray(log["phi_tip"]) < thr                  # realized modes (K, nf)
    cp = np.asarray(log["phi_pred"]) < thr                # predicted modes (K, N + 1, nf)
    K, N1, nf = cp.shape
    out = []
    for j in range(nf):
        for k in range(1, K):
            if c[k, j] == c[k - 1, j]:
                continue
            kind, lead = ("make" if c[k, j] else "break"), -1
            for k0 in range(max(0, k - N1 + 1), k):
                hit = False
                for i in (k - k0 - 1, k - k0, k - k0 + 1):
                    if 1 <= i < N1 and cp[k0, i, j] == c[k, j] and cp[k0, i - 1, j] == c[k - 1, j]:
                        hit = True
                if hit:
                    lead = k - k0
                    break
            out.append(dict(finger=j, step=k, kind=kind, lead=lead))
    return out


def plot_gait(ax, t, phi, thr, yaw_deg=None, label=True):
    """Gait diagram (paper Fig. 6): one row per finger, shaded while phi < thr;
    optionally the object yaw on a twin axis."""
    c = np.asarray(phi) < thr
    for j in range(c.shape[1]):
        ax.fill_between(t, j + 0.1, j + 0.9, where=c[:, j], step="post", color=SERIES[j], lw=0)
    ax.set_yticks(np.arange(c.shape[1]) + 0.5)
    ax.set_yticklabels([f"finger {j + 1}" for j in range(c.shape[1])] if label else [])
    ax.set_ylim(0, c.shape[1])
    ax.grid(False)
    if yaw_deg is not None:
        a2 = ax.twinx()
        a2.plot(t, yaw_deg, color=MUTED, lw=1)
        a2.set_ylabel("yaw [deg]", color=MUTED)
        a2.spines["right"].set_visible(True)
    return ax


# ------------------------------ utilities ------------------------------------
def pmap(fn, jobs, procs=None):
    """[fn(job) for job in jobs] in parallel (spawned processes: each builds its
    own qsim model). fn must be a top-level function of the calling script."""
    procs = procs or min(len(jobs), max(1, os.cpu_count() - 2))
    if procs == 1:
        return [fn(j) for j in jobs]
    # maxtasksperchild=1: a worker exits (freeing its qsim/Drake memory) after each job;
    # leaving the with-block terminates the pool, so no process outlives the script
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        return pool.map(fn, jobs, chunksize=1)


def save_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    print("saved", path)


def results_dir(script_file):
    d = os.path.join(os.path.dirname(os.path.abspath(script_file)), "results")
    os.makedirs(d, exist_ok=True)
    return d


def finish(fig, path, plt=None):
    fig.savefig(path, dpi=130)
    print("saved", path)
    if plt is not None:
        plt.close(fig)


def animate_topdown(P, X, path, fps=10, title=""):
    """Top-down video of a trajectory: object outline with its yaw marker, and
    each fingertip sphere (filled while within contact_phi of the object)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    cfg, r = P.cfg, P.cfg["obj_radius"]
    r_tip = cfg["hand_spheres"]["tip"][0][-1]
    tips = []
    for x in X:
        scene.set_x(P.s, x)
        tips.append([scene.tip_sphere_center(P.s, f, cfg) for f in scene.FINGERS])
    tips, phi, th = np.array(tips), tip_phi(P, X), yaw(cfg, X)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    writer = FFMpegWriter(fps=fps)
    with writer.saving(fig, path, dpi=110):
        for i, x in enumerate(X):
            ax.clear()
            c = scene.object_center(cfg, x)
            ax.add_patch(plt.Circle(c[:2], r, color="#2a78d6", alpha=0.25))
            ax.plot([c[0], c[0] + r * np.cos(th[i])], [c[1], c[1] + r * np.sin(th[i])], color=INK)
            for f in scene.FINGERS:
                ax.add_patch(plt.Circle(tips[i, f, :2], r_tip, color=SERIES[f],
                                        fill=bool(phi[i, f] < cfg["contact_phi"]), lw=1.5))
            o = np.asarray(cfg["obj_center"])
            ax.set_xlim(o[0] - 0.09, o[0] + 0.09)
            ax.set_ylim(o[1] - 0.09, o[1] + 0.09)
            ax.set_aspect("equal")
            ax.set_title(f"{title}  t = {i * cfg['h']:.1f} s  yaw = {np.degrees(th[i] - th[0]):.0f} deg",
                         fontsize=8)
            writer.grab_frame()
    plt.close(fig)
    print("saved", path)
