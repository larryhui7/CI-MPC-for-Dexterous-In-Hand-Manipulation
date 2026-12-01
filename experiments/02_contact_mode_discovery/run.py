"""02 Contact-mode discovery and basin of attraction.

Question  How far from the object can DDP on the smoothed CQDC model discover
          useful contacts, what sets that distance, and can it find contact
          configurations that are not local adjustments of existing ones?
Math      Log-barrier smoothing of Eq. (2) gives a contact impulse lambda ~
          1 / (kappa s), s = phi / h + J_n v (slack): a force at a distance that
          decays like 1/phi, so d(theta+)/du ~ h / (kappa phi^2) (power law, no
          exponential cut-off) - until qsim drops the pair at phi >
          contact_detection_tolerance, where the gradient is exactly zero.
          With the posture reference at the grasp, C_r itself pulls the fingers
          in and no contact gradient is needed; with the reference at the open
          start pose, C_r opposes closing and discovery must come from C_o.
Hypothesis H1 (Posa): success falls off quickly with distance. H2: the
          discovery radius scales like sqrt(1/kappa) (gradient ~ 1/(kappa phi^2))
          and is capped by the detection tolerance. H3: a finger far away never
          joins unless C_r pulls it in. H4: when progress requires first moving
          away (stroke end), C_r toward a retracted nominal pose is required.
Independent initial gap d, kappa, contact_detection_tolerance, posture
          reference, grasp offset, initial azimuth shift, random warm starts.
Dependent  rotation ratio, success (>= 50 % of commanded rotation), time to first
          contact, number of fingers that touch, gradient norms.
Controlled RotZ sphere, DG-3F-M, omega_ref 0.79 rad/s, 5 s, planner = plant.

  .venv/bin/python experiments/02_contact_mode_discovery/run.py          # all sections
  .venv/bin/python experiments/02_contact_mode_discovery/run.py C D E    # only these
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "core"))
import numpy as np

import ccp
import lab
import mpc
import scene

# ============================ PARAMETERS =====================================
STEPS = 50                                       # 5 s closed loop
SUCCESS = 0.5                                    # rotation / commanded
GAPS_MM = [1, 2, 3, 5, 7.5, 10, 15, 20, 25, 30, 40]
KAPPAS = [30.0, 100.0, 300.0, 1000.0]
TOLERANCES = [0.010, 0.025, 0.050, 0.100]        # [m] contact_detection_tolerance
GRAD_KAPPAS = [10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0]
GRAD_GAPS_MM = np.geomspace(0.25, 60, 25)
FAR_FINGER_GAPS_MM = [5, 10, 20, 30, 40]         # finger 3 only; fingers 1-2 at 1 mm
AZIMUTH_SHIFTS_DEG = [0, 15, 30, 45, 60]         # contacts displaced along the rotation
BASIN_GAPS_MM = [1, 5, 10, 15, 20, 25]
BASIN_OFFSETS_MM = [-10, -5, 0, 5, 10]           # grasp center offset along world x
INIT_SIGMAS = [0.0, 0.01, 0.03]                  # [rad] random initial controls
INIT_SEEDS = 5
INIT_GAPS_MM = [5, 15, 25]
# =============================================================================
OUT = lab.results_dir(__file__)


def start_state(cfg):
    """Initial state of cfg (IK); None if a fingertip cannot reach it."""
    try:
        return lab.setup(cfg).x0
    except AssertionError:
        return None


def job(spec):
    """spec: cfg overrides + 'posture' in {grasp, start, none} + optional
    'U0_sigma', 'seed'. Returns summary dict (+ gait trace)."""
    spec = dict(spec)
    posture, sigma, seed = spec.pop("posture"), spec.pop("U0_sigma", 0.0), spec.pop("seed", 0)
    cfg = lab.make_cfg("rotz", **spec)
    try:
        P = lab.setup(cfg)
    except AssertionError:
        return dict(spec, posture=posture, reachable=False), None
    # posture "grasp" = the NOMINAL grasp: drop the stroke-end azimuth / IK overrides too
    # (bug fix: with them, the "grasp" reference equalled the shifted start pose)
    nominal = {k: v for k, v in spec.items() if k not in AZIMUTH_KEYS}
    grasp = lab.setup(lab.make_cfg("rotz", **{**nominal, "grasp_gap": 0.001,
                                              "grasp_center_offset": np.zeros(3)})).x0[:scene.NU]
    q_ref = {"grasp": grasp, "start": P.x0[:scene.NU], "none": P.x0[:scene.NU]}[posture]
    if posture == "none":
        cfg["w_posture"] = 0.0
    U0 = np.random.default_rng(seed).normal(0, sigma, (cfg["N"], scene.NU)) if sigma else None
    try:
        log = lab.closed_loop(P, STEPS, q_r_ref=q_ref, log_pred=False, U0=U0)
    except RuntimeError as e:  # qsim failure
        return dict(spec, posture=posture, reachable=True, error=str(e)[:60]), None
    s = lab.summary(cfg, log, SUCCESS)
    g = lab.gait_stats(log["phi_tip"], cfg["contact_phi"])
    s.update({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in spec.items()},
             posture=posture, reachable=True, U0_sigma=sigma, seed=seed,
             fingers_touched=int((g["duty"] > 0).sum()),
             first_contact_s=cfg["h"] * g["first_contact"][g["first_contact"] >= 0].min()
             if (g["first_contact"] >= 0).any() else np.nan,
             finger3_duty=float(g["duty"][2]))
    return s, dict(phi_tip=log["phi_tip"], yaw=log["yaw"], t=log["t"])


def gradients():
    """|d theta+/d u| (one step, u = 0) and |d theta_N / d U| (N steps along the
    zero-input rollout) at the open start pose with gap d, per kappa and
    detection tolerance; also the smoothed force at zero input."""
    rows = []
    for tol in (0.025, 0.1):
        cfg = lab.make_cfg("rotz", contact_detection_tolerance=tol)
        P = lab.setup(cfg)
        for d in GRAD_GAPS_MM:
            x0 = start_state(lab.make_cfg("rotz", grasp_gap=1e-3 * d))
            if x0 is None:
                continue
            for kap in GRAD_KAPPAS:
                u = np.zeros(scene.NU)
                X, A, B = [x0], [], []
                for i in range(cfg["N"]):
                    x1, fx, fu = ccp.step(P.m, X[-1], u, grad=True, kappa=kap)
                    X.append(x1), A.append(fx), B.append(fu)
                _, cl = ccp.step(P.m, x0, u, contacts=True, kappa=kap)
                _, f, _ = lab.finger_contacts(cfg, x0, cl)
                # d x_N / d u_0 = A_{N-1} ... A_1 B_0
                G = B[0]
                for i in range(1, cfg["N"]):
                    G = A[i] @ G
                rows.append(dict(tol_mm=1e3 * tol, gap_mm=d, kappa=kap,
                                 dth1_du=np.linalg.norm(B[0][-1]), dthN_du0=np.linalg.norm(G[-1]),
                                 force_N=float(np.linalg.norm(f, axis=1).max())))
    return rows


def first_step(spec):
    """Component of the first DDP iteration's update on the closing joints."""
    d, kap = spec
    cfg = lab.make_cfg("rotz", grasp_gap=1e-3 * d, kappa=kap)
    try:
        P = lab.setup(cfg)
    except AssertionError:
        return None
    cost = lab.make_cost(cfg, P.x0, 0, q_r_ref=P.x0[:scene.NU])
    X, U, info = mpc.mpc_solve(P.m, P.x0, np.zeros((cfg["N"], scene.NU)), cost, cfg, P.q_lim, 1)
    sq = [scene.joint_index(j, scene.HAND["squeeze"][j]) for j in scene.FINGERS]
    return dict(gap_mm=d, kappa=kap, closing_step=float(U[:, sq].sum(1).mean()),
                yaw_gain_deg=float(np.degrees(X[-1, -1] - P.x0[-1])), accepted=len(info["costs"]) > 1
                and info["costs"][-1] < info["costs"][0])


AZIMUTH_KEYS = ("finger_azimuth", "grasp_fixed", "grasp_ik_guess", "grasp_ik_bounds")


def offset_ik():
    """IK settings for off-centre grasps: joint 1 (abduction) is solved too, so
    each finger has 3 free joints for its 3-D target (bug fix: with joints 0-1
    fixed, no off-centre target was reachable)."""
    base = lab.make_cfg("rotz")
    return dict(grasp_fixed=[{0: f[0]} for f in base["grasp_fixed"]])


def azimuth_cfg(shift_deg):
    """Grasp with every contact displaced by shift_deg along the rotation
    direction (fingers at the end of their pushing stroke); j2 solved by IK."""
    base = lab.make_cfg("rotz")
    az = np.asarray(base["finger_azimuth"]) + np.radians(shift_deg)
    fixed = [{0: f[0]} for f in base["grasp_fixed"]]
    guess = [[f[0], -np.radians(shift_deg), 1.2, 0.6] for f in base["grasp_fixed"]]
    return dict(finger_azimuth=az, grasp_fixed=fixed, grasp_ik_guess=guess,
                grasp_ik_bounds={2: (0.0, 2.81), 3: (-1.57, 1.86)})


def main():
    thr = lab.make_cfg("rotz")["contact_phi"]
    parts = "".join(a.upper() for a in sys.argv[1:]) or "ABCDE"   # e.g. `run.py C D E`

    if "A" in parts:
        # --- A. gradients -----------------------------------------------------------
        rows = gradients()
        lab.save_csv(os.path.join(OUT, "gradients.csv"), rows)
        fs = [r for r in lab.pmap(first_step, [(d, k) for d in GAPS_MM for k in KAPPAS]) if r]
        lab.save_csv(os.path.join(OUT, "first_ddp_step.csv"), fs)
        plt, fig, ax = lab._fig(1, 4, w=17, h=4)
        for i, kap in enumerate(GRAD_KAPPAS):
            for tol, ls in ((25.0, "-"), (100.0, ":")):
                rr = [r for r in rows if r["kappa"] == kap and r["tol_mm"] == tol]
                g = np.array([r["gap_mm"] for r in rr])
                col = lab.SERIES[i % 4] if i < 4 else [lab.INK, lab.MUTED][i - 4]
                lbl = f"kappa={kap:g}" if tol == 25.0 else None
                ax[0].loglog(g, [max(r["dth1_du"], 1e-12) for r in rr], ls, color=col, label=lbl)
                ax[1].loglog(g, [max(r["dthN_du0"], 1e-12) for r in rr], ls, color=col)
                ax[2].loglog(g, [max(r["force_N"], 1e-6) for r in rr], ls, color=col)
        gg = np.array(GRAD_GAPS_MM)
        ax[0].loglog(gg, 1e-2 * (gg / gg[0]) ** -2, color=lab.MUTED, lw=1, ls="--", label="slope -2")
        ax[2].loglog(gg, 10 * (gg / gg[0]) ** -1, color=lab.MUTED, lw=1, ls="--", label="slope -1")
        for a, ttl in zip(ax[:3], ("|d theta+ / d u| one step [rad/rad]", "|d theta_N / d u_0| (N = 10)",
                                   "max finger force at u = 0 [N]")):
            a.set_title(ttl, loc="left")
            a.set_xlabel("gap phi [mm] (solid: tol 25 mm, dotted: 100 mm)")
            a.set_ylim(1e-9, None)
        ax[0].legend(fontsize=7)
        ax[2].legend(fontsize=7)
        for i, kap in enumerate(KAPPAS):
            rr = [r for r in fs if r["kappa"] == kap]
            ax[3].semilogx([r["gap_mm"] for r in rr], [r["yaw_gain_deg"] for r in rr], "o-",
                           color=lab.SERIES[i], label=f"kappa={kap:g}")
        ax[3].set_title("yaw gained by the first DDP iteration [deg]", loc="left")
        ax[3].set_xlabel("gap [mm]")
        ax[3].legend(fontsize=7)
        lab.finish(fig, os.path.join(OUT, "gradients.png"), plt)

    if "B" in parts:
        # --- B. distance sweep ------------------------------------------------------
        jobs = [dict(grasp_gap=1e-3 * d, kappa=k, posture="start") for d in GAPS_MM for k in KAPPAS]
        jobs += [dict(grasp_gap=1e-3 * d, posture=p) for d in GAPS_MM for p in ("grasp", "none")]
        jobs += [dict(grasp_gap=1e-3 * d, contact_detection_tolerance=tol, posture="start")
                 for d in GAPS_MM for tol in TOLERANCES if tol != 0.025]
        res = lab.pmap(job, jobs)
        rows = [r for r, _ in res]
        lab.save_csv(os.path.join(OUT, "distance_sweep.csv"), rows)
        plt, fig, ax = lab._fig(1, 3, w=16, h=4.2)

        def curve(a, sel, label, col, key="ratio"):
            rr = [r for r in rows if sel(r) and r.get("reachable") and "error" not in r]
            rr.sort(key=lambda r: r["grasp_gap"])
            a.plot([1e3 * r["grasp_gap"] for r in rr], [r[key] for r in rr], "o-", color=col, label=label)

        base_k, base_t = 100.0, 0.025
        for i, k in enumerate(KAPPAS):
            curve(ax[0], lambda r, k=k: r["posture"] == "start" and r.get("kappa", base_k) == k
                  and r.get("contact_detection_tolerance", base_t) == base_t, f"kappa={k:g}", lab.SERIES[i])
        for i, tol in enumerate(TOLERANCES):
            curve(ax[1], lambda r, tol=tol: r["posture"] == "start" and r.get("kappa", base_k) == base_k
                  and r.get("contact_detection_tolerance", base_t) == tol, f"tol={1e3 * tol:g} mm",
                  lab.SERIES[i])
        for i, p in enumerate(("grasp", "start", "none")):
            curve(ax[2], lambda r, p=p: r["posture"] == p and r.get("kappa", base_k) == base_k
                  and r.get("contact_detection_tolerance", base_t) == base_t, f"q_r,ref = {p}", lab.SERIES[i])
        for a, ttl in zip(ax, ("posture ref = start pose: vs kappa", "posture ref = start pose: vs "
                                                                       "detection tolerance (kappa 100)",
                               "posture reference (kappa 100)")):
            a.axhline(SUCCESS, color=lab.MUTED, ls="--", lw=1)
            a.set_title(ttl, loc="left")
            a.set_xlabel("initial fingertip gap [mm]")
            a.set_ylabel("rotation / commanded (5 s)")
            a.set_xscale("log")
            a.legend(fontsize=7)
        lab.finish(fig, os.path.join(OUT, "success_vs_distance.png"), plt)
        plt, fig, ax = lab._fig(1, 2, w=12, h=4)
        for i, k in enumerate(KAPPAS):
            curve(ax[0], lambda r, k=k: r["posture"] == "start" and r.get("kappa", base_k) == k
                  and r.get("contact_detection_tolerance", base_t) == base_t, f"kappa={k:g}", lab.SERIES[i],
                  key="first_contact_s")
        for i, p in enumerate(("grasp", "start", "none")):
            curve(ax[1], lambda r, p=p: r["posture"] == p and r.get("kappa", base_k) == base_k
                  and r.get("contact_detection_tolerance", base_t) == base_t, f"q_r,ref = {p}", lab.SERIES[i],
                  key="first_contact_s")
        for a in ax:
            a.set_xscale("log")
            a.set_xlabel("initial gap [mm]")
            a.set_ylabel("time to first contact [s] (none: missing)")
            a.legend(fontsize=7)
        lab.finish(fig, os.path.join(OUT, "time_to_contact.png"), plt)

    resC = []
    if "C" in parts:
        # --- C. a far finger joining ------------------------------------------------
        jobs = [dict(grasp_gap=[1e-3, 1e-3, 1e-3 * g], posture=p) for g in FAR_FINGER_GAPS_MM
                for p in ("grasp", "start")]
        resC = lab.pmap(job, jobs)
        lab.save_csv(os.path.join(OUT, "far_finger.csv"), [r for r, _ in resC])

    if "D" in parts:
        # --- D. stroke-end local minimum ----------------------------------------------
        jobs = [dict(azimuth_cfg(a), posture=p, mpc_steps=STEPS) for a in AZIMUTH_SHIFTS_DEG
                for p in ("grasp", "start")]
        resD = lab.pmap(job, jobs)
        for (r, _), a in zip(resD, [a for a in AZIMUTH_SHIFTS_DEG for _ in range(2)]):
            r["azimuth_shift_deg"] = a
            for k in ("finger_azimuth", "grasp_fixed", "grasp_ik_guess", "grasp_ik_bounds"):
                r.pop(k, None)
        lab.save_csv(os.path.join(OUT, "stroke_end.csv"), [r for r, _ in resD])
        plt, fig, ax = lab._fig(2, 5, w=17, h=4.5)
        for a, (r, tr) in zip(ax, resC + resD):
            if tr is None:
                a.axis("off")
                continue
            lab.plot_gait(a, tr["t"][:-1], tr["phi_tip"], thr, label=False)
            tag = (f"finger-3 gap {1e3 * r['grasp_gap'][2]:.0f} mm" if "azimuth_shift_deg" not in r
                   else f"shift {r['azimuth_shift_deg']} deg")
            a.set_title(f"{tag}, ref={r['posture']}: {r.get('rotation_deg', 0):.0f} deg", fontsize=8, loc="left")
        lab.finish(fig, os.path.join(OUT, "far_finger_and_stroke_end_gaits.png"), plt)

    if "E" in parts:
        # --- E. basin of attraction -----------------------------------------------------
        jobs = [dict(grasp_gap=1e-3 * g, grasp_center_offset=np.array([1e-3 * o, 0, 0]), posture="start",
                     **offset_ik()) for g in BASIN_GAPS_MM for o in BASIN_OFFSETS_MM]
        resE = lab.pmap(job, jobs)
        lab.save_csv(os.path.join(OUT, "basin_offset.csv"), [r for r, _ in resE])
        jobs = [dict(grasp_gap=1e-3 * g, posture="start", U0_sigma=s, seed=sd) for g in INIT_GAPS_MM
                for s in INIT_SIGMAS for sd in range(INIT_SEEDS if s > 0 else 1)]
        resI = lab.pmap(job, jobs)
        lab.save_csv(os.path.join(OUT, "basin_init.csv"), [r for r, _ in resI])
        plt, fig, ax = lab._fig(1, 2, w=12, h=4.2)
        Z = np.full((len(BASIN_GAPS_MM), len(BASIN_OFFSETS_MM)), np.nan)
        for (r, _), (i, j) in zip(resE, [(i, j) for i in range(len(BASIN_GAPS_MM))
                                         for j in range(len(BASIN_OFFSETS_MM))]):
            Z[i, j] = r.get("ratio", np.nan)
        im = ax[0].imshow(Z, origin="lower", cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax[0].set_xticks(range(len(BASIN_OFFSETS_MM)), BASIN_OFFSETS_MM)
        ax[0].set_yticks(range(len(BASIN_GAPS_MM)), BASIN_GAPS_MM)
        ax[0].set_xlabel("grasp center offset along x [mm]")
        ax[0].set_ylabel("nominal fingertip gap [mm]")
        ax[0].set_title("rotation / commanded (posture ref = start pose)", loc="left")
        ax[0].grid(False)
        fig.colorbar(im, ax=ax[0])
        for i, g in enumerate(INIT_GAPS_MM):
            rr = [r for r, _ in resI if abs(r["grasp_gap"] - 1e-3 * g) < 1e-9 and "ratio" in r]
            for s_i, s in enumerate(INIT_SIGMAS):
                v = [r["ratio"] for r in rr if r["U0_sigma"] == s]
                ax[1].scatter(np.full(len(v), s_i + 0.25 * (i - 1)), v, color=lab.SERIES[i], s=14,
                              label=f"gap {g} mm" if s_i == 0 else None)
        ax[1].set_xticks(range(len(INIT_SIGMAS)), [f"sigma={s}" for s in INIT_SIGMAS])
        ax[1].set_ylabel("rotation / commanded")
        ax[1].set_title("random initial controls (5 seeds)", loc="left")
        ax[1].legend(fontsize=7)
        lab.finish(fig, os.path.join(OUT, "basin_of_attraction.png"), plt)


if __name__ == "__main__":
    main()
