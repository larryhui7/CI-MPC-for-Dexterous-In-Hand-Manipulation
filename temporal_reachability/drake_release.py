"""Temporal reachability in Drake physics: release one Allegro finger from the free sphere,
bring it back after T, and see whether the ball is recovered.

Setup  free sphere (1 kg, r 40 mm, mu 1), Allegro palm up, the repo's Drake plant (core/sim.build:
       point contact 3e4 N/m, Hunt-Crossley 5 s/m, 1 kHz, armature 1e-3, effort 10 N m).
Hold   joint PD (kp = Kp = 100, critical kd with armature) to the IK grasp with each tip
       commanded SQUEEZE into the ball, hand gravity compensated (as experiment 13), plus an
       optional force feed-forward tau_ff = J^T lam* (mode "ff"): lam* = the supporting-contact
       forces that minimise the ball's residual acceleration (LP on the measured contacts).
Release at t_r (after SETTLE) finger i is commanded LIFT outside the ball; at t_r + T it is
       commanded back to its hold target. T = inf: never returns (3-finger hold).
Outcome RECOVERED: 1 s after the return the ball is within POS_OK of its pre-release pose and
       the returned finger carries load (> 0.5 N); DROP: centre > 30 mm below (run stops).

  .venv/bin/python temporal_reachability/drake_release.py probe          # T = inf per release / plant / squeeze / mode
  .venv/bin/python temporal_reachability/drake_release.py baseline       # 4-finger hold, nothing released
  .venv/bin/python temporal_reachability/drake_release.py sweep          # T sweep on the configurations that drop
  .venv/bin/python temporal_reachability/drake_release.py report | figure
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "core"))
import numpy as np
from scipy.optimize import linprog

import lab
import scene
import sim

OUT = os.path.join(HERE, "results", "drake")
os.makedirs(OUT, exist_ok=True)
SETTLE = 0.6           # [s] before the release
LIFT = 0.010           # [m] commanded tip clearance while released
POS_OK = 0.010         # [m] recovered: back within this of the pre-release centre ...
ROT_OK = np.radians(10)
AFTER = 1.0            # [s] ... this long after the return command
DROP = 0.030           # [m] centre below the pre-release height: stop
FINGERS = ["index", "middle", "ring", "thumb"]

_P = {}


def problem():
    if "P" not in _P:
        _P["P"] = lab.setup(lab.make_cfg("free", "allegro", kappa=100.0))
    return _P["P"]


_IK = {}


def grasp(gap):
    key = round(gap, 9)
    if key not in _IK:
        P = problem()
        _IK[key] = scene.initial_grasp(P.s, dict(P.cfg, grasp_gap=gap))[:scene.NU]
    return _IK[key]


def nominal_state():
    P = problem()
    x = P.x0.copy()
    x[:scene.NU] = grasp(0.0)
    return x


# ------------------------------ support LP ------------------------------------
def cone_basis(n, k=8):
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = np.cross(n, a); t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    return [(np.cos(2 * np.pi * j / k) * t1 + np.sin(2 * np.pi * j / k) * t2) for j in range(k)]


def support_lp(pts, normals, c0, m, I, mu, f_max=np.inf, Js=None, tau_avail=None):
    """Contact forces F_c = sum_j beta_cj g_cj (8-sided pyramid inscribed in the friction cone),
    normal force <= f_max, optional joint-torque limits |J_c^T F_c| <= tau_avail_c, minimising
    s = max(|a|_inf [m/s^2], |alpha|_inf * R [m/s^2]) of the ball under gravity.
    Returns (s, F (nc, 3), acc (6)); s = 0: statically feasible."""
    nc, ng = len(pts), 8
    R = 0.04
    gens = [[n + mu * np.cos(np.pi / ng) * t for t in cone_basis(n, ng)] for n in normals]
    nv = nc * ng + 1
    A = np.zeros((6, nc * ng))
    for ci in range(nc):
        r = pts[ci] - c0
        for j, gv in enumerate(gens[ci]):
            A[:3, ci * ng + j] = gv / m
            A[3:, ci * ng + j] = np.cross(r, gv) / I
    b0 = np.r_[0, 0, -9.81, 0, 0, 0]
    w = np.r_[np.ones(3), R * np.ones(3)]
    Aub, bub = [], []
    for k in range(6):
        row = np.zeros(nv); row[:-1] = w[k] * A[k]; row[-1] = -1; Aub.append(row); bub.append(-w[k] * b0[k])
        row = np.zeros(nv); row[:-1] = -w[k] * A[k]; row[-1] = -1; Aub.append(row); bub.append(w[k] * b0[k])
    for ci in range(nc):
        if np.isfinite(f_max):
            row = np.zeros(nv); row[ci * ng:(ci + 1) * ng] = 1.0; Aub.append(row); bub.append(f_max)
        if Js is not None:
            JT = Js[ci].T                       # 4 x 3
            for jj in range(JT.shape[0]):
                coef = np.array([JT[jj] @ gv for gv in gens[ci]])
                for sgn in (1, -1):
                    row = np.zeros(nv); row[ci * ng:(ci + 1) * ng] = sgn * coef
                    Aub.append(row); bub.append(max(tau_avail[ci][jj], 0.0))
    cost = np.zeros(nv); cost[-1] = 1.0
    r = linprog(cost, A_ub=np.array(Aub), b_ub=np.array(bub), bounds=[(0, None)] * nv, method="highs")
    beta = r.x[:-1]
    F = np.array([sum(beta[ci * ng + j] * gens[ci][j] for j in range(ng)) for ci in range(nc)])
    return float(r.x[-1]), F, A @ beta + b0


def support_at(S, P, x, keep, mu, f_max=np.inf):
    """support_lp on the measured contacts of fingers `keep` with the plant's torque limits
    (minus the hand gravity compensation)."""
    nu = scene.NU
    geo = sim.tip_geometry(S, P.cfg, x)
    c = scene.object_center(P.cfg, x)
    m = P.cfg["obj_mass"]
    I = 0.4 * m * P.cfg["obj_radius"] ** 2
    gc = sim.gravity_comp(S)
    Js = [geo[f]["J"][:, 4 * f:4 * f + 4] for f in keep]
    tau_av = [S["effort"][4 * f:4 * f + 4] - np.abs(gc[4 * f:4 * f + 4]) for f in keep]
    return support_lp([geo[f]["p"] for f in keep], [-geo[f]["n"] for f in keep], c, m, I, mu,
                      f_max, Js, tau_av), geo


# ------------------------------ one trial -------------------------------------
def trial(release, T, squeeze=0.001, mode="pd", true=None, lift=LIFT, after=AFTER, log=False):
    """Lift the fingers in `release` for T seconds (np.inf: never back). mode pd: joint PD hold
    only; ff: + feed-forward J^T F* of the LP-optimal forces on the remaining fingers (re-solved
    at 100 Hz on the measured contacts, torque limits included)."""
    P = problem()
    nu = scene.NU
    true = dict(true or {})
    S = sim.build(P, dict(true, dt=1e-3))
    mu = true.get("mu", P.cfg["mu"])
    plant = S["plant"]
    x0 = nominal_state()
    sim.set_x(S, x0)
    q_hold, q_lift = grasp(-squeeze), grasp(lift)
    des = plant.get_desired_state_input_port(S["hand"])
    act = plant.get_actuation_input_port()
    plant.get_applied_generalized_force_input_port().FixValue(S["pctx"], np.zeros(plant.num_velocities()))
    release = list(release)
    keep = [f for f in range(4) if f not in release]
    t_r, dt = SETTLE, 1e-3
    t_back = t_r + T
    t_end = (t_r + 1.0) if not np.isfinite(T) else (t_back + after)
    n = int(round(t_end / dt))
    c_ref = q_ref = None
    rec = dict(t=[], c=[], F=[], phi=[])
    tau_ff = np.zeros(nu)
    lost_at = back_at = None
    dropped = False
    lp_res = None
    dev_max, t5, t10 = 0.0, None, None
    for i in range(n):
        t = i * dt
        x = sim.get_x(S)
        q_cmd = q_hold.copy()
        released = t_r <= t < t_back
        if released:
            for f in release:
                q_cmd[4 * f:4 * f + 4] = q_lift[4 * f:4 * f + 4]
        if i % 10 == 0:
            F, _, _ = sim.contacts(S, P.cfg, x)
            c = scene.object_center(P.cfg, x)
            if c_ref is None and t >= t_r:
                c_ref, q_ref = c.copy(), x[nu:nu + 4].copy()
            tau_ff = np.zeros(nu)
            if (mode == "ff" and released) or (lp_res is None and t >= t_r):
                (res, Fs, _), geo = support_at(S, P, x, keep, mu)
                if lp_res is None:
                    lp_res = res          # residual at the release instant
                if mode == "ff" and released:
                    for k, f in enumerate(keep):
                        tau_ff += geo[f]["J"].T @ Fs[k]
            fn = np.linalg.norm(F, axis=1)
            if release and t >= t_r and lost_at is None and fn[release].max() < 0.05:
                lost_at = t - t_r
            if release and np.isfinite(T) and t >= t_back and back_at is None and fn[release].min() > 0.5:
                back_at = t - t_r
            if log:
                rec["t"].append(t); rec["c"].append(c); rec["F"].append(F)
                rec["phi"].append([g["phi"] for g in sim.tip_geometry(S, P.cfg, x)])
        des.FixValue(S["pctx"], np.r_[np.clip(q_cmd, *P.q_lim), np.zeros(nu)])
        act.FixValue(S["pctx"], np.clip(sim.gravity_comp(S) + tau_ff, -S["effort"], S["effort"]))
        S["sim"].AdvanceTo((i + 1) * dt)
        x = sim.get_x(S)
        c = scene.object_center(P.cfg, x)
        if not np.all(np.isfinite(x)) or (c_ref is not None and c_ref[2] - c[2] > DROP):
            dropped = True
            break
        if c_ref is not None:
            dev = float(np.linalg.norm(c - c_ref))
            dev_max = max(dev_max, dev)
            if dev > 0.005 and t5 is None:
                t5 = t + dt - t_r
            if dev > 0.010 and t10 is None:
                t10 = t + dt - t_r
    x = sim.get_x(S)
    c = scene.object_center(P.cfg, x)
    ang = 2 * np.arccos(min(1.0, abs(float(np.dot(x[nu:nu + 4], q_ref))))) if q_ref is not None else np.nan
    F, _, _ = sim.contacts(S, P.cfg, x)
    pos_err = float(np.linalg.norm(c - c_ref)) if c_ref is not None else np.nan
    held = (not dropped) and pos_err <= POS_OK and ang <= ROT_OK
    load = float(np.linalg.norm(F[release], axis=1).min()) if release else np.inf
    out = dict(release=release, T=float(T), squeeze=squeeze, mode=mode, true=true, lift=lift,
               dropped=dropped, pos_err=pos_err, ang_err=float(ang), held=bool(held), return_load=load,
               recovered=bool(held and (not np.isfinite(T) or load > 0.5)),
               lost_at=lost_at, back_at=back_at, dev_max=dev_max, t5=t5, t10=t10, lp_res=lp_res,
               hold_F=None)
    if log:
        out["log"] = {k: np.array(v).tolist() for k, v in rec.items()}
    return out


def _job(kw):
    try:
        return trial(**kw)
    except Exception as e:  # noqa
        return dict(kw, error=repr(e))


def run_pool(jobs, workers):
    from multiprocessing import get_context
    with get_context("spawn").Pool(workers, maxtasksperchild=4) as pool:
        return pool.map(_job, jobs)


def name(r):
    t = r["true"] or {}
    return (f"eff {t.get('effort_limit', 10)} mu {t.get('mu', 1.0)} sq {1e3 * r['squeeze']:.1f}mm "
            f"rel {'+'.join(FINGERS[f] for f in r['release']):12s} {r['mode']}")


PLANTS = [dict(), dict(effort_limit=0.7), dict(mu=0.5), dict(effort_limit=0.7, mu=0.5)]
RELEASES = [(0,), (1,), (2,), (3,), (0, 1), (1, 2), (0, 2)]


def cmd_probe(a):
    jobs = [dict(release=rl, T=np.inf, squeeze=sq, mode=md, true=pl)
            for pl in PLANTS for sq in a.squeeze for rl in RELEASES for md in a.modes]
    rows = run_pool(jobs, a.workers)
    json.dump(rows, open(os.path.join(OUT, "probe.json"), "w"), indent=1, default=float)
    for r in rows:
        if "error" in r:
            print("ERROR", r); continue
        print(f"{name(r)}  holds {str(r['held']):5s}  LP residual {r['lp_res']:.2f} m/s^2  "
              f"t5 {r['t5']}  t10 {r['t10']}")


def cmd_baseline(a):
    """4-finger hold, nothing released: which (plant, squeeze) hold at all."""
    rows = run_pool([dict(release=(), T=np.inf, squeeze=sq, mode="pd", true=pl)
                     for pl in PLANTS for sq in a.squeeze], a.workers)
    json.dump(rows, open(os.path.join(OUT, "baseline.json"), "w"), indent=1, default=float)
    for r in rows:
        print(r["true"], r["squeeze"], "holds", r["held"], "dev_max mm", round(1e3 * r["dev_max"], 2))


def cmd_sweep(a):
    probe = json.load(open(os.path.join(OUT, "probe.json")))
    base = json.load(open(os.path.join(OUT, "baseline.json")))   # 4-finger hold, nothing released
    bad = {(json.dumps(b["true"], sort_keys=True), b["squeeze"]) for b in base if not b["held"]}
    cand = [r for r in probe if "error" not in r and not r["held"]
            and (json.dumps(r["true"], sort_keys=True), r["squeeze"]) not in bad]
    print(f"{len(cand)} configurations drop without a return (baseline holds)")
    Ts = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.2, 0.3]
    jobs = [dict(release=r["release"], T=T, squeeze=r["squeeze"], mode=r["mode"], true=r["true"])
            for r in cand for T in Ts]
    rows = run_pool(jobs, a.workers)
    json.dump(rows, open(os.path.join(OUT, "sweep.json"), "w"), indent=1, default=float)
    cmd_report(a)


def cmd_report(a):
    probe = json.load(open(os.path.join(OUT, "probe.json")))
    rows = json.load(open(os.path.join(OUT, "sweep.json"))) if os.path.exists(os.path.join(OUT, "sweep.json")) else []
    groups = {}
    for r in rows:
        if "error" in r:
            continue
        groups.setdefault(name(r), []).append(r)
    pr = {name(r): r for r in probe if "error" not in r}
    print("\nconfigurations that drop when the finger(s) never return, and their recovery windows:")
    for k, g in groups.items():
        g.sort(key=lambda r: r["T"])
        ok = [r["T"] for r in g if r["recovered"]]
        p = pr[k]
        lost = [r["lost_at"] for r in g if r["lost_at"] is not None]
        print(f"  {k}: LP residual {p['lp_res']:.2f} m/s^2, t(5 mm) {p['t5']}, recovered at T = "
              f"{[round(1e3 * t) for t in ok]} ms; contact lost after {1e3 * min(lost) if lost else None} ms")
        for r in g:
            print(f"      T {1e3 * r['T']:4.0f} ms  recovered {str(r['recovered']):5s} dev_max {1e3 * r['dev_max']:5.1f} mm"
                  f"  back_at {r['back_at']}  pos_err {1e3 * r['pos_err']:.1f} mm")



def figure():
    """results/drake/windows.png: drift time t(5 mm) and longest recovered release vs the LP residual."""
    import collections
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = json.load(open(os.path.join(OUT, "sweep.json")))
    probe = {name(r): r for r in json.load(open(os.path.join(OUT, "probe.json"))) if "error" not in r}
    G = collections.defaultdict(list)
    for r in rows:
        if "error" not in r:
            G[name(r)].append(r)
    pts = []
    for k, g in G.items():
        g.sort(key=lambda r: r["T"])
        Tr = 0.0
        for r in g:
            if not r["recovered"]:
                break
            Tr = r["T"]
        p = probe[k]
        pts.append((p["lp_res"], p["t5"], Tr, p["mode"]))
    pts = np.array([(a, b, c, m == "ff") for a, b, c, m in pts], float)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    a = np.linspace(0.03, 7, 300)
    ax.plot(a, 1e3 * np.sqrt(2 * 0.005 / a), color="#5f6368", lw=1, ls="--", label="sqrt(2*5 mm / a)  (reduced model)")
    for ff, mk in ((0, "o"), (1, "s")):
        m = pts[:, 3] == ff
        lab = "ff (LP forces fed forward)" if ff else "pd hold"
        ax.scatter(np.maximum(pts[m, 0], 0.03), 1e3 * pts[m, 1], marker=mk, s=18, facecolors="none",
                   edgecolors="#1a73e8", label=f"t(5 mm drift), {lab}")
        ax.scatter(np.maximum(pts[m, 0], 0.03), 1e3 * pts[m, 2] + 0.5, marker=mk, s=14, color="#d93025",
                   alpha=0.7, label=f"longest recovered release, {lab}")
    ax.axhspan(100, 400, color="#fbbc04", alpha=0.12, lw=0)
    ax.text(0.035, 300, "typical finger reposition / CI-MPC step (>= 100 ms)", fontsize=7, color="#5f6368")
    ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=10)
    ax.set_ylim(0, 400)
    ax.set_xlabel("residual acceleration of the best supporting wrench [m/s^2] (0 plotted at 0.03)")
    ax.set_ylabel("time [ms]")
    ax.legend(frameon=False, fontsize=6.5, loc="lower left")
    ax.set_title("Allegro + free 1 kg sphere in Drake: 93 releases that drop if not returned", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "windows.png"), dpi=150)
    print("saved", os.path.join(OUT, "windows.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probe", "baseline", "sweep", "report", "figure"])
    ap.add_argument("--squeeze", type=float, nargs="+", default=[0.0005, 0.001, 0.002])
    ap.add_argument("--modes", nargs="+", default=["pd", "ff"])
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    {"probe": cmd_probe, "baseline": cmd_baseline, "sweep": cmd_sweep, "report": cmd_report, "figure": lambda _: figure()}[a.cmd](a)

