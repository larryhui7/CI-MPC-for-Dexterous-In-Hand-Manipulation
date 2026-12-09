"""Can the free Allegro sphere be finger-gaited? kappa x object mass x reference speed.

At kappa = 100 the planner never plans a true release on the free sphere (force at a
distance), so every low-level controller keeps pressing. At kappa >= 3000 the plan does
release, but rarely, and every Drake run that gaited dropped the ball at a handoff
(FINDINGS_2026-12-03.md sec. 9). Two task properties may work against gaiting:
  - mass 1.0 kg (hinge task: 0.1 kg): three fingers must carry ~10 N during a handoff;
  - omega 0.29 rad/s (133 deg in 8 s): reachable by rolling/sliding, no need to regrasp.

  planning model  CI-MPC executed in its own smoothed model (lab.closed_loop)
  physics         Drake + low-level controller, gains from
                  results/controller_tracking/tuned_gains_free_kappa<K>.json
                  (tuned at 1.0 kg, omega 0.29: not retuned per mass / speed)

A real release = gap > 3 mm AND force < 0.5 N, both for >= 0.1 s (planned force in the
planning model, measured force in physics; same definition as homing_gait.py).

  .venv/bin/python experiments/05_planning_execution_gap/gait_sweep.py run     # all runs (skips existing)
  .venv/bin/python experiments/05_planning_execution_gap/gait_sweep.py report  # table + csv
  .venv/bin/python experiments/05_planning_execution_gap/gait_sweep.py plot
  .venv/bin/python experiments/05_planning_execution_gap/gait_sweep.py video   # videos of the runs that gait
  .venv/bin/python experiments/05_planning_execution_gap/gait_sweep.py tune    # retune gains per mass / speed
"""
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "core"))
import numpy as np

import lab
import scene
import sim

HAND = "allegro"
STEPS = 80
KAPPAS = [3000.0, 10000.0]
MASSES = [1.0, 0.3, 0.1]
OMEGAS = [0.29, 0.79]
CTRLS = ["contact", "osc"]
GAP, F_OFF, MIN_S = 0.003, 0.5, 0.1
DROP_V, DROP_N, SKIP_S = 100.0, 5, 0.1   # drop = centre speed > 100 mm/s for 5 ticks, after 0.1 s
GAIT_T0 = 0.2   # [s] releases starting earlier are fingers separating from a ball that is already falling
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "gait_sweep")
os.makedirs(OUT, exist_ok=True)
CONFIGS = list(itertools.product(KAPPAS, MASSES, OMEGAS))


def gains(kappa, ctrl):
    f = os.path.join(HERE, "results", "controller_tracking", f"tuned_gains_free_kappa{kappa:g}.json")
    return json.load(open(f))[ctrl]["gains"]


def problem(kappa, mass, omega):
    return lab.setup(lab.make_cfg("free", HAND, kappa=float(kappa), obj_mass=float(mass), omega_ref=float(omega)))


def path(kind, kappa, mass, omega, ctrl=None):
    return os.path.join(OUT, f"{kind}_k{kappa:g}_m{mass:g}_w{omega:g}" + (f"_{ctrl}" if ctrl else "") + ".npz")


def release_runs(mask, dt):
    """[(start, end)] of True-runs lasting >= MIN_S, in seconds."""
    out, start = [], None
    for i, v in enumerate(list(np.asarray(mask, bool)) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if (i - start) * dt >= MIN_S - 1e-9:
                out.append((start * dt, i * dt))
            start = None
    return out


def gait(phi, F, dt):
    rel = [release_runs((phi[:, f] > GAP) & (F[:, f] < F_OFF), dt) for f in range(phi.shape[1])]
    return dict(releases=[len(r) for r in rel], release_starts=sorted(round(s, 2) for r in rel for s, _ in r),
                fingers_released=int(sum(len(r) > 0 for r in rel)), max_gap_mm=list(np.round(1e3 * phi.max(0), 1)))


# ------------------------------ jobs -----------------------------------------
def job(spec):
    kind, kappa, mass, omega, ctrl = spec
    P = problem(kappa, mass, omega)
    try:
        if kind == "model":
            log = lab.closed_loop(P, STEPS, log_pred=False)
            np.savez(path("model", kappa, mass, omega), x=np.asarray(log["x"]), f=np.asarray(log["f"]),
                     yaw=np.asarray(log["yaw"]), yaw_ref=np.asarray(log["yaw_ref"]), t=np.asarray(log["t"]))
        else:
            out = sim.run(P, ctrl, STEPS, true=gains(kappa, ctrl))
            np.savez(path("phys", kappa, mass, omega, ctrl), **out)
    except Exception as e:  # planner crash: record it and keep the sweep going
        np.savez(path(kind, kappa, mass, omega, ctrl if kind == "phys" else None), error=str(e)[:200])
    print("done", spec, flush=True)


def run():
    jobs = [("model", k, m, w, None) for k, m, w in CONFIGS] + \
           [("phys", k, m, w, c) for k, m, w in CONFIGS for c in CTRLS]
    jobs = [j for j in jobs if not os.path.exists(path(j[0], *j[1:4], j[4]))]
    print(f"{len(jobs)} runs to do", flush=True)
    if jobs:
        lab.pmap(job, jobs)
    report()


# ------------------------------ analysis -------------------------------------
def model_row(kappa, mass, omega):
    o = dict(np.load(path("model", kappa, mass, omega)))
    row = dict(kind="model", kappa=kappa, mass=mass, omega=omega, ctrl="-")
    if "error" in o:
        return dict(row, error=str(o["error"]))
    P = problem(kappa, mass, omega)
    X, F = o["x"][:STEPS], np.linalg.norm(o["f"], axis=-1)[:STEPS]
    c = np.array([scene.object_center(P.cfg, x) for x in o["x"]])
    rot = (o["yaw"][-1] - o["yaw"][0]) / (o["yaw_ref"][-1] - o["yaw_ref"][0])
    return dict(row, held_s=None, rotation_pct=round(100 * float(rot)), max_drift_mm=round(1e3 * float(
        np.linalg.norm(c - c[0], axis=1).max()), 1), min_planned_F=round(float(F.min()), 2),
                **gait(lab.tip_phi(P, X), F, P.cfg["h"]))


def phys_row(kappa, mass, omega, ctrl, f=None):
    o = dict(np.load(f or path("phys", kappa, mass, omega, ctrl)))
    row = dict(kind="physics", kappa=kappa, mass=mass, omega=omega, ctrl=ctrl)
    if "error" in o:
        return dict(row, error=str(o["error"]))
    P = problem(kappa, mass, omega)
    t = o["ll_t"]
    c = np.array([scene.object_center(P.cfg, x) for x in o["ll_x"]])
    v = 1e3 * np.linalg.norm(np.diff(c, axis=0), axis=1) / 0.01
    fast = (np.convolve(v > DROP_V, np.ones(DROP_N), "valid") >= DROP_N) & (t[1:len(v) - DROP_N + 2] > SKIP_S)
    ts = float(t[1 + int(np.argmax(fast))]) if fast.any() else None
    m, k = t <= (ts or np.inf), o["t"] <= (ts or np.inf)
    rot = (o["yaw"][k][-1] - o["yaw"][0]) / (o["yaw_ref"][k][-1] - o["yaw_ref"][0])
    # planned releases (first planned state of each plan made before the drop)
    Fp = np.linalg.norm(o["F_plan"], axis=-1)
    phi_p = np.array([lab.tip_phi(P, Xp[1:2])[0] for Xp in o["X_pred"]])
    kp = np.arange(len(Fp)) * P.cfg["h"] < (ts or np.inf)
    g = gait(np.asarray(o["ll_phi"])[m], np.linalg.norm(o["ll_F"], axis=-1)[m], 0.01)
    last = [s for s in g["release_starts"] if ts is not None and s <= ts]
    return dict(row, held_s=ts, rotation_pct=round(100 * float(rot)),
                yaw_err_deg=round(float(np.degrees(np.abs(o["yaw"][k] - o["yaw_ref"][k]).mean())), 2),
                gait_releases=sum(s >= GAIT_T0 for s in g["release_starts"]),
                max_drift_mm=round(1e3 * float(np.linalg.norm(c[m] - c[0], axis=1).max()), 1),
                planned_releases=gait(phi_p[kp], Fp[kp], P.cfg["h"])["releases"],
                plan_failures=int(np.sum(o["fail"][:int(kp.sum())])),
                drop_after_release_s=round(ts - last[-1], 2) if last else None, **g)


def rows():
    out = []
    for k, m, w in CONFIGS:
        if os.path.exists(path("model", k, m, w)):
            out.append(model_row(k, m, w))
        for c in CTRLS:
            if os.path.exists(path("phys", k, m, w, c)):
                out.append(phys_row(k, m, w, c))
    return out


def report():
    rr = rows()
    lab.save_csv(os.path.join(OUT, "gait_sweep.csv"), [{k: str(v) for k, v in r.items()} for r in rr])
    for r in rr:
        tag = f"{r['kind']:7s} k={r['kappa']:<6g} m={r['mass']:<4g} w={r['omega']:<5g} {r['ctrl']:>7s}"
        if "error" in r:
            print(tag, "ERROR", r["error"][:90])
            continue
        held = "" if r["kind"] == "model" else ("held 8 s   " if r["held_s"] is None else f"drop {r['held_s']:4.2f} s")
        extra = "" if r["kind"] == "model" else (f" | plan rel {r['planned_releases']} fails {r['plan_failures']}"
                                                f" | drop {r['drop_after_release_s']} s after last release")
        print(f"{tag} {held} rot {r['rotation_pct']:4d}% drift {r['max_drift_mm']:6.1f} mm | releases {r['releases']}"
              f" ({r['fingers_released']} fingers) at {r['release_starts']}{extra}", flush=True)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rr = [r for r in rows() if "error" not in r]
    fig, ax = plt.subplots(len(KAPPAS), 3, figsize=(15, 4.2 * len(KAPPAS)), squeeze=False)
    col = {"-": "#202124", "contact": "#e8613c", "osc": "#8e44ad"}
    for i, k in enumerate(KAPPAS):
        for wi, w in enumerate(OMEGAS):
            for c in ["-"] + CTRLS:
                sel = [r for r in rr if r["kappa"] == k and r["omega"] == w and r["ctrl"] == c]
                if not sel:
                    continue
                ms = [r["mass"] for r in sel]
                ls = "-" if wi == 0 else "--"
                lab_ = f"{'planning model' if c == '-' else c}, ω {w:g}"
                ax[i, 0].plot(ms, [sum(r["releases"]) for r in sel], "o" + ls, color=col[c], label=lab_)
                ax[i, 1].plot(ms, [r["fingers_released"] for r in sel], "o" + ls, color=col[c], label=lab_)
                if c != "-":
                    ax[i, 2].plot(ms, [8.0 if r["held_s"] is None else r["held_s"] for r in sel], "s" + ls,
                                  color=col[c], label=lab_)
        ax[i, 0].set_ylabel(f"κ = {k:g}\nreal releases (all fingers, 8 s)")
        ax[i, 1].set_ylabel("fingers that release at least once")
        ax[i, 2].set_ylabel("ball held for [s]")
        ax[i, 2].set_ylim(0, 8.5)
        for a in ax[i]:
            a.set_xscale("log")
            a.set_xlabel("object mass [kg]")
            a.legend(fontsize=7)
    fig.suptitle("Free Allegro sphere: real finger releases (gap > 3 mm and force < 0.5 N for ≥ 0.1 s) vs "
                 "κ, mass and reference speed; physics gains tuned at 1 kg, ω 0.29", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "gait_sweep.png"), dpi=130)
    print("saved", os.path.join(OUT, "gait_sweep.png"))


# ------------------------------ videos ---------------------------------------
COLORS = ["#2a78d4", "#e8613c", "#1aa37a", "#f2a516"]
CTRL_NAME = {"contact": "paper's contact controller (LQ admittance)", "osc": "operational-space control + force feed-forward"}


def video_one(spec):
    """Render a saved physics run (no re-simulation: the video is the run in the table)."""
    import render
    kappa, mass, omega, ctrl = spec[:4]
    g_, f, tag = spec[4:] if len(spec) > 4 else (gains(kappa, ctrl), None, "")
    r = phys_row(kappa, mass, omega, ctrl, f)
    o = dict(np.load(f or path("phys", kappa, mass, omega, ctrl)))
    P = problem(kappa, mass, omega)
    t, X = np.r_[0.0, o["ll_t"]], np.vstack([P.x0, o["ll_x"]])
    tp = o["ll_t"]
    phi, F = 1e3 * np.asarray(o["ll_phi"]), np.linalg.norm(o["ll_F"], axis=-1)
    c = np.array([scene.object_center(P.cfg, x) for x in X])
    drift = 1e3 * np.linalg.norm(c - c[0], axis=1)
    nf = phi.shape[1]
    panels = [
        dict(title="object yaw [deg]", t=o["t"], series=[("object", np.degrees(o["yaw"]), COLORS[0], "-"),
                                                         ("reference", np.degrees(o["yaw_ref"]), "#9aa0a6", "--")]),
        dict(title="fingertip gap to ball [mm]", t=tp, ylim=(-1, max(20.0, float(np.nanmax(phi[t[1:] <= (r["held_s"] or 9)])) + 2)),
             series=[(f"finger {f + 1}", phi[:, f], COLORS[f % 4], "-") for f in range(nf)],
             hlines=[(1e3 * GAP, "release gap 3 mm")]),
        dict(title="measured contact force [N]", t=tp,
             series=[(f"finger {f + 1}", F[:, f], COLORS[f % 4], "-") for f in range(nf)],
             hlines=[(F_OFF, "release force 0.5 N")]),
        dict(title="ball position drift [mm]" + (" (axis capped: the ball falls after the drop)" if r["held_s"] else ""),
             t=t, series=[("drift", drift, COLORS[1], "-")],
             ylim=(0, max(10.0, 2 * float(drift[t <= (r["held_s"] or np.inf)].max()))))]
    # real releases before the drop, per finger
    ph, keep = np.asarray(o["ll_phi"]), tp <= (r["held_s"] or np.inf)
    rel = []
    for f in range(nf):
        for s, e in release_runs((ph[keep, f] > GAP) & (F[keep, f] < F_OFF), 0.01):
            rel.append((s, f"f{f + 1} {s:.1f}-{e:.1f} s"))
    rel = [x for _, x in sorted(rel)]
    held = (f"held for the whole {STEPS * P.cfg['h']:g} s" if r["held_s"] is None else
            f"dropped at {r['held_s']:.2f} s" + (f" ({r['drop_after_release_s']:.2f} s after the last release began)"
                                                if r["drop_after_release_s"] is not None else ""))
    res = (f"{held}; before any drop: rotation {r['rotation_pct']}% of commanded, max drift {r['max_drift_mm']:.0f} mm, "
           f"planner failures {r['plan_failures']}; {len(rel)} real finger releases ({', '.join(rel)}); "
           f"releases in the plans: {r['planned_releases']} per finger.")
    caption = (f"05  |  Allegro (4 fingers, 16 DOF)  |  free 6-DOF sphere (gravity)  |  second-order physics plant (Drake)\n"
               f"Planner smoothing kappa = {kappa:g}, ball mass {mass:g} kg, reference speed {omega:g} rad/s "
               f"({np.degrees(omega * STEPS * P.cfg['h']):.0f} deg in 8 s). Low-level controller: {CTRL_NAME[ctrl]}, " +
               (f"gains {g_} (retuned for this mass and speed). " if tag else f"gains {g_} (tuned at 1 kg, 0.29 rad/s; not retuned). ") +
               f"A real release = gap > 3 mm and measured force < 0.5 N for >= 0.1 s.\n\nResult of this run: {res}")
    name = f"allegro_free_k{kappa:g}_m{mass:g}_w{omega:g}_{ctrl}{tag}.mp4"
    out = os.path.join(OUT, "videos", name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    render.write_video(out, P, t, X, f"Finger gaiting sweep: kappa {kappa:g}, {mass:g} kg, {omega:g} rad/s, {ctrl}" + (", retuned gains" if tag else ""),
                       caption, panels, P.cfg["contact_phi"], fps=25)
    print("video", out, "|", res, flush=True)


def videos():
    """Videos of every physics run with a real release before any drop that starts >= 0.2 s in
    (earlier "releases" are fingers separating from a ball that is already falling at ~0.3 s)."""
    sel = [(r["kappa"], r["mass"], r["omega"], r["ctrl"]) for r in rows()
           if r["kind"] == "physics" and "error" not in r and r["gait_releases"] > 0]
    print(f"{len(sel)} gaiting runs: {sel}", flush=True)
    if sel:
        lab.pmap(video_one, sel)


# ------------------------------ retuning -------------------------------------
# Gains per (kappa, mass, omega) setting other than 1 kg / 0.29 rad/s (already tuned there by
# controller_tracking.py tune --kappa K). Selection as controller_tracking.py --kappa: the longest
# hold, then (within HOLD_TOL of it) the most real releases starting >= GAIT_T0, then yaw error.
TUNE_GRID = {
    "contact": [dict(cc_w_f=wf, cc_w_u=wu, kp_scale=k) for wf in (0.001, 0.01, 0.1, 0.3)
                for k in (0.25, 0.5, 1.0) for wu in (3.0, 30.0)],
    "osc": [dict(osc_omega=float(w), osc_k_null=kn) for w in (25, 50, 100, 150, 250) for kn in (3.0, 10.0, 30.0)],
}
HOLD_TOL = 0.25
TUNE_CONFIGS = [c for c in CONFIGS if not (c[1] == 1.0 and c[2] == 0.29)]
TUNE_DIR = os.path.join(OUT, "tune")


def tune_path(kappa, mass, omega, ctrl, g):
    os.makedirs(TUNE_DIR, exist_ok=True)
    return os.path.join(TUNE_DIR, f"k{kappa:g}_m{mass:g}_w{omega:g}_{ctrl}_"
                        + "_".join(f"{k}{v:g}" for k, v in sorted(g.items())) + ".npz")


def tune_job(spec):
    kappa, mass, omega, ctrl, g = spec
    try:
        out = sim.run(problem(kappa, mass, omega), ctrl, STEPS, true=g)
        np.savez(tune_path(*spec), **out)
    except Exception as e:
        np.savez(tune_path(*spec), error=str(e)[:200])
    print("done", spec, flush=True)


def tune_rows():
    rows = []
    for k, m, w in TUNE_CONFIGS:
        for c, grid in TUNE_GRID.items():
            for g in grid:
                f = tune_path(k, m, w, c, g)
                if os.path.exists(f):
                    rows.append(dict(phys_row(k, m, w, c, f), gains=g, file=f))
    return rows


def pick(cand):
    cand = [r for r in cand if "error" not in r]
    if not cand:
        return None
    held = lambda r: STEPS * 0.1 if r["held_s"] is None else r["held_s"]
    top = max(held(r) for r in cand)
    return min((r for r in cand if held(r) >= top - HOLD_TOL), key=lambda r: (-r["gait_releases"], r["yaw_err_deg"]))


def tune():
    jobs = [(k, m, w, c, g) for k, m, w in TUNE_CONFIGS for c, grid in TUNE_GRID.items() for g in grid
            if not os.path.exists(tune_path(k, m, w, c, g))]
    print(f"{len(jobs)} tuning runs to do", flush=True)
    if jobs:
        lab.pmap(tune_job, jobs)
    rows = tune_rows()
    lab.save_csv(os.path.join(OUT, "tuning.csv"), [{k: str(v) for k, v in r.items() if k != "file"} for r in rows])
    best, sel = {}, []
    for k, m, w in TUNE_CONFIGS:
        for c in TUNE_GRID:
            cand = [r for r in rows if (r["kappa"], r["mass"], r["omega"], r["ctrl"]) == (k, m, w, c)]
            b = pick(cand)
            if b is None:
                continue
            ok = [r for r in cand if "error" not in r]
            held8 = [r for r in ok if r["held_s"] is None]
            most = max(ok, key=lambda r: (r["gait_releases"], STEPS if r["held_s"] is None else r["held_s"]))
            best[f"k{k:g}_m{m:g}_w{w:g}_{c}"] = dict(gains=b["gains"], held_s=b["held_s"], gait_releases=b["gait_releases"],
                                                    releases=b["releases"], yaw_err_deg=b["yaw_err_deg"])
            held = "held 8 s  " if b["held_s"] is None else f"drop {b['held_s']:4.2f} s"
            print(f"k={k:<6g} m={m:<4g} w={w:<5g} {c:>7s} best {str(b['gains']):58s} {held} gait releases "
                  f"{b['gait_releases']} {b['releases']} yaw err {b['yaw_err_deg']:.1f} deg | {len(held8)}/{len(ok)} "
                  f"settings hold 8 s | most releases: {most['gait_releases']} ({most['gains']}, "
                  f"{'held' if most['held_s'] is None else 'drop %.2f s' % most['held_s']})", flush=True)
            sel.append(b)
    with open(os.path.join(OUT, "tuned_gains.json"), "w") as fh:
        json.dump(best, fh, indent=2, default=float)
    vids = [(r["kappa"], r["mass"], r["omega"], r["ctrl"], r["gains"], r["file"], "_retuned") for r in sel
            if r["gait_releases"] > 0]
    print(f"{len(vids)} selected settings gait: rendering videos", flush=True)
    if vids:
        lab.pmap(video_one, vids)


if __name__ == "__main__":
    {"run": run, "report": report, "plot": plot, "video": videos, "tune": tune}[sys.argv[1]]()
