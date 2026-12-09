"""Is it the plan or the low-level controller? Three checks on the free Allegro sphere.

  stroke  What becomes of a planned lift-off in physics? Per finger and 100 Hz sample, the plan's
          phase (lift-off: its next-step fingertip gap > 3 mm; stroke: otherwise) against the measured
          contact and the fingertip's velocity relative to the ball surface along the turning direction.
          Data: homing_gait.py physics runs at W_r = 0.1, kappa = 100 (ball held 8 s).
  gap     Why does a ball dropped 5+ mm from the fingers fall? The planning model from the same open
          start (fingers 5 / 10 / 20 mm away, homing reference = start pose) against Drake
          (free_physics.py, experiment 02 section B, kappa = 100).
  fall    Why does the ball fall in a held grasp? Every Drake run of homing_gait.py (W_r and kappa
          sweeps): in the 0.3 s before the drop, how many fingers the plan lifts (> 3 mm) while
          still loading them, and how many really touch; held runs as reference.
  plot    Figure results/why_plan_fails.png (needs the three steps above).

  .venv/bin/python experiments/05_planning_execution_gap/why_plan_fails.py stroke|gap|fall|plot
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "core"))
import numpy as np

import lab
import scene
import sim

HG = os.path.join(HERE, "results", "homing_gait")
OUT = os.path.join(HERE, "results", "why_plan_fails")
os.makedirs(OUT, exist_ok=True)
FP02 = os.path.join(HERE, "..", "02_contact_mode_discovery", "results", "free_physics")
GAP, F_TOUCH = 3.0, 0.5   # [mm], [N]
HOLD = ["contact", "osc", "ff_pos", "ff_torque"]
COL = {"ff_torque": "#2a78d6", "ff_pos": "#1baf7a", "contact": "#eb6834", "osc": "#8e44ad", "pd": "#7f8c8d"}


def quat_R(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def omega(R0, R1, dt):
    """World angular velocity taking R0 to R1 over dt (small rotation)."""
    W = (R1 @ R0.T - R1.T @ R0.T.T) / 2  # ~ skew(w dt) for small rotations: (dR - dR^T)/2
    dR = R1 @ R0.T
    S = (dR - dR.T) / 2
    return np.array([S[2, 1], S[0, 2], S[1, 0]]) / dt


def planned_next_gap(P, o):
    return 1e3 * np.array([lab.tip_phi(P, Xp[1:2])[0] for Xp in o["X_pred"]])


# ------------------------------ stroke ---------------------------------------
def stroke():
    P = lab.setup(lab.make_cfg("free", "allegro", w_posture=0.1))
    nu = scene.NU
    res = {}
    for c in HOLD:
        o = np.load(os.path.join(HG, f"phys_wr0.1_{c}.npz"))
        S = sim.build(P, {"pd": c != "osc"})
        X, tl = o["ll_x"], o["ll_t"]
        n, nf = len(X), len(scene.FINGERS)
        phip = planned_next_gap(P, o)                                  # (80, nf)
        k = np.minimum((tl / P.cfg["h"] - 1e-9).astype(int), len(phip) - 1)
        lift = phip[k] > GAP                                           # plan phase per sample
        Fm = np.linalg.norm(o["ll_F"], axis=-1)
        gap_m = 1e3 * o["ll_phi"]
        P_tip = np.zeros((n, nf, 3))
        for i, x in enumerate(X):
            sim.set_x(S, x)
            for f, g in enumerate(sim.tip_geometry(S, P.cfg, x)):
                P_tip[i, f] = g["p"]
        C = np.array([scene.object_center(P.cfg, x) for x in X])
        R = np.array([quat_R(x[nu:nu + 4]) for x in X])
        dt = np.diff(tl).mean()
        v_rel_t = np.full((n, nf), np.nan)
        v_tip_t = np.full((n, nf), np.nan)
        for i in range(1, n - 1):
            w = omega(R[i - 1], R[i + 1], 2 * dt)
            vc = (C[i + 1] - C[i - 1]) / (2 * dt)
            for f in range(nf):
                r = P_tip[i, f] - C[i]
                nrm = r / np.linalg.norm(r)
                t_hat = np.cross([0, 0, 1.0], r)
                t_hat -= nrm * (t_hat @ nrm)
                if np.linalg.norm(t_hat) < 1e-6:
                    continue
                t_hat /= np.linalg.norm(t_hat)                         # direction the ball surface turns
                v_tip = (P_tip[i + 1, f] - P_tip[i - 1, f]) / (2 * dt)
                v_ball = vc + np.cross(w, r)
                v_rel_t[i, f] = 1e3 * (v_tip - v_ball) @ t_hat         # + : tip ahead of the surface
                v_tip_t[i, f] = 1e3 * v_tip @ t_hat                    # + : tip moving with the turn
        ok = (tl > 0.2)[:, None] & np.isfinite(v_rel_t)
        touch = Fm > F_TOUCH
        r = {}
        for ph, m in (("stroke", ~lift), ("liftoff", lift)):
            mm = ok & m
            r[ph] = dict(share=float(mm.sum() / ok.sum()), touching=float(touch[mm].mean()),
                         gap_med_mm=float(np.median(gap_m[mm])), force_med_N=float(np.median(Fm[mm])),
                         tip_vel_med=float(np.median(v_tip_t[mm])), slip_med=float(np.median(v_rel_t[mm])),
                         slip_abs_med=float(np.median(np.abs(v_rel_t[mm]))),
                         slip_backward=float((v_rel_t[mm] < -2).mean()))
        res[c] = r
        np.savez(os.path.join(OUT, f"stroke_{c}.npz"), tl=tl, lift=lift, gap=gap_m, F=Fm, v_rel=v_rel_t, v_tip=v_tip_t,
                 phip=phip)
        print(c, json.dumps(r, indent=None), flush=True)
    json.dump(res, open(os.path.join(OUT, "stroke.json"), "w"), indent=1)


# ------------------------------ gap ------------------------------------------
def gap():
    res = {}
    for g in (5, 10, 20):
        P = lab.setup(lab.make_cfg("free", "allegro", grasp_gap=g * 1e-3))
        nu = scene.NU
        log = lab.closed_loop(P, 10, q_r_ref=P.x0[:nu], log_pred=False)
        c = np.array([scene.object_center(P.cfg, x) for x in log["x"]])
        F = np.asarray(log["f"])
        phi = 1e3 * lab.tip_phi(P, np.asarray(log["x"])[:len(F)])
        dz_model = 1e3 * (c[:, 2] - c[0, 2])
        o = np.load(os.path.join(FP02, f"allegro_contact_B_gap{g}_kappa100.npz"))
        cp = np.array([scene.object_center(P.cfg, x) for x in o["ll_x"]])
        res[g] = dict(t_model=list(np.asarray(log["t"])), dz_model_mm=list(dz_model),
                      plan_Fz_first_N=float(F[0, :, 2].sum()), plan_gap_first_mm=list(phi[0]),
                      plan_F_first_N=list(np.linalg.norm(F[0], axis=-1)),
                      t_phys=list(o["ll_t"]), dz_phys_mm=list(1e3 * (cp[:, 2] - cp[0, 2])))
        print(f"gap {g} mm: model ball dz after 0.1/0.5/1 s: {dz_model[1]:.1f} / {dz_model[5]:.1f} / {dz_model[10]:.1f} mm; "
              f"first plan: fingertip gaps {np.round(phi[0], 1)} mm, forces {np.round(np.linalg.norm(F[0], axis=-1), 1)} N, "
              f"vertical {F[0, :, 2].sum():.2f} N; Drake dz at 0.1/0.2 s: "
              f"{1e3 * (cp[np.searchsorted(o['ll_t'], 0.1), 2] - cp[0, 2]):.0f} / "
              f"{1e3 * (cp[min(len(cp) - 1, np.searchsorted(o['ll_t'], 0.2)), 2] - cp[0, 2]):.0f} mm", flush=True)
    json.dump(res, open(os.path.join(OUT, "gap.json"), "w"))


# ------------------------------ fall -----------------------------------------
def drop_time(P, o):
    c = np.array([scene.object_center(P.cfg, x) for x in o["ll_x"]])
    v = 1e3 * np.linalg.norm(np.diff(c, axis=0), axis=1) / 0.01
    fast = np.convolve(v > 100.0, np.ones(5), "valid") >= 5
    fast[:10] = False
    return float(o["ll_t"][1 + int(np.argmax(fast))]) if fast.any() else None


def fall():
    """For every Drake run that drops the ball after 0.3 s: the first finger to lose real contact in the
    0.5 s before the drop (measured force < 0.5 N and gap > 1 mm for >= 50 ms, after touching), and what
    the plan wanted from that finger at that moment (planned force; the plan's own next-step gap)."""
    rows = []
    for p in sorted(glob.glob(os.path.join(HG, "phys_*.npz"))):
        name = os.path.basename(p)[5:-4]
        ctrl = next(c for c in ("ff_torque", "ff_pos", "contact", "osc", "pd") if name.endswith("_" + c))
        key = name[:-len(ctrl) - 1]
        if ctrl == "pd":
            continue
        kw = dict(kappa=float(key[5:])) if key.startswith("kappa") else dict(w_posture=float(key[2:]))
        P = lab.setup(lab.make_cfg("free", "allegro", **kw))
        o = np.load(p)
        ts = drop_time(P, o)
        row = dict(run=name, kappa=kw.get("kappa", 100.0), w_r=kw.get("w_posture", 0.1), ctrl=ctrl, dropped_s=ts)
        if ts is None:
            row["cause"] = "held"
        elif ts <= 0.3:
            row["cause"] = "early"
        else:
            tl = o["ll_t"]
            Fm = np.linalg.norm(o["ll_F"], axis=-1)
            gm = 1e3 * o["ll_phi"]
            Fp = np.linalg.norm(o["F_plan"], axis=-1)
            phip = planned_next_gap(P, o)
            ev = None
            for i in np.flatnonzero((tl >= ts - 0.5) & (tl <= ts)):
                for f in range(Fm.shape[1]):
                    j = slice(i, i + 5)
                    if (Fm[j, f] < F_TOUCH).all() and (gm[j, f] > 1).all() and Fm[max(0, i - 10):i, f].max() > 1:
                        k = min(int(tl[i] / P.cfg["h"]), len(Fp) - 1)
                        ev = dict(t=float(tl[i]), finger=f + 1, plan_F=float(Fp[k, f]), plan_gap=float(phip[k, f]),
                                  touching=int((Fm[i] > F_TOUCH).sum()))
                        break
                if ev:
                    break
            k1 = min(int(ts / P.cfg["h"]), len(Fp) - 1)
            row["plan_total_F"] = float(Fp[max(0, k1 - 3):k1 + 1].sum(1).mean())   # last 0.3 s, all fingers
            i0, i1 = np.searchsorted(tl, ts - 0.05), min(len(tl) - 1, np.searchsorted(tl, ts + 0.15))
            c = np.array([scene.object_center(P.cfg, o["ll_x"][i]) for i in (i0, i1)])
            row["disp_mm"] = float(1e3 * np.linalg.norm(c[1] - c[0]))
            if ev is not None:
                row["cause"] = "released" if ev["plan_F"] < 1.0 else "loaded"
            else:
                row["cause"] = "squeeze" if row["plan_total_F"] > 60 else "none"
            row["loss"] = ev
        rows.append(row)
        print(row, flush=True)
    json.dump(rows, open(os.path.join(OUT, "fall.json"), "w"), indent=1)
    import collections
    print(collections.Counter(r["cause"] for r in rows))
    ld = [r["loss"] for r in rows if r["cause"] == "loaded"]
    if ld:
        print(f"loaded: planned force on the lost finger {min(v['plan_F'] for v in ld):.1f}-{max(v['plan_F'] for v in ld):.1f} N "
              f"(median {np.median([v['plan_F'] for v in ld]):.1f}); plan's own next gap median {np.median([v['plan_gap'] for v in ld]):.1f} mm; "
              f"lead time to drop median {np.median([r['dropped_s'] - r['loss']['t'] for r in rows if r['cause'] == 'loaded']):.2f} s")


# ------------------------------ plot -----------------------------------------
def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(16, 14))
    gs = fig.add_gridspec(3, 3)
    # (a) one finger over time: planned phase vs measured gap and slip, contact controller
    a = fig.add_subplot(gs[0, 0:2])
    s = np.load(os.path.join(OUT, "stroke_contact.npz"))
    f = int(np.argmax(s["lift"].mean(0)))
    tl = s["tl"]
    lift = s["lift"][:, f]
    for i0 in np.flatnonzero(np.diff(np.r_[0, lift.astype(int)]) == 1):
        i1 = i0 + np.argmax(~lift[i0:]) if (~lift[i0:]).any() else len(lift)
        a.axvspan(tl[i0], tl[min(i1, len(tl) - 1)], color="#f6c1a8", alpha=0.5, lw=0)
    a.plot(tl, s["v_rel"][:, f], color="#202124", lw=0.9, label="fingertip velocity relative to the ball surface")
    a.plot(tl, s["v_tip"][:, f], color=COL["contact"], lw=0.9, alpha=0.8, label="fingertip velocity (world)")
    a.axhline(0, color="#9aa0a6", lw=0.8)
    a.set_ylim(-150, 150)
    a.set_ylabel("along the turning direction [mm/s]")
    a2 = a.twinx()
    a2.plot(tl, s["gap"][:, f], color="#2a78d6", lw=1.2, label="measured gap")
    a2.step(tl, s["phip"][np.minimum((tl / 0.1 - 1e-9).astype(int), len(s["phip"]) - 1), f], where="post",
            color="#2a78d6", lw=1, ls="--", label="planned next-step gap")
    a2.set_ylabel("fingertip gap [mm]", color="#2a78d6")
    a2.set_ylim(-3, 12)
    a.set_xlim(2, 5)
    a.set_xlabel("time [s] (shaded: the plan lifts this finger > 3 mm)")
    a.set_title(f"(a) Contact controller, finger {f + 1}: planned lift-offs become slides back along the ball", fontsize=10)
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left", ncol=2)
    # (b) summary per controller: stroke vs lift-off
    b = fig.add_subplot(gs[0, 2])
    st = json.load(open(os.path.join(OUT, "stroke.json")))
    x = np.arange(len(HOLD))
    b.bar(x - 0.2, [st[c]["stroke"]["slip_med"] for c in HOLD], 0.4, color="#9aa0a6", label="planned stroke")
    b.bar(x + 0.2, [st[c]["liftoff"]["slip_med"] for c in HOLD], 0.4, color="#eb6834", label="planned lift-off")
    for i, c in enumerate(HOLD):
        b.text(i + 0.2, st[c]["liftoff"]["slip_med"] / 2, f"{100 * st[c]['liftoff']['touching']:.0f}%\ntouch-\ning",
               ha="center", va="center", fontsize=7, color="white")
    b.set_ylim(-21, 3)
    b.axhline(0, color="#202124", lw=0.8)
    b.set_xticks(x, ["contact", "OSC", "FF+pos", "FF+torque"], fontsize=8)
    b.set_ylabel("median fingertip velocity relative\nto the ball surface [mm/s]")
    b.set_title("(b) All 4 controllers: during planned lift-offs\nthe tip stays on and slides back", fontsize=10)
    b.legend(fontsize=8, loc="lower left")
    # (c) start gap: planning model vs Drake
    c_ = fig.add_subplot(gs[1, 0])
    gj = json.load(open(os.path.join(OUT, "gap.json")))
    for i, g in enumerate(("5", "10", "20")):
        col = ["#1baf7a", "#2a78d6", "#8e44ad"][i]
        c_.plot(gj[g]["t_model"], gj[g]["dz_model_mm"], "o-", color=col, ms=3, label=f"plan model, {g} mm gap")
        c_.plot(gj[g]["t_phys"], gj[g]["dz_phys_mm"], "--", color=col, label=f"Drake, {g} mm gap")
    tt = np.linspace(0, 0.3, 50)
    c_.plot(tt, -0.5 * 9.81 * tt ** 2 * 1e3, ":", color="#202124", lw=1, label="free fall")
    c_.set_xlim(0, 1)
    c_.set_ylim(-80, 5)
    c_.set_xlabel("time [s]")
    c_.set_ylabel("ball height change [mm]")
    c_.set_title("(c) Fingers start away: the plan thinks the ball is held", fontsize=10)
    c_.legend(fontsize=7, loc="lower left")
    # (d) planned support at the first step from the open start
    d = fig.add_subplot(gs[1, 1])
    for i, g in enumerate(("5", "10", "20")):
        F = gj[g]["plan_F_first_N"]
        d.bar(np.arange(4) + (i - 1) * 0.27, F, 0.27, color=["#1baf7a", "#2a78d6", "#8e44ad"][i],
              label=f"{g} mm gap: gaps {', '.join(f'{v:.0f}' for v in gj[g]['plan_gap_first_mm'])} mm, "
                    f"vertical {gj[g]['plan_Fz_first_N']:.1f} N")
    d.set_xticks(range(4), [f"finger {i + 1}" for i in range(4)])
    d.set_ylabel("planned force, first step [N]")
    d.set_title("(d) ...because smoothed contact lifts it from a distance", fontsize=10)
    d.legend(fontsize=7)
    # (e) what precedes each drop in a held grasp
    e = fig.add_subplot(gs[1, 2])
    rows = json.load(open(os.path.join(OUT, "fall.json")))
    cats = [("loaded", "plan lifts a finger it still\nloads (2-17 N); contact lost", "#c0392b"),
            ("squeeze", "plan squeezes (70-190 N total),\nall fingers on: ball rattles out", "#8e44ad"),
            ("released", "plan really releases a finger\n(κ ≥ 30000); 2-3 left can't hold", "#e8a33c"),
            ("none", "other (κ = 100000,\nno contact lost)", "#9aa0a6")]
    nd = sum(r["cause"] in [c[0] for c in cats] for r in rows)
    for i, (k, lab_, col) in enumerate(cats):
        n = sum(r["cause"] == k for r in rows)
        e.barh(i, n, color=col)
        e.text(n + 0.2, i, str(n), va="center", fontsize=9)
    e.set_yticks(range(len(cats)), [c[1] for c in cats], fontsize=8)
    e.invert_yaxis()
    e.set_xlabel(f"number of runs (drops after 0.3 s, n = {nd})")
    e.set_title("(e) What happens just before the ball falls", fontsize=10)
    # (f-h) example of the commonest cause: kappa = 3000, contact controller (ball falls 23 mm)
    run, kw, fings = "kappa3000_contact", dict(kappa=3000.0), (0, 2)
    o = np.load(os.path.join(HG, f"phys_{run}.npz"))
    P = lab.setup(lab.make_cfg("free", "allegro", **kw))
    phip = planned_next_gap(P, o)
    Fp = np.linalg.norm(o["F_plan"], axis=-1)
    Fm = np.linalg.norm(o["ll_F"], axis=-1)
    tl = o["ll_t"]
    ts = drop_time(P, o)
    tk = np.arange(len(Fp)) * P.cfg["h"]
    c = np.array([scene.object_center(P.cfg, x) for x in o["ll_x"]])
    lo, hi = 0.2, min(tl[-1], ts + 0.15)
    fc = {0: "#2a78d6", 2: "#eb6834"}
    for j, (ttl, plan, meas, yl, ylim) in enumerate((
            ("(f) Planned vs measured force", Fp, Fm, "force [N]", (-1, 35)),
            ("(g) Planned next-step vs measured gap", phip, 1e3 * o["ll_phi"], "fingertip gap [mm]", (-3, 15)))):
        ax_ = fig.add_subplot(gs[2, j])
        for f in fings:
            ax_.step(tk, plan[:, f], where="post", color=fc[f], ls="--", lw=1.2, label=f"finger {f + 1}, plan")
            ax_.plot(tl, meas[:, f], color=fc[f], lw=1.5, label=f"finger {f + 1}, Drake")
        ax_.axvline(ts, color="#c0392b", lw=1, ls=":")
        if j == 1:
            ax_.axhline(GAP, color="#9aa0a6", ls=":", lw=1)
        ax_.set_xlim(lo, hi)
        ax_.set_ylim(*ylim)
        ax_.set_xlabel("time [s] (red: drop detected)")
        ax_.set_ylabel(yl)
        ax_.set_title(ttl + " — κ = 3000, contact controller", fontsize=10)
        ax_.legend(fontsize=7, ncol=2, loc="upper left")
    ax_ = fig.add_subplot(gs[2, 2])
    ax_.plot(tl, 1e3 * (c[:, 2] - c[0, 2]), color="#202124", lw=1.5, label="Drake")
    ax_.plot(tk[:len(o["x"])], [1e3 * (scene.object_center(P.cfg, x)[2] - c[0, 2]) for x in o["x"]][:len(tk)],
             "o", color="#9aa0a6", ms=3, label="state the planner starts from")
    pz = [1e3 * (scene.object_center(P.cfg, Xp[1])[2] - c[0, 2]) for Xp in o["X_pred"]]
    ax_.step(tk[:len(pz)], pz, where="post", color="#202124", ls="--", lw=1, label="plan's next-step prediction")
    ax_.axvline(ts, color="#c0392b", lw=1, ls=":")
    ax_.set_xlim(lo, hi)
    ax_.set_ylim(-40, 5)
    ax_.set_xlabel("time [s] (red: drop detected)")
    ax_.set_ylabel("ball height change [mm]")
    ax_.set_title("(h) Ball height: the plan always predicts it held", fontsize=10)
    ax_.legend(fontsize=7, loc="lower left")
    fig.suptitle("Why there is no gait and why the ball falls: the plan, not the controller (Allegro, free 1 kg sphere, Drake)",
                 fontsize=11)
    fig.tight_layout()
    p = os.path.join(HERE, "results", "why_plan_fails.png")
    fig.savefig(p, dpi=130)
    print("saved", p)


if __name__ == "__main__":
    {"stroke": stroke, "gap": gap, "fall": fall, "plot": plot}[sys.argv[1]]()
