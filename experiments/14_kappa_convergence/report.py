"""Tables, figures and videos of experiment 14 (called from run.py: `report`, `video`)."""
import collections
import csv
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "core"))
import numpy as np

OUT = os.path.join(HERE, "results")
KAPPAS = [50.0, 100.0, 500.0, 1000.0, 2000.0, 5000.0]
CMAP = ["#2a78d6", "#1baf7a", "#e8a33c", "#eb6834", "#c0392b", "#8e44ad"]
COL = dict(zip(KAPPAS, CMAP))
REASONS = ["small cost decrease", "small step", "max_iter", "mu_max (line search)", "mu_max (backward)", "qsim failure"]
RCOL = dict(zip(REASONS, ["#1baf7a", "#2a78d6", "#e8a33c", "#c0392b", "#8e44ad", "#202124"]))


def kname(k):
    return f"kappa{k:g}"


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def closed_rows():
    rows = collections.defaultdict(list)
    for p in sorted(glob.glob(os.path.join(OUT, "closed", "kappa*_rep*.json"))):
        r = json.load(open(p))
        rows[r["kappa"]].append(r)
    return rows


def inhand(rr):
    cut = rr.get("fell_s") if rr.get("fell_s") is not None else np.inf
    return [x for x in rr["solves"] if x["k"] > 0 and 0.1 * x["k"] < cut]


def q(v, p):
    return float(np.percentile(v, p)) if len(v) else float("nan")


# ------------------------------ tables ---------------------------------------
def tables():
    A = load(os.path.join(OUT, "matched", "matched.json"))
    C = closed_rows()
    M = {k: load(os.path.join(OUT, "model", f"{kname(k)}.json")) for k in KAPPAS}
    B = load(os.path.join(OUT, "matchedB", "matchedB.json"))
    out = dict(matched=[], closed=[], model=[], matchedB=[])
    for k in KAPPAS:
        a = A[kname(k)]
        r = a["result"]
        t = [x["time"] for x in a["repeats"]]
        out["matched"].append(dict(
            kappa=k, iters=r["iters"], accepted=r["accepted"], rejected=sum(1 for l in r["log"] if l["accepted"] is False and l["tries"] > 0), reason=r["reason"],
            time_median_s=float(np.median(t)), time_min_s=min(t), time_max_s=max(t), warmup_time_s=a["warmup"]["time"],
            repeats=len(t), all_repeats_identical=all(x["identical"] for x in a["repeats"]),
            J0=r["J0"], Jf=r["Jf"], reduction_pct=100 * (1 - r["Jf"] / r["J0"]),
            J0_exact=r["J0_exact"], Jf_exact=r["Jf_exact"], J0_kappa100=r["J0_kappa100"], Jf_kappa100=r["Jf_kappa100"],
            **{f"final_{c}": v for c, v in r["final"].items()}, **{f"initial_{c}": v for c, v in r["initial"].items()}))
    for k in KAPPAS:
        npz = os.path.join(OUT, "closed", f"{kname(k)}_rep0.npz")
        o = np.load(npz) if os.path.exists(npz) else None
        for rr in C.get(k, []):
            s = rr["solves"]
            tf = rr.get("fell_s")
            cut = tf if tf is not None else np.inf
            inh = [x for x in s if x["k"] > 0 and 0.1 * x["k"] < cut]      # warm solves while the ball is in the hand
            post = [x for x in s if x["k"] > 0 and 0.1 * x["k"] >= cut]
            ok = [x for x in inh if x["reason"] != "qsim failure"]
            row = dict(kappa=k, rep=rr["rep"], status=rr["status"], first_fast_motion_s=rr.get("dropped_s"),
                       fell_30mm_s=tf, held_8s=tf is None, max_drift_inhand_mm=None,
                       solves=len(s), solves_inhand=len(inh), solves_after_fall=len(post),
                       first_solve_s=s[0]["time"], first_solve_iters=s[0]["iters"], first_solve_reason=s[0]["reason"],
                       inhand_time_median_ms=1e3 * float(np.median([x["time"] for x in inh])),
                       inhand_time_p10_ms=1e3 * q([x["time"] for x in inh], 10),
                       inhand_time_p90_ms=1e3 * q([x["time"] for x in inh], 90),
                       inhand_time_max_ms=1e3 * max(x["time"] for x in inh),
                       inhand_iters_median=float(np.median([x["iters"] for x in inh])),
                       inhand_ms_per_iter_median=1e3 * float(np.median([x["time"] / max(x["iters"], 1) for x in ok])),
                       inhand_at_iter_limit_pct=100 * float(np.mean([x["reason"] == "max_iter" for x in inh])),
                       inhand_converged_pct=100 * float(np.mean([x["reason"] in ("small cost decrease", "small step")
                                                                 for x in inh])),
                       inhand_linesearch_fail_pct=100 * float(np.mean([x["reason"].startswith("mu_max") for x in inh])),
                       inhand_solver_failures=sum(x["reason"] == "qsim failure" for x in inh),
                       inhand_rejected_iters=int(sum(1 for x in ok for l in x["log"] if l["accepted"] is False and l["tries"] > 0)),
                       after_fall_time_median_ms=1e3 * float(np.median([x["time"] for x in post])) if post else None,
                       after_fall_iters_median=float(np.median([x["iters"] for x in post])) if post else None,
                       after_fall_solver_failures=sum(x["reason"] == "qsim failure" for x in post),
                       after_fall_rejected_iters=int(sum(1 for x in post for l in x["log"]
                                                         if l["accepted"] is False and l["tries"] > 0)),
                       setup_s=rr["setup_s"], wall_s=rr["wall_s"])
            if o is not None:  # trajectories are identical across repeats (checked: same events, rotation)
                keep = o["t"] < cut
                err = np.degrees(o["yaw"] - o["yaw_ref"])[keep]
                row.update(rotation_pct_inhand=float(100 * (o["yaw"][keep][-1] - o["yaw"][0])
                                                     / max(o["yaw_ref"][keep][-1] - o["yaw_ref"][0], 1e-9)),
                           mean_abs_yaw_err_inhand_deg=float(np.abs(err).mean()),
                           rotation_pct_8s=rr.get("rotation_pct"))
                import lab
                cfg = lab.make_cfg("free", "allegro", kappa=k)
                c = np.array([lab.scene.object_center(cfg, x) for x in o["ll_x"]])
                kk = o["ll_t"] < cut
                row["max_drift_inhand_mm"] = float(1e3 * np.linalg.norm(c[kk] - c[0], axis=1).max())
            out["closed"].append(row)
    for k in KAPPAS:
        m = M[k]
        if m is None:
            continue
        s = m["solves"]
        out["model"].append(dict(kappa=k, status=m["status"], rotation_pct=m.get("rotation_pct"),
                                 mean_abs_yaw_err_deg=m.get("mean_abs_yaw_err_deg"), max_drift_mm=m.get("max_drift_mm"),
                                 min_z_mm=m.get("min_z_mm"), solves=len(s),
                                 solver_failures=sum(x["reason"] == "qsim failure" for x in s),
                                 warm_time_median_ms=1e3 * float(np.median([x["time"] for x in s[1:]])),
                                 warm_iters_median=float(np.median([x["iters"] for x in s[1:]])),
                                 at_iter_limit_pct=100 * float(np.mean([x["reason"] == "max_iter" for x in s[1:]]))))
    if B:
        for key, v in B.items():
            r = v["result"]
            out["matchedB"].append(dict(step=v["step"], kappa=v["kappa"], iters=r.get("iters"), accepted=r.get("accepted"),
                                        reason=r.get("reason"), J0=r.get("J0"), Jf=r.get("Jf"),
                                        Jf_exact=r.get("Jf_exact"), J0_exact=r.get("J0_exact"),
                                        time_median_ms=1e3 * float(np.median(v["times"])),
                                        time_min_ms=1e3 * min(v["times"]), time_max_ms=1e3 * max(v["times"])))
    for name, rows in out.items():
        if not rows:
            continue
        keys = list(dict.fromkeys(kk for r in rows for kk in r))
        with open(os.path.join(OUT, f"summary_{name}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rows)
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    return out


# ------------------------------ figures --------------------------------------
def figures(S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    A = load(os.path.join(OUT, "matched", "matched.json"))
    C = closed_rows()
    B = load(os.path.join(OUT, "matchedB", "matchedB.json"))
    xs = np.array(KAPPAS)

    # ---- figure 1: matched initial solve
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))
    a = ax[0, 0]
    for k in KAPPAS:
        r = A[kname(k)]["result"]
        a.semilogy(range(len(r["costs"])), r["costs"], color=COL[k], lw=1.6, label=f"κ = {k:g}")
    a.set_xlabel("DDP iteration")
    a.set_ylabel("objective in its own (κ) model")
    a.set_title("(a) Objective vs iteration (same x₀, U = 0, budget 100)", fontsize=10)
    a.legend(fontsize=8)
    a = ax[0, 1]
    for k in KAPPAS:
        r = A[kname(k)]["result"]
        tt = [l["t"] for l in r["log"]]
        jj = [l["J"] for l in r["log"]]
        med = np.median([rep["iter_t"] for rep in A[kname(k)]["repeats"]], axis=0)  # median timestamps of repeats
        a.semilogy(med if len(med) == len(jj) else tt, jj, color=COL[k], lw=1.6, label=f"κ = {k:g}")
    a.set_xlabel("cumulative wall-clock time in the solve [s] (median of 10 repeats)")
    a.set_ylabel("objective in its own (κ) model")
    a.set_title("(b) Objective vs elapsed time", fontsize=10)
    a = ax[0, 2]
    m = S["matched"]
    a.plot(xs, [r["iters"] for r in m], "o-", color="#202124", label="attempted iterations")
    a.plot(xs, [r["accepted"] for r in m], "s--", color="#1baf7a", label="accepted updates")
    a.axhline(100, color="#9aa0a6", ls=":", lw=1)
    a.text(60, 101, "iteration budget", fontsize=7, color="#5f6368", va="bottom")
    a.text(0.03, 0.80, "every κ: converged (relative cost decrease < 1e-5),\nno rejected iterations, no failures",
           transform=a.transAxes, fontsize=8, color="#1baf7a")
    a.set_xscale("log")
    a.set_ylim(0, 110)
    a.set_xlabel("κ (log scale; larger = less smoothing)")
    a.set_ylabel("iterations")
    a.set_title("(c) Iterations and termination", fontsize=10)
    a.legend(fontsize=8, loc="lower right")
    a = ax[1, 0]
    a.plot(xs, [r["J0"] for r in m], "o--", color="#9aa0a6", label="initial, own κ model")
    a.plot(xs, [r["Jf"] for r in m], "o-", color="#202124", label="final, own κ model")
    a.plot(xs, [r["J0_exact"] for r in m], "^--", color="#eb6834", alpha=0.6, label="initial, exact contact (common)")
    a.plot(xs, [r["Jf_exact"] for r in m], "^-", color="#eb6834", label="final plan, exact contact (common)")
    a.plot(xs, [r["Jf_kappa100"] for r in m], "v-", color="#2a78d6", label="final plan, κ = 100 model (common)")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("κ (log scale)")
    a.set_ylabel("objective (tracking + homing + effort + terminal)")
    a.set_title("(d) Initial / final objective; same plan re-scored in common dynamics", fontsize=10)
    a.set_ylim(1e-2, 3e4)
    a.legend(fontsize=7, ncol=2, loc="upper left")
    a = ax[1, 1]
    bottom = np.zeros(len(m))
    for c, colr in (("tracking", "#2a78d6"), ("homing", "#1baf7a"), ("effort", "#e8a33c"), ("terminal", "#8e44ad")):
        v = np.array([r[f"final_{c}"] for r in m])
        a.bar(range(len(m)), v, bottom=bottom, color=colr, label=c)
        bottom += v
    a.set_xticks(range(len(m)), [f"{k:g}" for k in KAPPAS])
    a.set_xlabel("κ")
    a.set_ylabel("final objective in own model, by term")
    a.set_title("(e) Final objective components", fontsize=10)
    a.legend(fontsize=8)
    a = ax[1, 2]
    med = [r["time_median_s"] for r in m]
    a.errorbar(xs, med, yerr=[np.subtract(med, [r["time_min_s"] for r in m]), np.subtract([r["time_max_s"] for r in m], med)],
               fmt="o-", color="#202124", capsize=3, label="median, min–max of 10 repeats")
    a.plot(xs, [r["warmup_time_s"] for r in m], "x", color="#c0392b", label="first solve after model build")
    a2 = a.twinx()
    a2.plot(xs, [1e3 * r["time_median_s"] / max(r["iters"], 1) for r in m], "s:", color="#2a78d6", ms=4)
    a2.set_ylabel("median time per iteration [ms]", color="#2a78d6")
    a.set_xscale("log")
    a.set_xlabel("κ (log scale)")
    a.set_ylabel("solve time [s]")
    a.set_title("(f) Wall-clock time of the solve", fontsize=10)
    a.legend(fontsize=7, loc="upper left")
    fig.suptitle("Experiment 14A — matched initial optimization (Allegro, free 1 kg sphere; same x₀ and U = 0 for every κ)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "kappa_matched.png"), dpi=120)
    plt.close(fig)

    # ---- figure 2: closed loop
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))
    a = ax[0, 0]
    data, data_pre = [], []
    for k in KAPPAS:
        data.append([1e3 * x["time"] for rr in C.get(k, []) for x in inhand(rr)])
    a.boxplot(data, positions=range(len(KAPPAS)), widths=0.5, showfliers=True, flierprops=dict(ms=2, alpha=0.4))
    for i, k in enumerate(KAPPAS):
        f0 = [1e3 * rr["solves"][0]["time"] for rr in C.get(k, []) if rr["solves"]]
        a.plot([i] * len(f0), f0, "x", color="#c0392b", label="first (cold) solve, 100-it budget" if i == 0 else None)
    a.axhline(100, color="#9aa0a6", ls=":", lw=1)
    a.text(-0.4, 104, "real time (h = 100 ms)", fontsize=7, color="#5f6368")
    a.set_yscale("log")
    a.set_xticks(range(len(KAPPAS)), [f"{k:g}" for k in KAPPAS])
    a.set_xlabel("κ")
    a.set_ylabel("solve time per MPC step [ms]")
    a.set_xticks(range(len(KAPPAS)), [f"{k:g}\n({sum(len(inhand(rr)) for rr in C.get(k, []))} solves)" for k in KAPPAS], fontsize=7)
    a.set_title(f"(a) Solve time, warm-started solves while the ball is in the hand, {len(C.get(100.0, []))} repeats",
                fontsize=10)
    a.legend(fontsize=7, loc="upper left")
    a = ax[0, 1]
    data = [[x["iters"] for rr in C.get(k, []) for x in inhand(rr)] for k in KAPPAS]
    a.boxplot(data, positions=range(len(KAPPAS)), widths=0.5, flierprops=dict(ms=2, alpha=0.4))
    a.axhline(20, color="#9aa0a6", ls=":", lw=1)
    a.set_xticks(range(len(KAPPAS)), [f"{k:g}" for k in KAPPAS])
    a.set_xlabel("κ")
    a.set_ylabel("DDP iterations per solve (budget 20)")
    a.set_title("(b) Iterations per warm-started solve (ball in the hand)", fontsize=10)
    a = ax[0, 2]
    bottom = np.zeros(len(KAPPAS))
    for rs in REASONS:
        v = np.array([100 * np.mean([x["reason"] == rs for rr in C.get(k, []) for x in inhand(rr)] or [0])
                      for k in KAPPAS])
        if v.any():
            a.bar(range(len(KAPPAS)), v, bottom=bottom, color=RCOL[rs], label=rs.replace("max_iter", "iteration limit"))
            bottom += v
    a.set_xticks(range(len(KAPPAS)), [f"{k:g}" for k in KAPPAS])
    a.set_xlabel("κ")
    a.set_ylabel("share of warm-started solves [%]")
    a.set_title("(c) Termination reason (ball in the hand)", fontsize=10)
    a.legend(fontsize=7, loc="lower left")
    for j, (key, ttl, yl) in enumerate((("yaw", "(d) Object yaw (repeat 0)", "yaw − reference [deg]"),
                                        ("z", "(e) Ball height (repeat 0)", "ball height change [mm]"))):
        a = ax[1, j]
        for k in KAPPAS:
            p = os.path.join(OUT, "closed", f"{kname(k)}_rep0.npz")
            if not os.path.exists(p):
                continue
            o = np.load(p)
            if key == "yaw":
                a.plot(o["t"], np.degrees(o["yaw"] - o["yaw_ref"]), color=COL[k], lw=1.4, label=f"κ = {k:g}")
            else:
                import lab
                cfg = lab.make_cfg("free", "allegro", kappa=k)
                z = np.array([lab.scene.object_center(cfg, x)[2] for x in o["ll_x"]])
                a.plot(o["ll_t"], 1e3 * (z - z[0]), color=COL[k], lw=1.4, label=f"κ = {k:g}")
        a.set_xlabel("time [s]")
        a.set_ylabel(yl)
        a.set_title(ttl, fontsize=10)
        if key == "yaw":
            a.set_ylim(-60, 30)
        else:
            a.set_ylim(-60, 10)
        a.legend(fontsize=7)
    a = ax[1, 2]
    if B:
        for kk, mk in zip(sorted({v["step"] for v in B.values()}), ("o", "s", "^")):
            rows = sorted([v for v in B.values() if v["step"] == kk], key=lambda v: v["kappa"])
            a.errorbar([v["kappa"] for v in rows], [1e3 * np.median(v["times"]) for v in rows],
                       yerr=[[1e3 * (np.median(v["times"]) - min(v["times"])) for v in rows],
                             [1e3 * (max(v["times"]) - np.median(v["times"])) for v in rows]],
                       fmt=mk + "-", color="#202124", capsize=2, label=f"state at t = {0.1 * kk:.0f} s")
            for v in rows:
                if v["result"].get("iters") != 20:
                    a.annotate(f"{v['result']['iters']} it", (v["kappa"], 1e3 * np.median(v["times"])),
                               textcoords="offset points", xytext=(4, -10), fontsize=7, color="#1baf7a")
        a.text(0.03, 0.9, "20 iterations (the budget) unless labelled", transform=a.transAxes, fontsize=7.5, color="#5f6368")
        a.set_xscale("log")
        a.set_xlabel("κ (log scale)")
        a.set_ylabel("solve time [ms] (median, min–max of 10)")
        a.set_title("(f) Matched warm-started solves (same state + warm start)", fontsize=10)
        a.legend(fontsize=6.5)
    fig.suptitle("Experiment 14B — closed-loop free rotation in Drake (contact controller, gains tuned at κ = 100, not retuned)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "kappa_closed.png"), dpi=120)
    plt.close(fig)


def report():
    S = tables()
    figures(S)
    print(json.dumps({k: v for k, v in S.items() if k != "matchedB"}, indent=1, default=str)[:6000])


# ------------------------------ videos ---------------------------------------
def video():
    import lab
    import render
    import scene
    os.makedirs(os.path.join(OUT, "videos"), exist_ok=True)
    S = json.load(open(os.path.join(OUT, "summary.json")))
    for k in KAPPAS:
        o = np.load(os.path.join(OUT, "closed", f"{kname(k)}_rep0.npz"))
        row = next(r for r in S["closed"] if r["kappa"] == k and r["rep"] == 0)
        P = lab.setup(lab.make_cfg("free", "allegro", kappa=k))
        t, X = np.r_[0.0, o["ll_t"]], np.vstack([P.x0, o["ll_x"]])
        phi = 1e3 * o["ll_phi"]
        ts = row["fell_30mm_s"]
        g = phi[o["ll_t"] <= (ts if ts is not None else np.inf)]
        top = min(20.0, max(5.0, 1.15 * float(np.nanmax(g)))) if g.size else 5.0
        cols = ["#2a78d4", "#e8613c", "#1aa37a", "#f2a516"]
        panels = [
            dict(title="object yaw [deg]", t=o["t"], series=[("object", np.degrees(o["yaw"]), cols[0], "-"),
                                                            ("reference", np.degrees(o["yaw_ref"]), "#9aa0a6", "--")]),
            dict(title="fingertip gap to object [mm], zoomed" + (" to in-hand gaps" if ts is not None else ""), t=o["ll_t"], ylim=(-0.5, top),
                 series=[(f"finger {f + 1}", phi[:, f], cols[f], "-") for f in range(phi.shape[1])],
                 hlines=[(3.0, "contact")]),
            dict(title="DDP solve time per MPC step [ms]", t=o["t"][:len(o["time"])],
                 series=[("solve time", 1e3 * o["time"], cols[1], "-")], hlines=[(100.0, "real time")])]
        res = ((f"ball fell (30 mm below its start) at {ts:.2f} s; " if ts is not None else "held for the whole 8 s; ")
               + f"rotation {row['rotation_pct_inhand']:.0f}% of commanded while in the hand; warm-started solves in "
               f"the hand: median {row['inhand_time_median_ms']:.0f} ms, {row['inhand_iters_median']:.0f} DDP iterations "
               f"(budget 20), {row['inhand_at_iter_limit_pct']:.0f}% at the iteration limit, solver failures "
               f"{row['inhand_solver_failures']}")
        caption = ("14  |  Allegro (4 fingers, 16 DOF)  |  free 6-DOF sphere (gravity)  |  second-order physics plant (Drake)\n"
                   f"Planner smoothing κ = {k:g} (default 100; larger = less force at a distance). Contact controller with the "
                   "gains tuned at κ = 100, not retuned; everything else fixed.\n\nResult of this run: " + res + ".")
        path = os.path.join(OUT, "videos", f"allegro_kappa{k:g}.mp4")
        render.write_video(path, P, t, X, f"Exp 14: closed-loop free rotation, κ = {k:g}", caption, panels,
                           P.cfg["contact_phi"], fps=25)
        print("video", path, res, flush=True)
