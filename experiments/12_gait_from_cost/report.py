"""Tables and figures for experiment 12 (run.py report)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "core"))
import numpy as np

import lab
import run
import scene
from run_rotz import INK, MUTED, SERIES, _fig

OUT = run.OUT
HINGE, FREE = SERIES[0], SERIES[1]
LABEL = {"hinge_slow": "hinge, 0.29 rad/s", "free_slow": "free, 0.29 rad/s",
         "hinge_fast": "hinge, 0.79 rad/s", "free_fast": "free, 0.79 rad/s"}


def color(case):
    return HINGE if case.startswith("hinge") else FREE


def loop_table():
    rows = [run.loop_metrics(c, p) for c in run.CASES for p in run.PLANTS
            if os.path.exists(run.loop_path(c, p))]
    lab.save_csv(os.path.join(OUT, "summary_loop.csv"), [{k: str(v) for k, v in r.items()} for r in rows])
    for r in rows:
        print(r)
    return rows


def phys_table():
    rows = []
    for c in run.CASES:
        for k in run.CTRLS:
            p = run.phys_path(c, k)
            if os.path.exists(p):
                r = json.loads(str(np.load(p)["row"]))
                rows.append(r)
                print(c, k, {x: r[x] for x in ("held", "dropped_s", "rotation_deg", "ratio", "releases",
                                               "releases_per_finger", "gap_liftoffs", "max_drift_mm",
                                               "plan_failures")})
    lab.save_csv(os.path.join(OUT, "summary_physics.csv"), [{k: str(v) for k, v in r.items()} for r in rows])
    return rows


def ghost_table():
    allr = []
    for c in run.CASES:
        rr = run.ghost_rows(c)
        for r in rr:
            r["dJ"] = r["J_ghost"] - r["J_full"]
            for t in ("C_o_rot", "C_o_pos", "C_r", "C_u"):
                r[f"d{t}"] = r.get(f"{t}_ghost", np.nan) - r[f"{t}_full"]
        allr += rr
        if not rr:
            continue
        for lifted in (False, True):
            s = [r for r in rr if r["lifted"] == lifted and np.isfinite(r["dJ"])]
            if not s:
                continue
            q = lambda key: np.percentile([r[key] for r in s], [25, 50, 75])
            rel = np.array([r["dJ"] / r["J_full"] for r in s])
            print(f"{c:11s} {'lifted' if lifted else 'stroke'} n={len(s):3d}  dJ median {q('dJ')[1]:8.3f} "
                  f"IQR [{q('dJ')[0]:.3f}, {q('dJ')[2]:.3f}]  rel {100 * np.median(rel):6.1f} %  "
                  f"dC_o,rot {q('dC_o_rot')[1]:.3f}  dC_o,pos {q('dC_o_pos')[1]:.3f}  dC_r {q('dC_r')[1]:.3f}  "
                  f"dC_u {q('dC_u')[1]:.3f}  share dJ<0 {np.mean([r['dJ'] < 0 for r in s]):.2f}  "
                  f"F median {np.median([r['F_N'] for r in s]):.1f} N  "
                  f"drift {np.median([r.get('drift_ghost_mm', 0) for r in s]):.1f} mm")
    if allr:
        lab.save_csv(os.path.join(OUT, "ghost.csv"), allr)
    return allr



# ------------------------------ figures --------------------------------------
def _load(case):
    return dict(np.load(run.loop_path(case, "model"), allow_pickle=True))


def fig_timeline(cases=("hinge_fast", "free_slow"), fingers=(0, 1)):
    """Planning model, each system at its baseline speed: one finger on the hinge and one on the
    free sphere. Rows: fingertip gap, force on the object from that finger, its posture cost."""
    plt, fig, ax = _fig(3, 2, w=11, h=6.4)
    ax = ax.reshape(3, 2)
    for col, (case, j) in enumerate(zip(cases, fingers)):
        o = _load(case)
        cfg = run.cfg_of(case)
        t = o["t"][:-1]
        gap = 1e3 * o["phi_tip"][:, j]
        F = np.linalg.norm(o["f"][:, j], axis=-1)
        q = o["x"][:-1, 4 * j:4 * j + 4] - o["x0"][4 * j:4 * j + 4]
        Cr = cfg["w_posture"] * (q ** 2).sum(1)
        lift = gap > 1e3 * run.GAP
        c = color(case)
        for a in ax[:, col]:
            a.fill_between(t, 0, 1, where=lift, step="post", color=MUTED, alpha=0.15, lw=0,
                           transform=a.get_xaxis_transform())
        ax[0, col].step(t, gap, where="post", color=c)
        ax[0, col].axhline(3, color=MUTED, ls="--", lw=1)
        ax[0, col].set_ylabel("fingertip gap [mm]")
        ax[0, col].set_title(f"{'Hinge' if case.startswith('hinge') else 'Free sphere'}, finger {j + 1} "
                             f"(planning model, {cfg['omega_ref']} rad/s; grey = gap > 3 mm)",
                             fontsize=9, color=INK)
        ax[1, col].step(t, F, where="post", color=c)
        ax[1, col].axhline(0.5, color=MUTED, ls="--", lw=1)
        ax[1, col].set_ylabel("force on object [N]")
        ax[1, col].set_ylim(bottom=0)
        ax[2, col].step(t, 1e3 * Cr, where="post", color=c)
        ax[2, col].set_ylabel("posture cost of this finger\n" r"$W_r\|q_j-q_{j,ref}\|^2$ [$10^{-3}$]")
        ax[2, col].set_xlabel("time [s]")
    ax[0, 0].set_ylim(0, None)
    path = os.path.join(OUT, "gait_from_cost_timeline.png")
    lab.finish(fig, path, plt)
    return path


def fig_evidence():
    """(a) Ghost-finger test: change in the optimal horizon cost when finger j can't touch the
    object, per finger, hinge vs free (0.29 rad/s). (b) Planned force vs fingertip gap."""
    plt, fig, ax = _fig(1, 2, w=11, h=4.2)
    rows = {c: run.ghost_rows(c) for c in ("hinge_slow", "free_slow")}
    rng = np.random.default_rng(0)
    for i, (case, rr) in enumerate(rows.items()):
        for j in range(4):
            d = np.array([r["J_ghost"] - r["J_full"] for r in rr if r["finger"] == j])
            d = d[np.isfinite(d)]
            x = j + (-0.18 if i == 0 else 0.18)
            ax[0].scatter(x + rng.uniform(-0.07, 0.07, len(d)), d, s=9, color=color(case), alpha=0.45, lw=0)
            ax[0].plot([x - 0.13, x + 0.13], [np.median(d)] * 2, color=INK, lw=2)
    ax[0].set_yscale("symlog", linthresh=0.01)
    ax[0].axhline(0, color=MUTED, lw=1)
    ax[0].set_xticks(range(4))
    ax[0].set_xticklabels(["finger 1\n(index)", "finger 2\n(middle)", "finger 3\n(ring)", "finger 4\n(thumb)"])
    ax[0].set_ylabel(r"$J^*_{\rm no\ finger\ j} - J^*$  (horizon cost, symlog)")
    ax[0].set_title("(a) Cost change when finger j can't touch the object\n"
                    "above 0: the cost needs that finger; black bar = median", fontsize=9, color=INK)
    ax[0].text(0.02, 0.97, "hinge", color=HINGE, transform=ax[0].transAxes, va="top", fontweight="bold")
    ax[0].text(0.02, 0.90, "free sphere", color=FREE, transform=ax[0].transAxes, va="top", fontweight="bold")
    for case in ("hinge_slow", "free_slow"):
        o = _load(case)
        gap = 1e3 * o["phi"].ravel()                     # closest link of each finger
        F = np.linalg.norm(o["f"], axis=-1).ravel()
        ax[1].scatter(gap, F, s=9, color=color(case), alpha=0.45, lw=0)
    g = np.linspace(0.5, 30, 200)
    ax[1].plot(g, 2 * 1.0 / (100 * 1e-3 * g), color=MUTED, ls="--", lw=1)
    ax[1].text(18, 2 / (100 * 18e-3) + 1.5, r"finger at rest, $2\mu/(\kappa\phi)$", color=MUTED, fontsize=8)
    ax[1].axvline(3, color=MUTED, ls=":", lw=1)
    ax[1].set_xlabel("gap of the finger's closest link [mm]")
    ax[1].set_ylabel("force on the object [N]")
    ax[1].set_ylim(0, 60)
    ax[1].set_xlim(-1, 32)
    ax[1].set_title("(b) Force vs gap, every finger-step (planning model, 0.29 rad/s)", fontsize=9, color=INK)
    ax[1].text(0.62, 0.95, "hinge", color=HINGE, transform=ax[1].transAxes, va="top", fontweight="bold")
    ax[1].text(0.62, 0.88, "free sphere", color=FREE, transform=ax[1].transAxes, va="top", fontweight="bold")
    path = os.path.join(OUT, "gait_from_cost_evidence.png")
    lab.finish(fig, path, plt)
    return path


def main():
    loop_table()
    phys_table()
    ghost_table()
    fig_timeline()
    fig_evidence()
