"""Poster figures, drawn at their printed size so fonts match the poster text.

Run from the repo root:  .venv/bin/python group_20_poster_f26/figures/make_figures.py
Reads the experiment CSVs in experiments/*/results and writes PDFs next to this file.
"""
import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXP = os.environ.get("CIMPC_EXPERIMENTS", os.path.join(ROOT, "experiments"))
CM = 1 / 2.54
W = 25.0 * CM  # printed width of one poster column (inside the block)

# Penn palette + two extra hues
BLUE, RED, GRAY, LIGHT = "#011F5B", "#990000", "#333F48", "#82AFD3"
ORANGE, GREEN = "#D97C00", "#2E7D32"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Lato", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 19, "axes.labelsize": 20, "axes.titlesize": 20,
    "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 17,
    "axes.linewidth": 1.6, "lines.linewidth": 4, "lines.markersize": 12,
    "xtick.major.width": 1.6, "ytick.major.width": 1.6,
    "xtick.major.size": 7, "ytick.major.size": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "pdf.fonttype": 42, "savefig.transparent": True,
})


def rows(path):
    with open(os.path.join(EXP, path)) as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(os.path.join(HERE, name), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("wrote", name)


def discovery():
    """(a) planner gradient vs gap, (b) closed-loop success vs gap."""
    g = rows("02_contact_mode_discovery/results/gradients.csv")
    d = rows("02_contact_mode_discovery/results/distance_sweep.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 4.4 * CM), gridspec_kw={"wspace": 0.42})

    colors = {"30": LIGHT, "100": BLUE, "1000": RED}
    for k, c in colors.items():
        for tol, ls in (("25", "-"), ("100", ":")):
            pts = sorted((float(x["gap_mm"]), float(x["dth1_du"]))
                         for x in g if x["tol_mm"] == tol and x["kappa"] == k)
            gap, val = np.array(pts).T
            a.plot(gap, val, ls, color=c, lw=4 if ls == "-" else 3.5,
                   label=f"κ = {k}" if tol == "25" else None)
    a.axvline(25, ymax=0.55, color=GRAY, ls="--", lw=2.5)
    a.text(28, 0.42, "25 mm\ncutoff", fontsize=14, color=GRAY, va="bottom", ha="left")
    a.plot([], [], ":", color=GRAY, lw=3.5, label="100 mm cutoff")
    a.set_xscale("log")
    a.set_xticks([1, 3, 10, 30])
    a.set_xticklabels(["1", "3", "10", "30"])
    a.set_xlim(0.8, 60)
    a.set_ylim(0, 2.0)
    a.set_yticks([0, 0.5, 1.0])
    a.set_xlabel("Finger–object gap [mm]")
    a.set_ylabel("Gradient ∂θ/∂u")
    a.set_title("(a) Planner gradient")
    a.legend(loc="upper right", ncol=2, frameon=False, handlelength=1.2, fontsize=13,
             columnspacing=0.8, borderaxespad=0.0)

    acc = defaultdict(dict)
    for x in d:
        key = (x["posture"], x["kappa"], x["contact_detection_tolerance"])
        acc[key][1000 * float(x["grasp_gap"])] = 100 * max(float(x["ratio"]), 0)
    series = [
        (("start", "100", ""), "25 mm cutoff\n(any κ)", BLUE, "o", "-", (26, 22, "left")),
        (("start", "", "0.01"), "10 mm\ncutoff", LIGHT, "s", "-", (11.6, 45, "right")),
        (("start", "", "0.1"), "100 mm", ORANGE, "^", "-", (31, 60, "left")),
        (("grasp", "", ""), "25 mm + homing to a grasp", GREEN, "D", "--", (0.5, 121, "left")),
    ]
    for key, lab, c, m, ls, (tx, ty, ha) in series:
        gap, val = np.array(sorted(acc[key].items())).T
        b.plot(gap, val, ls, color=c, marker=m, lw=3.5, ms=11,
               markeredgecolor="white", markeredgewidth=1.2)
        b.text(tx, ty, lab, color=c if c != LIGHT else "#5B8DB8", fontsize=14, ha=ha,
               va="center", fontweight="bold")
    b.axvline(25, ymax=0.79, color=GRAY, ls="--", lw=2.5)
    b.set_xlabel("Initial gap [mm]")
    b.set_ylabel("Rotation achieved [%]")
    b.set_xlim(0, 41)
    b.set_ylim(-5, 132)
    b.set_yticks([0, 25, 50, 75, 100])
    b.set_xticks([0, 10, 20, 30, 40])
    b.set_title("(b) Closed-loop MPC")
    save(fig, "discovery.pdf")


def controllers():
    """Rotation in the physics plant, per low-level controller and hand."""
    names = ["PD on\nplanned q", "FF + pos.", "OSC", "Contact\nctrl. [1]"]
    dg = [0, 100, 100, 100]               # 06 metrics, nominal (ratio, capped at 100)
    al = [1, 42, 68, 56]                  # Allegro, DG-3F-M gains (videos_summary.csv)
    alt = [np.nan, 44, 100, 99]           # Allegro, own gains (06 tuning)
    x = np.arange(len(names))
    w = 0.27
    fig, ax = plt.subplots(figsize=(W, 4.2 * CM))
    for off, vals, c, lab in ((-w, dg, BLUE, "DG-3F-M"),
                              (0, al, LIGHT, "Allegro, DG-3F-M gains"),
                              (w, alt, RED, "Allegro, tuned gains")):
        bars = ax.bar(x + off, vals, w * 0.95, color=c, label=lab)
        for xi, v in zip(x + off, vals):
            if not np.isnan(v):
                ax.text(xi, v + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=16)
    ax.text(x[0] + w, 4, "no gains", ha="center", va="bottom", fontsize=14,
            rotation=90, color=GRAY)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Rotation achieved [%]")
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3, frameon=False, fontsize=16,
              handlelength=1.0, columnspacing=1.0, borderaxespad=0.0)
    save(fig, "controllers.pdf")


def robustness():
    """DG-3F-M, physics: observation delay and friction mismatch."""
    m = rows("08_model_mismatch/results/metrics.csv")
    nom = {x["controller"]: 100 * float(x["ratio"]) for x in m if x["sweep"] == "nominal"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 4.0 * CM), gridspec_kw={"wspace": 0.35})
    for ax, sweep, x0, xl, title in ((a, "delay [s]", 0.0, "Planner delay [s]", "(a) Delay"),
                                     (b, "friction mu", 1.0, "Friction μ (planner: 1.0)", "(b) Friction")):
        for ctrl, c, m_, lab in (("contact", RED, "o", "contact ctrl."), ("ff_pos", BLUE, "s", "FF + pos.")):
            pts = [(float(x["value"]), 100 * min(float(x["ratio"]), 1.0))
                   for x in m if x["sweep"] == sweep and x["controller"] == ctrl]
            pts.append((x0, min(nom[ctrl], 100)))
            xs, ys = np.array(sorted(pts)).T
            ax.plot(xs, ys, color=c, marker=m_, label=lab, markeredgecolor="white",
                    markeredgewidth=1.2)
        ax.set_xlabel(xl)
        ax.set_ylim(40, 105)
        ax.set_title(title)
    a.set_ylabel("Rotation achieved [%]")
    a.set_xticks([0, 0.05, 0.1, 0.2])
    a.set_xticklabels(["0", ".05", ".1", ".2"])
    b.set_xticks([0.2, 0.4, 0.7, 1.0, 1.5])
    b.set_xticklabels([".2", ".4", ".7", "1", "1.5"])
    b.legend(loc="lower right", frameon=False, borderaxespad=0.1)
    save(fig, "robustness.pdf")


def homing():
    """Finger gaiting vs the homing (posture) cost weight."""
    r = [x for x in rows("01_finger_gaiting/results/ablations.csv") if x["ablation"] == "w_posture"]
    r.sort(key=lambda x: float(x["w_posture"]))
    lab = [x["w_posture"].rstrip("0").rstrip(".") if "." in x["w_posture"] else x["w_posture"] for x in r]
    re = [int(x["total_recontacts"]) for x in r]
    rot = [100 * min(float(x["ratio"]), 1) for x in r]
    fig, ax = plt.subplots(figsize=(W, 3.0 * CM))
    xs = np.arange(len(r))
    ax.bar(xs, re, 0.7, color=[LIGHT if v < 0.03 else BLUE for v in map(float, (x["w_posture"] for x in r))])
    for xi, v, p in zip(xs, re, rot):
        ax.text(xi, v + 0.3, f"{v}", ha="center", va="bottom", fontsize=17)
    ax.text(xs[0] - 0.35, 8.2, f"$W_r=0$: only {rot[0]:.0f}% rotation", ha="left", va="bottom",
            fontsize=15, color=RED)
    ax.set_xticks(xs)
    ax.set_xticklabels(lab)
    ax.set_xlabel("Homing weight $W_r$ (0 = none)", labelpad=2)
    ax.set_ylabel("Re-grasps")
    ax.set_ylim(0, 15)
    ax.set_yticks([0, 5, 10])
    save(fig, "homing.pdf")


def hands():
    """Oblique + top render of each hand, cropped side by side."""
    from PIL import Image
    src = os.environ.get("HAND_RENDERS", HERE)
    tiles = []
    for h in ("dg3fm", "allegro"):
        im = Image.open(os.path.join(src, f"{h}.png")).convert("RGB")
        tiles.append(im.crop((110, 90, 570, 480)))   # oblique view
        tiles.append(im.crop((790, 70, 1180, 410)))  # top view
    hgt = 360
    tiles = [t.resize((int(t.width * hgt / t.height), hgt), Image.LANCZOS) for t in tiles]
    gap = 24
    out = Image.new("RGB", (sum(t.width for t in tiles) + gap * 3 + 40, hgt), (244, 244, 240))
    x = 0
    for i, t in enumerate(tiles):
        out.paste(t, (x, 0))
        x += t.width + (gap + 40 if i == 1 else gap)
    out.save(os.path.join(HERE, "hands.png"))
    print("wrote hands.png")
    # plant picture for the block diagram (DG-3F-M, oblique view)
    im = Image.open(os.path.join(src, "dg3fm.png")).convert("RGB")
    im.crop((130, 90, 470, 480)).save(os.path.join(HERE, "plant_dg3fm.png"))  # taller, unscaled
    print("wrote plant_dg3fm.png")


def fig1():
    """Figure 1 (render_fig1.py): DG-3F-M + valve, Allegro + sphere; oblique + top view each."""
    from PIL import Image
    crops = {"fig1_dg3fm_valve": [(170, 60, 730, 640), (1250, 120, 1710, 600)],
             "fig1_allegro_sphere": [(160, 80, 760, 720), (1210, 130, 1750, 590)]}
    tiles = []
    for name, cs in crops.items():
        im = Image.open(os.path.join(HERE, f"{name}.png")).convert("RGB")
        tiles += [im.crop(c) for c in cs]
    hgt = 360
    tiles = [t.resize((int(t.width * hgt / t.height), hgt), Image.LANCZOS) for t in tiles]
    gap = 24
    out = Image.new("RGB", (sum(t.width for t in tiles) + gap * 3 + 40, hgt), (0xE4, 0xE4, 0xE4))
    x = 0
    for i, t in enumerate(tiles):
        out.paste(t, (x, 0))
        x += t.width + (gap + 40 if i == 1 else gap)
    out.save(os.path.join(HERE, "fig1.png"))
    print("wrote fig1.png", out.size)


if __name__ == "__main__":
    with plt.rc_context({"font.size": 17, "axes.labelsize": 17, "axes.titlesize": 18,
                         "xtick.labelsize": 15, "ytick.labelsize": 15}):
        discovery()
    controllers()
    robustness()
    homing()
    if os.path.exists(os.path.join(os.environ.get("HAND_RENDERS", HERE), "dg3fm.png")):
        hands()
    if os.path.exists(os.path.join(HERE, "fig1_dg3fm_valve.png")):
        fig1()
