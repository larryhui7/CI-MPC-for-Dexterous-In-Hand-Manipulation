"""Plot fixed hand-reference perturbations, not executed trajectories.

Examples:
  python plot_free_perturbations.py results/free_refs_20261118_024127
  python plot_free_perturbations.py results/free_refs_* --output results/perturbations.png

Only NumPy and Matplotlib required; no Drake/model setup. Offsets are measured
from each case's physical initial hand configuration. Sweep summary.csv supplies
requested RMS amplitudes when available; actual offsets always come from NPZ.
"""
import argparse
import csv
from pathlib import Path

import numpy as np


NU = 12


def collect_paths(inputs):
    """Expand directories non-recursively, deduplicate while preserving order."""
    paths = []
    for item in inputs:
        if item.is_dir():
            found = sorted(item.glob("*.npz"))
            if not found:
                raise ValueError(f"{item}: no NPZ files")
        elif item.is_file() and item.suffix == ".npz":
            found = [item]
        else:
            raise ValueError(f"{item}: expected sweep directory or NPZ file")
        paths.extend(path.resolve() for path in found)
    return list(dict.fromkeys(paths))


def load_cases(paths):
    cases = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            if "x0" not in data or "q_r_ref" not in data:
                raise ValueError(f"{path}: missing x0/q_r_ref; expected reference-sweep archive")
            x0, ref = data["x0"], data["q_r_ref"]
            if x0.shape != (19,) or ref.shape != (NU,):
                raise ValueError(f"{path}: expected x0 (19,) and q_r_ref (12,)")
            if not np.isfinite(x0).all() or not np.isfinite(ref).all():
                raise ValueError(f"{path}: nonfinite initial state or hand reference")
            delta = ref - x0[:NU]
            if "reference_offset" in data and not np.allclose(
                    data["reference_offset"], delta, rtol=1e-8, atol=1e-10):
                raise ValueError(f"{path}: reference_offset disagrees with q_r_ref - x0[:12]")
        requested = np.nan
        summary = path.parent / "summary.csv"
        if summary.exists():
            with summary.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    if row["case"] == path.stem:
                        requested = float(row.get("requested_rms_rad") or "nan")
                        break
        cases.append(dict(path=path, label=f"{path.parent.name}/{path.stem}",
                          x0=x0, delta=delta, requested=requested,
                          rms=float(np.sqrt(np.mean(delta ** 2))),
                          maximum=float(np.max(np.abs(delta)))))
    return cases


def plot_cases(cases, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    offsets = np.stack([case["delta"] for case in cases])
    rows = np.arange(len(cases))
    scale = max(float(np.max(np.abs(offsets))), 1e-6)
    fig, (ax, summary) = plt.subplots(
        1, 2, figsize=(17, max(4, .43 * len(cases) + 2)),
        gridspec_kw={"width_ratios": [3, 1.5]}, layout="constrained")
    try:
        image = ax.imshow(offsets, cmap="RdBu_r", vmin=-scale, vmax=scale,
                          aspect="auto", interpolation="nearest")
        ax.set_xticks(np.arange(NU),
                      [f"F{finger + 1}:J{joint + 1}"
                       for finger in range(3) for joint in range(4)], rotation=45)
        ax.set_yticks(rows, [case["label"] for case in cases], fontsize=8)
        ax.set_ylim(len(cases) - .5, -.5)
        for boundary in (3.5, 7.5):
            ax.axvline(boundary, color="black", linewidth=1)
        if len(cases) <= 20:
            for row in rows:
                for joint in range(NU):
                    value = offsets[row, joint]
                    ax.text(joint, row, f"{value:+.3f}", ha="center", va="center",
                            fontsize=7, color="white" if abs(value) > .6 * scale else "black")
        ax.set_title("Signed reference offset per joint")
        fig.colorbar(image, ax=ax, label="q_r_ref − q_r_initial [rad]", shrink=.85)

        summary.plot([case["rms"] for case in cases], rows, "o",
                     label="Actual RMS", color="tab:blue")
        summary.plot([case["maximum"] for case in cases], rows, "s",
                     label="Max |offset|", color="tab:orange")
        requested = np.array([case["requested"] for case in cases])
        available = np.isfinite(requested)
        if available.any():
            summary.scatter(requested[available], rows[available], marker="x",
                            color="black", s=65, label="Requested RMS (pre-clipping)")
        summary.set_yticks(rows, [])
        summary.set_ylim(ax.get_ylim())
        summary.set_xlim(left=-.005)
        summary.set_xlabel("Offset [rad]")
        summary.set_title("Perturbation magnitude")
        summary.grid(alpha=.25)
        summary.legend(fontsize=8)
        fig.suptitle("Fixed hand-cost reference perturbations — not physical initial grasps")
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=160)
    finally:
        plt.close(fig)


def export_csv(cases, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    joints = [f"f{f + 1}_j{j + 1}_offset_rad" for f in range(3) for j in range(4)]
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "requested_rms_rad", "actual_rms_rad", "max_abs_offset_rad",
                         *joints])
        for case in cases:
            writer.writerow([str(case["path"]), case["requested"], case["rms"],
                             case["maximum"], *case["delta"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", type=Path, nargs="+", help="Sweep directories or NPZ files")
    parser.add_argument("--output", type=Path, default=Path("results/free_perturbations.png"))
    parser.add_argument("--csv", type=Path, help="Optional per-case/per-joint offset table")
    args = parser.parse_args()
    try:
        cases = load_cases(collect_paths(args.inputs))
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    if any(not np.allclose(case["x0"], cases[0]["x0"], rtol=0, atol=1e-10)
           for case in cases[1:]):
        print("WARNING: initial states differ; each offset uses its own initial hand state.")
    plot_cases(cases, args.output)
    print(f"Saved {args.output} ({len(cases)} cases)")
    if args.csv:
        export_csv(cases, args.csv)
        print(f"Saved {args.csv}")


if __name__ == "__main__":
    main()
