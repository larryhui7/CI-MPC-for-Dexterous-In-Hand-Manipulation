"""Sweep one factor: random references OR one weight OR ball position.

Weight/ball sweeps use nominal hand references, without random perturbations.
Ball offsets are applied AFTER grasp IK: the initial hand stays fixed.
"""
import argparse
from copy import deepcopy
from itertools import product
import csv
import json
from pathlib import Path
import time

import numpy as np

import run_free as free


def reference_cases(nominal, limits, amplitudes, seeds, include_nominal=False):
    """Joint-limit-clipped random offsets, optionally preceded by nominal."""
    lo, hi = limits
    if include_nominal:
        yield "nominal", None, 0.0, nominal.copy()
    for seed in seeds:
        direction = np.random.default_rng(seed).normal(size=nominal.shape)
        direction /= np.sqrt(np.mean(direction ** 2))
        for index, amplitude in enumerate(amplitudes):
            ref = np.clip(nominal + amplitude * direction, lo, hi)
            yield f"seed_{seed}_amp_{index}_{amplitude:g}", seed, amplitude, ref


def physical_cases(x0, weights, terminal_weights, offsets):
    """Cartesian conditions; terminal weights are absolute, offsets are meters."""
    for index, (weight, terminal, offset) in enumerate(product(
            weights, terminal_weights, offsets)):
        initial = x0.copy()
        initial[free.NQ + 4:free.NQ + 7] += np.asarray(offset)
        yield index, weight, terminal, offset, initial


def metrics(log, x0, ref):
    X, U = log["x"], log["u"]
    t = free.CFG["h"] * np.arange(len(X))
    yaw_error = np.degrees(free.yaw(X) - free.CFG["omega_ref"] * t)
    position_error = 1e3 * free.pos_err(X, x0)
    violation = np.maximum(log["q_lo"] - X[:, :free.NQ],
                           X[:, :free.NQ] - log["q_hi"])
    reasons, counts = np.unique(log["reason"], return_counts=True)
    return dict(
        finite=bool(np.isfinite(X).all() and np.isfinite(U).all()),
        yaw_final_error_deg=float(yaw_error[-1]),
        yaw_mae_deg=float(np.abs(yaw_error).mean()),
        position_max_error_mm=float(position_error.max()),
        tilt_max_deg=float(np.degrees(free.tilt(X)).max()),
        drop_max_mm=float(1e3 * np.maximum(x0[free.NQ + 6] - X[:, free.NQ + 6], 0).max()),
        max_abs_u_rad=float(np.abs(U).max()),
        joint_limit_violation_rad=float(max(0, violation.max())),
        posture_tracking_rms_rad=float(np.sqrt(np.mean((X[:, :free.NQ] - ref) ** 2))),
        mean_tips_within_threshold=float(np.mean(
            (log["phi_tip"] < free.CFG["contact_phi"]).sum(axis=1))),
        mean_solve_s=float(log["time"].mean()),
        max_solve_s=float(log["time"].max()),
        mean_iters=float(log["iters"].mean()),
        termination_counts=json.dumps(dict(zip(reasons.tolist(), counts.tolist())), sort_keys=True),
    )


def plot_case(log, x0, path, name):
    """Same 12 diagnostic panels as run_free.cmd_mpc, without extra baseline."""
    h = free.CFG["h"]
    t = h * np.arange(len(log["x"]))
    th = free.yaw(log["x"])
    th_ref = free.CFG["omega_ref"] * t
    plt, fig, ax = free._fig(3, 4, w=14, h=9)
    try:
        ax[0].plot(t, np.degrees(th), color=free.SERIES[0], label="MPC")
        ax[0].plot(t, np.degrees(th_ref), color=free.MUTED, ls="--", lw=1,
                   label="reference")
        ax[0].legend()
        ax[1].plot(t, np.degrees(th - th_ref), color=free.SERIES[0])
        for i, label in enumerate("xyz"):
            ax[2].plot(t, 1e3 * (log["x"][:, free.NQ + 4 + i] - x0[free.NQ + 4 + i]),
                       color=free.SERIES[i], label=label)
        ax[2].legend()
        ax[3].plot(t, np.degrees(free.tilt(log["x"])), color=free.SERIES[0])
        for f in range(3):
            ax[4].plot(t[:-1], 1e3 * log["phi_tip"][:, f],
                       color=free.SERIES[f], label=f"tip {f + 1}")
            ax[5].plot(t[:-1], log["f_tip"][:, f], color=free.SERIES[f])
        ax[4].axhline(1e3 * free.CFG["contact_phi"], color=free.MUTED, ls="--", lw=1)
        ax[4].legend()
        ax[6].plot(t, 1e3 * (log["x"][:, free.NQ + 6] - x0[free.NQ + 6]),
                   color=free.SERIES[0])
        ax[7].plot(t[:-1], log["cost"], color=free.SERIES[0])
        ax[7].set_yscale("log")
        ax[8].bar(t[:-1], log["iters"], width=0.8 * h, color=free.SERIES[0])
        ax[9].plot(t[:-1], 1e3 * log["time"], color=free.SERIES[0])
        for a, j in ((ax[10], 1), (ax[11], 2)):
            for f in range(3):
                a.plot(t, log["x"][:, 4 * f + j], color=free.SERIES[f],
                       label=f"finger {f + 1}")
        ax[10].legend()
        titles = ["object yaw [deg]", "yaw tracking error [deg]",
                  "object position error [mm]", "object tilt [deg]",
                  "tip signed distance [mm]", "tip contact force |f| [N] (smoothed)",
                  "object height change [mm]", "optimized DDP cost",
                  "DDP iterations per step", "solve time [ms]",
                  "joint 2 position [rad]", "joint 3 position [rad]"]
        for a, title in zip(ax, titles):
            a.set_title(title, color=free.INK, loc="left")
            a.set_xlabel("time [s]")
        fig.suptitle(f"Free reference sweep: {name} (kappa = {free.CFG['kappa']:g})",
                     color=free.INK)
        fig.savefig(path, dpi=130)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amplitudes", type=float, nargs="+", default=None,
                        help="Requested RMS joint offsets in radians, before clipping")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--nominal", action="store_true",
                        help="Also run unperturbed reference baseline (default: skip)")
    axes = parser.add_mutually_exclusive_group()
    axes.add_argument("--w-posture", type=float, nargs="+",
                        help="Stage posture weights (default: current configuration)")
    axes.add_argument("--w-posture-terminal", type=float, nargs="+",
                        help="Absolute terminal posture weights, NOT multipliers; "
                             "default: fixed baseline terminal weight")
    axes.add_argument("--ball-offset", type=float, nargs=3, action="append",
                        metavar=("DX", "DY", "DZ"),
                        help="Initial ball offset in meters, with hand fixed. Repeat for "
                             "multiple positions; default: 0 0 0. Positive DZ raises ball.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print sweep size and conditions without building models or writing files")
    parser.add_argument("--steps", type=int, default=free.CFG["mpc_steps"])
    parser.add_argument("--output", type=Path,
                        default=Path("results") / time.strftime("free_refs_%Y%m%d_%H%M%S"))
    args = parser.parse_args()
    physical_sweep = any(v is not None for v in
                         (args.w_posture, args.w_posture_terminal, args.ball_offset))
    if physical_sweep and (args.amplitudes is not None or args.seeds is not None):
        parser.error("weight/ball sweeps use nominal posture; do not supply --amplitudes or --seeds")
    args.amplitudes = ([] if physical_sweep else [0.02, 0.05, 0.1]) if args.amplitudes is None else args.amplitudes
    args.seeds = ([] if physical_sweep else [0, 1, 2]) if args.seeds is None else args.seeds
    args.nominal = args.nominal or physical_sweep
    if args.steps < 1 or any(not np.isfinite(a) or a <= 0 for a in args.amplitudes):
        parser.error("steps and amplitudes must be positive; amplitudes must be finite")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be unique")
    if any(seed < 0 for seed in args.seeds):
        parser.error("seeds must be nonnegative")

    weights = args.w_posture if args.w_posture is not None else [free.CFG["w_posture"]]
    offsets = args.ball_offset if args.ball_offset is not None else [[0.0, 0.0, 0.0]]
    for label, values in (("w-posture", weights),
                          ("w-posture-terminal", args.w_posture_terminal or [])):
        if any(not np.isfinite(v) or v < 0 for v in values):
            parser.error(f"{label} values must be finite and nonnegative")
        if len(set(values)) != len(values):
            parser.error(f"{label} values must be unique")
    if not np.isfinite(offsets).all():
        parser.error("ball offsets must be finite")
    if len(set(map(tuple, offsets))) != len(offsets):
        parser.error("ball offsets must be unique")
    if len(set(args.amplitudes)) != len(args.amplitudes):
        parser.error("amplitudes must be unique")
    base_cfg = deepcopy(free.CFG)
    # Freeze absolute terminal weight at baseline when sweeping stage weight.
    baseline_terminal = base_cfg.get(
        "w_posture_terminal",
        base_cfg["w_posture"] * base_cfg["w_posture_terminal_scale"])
    terminals = args.w_posture_terminal or [baseline_terminal]
    conditions = list(product(weights, terminals, offsets))
    reference_count = len(args.seeds) * len(args.amplitudes) + int(args.nominal)
    print(f"Sweep: {len(conditions)} conditions x {reference_count} references "
          f"= {len(conditions) * reference_count} MPC runs", flush=True)
    for index, (weight, terminal, offset) in enumerate(conditions):
        print(f"  {index}: w_posture={weight:g}, w_posture_terminal={terminal:g}, "
              f"ball_offset_m={offset}", flush=True)
    if args.dry_run:
        return

    # Refuse reuse: never overwrite another sweep's data.
    args.output.mkdir(parents=True, exist_ok=False)
    free.CFG["mpc_steps"] = args.steps
    (args.output / "config.json").write_text(json.dumps(
        dict(cfg=free.CFG, amplitudes=args.amplitudes, seeds=args.seeds,
             nominal=args.nominal,
             sweep_axis=("w_posture" if args.w_posture is not None else
                         "w_posture_terminal" if args.w_posture_terminal is not None else
                         "ball_offset" if args.ball_offset is not None else "reference"),
             conditions=[
                 dict(w_posture=w, w_posture_terminal=terminal, ball_offset_m=offset)
                 for w, terminal, offset in conditions],
             ball_position_target="shifted initial position; hand fixed after nominal IK"),
        default=lambda value: value.tolist() if isinstance(value, np.ndarray) else str(value),
        indent=2,
    ))
    files, _, nominal_x0 = free.setup()
    _, limits = free.make_problem(files)
    rows = []
    # Preserve legacy filenames when no new sweep axes were requested.
    tagged = any(v is not None for v in
                 (args.w_posture, args.w_posture_terminal, args.ball_offset))
    cases = []
    for condition, (weight, terminal, offset) in enumerate(conditions):
        _, _, _, _, x0 = next(physical_cases(nominal_x0, [weight], [terminal], [offset]))
        for name, seed, amplitude, ref in reference_cases(
                nominal_x0[:free.NQ], limits, args.amplitudes, args.seeds,
                include_nominal=args.nominal):
            if tagged:
                name = (f"{name}_cond_{condition}_wp_{weight:g}_wt_{terminal:g}"
                        f"_ball_{offset[0]:g}_{offset[1]:g}_{offset[2]:g}")
            cases.append((name, seed, amplitude, ref, x0, weight, terminal, offset))
    for name, seed, amplitude, ref, x0, weight, terminal, offset in cases:
        free.CFG["w_posture"] = weight
        free.CFG["w_posture_terminal"] = terminal
        delta = ref - x0[:free.NQ]
        row = dict(case=name, seed=seed, requested_rms_rad=amplitude,
                   w_posture=weight, w_posture_terminal=terminal,
                   ball_dx_m=offset[0], ball_dy_m=offset[1], ball_dz_m=offset[2],
                   actual_rms_rad=float(np.sqrt(np.mean(delta ** 2))),
                   max_offset_rad=float(np.abs(delta).max()), status="ok", error="")
        print(f"\n=== {name}: actual RMS={row['actual_rms_rad']:.4f} rad ===", flush=True)
        started = time.perf_counter()
        try:
            # Each run resets model, physical state, and zero-control warm start.
            log = free.run_mpc(files, x0.copy(), q_r_ref=ref, progress=True)
            np.savez_compressed(args.output / f"{name}.npz", **log,
                                x0=x0, q_r_ref=ref, reference_offset=delta,
                                ball_offset_m=np.asarray(offset),
                                w_posture=weight, w_posture_terminal=terminal,
                                config_json=json.dumps(free.CFG, default=lambda v: v.tolist()
                                                       if isinstance(v, np.ndarray) else str(v)))
            row.update(metrics(log, x0, ref))
            plot_case(log, x0, args.output / f"{name}.png", name)
        except Exception as exc:
            row.update(status="error", error=f"{type(exc).__name__}: {exc}")
            print(row["error"], flush=True)
        row["wall_s"] = time.perf_counter() - started
        rows.append(row)
        # Persist after every case, including failures.
        fields = list(dict.fromkeys(key for item in rows for key in item))
        with (args.output / "summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {name}: {row['status']}, {row['wall_s']:.1f}s", flush=True)
    free.CFG.clear()
    free.CFG.update(base_cfg)
    print(f"\nResults: {args.output}", flush=True)


if __name__ == "__main__":
    main()
