# Planned multi-trajectory Free-system analysis

Implementation deferred. Separate from `plot_free_perturbations.py`, which only
visualizes changes to fixed hand cost references.

## Proposed CLI and outputs

```bash
python analyze_free_trajectories.py results/free_refs_* \
  --baseline results/free_mpc.npz --h 0.1 --omega-ref 0.29 \
  --output results/free_analysis
```

- Accept multiple sweep directories and individual NPZ archives; deduplicate paths.
- Read sweep `config.json` and `summary.csv`; join cases by directory + case name,
  not case name alone. Include failed/missing archives from summaries in report.
- Support both sweep keys (`x`, `u`, ...) and nominal keys (`mpc_x`, `mpc_u`, ...).
- Nominal archives lack config: require explicit missing timing/reference metadata,
  or a supplied config file. Never silently infer historical config from current code.
- Write `per_case.csv`, `vs_baseline.csv`, `grouped.csv`, comparison plots, and
  JSON manifest containing source paths, configs, metric definitions, warnings.

## Comparison checks

- Validate dimensions, finite values, state/control lengths, normalized quaternions,
  and required metadata. Flag invalid data rather than returning plausible metrics.
- Check initial state, object reference, timestep, physical/model parameters, cost
  weights, solver settings, joint limits and run duration. Report unknown metadata.
- Different hand reference is intended; other differences are comparison confounders.
- Report each full-run duration. Pairwise metrics use common physical time horizon;
  first version requires equal timesteps and truncates to shared duration, explicitly
  reporting this. No dynamic time warping: contact timing differences matter.
- Missing contact/timing fields yield unavailable metrics, never implicit zeros.

## Per-case metrics

| Family | Metrics |
|---|---|
| Object task | Unwrapped yaw MAE/RMSE, signed final and max absolute error; full orientation geodesic RMS/max error against quaternion target; position Euclidean RMS/max/final error; tilt RMS/max; maximum downward height displacement |
| Hand motion | RMS distance to own cost reference and shared nominal reference; joint-space path length; per-joint range; maximum joint-limit violation |
| Control | RMS/max input; sum squared inputs; fraction of joint-time samples at input bound; RMS successive-input difference (smoothness proxy, not physical jerk) |
| Contact pattern | Per-tip fraction below configured proximity threshold; mean near-contact tip count; fraction with 0/1/2/3 near tips; per-tip threshold crossings; longest threshold absence; first departure from all-three-near state |
| Smoothed force | Per-tip mean/RMS/peak magnitude; summed force magnitude; label as model forces, not hardware measurements |
| Solver | Mean/median/p95/max time; mean iterations; termination-reason counts; iteration-limit fraction; optional deadline misses against explicit deadline |
| Validity | Finite state/control flags, quaternion norm error, duration, bound violations; optional task-tolerance exceedance fractions supplied by user |

Contact proximity is not exact contact or a validated regrasp event. Raw threshold
crossings are sensitive to chatter; optional hysteresis thresholds can supplement,
not silently replace, raw counts. Inputs are commanded joint increments; squared
input sum is an effort proxy, not mechanical energy.

## Pairwise versus baseline metrics

- Hand RMS separation over all timestamps and joints; maximum joint separation;
  per-joint RMS separation.
- Object position Euclidean RMS/max separation.
- Object orientation geodesic RMS/max separation:
  `2 * acos(clip(abs(dot(q_a, q_b)), 0, 1))` after quaternion normalization.
- Per-tip and overall proximity-state disagreement fraction at matching timestamps.
- Control RMS separation and per-metric baseline deltas. Relative changes only
  where baseline denominator is meaningfully nonzero; otherwise unavailable.
- Optionally overlay selected joint, yaw-error and contact traces to explain spikes.

## Aggregation and plots

- Plot task errors, pairwise trajectory differences, force and effort versus
  **actual** perturbation RMS. Connect amplitudes within seed; identify clipping
  using requested versus actual RMS. Same seed is same direction only if initial
  reference, RNG procedure and clipping are consistent; compare normalized offsets.
- Group by compatible experiment config and requested amplitude, report actual
  amplitude spread, sample count, mean/std/median/range across independent seeds.
- Do not count time samples, repeated amplitudes from same seed, or duplicate
  archives as independent trials. No confidence intervals from a single seed.
- Plot task-performance versus motion-divergence scatter and contact raster.
- Do not rank by raw optimized horizon cost across changed references: objectives
  differ. Prefer common task metrics; optionally recompute a common evaluation cost.

## Tests before implementation acceptance

Synthetic identical trajectories produce zero pairwise error; quaternion sign flips
produce zero orientation distance; known offsets produce expected joint/position
RMS; known contact sequences give exact crossing counts and durations. Cover unequal
lengths, incompatible metadata, missing fields, nonfinite values, duplicate paths,
failed sweep cases, and baseline cost/reference mismatches. Smoke-test real archives
from `free_refs_20261118_023122` and `free_refs_20261118_024127`.
