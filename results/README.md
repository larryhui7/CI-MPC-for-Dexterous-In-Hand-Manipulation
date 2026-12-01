# Archived free-object results

Saved data and plots are tracked directly in Git for now. Timestamped
`free_refs_*` directories contain per-run `config.json`, `summary.csv`, and
trajectory NPZ files; PNG diagnostics are included where available. Saved configs
are historical records, not necessarily the current code defaults. Machine-local
paths in configs may need regeneration for replay.

## Included experiments

- `free_refs_20261118_015809`: seed 0, 0.05-rad reference offset; full 200-step
  trajectory, without a saved diagnostic PNG.
- `free_refs_20261118_023122`, `free_refs_20261118_024127`,
  `free_refs_20261118_032035`, `free_refs_20261127_213107`: reference perturbations.
- `free_refs_20261128_191831`: historical weight comparison; stage and terminal
  posture weights both increased from 0.1 to 0.5 relative to the matching case
  in `free_refs_20261127_213107`. Only canonical `seed_2_amp_0_0.02.npz` is
  archived; the locally renamed `_w_posture_0.5.npz` copy is byte-identical.
- `free_refs_20261128_200440`: initial ball-position sweep, plus saved open-loop
  Drake replay diagnostics for the 0.05-m vertical offset case.
- `free_refs_20261128_201150`: absolute terminal posture-weight sweep.
- `free_refs_20261128_203028`: stage posture-weight sweep.
- `free_perturbations.csv` and `free_perturbations.png`: reference-offset summary.

Config-only directories `free_refs_20261128_191724` and
`free_refs_20261128_200406` are not archived: no trajectories or summaries exist.

## Nominal artifacts and provenance limits

`free_mpc.npz` contains a 200-step MPC trajectory and zero-input baseline;
`free_mpc.png` is its diagnostic plot. `free_trajopt.npz` contains a 10-step
trajectory optimization result. These refreshed files do not embed a generating
configuration or source revision. Their exact generating configuration has not
been established; do not assume a timestamped sweep config matches them.
Use timestamped, config-bearing runs for comparisons requiring known settings.

Drake replay applies saved commands without replanning. It is a model-transfer
diagnostic, not a closed-loop MPC test. See the root README for replay assumptions
and `../report.md` for the historical weight comparison and limitations.
