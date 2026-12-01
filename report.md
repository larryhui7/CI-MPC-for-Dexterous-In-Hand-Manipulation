# Free-object MPC: posture-weight test

## Test setup

Run: `results/free_refs_20261128_191831`.

For this test, `w_posture` in `run_rotz.py` was changed to **0.5** (previous test: **0.1**). The saved `config.json` confirms this value. The two saved configurations differ only in `w_posture`, but both use
`w_posture_terminal_scale = 1.0` and neither specifies an absolute terminal
weight. Consequently, effective stage **and terminal** posture weights increased
from 0.1 to 0.5. This is a coupled-weight comparison, not an isolated stage-weight
test.

- System: free 6-DoF object held by the fingers.
- Reference perturbation: seed 2, RMS amplitude 0.02 rad.
- Duration: 200 MPC steps at 0.1 s per step (20 s).
- Horizon: 10 steps; target angular velocity: 0.29 rad/s.
- Trajectory: [`seed_2_amp_0_0.02.npz`](results/free_refs_20261128_191831/seed_2_amp_0_0.02.npz).
- Trajectory, plot, and `summary.csv` use the original sweep case identifier,
  `seed_2_amp_0_0.02`. The byte-identical renamed trajectory is not archived.

## Observation

**Gaiting occurs at much shorter intervals than in the previous tests.** This is a qualitative observation from trajectory playback and the diagnostic plots; gait-event intervals have not been extracted or measured numerically.

The higher posture weight penalizes deviations from the hand reference more strongly. More frequent finger repositioning is consistent with this change, but one paired run does not establish a general causal trend.

### Current test — `w_posture = 0.5`

![Free-object MPC with posture weight 0.5, seed 2 and reference RMS offset 0.02 rad](results/free_refs_20261128_191831/seed_2_amp_0_0.02.png)

### Previous test — `w_posture = 0.1`, same seed and amplitude

![Previous free-object MPC with posture weight 0.1, seed 2 and reference RMS offset 0.02 rad](results/free_refs_20261127_213107/seed_2_amp_0_0.02.png)

### Earlier test — seed 1, reference RMS offset 0.1 rad

![Earlier free-object MPC, seed 1 and reference RMS offset 0.1 rad](results/free_refs_20261118_024127/seed_1_amp_2_0.1.png)

This earlier case provides additional visual context for gaiting intervals, not a controlled posture-weight comparison: its seed and reference amplitude differ, and other settings may differ.

## Quantitative comparison

Values below come from each run's `summary.csv`; the comparison uses seed 2 and the same 0.02-rad reference perturbation.

| Metric | Previous: weight 0.1 | Current: weight 0.5 |
| --- | ---: | ---: |
| Final yaw error (deg, signed) | -0.0095 | -0.2290 |
| Mean absolute yaw error (deg) | 1.7828 | 0.0519 |
| Maximum position error (mm) | 76.8839 | 1.3654 |
| Maximum tilt (deg) | 105.0604 | 0.6352 |
| Maximum drop (mm) | 8.8318 | 1.3642 |
| Posture tracking RMS (rad) | 0.7515 | 0.0921 |
| Mean fingertips within contact threshold | 1.425 | 2.655 |
| Joint-limit violation (rad) | 0.0413 | 0.0000 |
| Mean MPC solve time (s) | 8.1193 | 2.0140 |

## Takeaway

With `w_posture = 0.5`, this run shows shorter observed gaiting intervals alongside substantially better position, tilt, and posture regulation. Mean absolute yaw error improves, although final absolute yaw error is slightly larger. Contact proximity also improves: on average, 2.655 fingertips are within the configured threshold, compared with 1.425 previously. This threshold metric measures proximity, not verified load-bearing contact.

Repeat across seeds and measure gait-event timing before concluding that increasing posture weight consistently shortens gait intervals. Use the new absolute terminal-weight override to hold terminal weight fixed when testing stage weight alone.
