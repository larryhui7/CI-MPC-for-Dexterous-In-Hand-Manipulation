# 03 Prediction horizon

Evidence tags: **[obs]** observed in our runs · **[math]** derived · **[paper]** claimed
by Jiang et al. · **[prelim]** short development runs, not the final experiment.

Setup unless stated: RotZ sphere (r = 4 cm) on a damped hinge, DG-3F-M (3 fingers ×
4 joints), κ = 100, h = 0.1 s, N = 10, u_max = 0.05 rad, ω_ref = 0.79 rad/s. "Planning
model" = MPC actions executed in the same smoothed model (planner verification only).

Cross-experiment summary: [`../../TAKEAWAYS.md`](../../TAKEAWAYS.md). Raw outputs: `results/`.

- **[obs] Every horizon N = 1–30 rotates fully** in the planning model. A horizon is not
  needed for the task on a hinge.
- **[obs] Gaiting needs about 1 s of horizon to be well formed.** Minimum re-grasps per
  finger: 0 at N = 1, 1 for N = 2–8, 2 for N ≥ 10.
- **[obs] Short horizons return fingers prematurely (hypothesis confirmed).** The
  fraction of the return stroke completed before re-contact:
  - N ≤ 8: inconsistent, often negative (median −6 to +0.6). Fingers touch down before
    returning toward nominal.
  - N = 10: 0.98.
  - N ≥ 15: > 1 (1.3–2.1), i.e. they overshoot past nominal and take longer strokes.
- **[obs] Anticipation scales with the horizon.** No transition was ever unpredicted at
  any N. Median lead for releases grows with N: 1 step (N = 1), 3 (N = 10), 9 (N = 20).
- **[obs] Step size matters, not only duration (hypothesis H4 rejected).** At fixed
  T, with u_max scaled so the joint speed bound is unchanged:

  | Step size h | Re-grasps (T = 1 s) | Torque share from beyond 3 mm |
  |---|---|---|
  | 0.05 s | 16 | 19 % |
  | 0.1 s | 6 | 33 % |
  | 0.2 s | 3 | up to 59 % |

  A plausible cause: h enters the CQDC barrier through the slack φ/h, so a larger h
  smooths more. This is an inference, not tested separately.
- **[obs] A longer horizon helps discovery only at the edge.**
  - From 10 mm, every N succeeds.
  - From 20 mm, N = 2 reaches 93 % and N = 5 reaches 96 %, while N ≥ 10 reaches
    ≥ 99.6 %. Mean error falls from 5.8° to 0.3°.
  - So a longer horizon makes discovery near the tolerance edge faster, but cannot extend
    past the edge: there is no gradient there.
- **[obs] Cost grows about linearly with N.** Mean solve time rises from 113 ms (N = 1)
  through 678 ms (N = 10) to 2.1 s (N = 30); p95 at N = 10 is 1.2 s. All of these are
  slower than real time at h = 0.1 s in our Python DDP.

## Videos

Rendered with `experiments/make_videos.py`: an oblique view and a top view, plus timeline panels. Each case re-runs one condition of this experiment with both hands. Files are in `results/videos/<hand>_<case>.mp4`. The DG-3F-M is shown with its collision meshes, since the renderer can't read its .dae visuals.

| Case | DG-3F-M | Allegro |
|---|---|---|
| `N2` | [video](results/videos/dg3fm_N2.mp4): rotation 100%, min re-grasps 1, far torque 40%, mean solve 228 ms | [video](results/videos/allegro_N2.mp4): rotation 78%, min re-grasps 0, far torque 23%, mean solve 119 ms |
| `N20` | [video](results/videos/dg3fm_N20.mp4): rotation 100%, min re-grasps 2, far torque 32%, mean solve 1256 ms | [video](results/videos/allegro_N20.mp4): rotation 100%, min re-grasps 0, far torque 28%, mean solve 1930 ms |

- **Allegro, N = 2:** fails at 78 %, whereas the DG-3F-M still reaches 100 %. The 16-DOF hand needs a longer horizon.

## Videos: free object

The same cases re-run with the free 6-DOF sphere (gravity, no hinge), using `make_videos.py --system free`. Files: `results/videos/<hand>_free_<case>.mp4`. In these videos the third panel shows object drift. Planning model = quasi-dynamic: gravity but no inertia, and smoothed contact can hold the object from a distance. Physics plant = real gravity and inertia.

| Case | DG-3F-M | Allegro |
|---|---|---|
| `free_N2` | [video](results/videos/dg3fm_free_N2.mp4): held (drift 1 mm), rotation 100%, min re-grasps 0, far torque 46%, solve 91 ms | [video](results/videos/allegro_free_N2.mp4): held (drift 3 mm), rotation 100%, min re-grasps 0, far torque 21%, solve 216 ms |
| `free_N20` | [video](results/videos/dg3fm_free_N20.mp4): held (drift 2 mm), rotation 100%, min re-grasps 7, far torque 51%, solve 2647 ms | [video](results/videos/allegro_free_N20.mp4): held (drift 0 mm), rotation 100%, min re-grasps 4, far torque 32%, solve 4078 ms |

- **Both horizons hold and rotate fully with both hands.**
- **N = 2:** no re-grasps.
- **N = 20:** 7 re-grasps (DG-3F-M) and 4 (Allegro), at 2.6 s and 4.1 s per solve.
