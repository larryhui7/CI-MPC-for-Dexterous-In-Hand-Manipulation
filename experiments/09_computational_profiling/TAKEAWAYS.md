# 09 Computational profiling

Evidence tags: **[obs]** observed in our runs · **[math]** derived · **[paper]** claimed
by Jiang et al. · **[prelim]** short development runs, not the final experiment.

Setup unless stated: RotZ sphere (r = 4 cm) on a damped hinge, DG-3F-M (3 fingers ×
4 joints), κ = 100, h = 0.1 s, N = 10, u_max = 0.05 rad, ω_ref = 0.79 rad/s. "Planning
model" = MPC actions executed in the same smoothed model (planner verification only).

Cross-experiment summary: [`../../TAKEAWAYS.md`](../../TAKEAWAYS.md). Raw outputs: `results/`.

Serial runs, 30 MPC steps per configuration, Apple-silicon laptop, Python DDP + qsim
(C++). Components were timed by wrapping `ccp.step`, `mpc.rollout` and
`mpc.backward_pass`; the solver code itself was not modified.

## Baseline (N = 10), per call

| Component | Mean | Median | p95 | Max |
|---|---|---|---|---|
| collision detection (proxy query) | 0.022 ms | 0.021 | 0.032 | 0.049 |
| forward CQDC step | 0.34 ms | 0.29 | 0.58 | 1.32 |
| ↳ contact optimization (step − collision) | 0.32 ms | 0.27 | 0.56 | 1.30 |
| linearization (step w/ grads − step) | 0.73 ms | 0.68 | 1.01 | 1.53 |
| DDP backward pass | 1.34 ms | 1.32 | 1.59 | 2.31 |
| forward pass + line search rollout | 3.6 ms | 3.5 | 4.3 | 4.9 |
| warm start (shift) | 0.005 ms | – | – | – |
| **total MPC solve per step** | **275 ms** | 245 | 454 | 499 |

Share of solve time: linearization 50 %, rollouts and line search 44 %, backward pass
6 %, everything else < 0.1 %. 12.7 DDP iterations per step.

## Scaling

| Config | Contact pairs | Iterations per step | ms per step | ms per iteration |
|---|---|---|---|---|
| N = 5 | 12 | 9.9 | 110 | 11 |
| N = 10 | 12 | 12.7 | 275 | 22 |
| N = 20 | 12 | 12.9 | 574 | 45 |
| N = 40 | 12 | 16.2 | 1560 | 96 |
| tol 10 mm | 4 | 13.9 | 228 | 16 |
| tol 50 mm | 64 | 12.3 | 1030 | 84 |
| tol 100 mm | 392 | 13.7 | **6090** | 445 |
| free object (19 states) | 14 | 8.5 | 213 | 25 |
| Allegro (4 fingers, 16 DOF) | 14 | 11 | 304 | 28 |

Low-level control (per call):
- contact-controller LQ solve: 2.5 ms at 100 Hz (25 % of its 10 ms budget);
- OSC: 0.08 ms at 1 kHz;
- physics step (10 ms of simulated time): 0.7–0.9 ms.

File I/O and plotting: 0.4 s in total, excluded from all timings above.

## Takeaways

- **[obs] H1 confirmed: model evaluations dominate.** Contact-model calls (forward plus
  gradients) make up about 94 % of solve time; the DDP linear algebra (backward pass)
  is 6 %.
  - Inside a forward step, the convex contact solve is about 94 % and collision
    detection about 6 %.
  - Speed-ups must come from fewer or cheaper CQDC solves (fewer line-search trials,
    batched or parallel rollouts), not from the DDP algebra.
- **[obs] Not real time.** 275 ms mean (454 ms p95) per 100 ms control step, i.e.
  2.75× slower than real time. **[paper]** reports about 20 Hz with Crocoddyl in C++;
  our Python DDP is the likely gap.
- **[obs] H2 confirmed. Time per DDP iteration is linear in N** (11 → 96 ms for
  N = 5 → 40). Total time grows slightly faster because iterations also rise
  (9.9 → 16.2).
- **[obs] Time is roughly linear in the number of contact pairs** (about 0.02 ms per
  pair per step).
  - **This is the price of nonlocal discovery.** Raising the detection tolerance from
    25 to 100 mm, which in 02 extended discovery from < 25 mm to ≥ 40 mm, multiplies
    the solve time by **22×** (275 ms → 6.1 s).
  - Raising it to 50 mm (also ≥ 40 mm discovery in 02) costs 3.7×.
  - So the discovery radius is a direct compute trade-off, not a free hyperparameter.
- **[obs] DOF and number of fingers matter little** at a fixed number of contact pairs:
  the Allegro hand (16 DOF) costs +10 %. The free object (19 states) is faster than the
  hinge because it converged in fewer iterations in these 30 steps.
- **[obs] Low-level control isn't a bottleneck.** OSC is about 30× cheaper per call than
  the contact controller's batch LQ, but both fit their rates.

## Confounders

- Collision time is measured on an identical pydrake query (same geometry, engine and
  tolerance), because qsim's internal QueryObject isn't exposed to Python.
- 30 steps per configuration on a laptop with other processes idle; timings include
  Python overhead.

## Videos

Rendered with `experiments/make_videos.py`: an oblique view and a top view, plus timeline panels. Each case re-runs one condition of this experiment with both hands. Files are in `results/videos/<hand>_<case>.mp4`. The DG-3F-M is shown with its collision meshes, since the renderer can't read its .dae visuals.

| Case | DG-3F-M | Allegro |
|---|---|---|
| `baseline_timing` | [video](results/videos/dg3fm_baseline_timing.mp4): rotation 100%, min re-grasps 2, far torque 33%, mean solve 545 ms | [video](results/videos/allegro_baseline_timing.mp4): rotation 100%, min re-grasps 0, far torque 28%, mean solve 883 ms |
| `tol100mm_timing` | [video](results/videos/dg3fm_tol100mm_timing.mp4): rotation 81%, min re-grasps 5, far torque 43%, mean solve 22053 ms | no video: AssertionError: IK can't open the grasp |

- **Allegro:** baseline solve time is 883 ms per step, 1.6× the DG-3F-M's.
- **DG-3F-M, 100 mm tolerance from a 30 mm gap:** discovers contact (81 %) at 22 s per step.
- **Allegro, 100 mm tolerance:** no video (grasp IK can't open to 30 mm).

## Videos: free object

The same cases re-run with the free 6-DOF sphere (gravity, no hinge), using `make_videos.py --system free`. Files: `results/videos/<hand>_free_<case>.mp4`. In these videos the third panel shows object drift. Planning model = quasi-dynamic: gravity but no inertia, and smoothed contact can hold the object from a distance. Physics plant = real gravity and inertia.

| Case | DG-3F-M | Allegro |
|---|---|---|
| `free_baseline_timing` | [video](results/videos/dg3fm_free_baseline_timing.mp4): held (drift 2 mm), rotation 100%, min re-grasps 7, far torque 58%, solve 1259 ms | [video](results/videos/allegro_free_baseline_timing.mp4): held (drift 0 mm), rotation 100%, min re-grasps 4, far torque 30%, solve 1495 ms |
| `free_tol100mm_timing` | [video](results/videos/dg3fm_free_tol100mm_timing.mp4): held (drift 3 mm), rotation 100%, min re-grasps 0, far torque 100%, solve 1064 ms | no video: grasp IK can't open the fingers 30 mm |

- **Planning-model solve times, free object:** 1.26 s per step for the DG-3F-M and 1.5 s for the Allegro, versus 0.55 s and 0.88 s on the hinge.
- **`free_tol100mm_timing` (DG-3F-M):**
  - With a 100 mm detection tolerance and fingers starting 30 mm away, the planning model holds the free sphere against gravity and rotates it fully.
  - **100 % of the torque comes from fingers more than 3 mm away, with 0 re-grasps.** The sphere is held and turned entirely by force at a distance.
  - It's the clearest demonstration of how non-physical the smoothed model's "contact" can be.
