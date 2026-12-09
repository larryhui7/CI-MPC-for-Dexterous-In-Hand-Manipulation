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

## Free sphere in Drake physics (Allegro)

Every closed-loop condition of this experiment re-run on the **free 6-DOF sphere** (1 kg, gravity, held only by the fingers; run_free settings: ω_ref = 0.29 rad/s, u_max = 0.2 rad, κ = 100, N = 10, W_r = 0.1) on the **Allegro**, executed in the **Drake second-order plant** through three low-level controllers: the paper's contact controller, OSC and FF+pos. Gains are the ones tuned on the free-rotation task at the baseline (`05_planning_execution_gap/results/controller_tracking/tuned_gains_free.json`) and are **not retuned** per condition. Script: `../free_physics.py` (2026-12-09). Results: `results/free_physics/summary.csv` (one row per run) and `allegro_<ctrl>_<case>.npz`; videos: `results/videos/free_physics/allegro_<ctrl>_<case>.mp4` (one per run).

- **Drop** = ball-centre speed > 100 mm/s for 50 ms, ignoring the first 0.1 s; a run stops once the ball is 60 mm from its start. **Real release** = measured gap > 3 mm and measured force < 0.5 N for ≥ 0.1 s, before the drop and after that finger first touched. Rotation % is up to the drop (meaningless for drops within about 0.3 s). Single runs; the pipeline is deterministic.
- Table cells: hold or drop time, rotation if held, real releases ("rel."), planner failures ("pf"); each links to its video.
- The planner is not real time here: a DDP solve takes about 1.3–2.7 s (median per run) for each 0.1 s step. Drake waits for it, so the physics is unaffected, but real hardware could not.

u_max is scaled with the step size as on the hinge (u_max = 0.2 · h / 0.1).

| Condition | Contact ctrl. | OSC | FF+pos |
|---|---|---|---|
| horizon N = 1 (h = 0.1 s) | [drop 6.61 s, 2 rel.](results/videos/free_physics/allegro_contact_N1.mp4) | [drop 5.63 s, 1 rel.](results/videos/free_physics/allegro_osc_N1.mp4) | [drop 7.08 s, 3 rel.](results/videos/free_physics/allegro_ff_pos_N1.mp4) |
| horizon N = 2 (h = 0.1 s) | [drop 7.62 s](results/videos/free_physics/allegro_contact_N2.mp4) | [drop 6.54 s](results/videos/free_physics/allegro_osc_N2.mp4) | [**held 8 s**, 99%](results/videos/free_physics/allegro_ff_pos_N2.mp4) |
| horizon N = 3 (h = 0.1 s) | [drop 6.92 s](results/videos/free_physics/allegro_contact_N3.mp4) | [drop 6.44 s](results/videos/free_physics/allegro_osc_N3.mp4) | [drop 6.45 s](results/videos/free_physics/allegro_ff_pos_N3.mp4) |
| horizon N = 4 (h = 0.1 s) | [**held 8 s**, 98%](results/videos/free_physics/allegro_contact_N4.mp4) | [drop 6.53 s](results/videos/free_physics/allegro_osc_N4.mp4) | [**held 8 s**, 100%](results/videos/free_physics/allegro_ff_pos_N4.mp4) |
| horizon N = 6 (h = 0.1 s) | [**held 8 s**, 99%](results/videos/free_physics/allegro_contact_N6.mp4) | [drop 7.83 s](results/videos/free_physics/allegro_osc_N6.mp4) | [**held 8 s**, 101%](results/videos/free_physics/allegro_ff_pos_N6.mp4) |
| horizon N = 8 (h = 0.1 s) | [**held 8 s**, 100%](results/videos/free_physics/allegro_contact_N8.mp4) | [**held 8 s**, 100%](results/videos/free_physics/allegro_osc_N8.mp4) | [**held 8 s**, 100%](results/videos/free_physics/allegro_ff_pos_N8.mp4) |
| horizon N = 10 (h = 0.1 s) | [**held 8 s**, 99%](results/videos/free_physics/allegro_contact_N10.mp4) | [**held 8 s**, 99%](results/videos/free_physics/allegro_osc_N10.mp4) | [**held 8 s**, 101%](results/videos/free_physics/allegro_ff_pos_N10.mp4) |
| horizon N = 15 (h = 0.1 s) | [**held 8 s**, 99%](results/videos/free_physics/allegro_contact_N15.mp4) | [**held 8 s**, 100%](results/videos/free_physics/allegro_osc_N15.mp4) | [**held 8 s**, 100%](results/videos/free_physics/allegro_ff_pos_N15.mp4) |
| horizon N = 20 (h = 0.1 s) | [**held 8 s**, 99%](results/videos/free_physics/allegro_contact_N20.mp4) | [**held 8 s**, 100%](results/videos/free_physics/allegro_osc_N20.mp4) | [**held 8 s**, 100%](results/videos/free_physics/allegro_ff_pos_N20.mp4) |
| horizon N = 30 (h = 0.1 s) | [**held 8 s**, 100%](results/videos/free_physics/allegro_contact_N30.mp4) | [**held 8 s**, 99%](results/videos/free_physics/allegro_osc_N30.mp4) | [drop 0.83 s](results/videos/free_physics/allegro_ff_pos_N30.mp4) |
| T = 0.5 s, h = 0.05 s (N = 10) | [**held 8 s**, 100%](results/videos/free_physics/allegro_contact_T0.5_h0.05.mp4) | [**held 8 s**, 99%](results/videos/free_physics/allegro_osc_T0.5_h0.05.mp4) | [**held 8 s**, 100%](results/videos/free_physics/allegro_ff_pos_T0.5_h0.05.mp4) |
| T = 0.5 s, h = 0.1 s (N = 5) | [**held 8 s**, 99%](results/videos/free_physics/allegro_contact_T0.5_h0.1.mp4) | [**held 8 s**, 98%](results/videos/free_physics/allegro_osc_T0.5_h0.1.mp4) | [drop 5.83 s, 1 rel.](results/videos/free_physics/allegro_ff_pos_T0.5_h0.1.mp4) |
| T = 0.5 s, h = 0.2 s (N = 2) | [**held 8 s**, 97%, 1 rel.](results/videos/free_physics/allegro_contact_T0.5_h0.2.mp4) | [drop 6.49 s](results/videos/free_physics/allegro_osc_T0.5_h0.2.mp4) | [drop 3.65 s](results/videos/free_physics/allegro_ff_pos_T0.5_h0.2.mp4) |
| T = 1 s, h = 0.05 s (N = 20) | [**held 8 s**, 99%](results/videos/free_physics/allegro_contact_T1_h0.05.mp4) | [**held 8 s**, 99%](results/videos/free_physics/allegro_osc_T1_h0.05.mp4) | [**held 8 s**, 99%](results/videos/free_physics/allegro_ff_pos_T1_h0.05.mp4) |
| T = 1 s, h = 0.2 s (N = 5) | [**held 8 s**, 98%](results/videos/free_physics/allegro_contact_T1_h0.2.mp4) | [drop 6.72 s](results/videos/free_physics/allegro_osc_T1_h0.2.mp4) | [drop 5.17 s](results/videos/free_physics/allegro_ff_pos_T1_h0.2.mp4) |
| T = 2 s, h = 0.05 s (N = 40) | [**held 8 s**, 99%](results/videos/free_physics/allegro_contact_T2_h0.05.mp4) | [**held 8 s**, 101%](results/videos/free_physics/allegro_osc_T2_h0.05.mp4) | [**held 8 s**, 100%](results/videos/free_physics/allegro_ff_pos_T2_h0.05.mp4) |
| T = 2 s, h = 0.2 s (N = 10) | [**held 8 s**, 99%, 1 rel.](results/videos/free_physics/allegro_contact_T2_h0.2.mp4) | [drop 3.72 s](results/videos/free_physics/allegro_osc_T2_h0.2.mp4) | [drop 7.36 s](results/videos/free_physics/allegro_ff_pos_T2_h0.2.mp4) |
| fingers start 10 mm away, N = 2 | [drop 0.13 s](results/videos/free_physics/allegro_contact_gap10_N2.mp4) | [drop 0.18 s](results/videos/free_physics/allegro_osc_gap10_N2.mp4) | [drop 0.17 s](results/videos/free_physics/allegro_ff_pos_gap10_N2.mp4) |
| fingers start 10 mm away, N = 5 | [drop 0.22 s](results/videos/free_physics/allegro_contact_gap10_N5.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_osc_gap10_N5.mp4) | [drop 0.22 s](results/videos/free_physics/allegro_ff_pos_gap10_N5.mp4) |
| fingers start 10 mm away, N = 10 | [drop 0.31 s](results/videos/free_physics/allegro_contact_gap10_N10.mp4) | [drop 0.21 s, 1 rel.](results/videos/free_physics/allegro_osc_gap10_N10.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_ff_pos_gap10_N10.mp4) |
| fingers start 10 mm away, N = 20 | [drop 0.21 s](results/videos/free_physics/allegro_contact_gap10_N20.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_osc_gap10_N20.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_ff_pos_gap10_N20.mp4) |
| fingers start 10 mm away, N = 30 | [drop 0.12 s](results/videos/free_physics/allegro_contact_gap10_N30.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_osc_gap10_N30.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_ff_pos_gap10_N30.mp4) |
| fingers start 20 mm away, N = 2 | [drop 0.13 s](results/videos/free_physics/allegro_contact_gap20_N2.mp4) | [drop 0.22 s](results/videos/free_physics/allegro_osc_gap20_N2.mp4) | [drop 0.26 s](results/videos/free_physics/allegro_ff_pos_gap20_N2.mp4) |
| fingers start 20 mm away, N = 5 | [drop 0.12 s](results/videos/free_physics/allegro_contact_gap20_N5.mp4) | [drop 0.28 s](results/videos/free_physics/allegro_osc_gap20_N5.mp4) | [drop 0.18 s](results/videos/free_physics/allegro_ff_pos_gap20_N5.mp4) |
| fingers start 20 mm away, N = 10 | [drop 0.21 s, 58 pf](results/videos/free_physics/allegro_contact_gap20_N10.mp4) | [drop 0.27 s](results/videos/free_physics/allegro_osc_gap20_N10.mp4) | [drop 0.63 s](results/videos/free_physics/allegro_ff_pos_gap20_N10.mp4) |
| fingers start 20 mm away, N = 20 | [drop 0.42 s](results/videos/free_physics/allegro_contact_gap20_N20.mp4) | [drop 0.18 s](results/videos/free_physics/allegro_osc_gap20_N20.mp4) | [drop 0.14 s, 1 pf](results/videos/free_physics/allegro_ff_pos_gap20_N20.mp4) |
| fingers start 20 mm away, N = 30 | [drop 0.12 s](results/videos/free_physics/allegro_contact_gap20_N30.mp4) | [drop 0.22 s](results/videos/free_physics/allegro_osc_gap20_N30.mp4) | [drop 0.21 s](results/videos/free_physics/allegro_ff_pos_gap20_N30.mp4) |

- **[obs] At h = 0.1 s, N ≥ 8 (0.8 s) holds with every controller.** N = 1–3 drop late (5.6–7.6 s; FF+pos holds at N = 2), N = 1 with 6–29 mm of drift and 1–3 real releases before the drop. N = 4–6: the contact controller and FF+pos hold, OSC drops at 6.5–7.8 s. N = 8–20 hold with all three; at N = 30 FF+pos drops at 0.83 s.
- **[obs] A finer planner step matters more than a longer horizon.** h = 0.05 s holds with every controller at T = 0.5, 1 and 2 s (9/9), including T = 0.5 s (N = 10, half the baseline duration). At h = 0.2 s only the contact controller holds (3/3); OSC and FF+pos drop at 3.7–7.4 s.
- **[obs] The horizon doesn't extend discovery in physics:** with the fingers 10 or 20 mm away, all 30 runs (N = 2–30) drop within 0.63 s. That matches the hinge result (H3: the gradient at a distance, not N, sets the radius), but here gravity ends the run before discovery could matter.
- **[obs] Holds:** contact 14/27, OSC 9/27, FF+pos 10/27. Real releases in 7 runs; the two whole-run holds with one (contact at h = 0.2 s, T = 0.5 and 2 s) release f4 only in the last 0.3 s.
- **[obs] Cost:** median solve time 1.3–1.5 s per step for each controller (h = 0.1 s): about 13–15× slower than real time.
