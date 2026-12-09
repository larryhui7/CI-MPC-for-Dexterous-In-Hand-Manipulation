# 06 Low-level controller vs OSC

Evidence tags: **[obs]** observed in our runs · **[math]** derived · **[paper]** claimed
by Jiang et al. · **[prelim]** short development runs, not the final experiment.

Setup unless stated: RotZ sphere (r = 4 cm) on a damped hinge, DG-3F-M (3 fingers ×
4 joints), κ = 100, h = 0.1 s, N = 10, u_max = 0.05 rad, ω_ref = 0.79 rad/s. "Planning
model" = MPC actions executed in the same smoothed model (planner verification only).

Cross-experiment summary: [`../../TAKEAWAYS.md`](../../TAKEAWAYS.md). Raw outputs: `results/`.

Controllers:
- **pd:** plain joint PD on the planned positions.
- **ff_torque:** PD plus Jᵀλ\* added as torque.
- **ff_pos:** PD plus Jᵀλ\*/K_p added to the position target.
- **contact:** the paper's Eqs. 6–19.
- **osc:** Λ-weighted Cartesian impedance + force feed-forward + null-space posture.

Planners: baseline, N = 3, κ = 30. Conditions: nominal; disturbance (−0.3 N·m on the
hinge for 3.0–3.5 s); friction μ = 0.5. Physics plant, 8 s.

## Math

- **[math] Joint vs Cartesian impedance.** Under quasi-statics, a joint PD
  K_r(ξ_d − ξ) = Jᵀ F_e makes the fingertip a Cartesian spring
  K_x = (J K_r⁻¹ Jᵀ)⁻¹. This requires a full-rank J, small displacements and no
  saturation. So joint impedance + Jᵀλ\* equals Cartesian impedance + force
  feed-forward, which is what OSC does, up to the choice of K_x and the inertia
  weighting.
- **[math] What the contact controller adds.** It puts K_x in series with the contact
  stiffness K_c and picks ξ_d to track (ξ_ref, F_ref) using *measured* tactile force:
  an admittance outer loop.
  - It reduces to FF+torque as K_c → 0 (no contact) or W_F → 0 (no force tracking).
  - The paper's discrete model (17) omits the feed-forward Jᵀ F_ff that its control
    law (19) applies, an internal inconsistency.
- **[math] FF+pos ≡ FF+torque** for an unsaturated implicit PD:
  K_p(q_d + τ/K_p − q) = K_p(q_d − q) + τ.
- **[obs]** Results are identical to 3 significant figures in every unsaturated run.
  They diverge only in the one run that hit the 10 N·m limit (N = 3, μ = 0.5:
  0.743 vs 0.760 rad/s), exactly as the math predicts.

## Results (baseline planner, nominal)

| Controller | Rotation speed | Slip | Final error | Max torque |
|---|---|---|---|---|
| pd | **0** | – | −362° | 0.2 N·m |
| ff_torque | 0.790 rad/s | 4.4 mm/s | 0.06° | 3.9 N·m |
| ff_pos | 0.790 rad/s | 4.5 mm/s | 0.08° | 3.9 N·m |
| contact | 0.792 rad/s | 4.6 mm/s | 1.1° | 8.0 N·m |
| osc | 0.790 rad/s | 5.1 mm/s | 0.18° | 4.5 N·m |

## Takeaways

- **[obs] H1 confirmed: force feed-forward is what makes execution work.**
  - PD fails in all 9 planner × condition combinations (0°; −17° under disturbance).
  - Every controller with feed-forward succeeds in all 36 combinations (≥ 94 %, mostly
    100 %).
- **[obs] H2 confirmed: no nominal advantage for the contact controller over OSC.**
  - Same speed, similar slip.
  - The contact controller is *worse* on final error (1.1° vs 0.18°) and uses about
    2× the joint torque (8–10 N·m, often at the limit).
  - **[paper]** Table I's advantage of the contact controller over the FF baselines
    is not reproduced in this nominal simulation.
- **[obs] The disturbance condition here was too weak to discriminate.** −0.3 N·m for
  0.5 s left every feed-forward controller unchanged. 08 uses up to 1 N·m and other
  mismatches; that's where the contact controller shows an advantage.
- **[obs] Low friction with a short-horizon planner (μ = 0.5, N = 3) is the only
  condition that separates controllers:**

  | Controller | Rotation | Final error |
  |---|---|---|
  | ff_pos | 94 % | −22° (6 planner failures) |
  | ff_torque | 96 % | – |
  | contact | 100 % | 0.4° |
  | osc | 100 % | 0.5° |

- **[obs] The planner variant affects slip more than the controller does.** κ = 30
  plans give the lowest slip: OSC 0.85 mm/s, FF 1.7–1.9 mm/s. N = 3 plans give the
  highest (6–11 mm/s).
- **[obs] The contact controller is gain-sensitive.**

  | W_F | Slip | Rotation |
  |---|---|---|
  | 0.001 | 5.9 mm/s | – |
  | 0.01 (used) | 4.6 mm/s | – |
  | 0.1 | 24 mm/s | (chatters; contact fraction 0.99) |
  | 1 | 30 mm/s | 68 % (9 planner failures) |

  OSC is sensitive too: ω = 100 rad/s gives 30 mm/s slip, and ω = 400 is also worse
  than ω = 250.
- **[obs] Attribution (2-way sum-of-squares on rotation speed, feed-forward controllers
  only):**
  - Planner 52 %, controller 23 %, interaction 25 % (nominal). Similar under the other
    conditions.
  - **But** total variance is tiny: every cell is 0.74–0.80 rad/s. The shares describe
    noise-level differences. The meaningful attribution is binary: success needs the
    controller's feed-forward and the planner's forces.

## Confounders

- Contact-controller gains were tuned once on the nominal case (W_F = 0.01, W_u = 30).
- The hinge task hides grasp-stability effects where force feedback should matter most.

## Per-hand gain tuning (`run.py tune`)

- **Grid:** the same grid for both hands on the nominal hinge task in the physics plant
  (8 s):
  - FF+pos: joint stiffness ×{0.5, 1, 2};
  - OSC: ω ∈ {100, 150, 250, 400} × null-space stiffness ∈ {3, 10, 30};
  - contact controller: W_F ∈ {0.001, 0.003, 0.01, 0.03} × W_u ∈ {10, 30, 100} ×
    joint stiffness ×{0.5, 1, 2}.
- **Selection:** the lowest slip within 2 % of the best rotation.
- **Outputs:** `results/tuning.csv` and `results/tuned_gains.json`.

| Controller | DG-3F-M: settings that succeed (≥ 95 %) | DG-3F-M best | Allegro: settings that succeed | Allegro best |
|---|---|---|---|---|
| FF+pos | 3 / 3 | default (×1): 100 %, slip 4.5 mm/s | **0 / 3** | ×2: **44 %** (every stiffness 42–44 %) |
| OSC | 12 / 12 | ω 250, null 30: 100 %, slip 4.9 | 5 / 12 | ω 150, null 3: 100 %, slip 8.2 (default ω 250: 68 %) |
| contact | 34 / 36 | W_F 0.03, W_u 30, ×2: 100 %, slip 3.1, error 0.01° | 5 / 36 | W_F 0.001, W_u 30, ×0.5: 99 %, slip 9.0 (default: 56 %) |

- **[obs] The DG-3F-M defaults used throughout 05, 06 and 08 were already near-optimal.**
  - FF+pos default is the best setting.
  - OSC default is within 0.2 mm/s of the best.
  - Contact-controller default: same rotation; the best setting cuts slip from 4.6 to
    3.1 mm/s and final error from 1.1° to 0.01°.
  - So the DG-3F-M conclusions don't hinge on gain choice; that hand is robust to gains
    (49 of 51 settings succeed).
- **[obs] The Allegro's poor physics results were mostly a tuning artifact for OSC and
  the contact controller, but not for FF+pos.**
  - With its own gains, OSC reaches 100 % and the contact controller 99 %.
  - It needs a softer task loop (OSC ω 150) and a *softer* joint impedance with very low
    force weight (contact: W_F 0.001, K_p ×0.5).
  - FF+pos fails at every joint stiffness (42–44 %, ending about 204° behind).
    Open-loop force feed-forward through a joint PD isn't enough for the Allegro's
    longer, more compliant fingers; the measured-force or task-space loop is needed.
- **[obs] The Allegro is gain-sensitive:** only 10 of 51 settings succeed, versus 49 of 51
  for the DG-3F-M. Even tuned, it slips about 2× more (8–9 vs 3–5 mm/s), and the contact
  controller saturates the 10 N·m limit.
- **Takeaway for the planner-vs-controller question:** the controller can matter as
  much as the planner, depending on the hand. On the DG-3F-M every feed-forward
  controller works. On the Allegro, only the controllers that close a loop on
  measured force or task-space error succeed, and only inside narrow gain windows.

## Videos

Rendered with `experiments/make_videos.py`: an oblique view and a top view, plus timeline panels. Each case re-runs one condition of this experiment with both hands. Files are in `results/videos/<hand>_<case>.mp4`. The DG-3F-M is shown with its collision meshes, since the renderer can't read its .dae visuals.

| Case | DG-3F-M | Allegro |
|---|---|---|
| `physics_osc` | [video](results/videos/dg3fm_physics_osc.mp4): rotation 100%, slip 5.1 mm/s, planner failures 0/80 | [video](results/videos/allegro_physics_osc.mp4) (**tuned gains**): rotation 101%, slip 8.2 mm/s, planner failures 0/80 [untuned: 68%] |
| `physics_ff_pos` | [video](results/videos/dg3fm_physics_ff_pos.mp4): rotation 100%, slip 4.5 mm/s, planner failures 0/80 | [video](results/videos/allegro_physics_ff_pos.mp4) (**tuned gains**): rotation 44%, slip 1.7 mm/s, planner failures 0/80 [untuned: 42%] |
| `physics_contact_wf1` | [video](results/videos/dg3fm_physics_contact_wf1.mp4): rotation 69%, slip 29.8 mm/s, planner failures 9/80 | [video](results/videos/allegro_physics_contact_wf1.mp4) (**tuned gains**): rotation 29%, slip 31.6 mm/s, planner failures 56/80 [untuned: 31%] |

- **Allegro with tuned gains:** OSC **101 %** (68 % untuned) and contact controller 99 % (in 05). FF+pos stays at **44 %**: no joint stiffness fixes it.
- **The over-weighted contact controller (W_F = 1)** fails on both hands, by design.
- **DG-3F-M videos use the original gains,** which tuning showed are near-optimal.

## Videos: free object

Physics videos (hinge and free) were re-rendered on 2026-12-09 with the fingertip-gap panel zoomed to the measured gaps (before any drop, capped at 20 mm; larger gaps are clipped and the panel title says so) instead of a fixed 0–30 mm axis, so millimetre-scale releases are visible. Results are unchanged except where noted.

The same cases re-run with the free 6-DOF sphere (gravity, no hinge), using `make_videos.py --system free`. Files: `results/videos/<hand>_free_<case>.mp4`. In these videos the third panel shows object drift. Planning model = quasi-dynamic: gravity but no inertia, and smoothed contact can hold the object from a distance. Physics plant = real gravity and inertia.

**DG-3F-M** (original gains):

| Case | DG-3F-M |
|---|---|
| `free_physics_osc_no_finger_gaiting` | [video](results/videos/dg3fm_free_physics_osc.mp4): **dropped** at 5.52 s, then slid down onto the hand (drift 45 mm by the end); before the drop rotation 101%, drift 9 mm; 0 real releases; planner failures 6/80 |
| `free_physics_ff_pos_no_finger_gaiting` | [video](results/videos/dg3fm_free_physics_ff_pos.mp4): **dropped** at 5.17 s, then slid down onto the hand (drift 48 mm by the end); before the drop rotation 100%, drift 4 mm; 0 real releases; planner failures 0/80 |
| `free_physics_contact_wf1` | [video](results/videos/dg3fm_free_physics_contact_wf1.mp4): **dropped** at 1.15 s; before the drop rotation 107%, drift 7 mm; planner failures 1/80 |

- **DG-3F-M, FF+pos and OSC:** a 3-finger hold with full tracking (100–101 %) until the drop at 5.2–5.5 s, after which the sphere slides about 45 mm onto the hand. No finger makes a real release (gap > 3 mm and force < 0.5 N for ≥ 0.1 s) before the drop. Drop times and releases come from the 2026-12-09 re-render, which uses the speed-based drop detector; earlier captions gave whole-run rotation (79 % / 64 %).
- **Contact controller with W_F = 1:** drops the object at 1.15 s.

**Allegro, every low-level controller with gains tuned on the free-rotation task** (`make_videos.py --free-tuned`, files `allegro_free_physics_<ctrl>_no_finger_gaiting.mp4`: the ball is held by rolling and sliding with no finger releases; gains from `05_planning_execution_gap/results/controller_tracking/tuned_gains_free.json`, selected by `controller_tracking.py tune`: longest hold, then best yaw tracking, over a 52-point grid):

| Case | Gains | Allegro |
|---|---|---|
| `free_physics_pd_no_finger_gaiting` | kp ×4 (no setting holds) | [video](results/videos/allegro_free_physics_pd_no_finger_gaiting.mp4): **dropped** immediately; rotation 0% |
| `free_physics_ff_torque_no_finger_gaiting` | kp ×0.25 | [video](results/videos/allegro_free_physics_ff_torque_no_finger_gaiting.mp4): **held for the whole 8 s**, rotation 100%, slip 9.6 mm/s, max drift 3 mm, planner failures 0/80 |
| `free_physics_ff_pos_no_finger_gaiting` | kp ×0.25 | [video](results/videos/allegro_free_physics_ff_pos_no_finger_gaiting.mp4): **held for the whole 8 s**, rotation 101%, slip 9.5 mm/s, max drift 4 mm, planner failures 0/80 |
| `free_physics_contact_no_finger_gaiting` | W_F 0.1, W_u 30, kp ×0.5 | [video](results/videos/allegro_free_physics_contact_no_finger_gaiting.mp4): **held for the whole 8 s**, rotation 99%, slip 9.8 mm/s, max drift 3 mm, planner failures 0/80 |
| `free_physics_osc_no_finger_gaiting` | ω 100 rad/s, null stiffness 3 | [video](results/videos/allegro_free_physics_osc_no_finger_gaiting.mp4): **held for the whole 8 s**, rotation 99%, slip 10.1 mm/s, max drift 3 mm, planner failures 0/80 |

- **With free-rotation-tuned gains every feed-forward controller holds the Allegro sphere for the whole run.** With the hinge-tuned gains above (`tuned_gains.json`) they dropped it at 0.1–4.3 s. The fix is softer: the plan's fingertip targets stop 1–3 mm short of the sphere, so the controller must be soft enough to push past them and deliver the planned force.
- **The contact controller needs W_F = 0.1** (100× its hinge value); OSC holds only at ω = 100 (drops at 50 and 150); FF+torque / FF+pos hold at kp ×0.1–0.25 and drop at ×0.5 and stiffer.
- **PD cannot hold at any stiffness:** it has no force feed-forward.
- **No finger gaiting happens in these runs:** no finger's gap ever exceeds 3 mm (max 1–3.8 mm) and the measured force is almost never below 0.5 N; the rotation comes from the fingertips rolling and sliding on the sphere (≈ 10 mm/s slip). The gains are tuned and shown on the same task and plan.
- **The planner never asks for a real release on the free sphere.** In these closed-loop runs the planned force per finger never drops below 8–16 N, even when the plan opens a gap of 3–7 mm. Even CI-MPC run in its own planning model never lets a finger's planned force fall below 0.5 N (it stays at 5–20 N during its 3–7 mm "lift-offs"). The "re-grasps" that the gap-threshold metric counts there are force-at-a-distance excursions, not releases. A controller that delivers the planned force therefore has to keep the finger touching, so real physics shows no gait.
- The previous Allegro free videos (hinge-tuned gains; OSC dropped at ≈ 5.0 s, FF+pos at ≈ 0.2 s, contact W_F = 1 at ≈ 1.3 s) were replaced; they remain in git history.

**Allegro, less planner smoothing (κ = 3000 / 10000), gains retuned at each κ** (`make_videos.py --free-tuned 3000 10000`; gains from `tuned_gains_free_kappa<K>.json`, selected by `controller_tracking.py tune --kappa K`: longest hold, then most real releases). Raising κ removes most of the force at a distance, so the plan can really release fingers. Full write-up: `05_planning_execution_gap/FINDINGS_2026-12-03.md`.

| Case | Allegro |
|---|---|
| `free_physics_contact_kappa3000` | [video](results/videos/allegro_free_physics_contact_kappa3000.mp4): **held 8 s**, rotation 102%, drift 2 mm; 1 release (f3 at 7.9 s) |
| `free_physics_osc_kappa3000` | [video](results/videos/allegro_free_physics_osc_kappa3000.mp4): **held 8 s**, rotation 101%, drift 5 mm; no releases |
| `free_physics_ff_torque_kappa3000` | [video](results/videos/allegro_free_physics_ff_torque_kappa3000.mp4): dropped at 7.12 s; 3 releases (f3, f2, f4) |
| `free_physics_osc_kappa3000_gait` (OSC ω 100) | [video](results/videos/allegro_free_physics_osc_kappa3000_gait.mp4): dropped at 6.21 s; 3 releases (f2, f3, f3) |
| `free_physics_ff_pos_kappa3000` | [video](results/videos/allegro_free_physics_ff_pos_kappa3000.mp4): dropped at 0.32 s |
| `free_physics_osc_kappa10000` | [video](results/videos/allegro_free_physics_osc_kappa10000.mp4): **held 8 s**, rotation 99%, drift 5 mm; 1 release (f3 at 4.9 s) |
| `free_physics_contact_kappa10000` | [video](results/videos/allegro_free_physics_contact_kappa10000.mp4): dropped at 3.42 s; **5 releases, all four fingers in turn** (f1, f2 ×2, f3, f4) |
| `free_physics_ff_torque_kappa10000` | [video](results/videos/allegro_free_physics_ff_torque_kappa10000.mp4): dropped at 0.75 s |
| `free_physics_ff_pos_kappa10000` | [video](results/videos/allegro_free_physics_ff_pos_kappa10000.mp4): dropped at 0.17 s |

- **Holding vs gaiting trade-off:** the whole-run holds release at most once; every run with real gaiting drops at or after a handoff.
