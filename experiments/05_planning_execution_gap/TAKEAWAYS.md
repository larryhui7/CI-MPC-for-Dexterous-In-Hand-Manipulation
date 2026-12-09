# 05 Planning–execution gap

Evidence tags: **[obs]** observed in our runs · **[math]** derived · **[paper]** claimed
by Jiang et al. · **[prelim]** short development runs, not the final experiment.

Setup unless stated: RotZ sphere (r = 4 cm) on a damped hinge, DG-3F-M (3 fingers ×
4 joints), κ = 100, h = 0.1 s, N = 10, u_max = 0.05 rad, ω_ref = 0.79 rad/s. "Planning
model" = MPC actions executed in the same smoothed model (planner verification only).

Cross-experiment summary: [`../../TAKEAWAYS.md`](../../TAKEAWAYS.md). Raw outputs: `results/`.

Plants:
- **physics:** Drake MultibodyPlant, second-order dynamics, compliant point contact,
  1 kHz, 10 N·m effort limit.
- **model:** the planner's own smoothed CQDC model.
- **exact:** unsmoothed CQDC.

Runs are 8 s, baseline planner (κ = 100, N = 10).

## Results

| Plant | Controller | Execution | Rotation | Slip | Final error |
|---|---|---|---|---|---|
| model | – | closed loop | 362° (100 %) | – | – |
| exact | – | closed loop | 363° (100 %) | – | – |
| physics | PD on planned joints | closed loop | **0°** | – | −362° |
| physics | PD on planned joints | open-loop replay | **0°** | – | −362° |
| physics | contact controller | closed loop | 363° (100 %) | 4.6 mm/s | 1.1° |
| physics | contact controller | open-loop replay | 356° (98 %) | 6.7 mm/s | −5.8° |

## Takeaways

- **[obs] Joint trajectories alone don't transfer: plain PD rotates the object 0°,
  closed or open loop.**
  - The planned joint motion assumes forces at a distance. Tracking it in physics
    leaves the fingertips hovering: they make no contact at all (contact fraction 0).
  - **[paper]** Table I reports 0.05 rad/s for "Ours w/o ctrl". Same direction; ours is
    more extreme, likely because our PD is stiffer and there's no hardware compliance.
- **[obs] The planned *forces* do transfer.** Once the low-level controller feeds them
  forward:
  - Contact-mode agreement between plan and physics: **92.5 %** of finger-steps.
  - Median planned contact force 83 N; median measured force 93 N.
  - One-step prediction error: 1.1° of object yaw and 8.8 mrad of joints.
  - So the plan is a good *force* plan, even though its *kinematics* are biased by
    smoothing.
- **[obs] Replanning barely matters here.** Replaying the model-planned trajectory open
  loop with the contact controller still achieves 98 % (5.8° short after a full turn).
  - On the hinge, execution robustness comes mostly from the force-tracking low-level
    loop, not from replanning.
  - Caveat: the hinge is very forgiving, since the object can't escape.
- **[obs] Force at a distance in the plan: 18 % of planned force** is assigned to
  fingers with a gap > 3 mm. The closest planned tip gap is 0.57 mm (it never plans
  penetration).
- **[obs] Plans exceed the hardware.** Implied joint torque peaks at 7.1 N·m, and
  every plan exceeds the DG-3F-M's 2 N·m limit somewhere. See 08: execution still
  works at a 2 N·m limit, because the excess is short-lived.
- **[obs] No planner failures** in the nominal physics runs (CQDC from measured states).
  Failures do appear under contact-stiffness and geometry mismatch (see 08).

## Confounders

- Point contact rather than hydroelastic contact. The physics contact stiffness
  (3e4 N/m) was chosen to avoid deep penetration.
- The physics plant uses the same geometry as the planner, so it is not hardware.

## Videos

Rendered with `experiments/make_videos.py`: an oblique view and a top view, plus timeline panels. Each case re-runs one condition of this experiment with both hands. Files are in `results/videos/<hand>_<case>.mp4`. The DG-3F-M is shown with its collision meshes, since the renderer can't read its .dae visuals.

| Case | DG-3F-M | Allegro |
|---|---|---|
| `physics_pd` | [video](results/videos/dg3fm_physics_pd.mp4): rotation 0%, no contact, planner failures 0/80 | [video](results/videos/allegro_physics_pd.mp4): rotation 1%, slip 0.9 mm/s, planner failures 0/80 |
| `physics_contact` | [video](results/videos/dg3fm_physics_contact.mp4): rotation 100%, slip 4.6 mm/s, planner failures 0/80 | [video](results/videos/allegro_physics_contact.mp4) (**tuned gains**): rotation 99%, slip 9.0 mm/s, planner failures 0/80 [untuned: 56%] |

- **Allegro, contact controller, untuned:** 56 %. Fingers retracted beyond the 25 mm tolerance after about 3.5 s and never came back.
- **Allegro, contact controller, with its own gains** (experiment 06 tuning: W_F 0.001, K_p ×0.5): **99 %**, slip 9 mm/s, no planner failures. The earlier failure was a gain problem, not a planner limit.
- **PD:** fails for both hands (0–1 %). It has no gains to tune.

## Videos: free object

The same cases re-run with the free 6-DOF sphere (gravity, no hinge), using `make_videos.py --system free`. Files: `results/videos/<hand>_free_<case>.mp4`. In these videos the third panel shows object drift. Planning model = quasi-dynamic: gravity but no inertia, and smoothed contact can hold the object from a distance. Physics plant = real gravity and inertia.

| Case | DG-3F-M | Allegro |
|---|---|---|
| `free_physics_pd` | [video](results/videos/dg3fm_free_physics_pd.mp4): **dropped** at ≈ 3.2 s; slip 9.7 mm/s, planner failures 0/80 | [video](results/videos/allegro_free_physics_pd.mp4): **dropped** at ≈ 0.1 s; slip 3.7 mm/s, planner failures 0/80 |
| `free_physics_contact` | [video](results/videos/dg3fm_free_physics_contact.mp4): **dropped** at ≈ 6.1 s; slip 2.9 mm/s, planner failures 0/80 | [video](results/videos/allegro_free_physics_contact.mp4) (**tuned gains**): **slid down onto the hand** (drift 80 mm), rotation 28%; slip 5.2 mm/s, planner failures 58/80 [untuned: dropped] |

- **DG-3F-M, contact controller (physics):**
  - It holds the free sphere with all three fingers in contact and tracks the reference for about 5.3 s, with no gaiting.
  - When the planner releases a finger to re-grasp, the two remaining fingers can't hold it, and it falls (about 5.5–6 s).
  - The planning model's gait (releasing a finger while force at a distance still holds the object) is not survivable with real gravity and inertia.
- **Allegro, tuned contact controller:** no longer drops the sphere outright. It slides about 80 mm onto the hand while rotating only 28 %, with 58 planner failures.
- **PD:** drops the object with both hands.
- Rotation percentages after a drop are meaningless (a tumbling sphere), so they are omitted.

## Why the ball doesn't fall in the plan, and why the fingers stay on it in physics (2026-12-09)

Script: `why_no_gait.py` (uses the saved W_r = 0.1 runs of `homing_gait.py`; free Allegro sphere, κ = 100). Figure: `results/homing_gait/why_no_gait.png`.

- **[math] The planning model has no momentum.** qsim's quasi-dynamic step solves `Q v − τ_h = Σ J_iᵀ λ_i` for the end-of-step configuration, so the ball only stays up if the contact impulses balance gravity at every step. With our mass scaling (`unactuated_mass_scale = Kp h / hinge_damping = 20`) an unsupported ball would move about 20 m in one step, so the plan does need support.
- **[math] Smoothed contact supports it from a distance.** The log-barrier impulse for a fingertip at rest at gap φ is λ = 2/(κ w0), w0 = φ/(hμ), i.e. F ≈ 2μ/(κφ): 20 / 6.7 / 4 / 2 N at 1 / 3 / 5 / 10 mm for κ = 100, μ = 1, and 0 beyond the 25 mm cutoff. A finger moving toward the ball pushes more.
- **[obs] The plan's lift-offs carry load.** In the planning model, 43 % of finger-steps have a fingertip more than 3 mm away (max 7.1 mm), with planned force ≥ 4.8 N there (median 10.8 N); 0 finger-steps have force < 0.5 N.
- **[obs] In Drake the same fingertips stay pressed on the ball.** In the closed-loop runs (contact, OSC, FF+pos, FF+torque), the plan's next-step gap exceeds 3 mm in 17–30 % of finger-steps, but the measured fingertip gap has a median of −0.7 to −0.9 mm (compliant penetration). Contact controller and OSC: never above 0.2 mm. FF+pos / FF+torque: above 3 mm in 0.03 % of finger-time (max 3.1 / 3.8 mm).
- **[obs] Conclusion.** The controllers deliver the planned force, and a real fingertip only pushes when it touches, so the planned 3–7 mm lift-offs shrink to nothing and there is no gait: the ball turns by rolling and sliding. At κ = 3000 a finger at rest pushes < 0.5 N beyond about 1.3 mm, so the plan must really let go, and the ball drops at the handoff (see the κ sweep above).

## Are the low-level controllers the bottleneck? (2026-12-09)

Script: `controller_evidence.py` (figure `results/controller_evidence.png`), using `controller_tracking.py run/plot/torque --free-tuned` and `free_space_tracking.py run/plot --free-tuned` (Allegro, free 1 kg sphere, κ = 100, W_r = 0.1, gains from `tuned_gains_free.json`).

- **[obs] No ball:** tracking the planner's finger motion, fingertip error 0.02–0.12 mm RMS (max 0.41 mm), joint error 0.04–0.09° RMS, < 2 % of the torque limit.
- **[obs] On the ball (8 s):** FF+torque, FF+pos, contact controller and OSC all hold the ball, final yaw 132.1–134.1° vs 132.9°, mean |yaw error| 0.9–1.1°, ball within 0.8–1.3 mm of the plan per step. Planned load delivered: 81 / 81 / 99 / 88 %; normal-force error 4.4–6.4 N RMS; a loaded finger without real contact in 0.2–2.1 % of samples; peak torque 0.39–0.53 of the limit; joint-torque error 13–22 % of planned. PD (no feed-forward) drops the ball at 0.11 s.
- **[obs] Planner side:** 8–15 % of the planned normal force (mean 8.5–16.8 N, about the ball's weight) is requested from fingertips the plan puts more than 3 mm from the ball — the part no controller can deliver.
- **[obs] Agreement:** across the 231 reachable conditions of experiments 01–04, the contact controller, OSC and FF+pos reach the same outcome in 176 (76 %) and agree on held vs not held in 81 %; none gaits anywhere.
- **Caveats:** gains tuned once at the baseline, with a narrow window for FF+torque / FF+pos (1–2 of the grid points hold); the 55 disagreements are mostly "held vs late drop" away from the baseline; 81–88 % load delivery for FF and OSC; most unanimous early drops are experiment 02 starts ≥ 5 mm away. Supported claim: at the baseline the controllers deliver the plan wherever physics allows; the reported failures come from what the plan asks for.

## Plan or controller? Stroke-by-stroke and drop-by-drop (2026-12-09)

Script: `why_plan_fails.py stroke|gap|fall|plot` (figure `results/why_plan_fails.png`, data `results/why_plan_fails/`).

- **[obs] Stroke by stroke** (κ = 100, W_r = 0.1, Drake, 4 controllers that hold): in planned lift-offs (plan's next-step gap > 3 mm; 17–30 % of finger-time) the measured tip still touches 94–100 % of the time (median gap −0.2 to −0.3 mm, 10–15 N), moves back against the turn (−4 to −8 mm/s) and slides back along the surface at a median 7–19 mm/s. In planned strokes it moves with the turn (+5 to +6 mm/s) and nearly sticks (2–3 mm/s slip). A planned re-grasp is executed as a return slide, the same in every controller.
- **[obs] Plan never predicts a fall:** in the planning model the fingers' vertical force on the ball is 9.81 N at every one of 30 MPC steps (κ = 100 and 3000); predicted ball motion ≤ 0.14 mm per step. From fingertips 5/10/20 mm away, the first plan applies 5–33 N per finger and 9.8 N upward; the model holds the ball within 0.1 mm for 1 s, while in Drake it falls 20–30 mm in 0.1 s.
- **[obs] Drops after 0.3 s (21 runs, W_r and κ sweeps):** 8 — a finger loses contact while the plan still loads it (2.4–17.3 N, median 6.7 N; plan's own gap median 5.3 mm; drop a median 0.13 s later); 7 — the plan squeezes with 70–190 N total, all fingers on (W_r ≥ 1, κ = 1000 OSC); 4 — true planned release (< 1 N, κ ≥ 30000); 2 — κ = 100000, no contact lost. 11 more drop before 0.3 s.
- **Caveats:** 7 of the 21 had moved < 10 mm when the run stopped (detector: > 100 mm/s for 50 ms), so they are grasps shaking loose. In 4 of the 12 sweep conditions (W_r = 0.3, 1; κ = 300, 1000) the contact controller holds while others drop, so near the edge the controller matters. Contact-loss threshold (< 0.5 N, > 1 mm, 50 ms) is one choice. Single simulated runs.
