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
