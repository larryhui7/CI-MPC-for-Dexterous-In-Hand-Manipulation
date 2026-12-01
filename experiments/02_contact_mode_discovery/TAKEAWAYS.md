# 02 Contact-mode discovery and basin of attraction

Evidence tags: **[obs]** observed in our runs · **[math]** derived · **[paper]** claimed
by Jiang et al. · **[prelim]** short development runs, not the final experiment.

Setup unless stated: RotZ sphere (r = 4 cm) on a damped hinge, DG-3F-M (3 fingers ×
4 joints), κ = 100, h = 0.1 s, N = 10, u_max = 0.05 rad, ω_ref = 0.79 rad/s. "Planning
model" = MPC actions executed in the same smoothed model (planner verification only).

Cross-experiment summary: [`../../TAKEAWAYS.md`](../../TAKEAWAYS.md). Raw outputs: `results/`.

- **[math → obs] Gradient vs distance (my prediction was wrong).**
  - Predicted: ∂θ/∂u ∝ 1/(κφ²).
  - Observed: for κ ≤ 100, ∂θ/∂u stays ≈ 1 rad/rad out to 10–20 mm (the object just
    follows the finger). Only κ ≥ 1000 decays, roughly as 1/φ.
  - Every curve drops to **exactly zero** at the 25 mm detection tolerance. With a
    100 mm tolerance it continues smoothly.
  - Why: in the coupled quasi-dynamic solve a stiff barrier makes the object move with
    the finger. Sensitivity decays only once the barrier's stiffness falls below the
    object's resistance.
- **[obs] First DDP iteration.** From 10 mm it already gains 10–30° of yaw for κ ≤ 300,
  and it gains nothing beyond 25 mm for every κ.
- **[obs] Distance sweep (closed loop, 5 s; homing reference = the open start pose, so
  the homing cost doesn't help).**
  - Success is 100 % from 1 to 20 mm and 0 % from 25 mm on, for κ = 30, 100, 300 and
    1000. **κ has no measurable effect on the discovery radius.**
  - Detection tolerance sets the cliff: 10 mm fails from 15 mm, while 50 mm and 100 mm
    succeed out to 40 mm (the largest gap tested; 100 mm gives 79 % at 30 mm).
  - Time to first contact grows with distance, from 0.1 s at 3 mm to 0.9 s at 40 mm.
- **[obs] Homing reference = grasp.** Succeeds at every distance, including beyond the
  tolerance. Here the homing cost does the discovering, not the contact model. This is
  the confound in the paper's setup, where the nominal pose is a grasp.
- **[obs] No homing (W_r = 0).** 84–100 % up to 20 mm, 0 % from 25 mm.
- **[obs] A far finger joining.** Fingers 1–2 at 1 mm, finger 3 retracted 5–40 mm.
  - With homing toward the start pose, finger 3 **never** touches, even from 5 mm:
    two fingers already suffice on the hinge, so there's no incentive.
  - With homing toward the grasp, it joins at every distance.
  - So new contacts are added only when the cost demands them.
- **[obs] Stroke end (contacts pre-shifted 0–60° along the rotation): no local
  minimum, whichever homing reference is used.** Rerun after fixing the reference bug.
  - Homing toward the nominal grasp and homing toward the shifted start pose both reach
    100 % at every shift, with 1–2 re-grasps.
  - The reference changes little: finger-3 duty and re-grasps differ by at most one
    re-grasp.
  - The share of torque from fingers beyond 3 mm rises with the shift (33 % → 41–48 %).
    The further the contacts start from nominal, the more the planner leans on force at
    a distance.
- **[obs] Basin over grasp-centre offset (−10 to +10 mm along x) × nominal gap (1–25 mm):
  essentially everything succeeds.** Rerun after freeing joint 1 in the IK.
  - Rotation is ≥ 99.6 % in 29 of 30 cells.
  - The one failure is the planner itself: at 1 mm gap and −10 mm offset, one finger
    starts penetrating the object, and the CQDC solve is infeasible ("Phase 1").
  - Off-centre grasps succeed with fewer fingers: 1–2 touch and they don't re-grasp,
    whereas centred grasps use 3 fingers with 1–2 re-grasps. On the hinge one pusher is
    enough, so the planner doesn't bother bringing in the far fingers (consistent
    with section C).
  - **Offset cells at 25 mm succeed** because the offset brings some fingers inside
    the 25 mm tolerance.
- **[obs] At exactly the tolerance the outcome is a knife edge.**
  - The 25 mm / zero-offset cell gives 98 % here but 0 % in the distance sweep (B).
  - The two starting states differ by 5e-7 rad, with all tips at 25.00 mm.
  - Whether qsim includes the contact pairs, and so whether the planner gets any
    gradient, flips on a sub-micron difference.
  - So treat every result at exactly 25 mm (here and in B) as a boundary case.
- **[obs] Random initial controls cross the cliff.** Homing reference = start pose,
  5 seeds each:
  - At 5 mm and 15 mm, every initialization succeeds.
  - At **25 mm** (exactly at the tolerance), zero initialization fails, but random
    initial controls succeed in **6 of 10** runs in the first run and **7 of 10** in the
    rerun, with identical seeds (4/5 at σ = 0.01 rad and 3/5 at σ = 0.03 rad). Even with
    the same seeds the outcome isn't reproducible at the boundary.
  - Why: the random first moves bring some finger inside the tolerance, and from there
    the smoothed gradient does the rest.
  - So random exploration widens the basin across the hard cutoff. This is randomized
    smoothing in miniature.

## Known issues

- All results here are in the planning model. Physical validity depends on 05, 06 and 08.
- Results at exactly the 25 mm tolerance are knife-edge (see above). The 6/10 random-init
  rescues at 25 mm may partly reflect this boundary, not only exploration.

## Videos

Rendered with `experiments/make_videos.py`: an oblique view and a top view, plus timeline panels. Each case re-runs one condition of this experiment with both hands. Files are in `results/videos/<hand>_<case>.mp4`. The DG-3F-M is shown with its collision meshes, since the renderer can't read its .dae visuals.

| Case | DG-3F-M | Allegro |
|---|---|---|
| `gap15mm` | [video](results/videos/dg3fm_gap15mm.mp4): rotation 100%, min re-grasps 1, far torque 31%, mean solve 1825 ms | [video](results/videos/allegro_gap15mm.mp4): rotation 100%, min re-grasps 0, far torque 21%, mean solve 660 ms |
| `gap30mm` | [video](results/videos/dg3fm_gap30mm.mp4): rotation 0%, min re-grasps 0, no contact, mean solve 12 ms | no video: AssertionError: IK can't open the grasp |

- **gap15mm:** both hands close a 15 mm gap.
- **gap30mm, Allegro:** no video. Its grasp IK can't open the fingers to 30 mm.

## Videos: free object

The same cases re-run with the free 6-DOF sphere (gravity, no hinge), using `make_videos.py --system free`. Files: `results/videos/<hand>_free_<case>.mp4`. In these videos the third panel shows object drift. Planning model = quasi-dynamic: gravity but no inertia, and smoothed contact can hold the object from a distance. Physics plant = real gravity and inertia.

| Case | DG-3F-M | Allegro |
|---|---|---|
| `free_gap15mm` | [video](results/videos/dg3fm_free_gap15mm.mp4): held (drift 1 mm), rotation 100%, min re-grasps 1, far torque 1%, solve 606 ms | [video](results/videos/allegro_free_gap15mm.mp4): held (drift 1 mm), rotation 100%, min re-grasps 0, far torque 25%, solve 1412 ms |
| `free_gap30mm` | [video](results/videos/dg3fm_free_gap30mm.mp4): **falls immediately** (98 m in the quasi-dynamic model: no contact within the tolerance) | no video: grasp IK can't open the fingers 30 mm |

- **`free_gap15mm`:** the sphere is held from the very first step by smoothed contact across a 15 mm gap (drift 1 mm), while the fingers close in. A real unsupported sphere would already be falling.
- **`free_gap30mm`:** beyond the cutoff nothing holds the sphere. In the quasi-dynamic model it falls at constant speed, about 2 m per 0.1 s step (98 m by the end), and leaves the frame on the first step.
