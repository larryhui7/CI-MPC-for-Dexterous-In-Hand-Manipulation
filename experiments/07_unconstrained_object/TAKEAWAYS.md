# 07 Unconstrained object

Evidence tags: **[obs]** observed in our runs · **[math]** derived · **[paper]** claimed
by Jiang et al. · **[prelim]** short development runs, not the final experiment.

Setup unless stated: RotZ sphere (r = 4 cm) on a damped hinge, DG-3F-M (3 fingers ×
4 joints), κ = 100, h = 0.1 s, N = 10, u_max = 0.05 rad, ω_ref = 0.79 rad/s. "Planning
model" = MPC actions executed in the same smoothed model (planner verification only).

Cross-experiment summary: [`../../TAKEAWAYS.md`](../../TAKEAWAYS.md). Raw outputs: `results/`.

All runs are 10 s. Two task settings ("paper" values per level, and a common
ω = 0.29 rad/s with u_max = 0.05 for every level), each executed in two plants:
"model" (the planning model) and "exact" (the unsmoothed SOCP, still quasi-dynamic).

- **[obs] Planning model: every level "succeeds"** (96–100 % rotation), so success
  there does not degrade as constraints are removed. Several cases are non-physical:
  - **Supported:** 76 % of the torque comes from fingers beyond 3 mm. The object
    drifts 8–10 mm and tilts 5–13°. With zero input it rises 2.4 mm, floating on the
    barrier force.
  - **Free:** with the hand frozen it falls 25 mm in 3 s, yet under MPC it is held
    with < 2 mm drift.
  - **Planar, paper setting:** the object drifts 19 mm while rotating.
- **[obs] The exact plant separates real from artificial success:**

  | Level | Exact plant result | Torque share from beyond 3 mm |
  |---|---|---|
  | rotz | 100 % | 12 % |
  | slide | 100 % (transient drift up to 4.7 mm) | 15–37 % |
  | planar | **75 %** (paper setting; 30 steps with no finger in contact); 100 % (common) | – |
  | supported | 100 %, but **no gaiting** (fingers stay in contact the whole time) | 0 % |
  | free (paper) | 100 % rotation, but **one large excursion** | – |
  | free (common) | **planner crashed** (CQDC infeasible from a penetrating state, as in 05) | – |

  The free-paper excursion reached 40 mm drift and 22° tilt (flagged "dropped"), then
  came back to 0.7 mm. A one-step jump of that size looks like a solver artifact and
  needs inspection.
- **[obs] The friction bound is not reproduced by the planning model.** The free
  object rotates fully at μ = 0.4, below the 2-finger force-closure bound of 0.577,
  with 5 re-grasps. Either the smoothed contact holds it non-physically, or the
  2-finger phases are too short to matter. It has to be checked in physics, which
  this experiment didn't do.
- **[obs] Disturbance recovery (planning model).** Object pushed 5 mm at t = 4 s:
  every level recovers. Final yaw error is ≤ 0.4°, and drift returns to < 1 mm,
  except planar (2.7 mm).
- **[math] Grasp limit.** A two-finger (gaiting) grasp with fingers at 120° needs
  μ ≥ tan 30° = 0.577 for force closure. Holding at the equator is purely frictional.
- **Takeaway:** the method's apparent robustness to removing constraints is mostly a
  property of the smoothed model. In the exact plant, translational freedom (planar)
  and gravity (free) start to break it, and the planner itself can fail from
  penetrating states.
- **Not done:** levels 2–5 in the second-order physics plant (only rotz is set up there).

## Videos

Rendered with `experiments/make_videos.py`: an oblique view and a top view, plus timeline panels. Each case re-runs one condition of this experiment with both hands. Files are in `results/videos/<hand>_<case>.mp4`. The DG-3F-M is shown with its collision meshes, since the renderer can't read its .dae visuals.

| Case | DG-3F-M | Allegro |
|---|---|---|
| `planar_model` | [video](results/videos/dg3fm_planar_model.mp4): rotation 100%, min re-grasps 2, far torque 35%, mean solve 5559 ms | [video](results/videos/allegro_planar_model.mp4): rotation 91%, min re-grasps 1, far torque 21%, mean solve 3673 ms |
| `planar_exact` | [video](results/videos/dg3fm_planar_exact.mp4): rotation 75%, min re-grasps 3, far torque 6%, mean solve 6959 ms | [video](results/videos/allegro_planar_exact.mp4): rotation 78%, min re-grasps 1, far torque 18%, mean solve 4952 ms |
| `free_model` | [video](results/videos/dg3fm_free_model.mp4): rotation 100%, min re-grasps 8, far torque 47%, mean solve 1016 ms | [video](results/videos/allegro_free_model.mp4): rotation 100%, min re-grasps 6, far torque 31%, mean solve 1604 ms |
| `free_exact` | [video](results/videos/dg3fm_free_exact.mp4): rotation 100%, min re-grasps 5, far torque 20%, mean solve 1770 ms | [video](results/videos/allegro_free_exact.mp4): rotation 100%, min re-grasps 6, far torque 18%, mean solve 1111 ms |
| `rotz_model` | [video](results/videos/dg3fm_rotz_model.mp4): rotation 100%, min re-grasps 2, far torque 33%, mean solve 532 ms | [video](results/videos/allegro_rotz_model.mp4): rotation 100%, min re-grasps 0, far torque 29%, mean solve 911 ms |
| `slide_model` | [video](results/videos/dg3fm_slide_model.mp4): rotation 100%, min re-grasps 3, far torque 43%, mean solve 748 ms | [video](results/videos/allegro_slide_model.mp4): rotation 100%, min re-grasps 3, far torque 49%, mean solve 1233 ms |
| `supported_model` | [video](results/videos/dg3fm_supported_model.mp4): rotation 96%, min re-grasps 0, far torque 76%, mean solve 1483 ms | no video: RuntimeError: CQDC infeasible at step 0 |
| `supported_exact` | [video](results/videos/dg3fm_supported_exact.mp4): rotation 100%, min re-grasps 0, far torque 0%, mean solve 774 ms | no video: RuntimeError: CQDC infeasible at step 0 |

- **Allegro:** rotz, slide and free reach 100 % in both plants. Planar reaches 91 % in the model and 78 % in the exact plant (DG-3F-M 75 %).
- **Allegro, supported:** no video. The planner is infeasible from the first state, probably because the pedestal collides with the Allegro grasp.
