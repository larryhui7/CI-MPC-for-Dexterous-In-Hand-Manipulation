# 01 Finger gaiting

Evidence tags: **[obs]** observed in our runs · **[math]** derived · **[paper]** claimed
by Jiang et al. · **[prelim]** short development runs, not the final experiment.

Setup unless stated: RotZ sphere (r = 4 cm) on a damped hinge, DG-3F-M (3 fingers ×
4 joints), κ = 100, h = 0.1 s, N = 10, u_max = 0.05 rad, ω_ref = 0.79 rad/s. "Planning
model" = MPC actions executed in the same smoothed model (planner verification only).

Cross-experiment summary: [`../../TAKEAWAYS.md`](../../TAKEAWAYS.md). Raw outputs: `results/`.

- **[obs] Baseline works in the planning model.** 362° in 8 s, mean |error| 0.02°.
  Gait is strictly **one finger in contact at a time** (duty 0.33 per finger). On a
  hinge, one pusher is enough.
- **[obs] Why fingers release (mechanism).** During the return stroke a finger lifted
  7–14 mm still exerts −0.05 to −0.3 N·m of dragging torque through the smoothed
  model. Returning while in contact would drag the object backwards and raise C_o.
  Lifting off is how the optimizer limits that drag. Net torque ≈ one pusher
  (+0.55 N·m) minus two draggers (≈ −0.1 N·m each). The drag is an artifact; a real
  finger 10 mm away exerts nothing.
- **[obs] Why it doesn't resume pushing right away.** Counterfactual at every release:
  warm-starting DDP from "push now" starts at 13× the cost and converges back to the
  release solution (same final cost, 0 % keep contact). Releasing is the optimum of the
  horizon problem, not a local-minimum trap.
- **[obs] Planned vs replanned.** In MPC every release and re-contact was predicted by
  an earlier plan (0 unpredicted). Median lead was 3 steps for releases and 5 for
  re-contacts, max 8 (N = 10). Only 1.25 % of plans contain a full release→re-contact
  cycle, because the cycle (~3.4 s) is longer than the horizon (1 s). Long single plans
  do contain full cycles: N = 40 gives 1–2 re-grasps per finger, N = 80 gives 3–4.
- **[obs] Homing cost (W_r).** It drives gaiting but is not needed for rotation:
  - W_r = 0: no re-grasps, 81 % of commanded rotation (stalls at joint limits).
  - With relaxed joint limits and W_r = 0: 100 % rotation, still no re-grasps.
  - W_r ≥ 0.03: re-grasps appear, and more W_r gives more re-grasps (up to 12 at W_r = 3).
  - **[paper]** C_r "encourages periodic finger gaiting": confirmed for gaiting, but
    rotation itself doesn't need it on the hinge.
- **[obs] Other ablations.**
  - **Joint limits** matter only without homing.
  - **κ (planning model):** gaiting appears only for κ ∈ [30, 300]. κ = 10 rotates the
    object with almost no contact (force at a distance). κ ≥ 1000 rotates with ~0
    re-grasps and 5× the solve time. See the exact-plant check below, which changes
    the κ = 10 picture.
  - **Speed:** ω_ref ≥ 1.2 rad/s starts to fail (92 %, then 63 %).
  - **Input bound:** u_max = 0.02 fails (48 %).
  - **Terminal posture weight:** raising it adds re-grasps (**[paper]** "helpful to
    increase W_r near the end": consistent).
- **[obs] Share of torque from fingers beyond 3 mm (planning model).** Baseline 33 %.
  - Rises with W_r: 18 % at W_r = 0, 39 % at W_r = 1. The homing cost buys gaiting
    partly with drag from released fingers.
  - Falls with κ: 97 % at κ = 10, 13 % at κ = 1000, 10 % at κ = 3000.
  - Near 0 when the input bound is tight (4 % at u_max = 0.02).
- **[obs] κ sweep executed in the exact (unsmoothed) plant: every κ from 10 to 1000
  still rotates fully** (ratio 1.00), with real gaiting:

  | κ | Re-grasps per finger (min) | Mean |error| | Mean duty |
  |---|---|---|
  | 10 | 4 (14 total) | 1.9° | 0.47 |
  | 30 | 2 | 0.9° | – |
  | 100 | 2 | 0.4° | 0.34 |
  | 300 | 1 | 0.25° | – |
  | 1000 | 1 | 0.24° | 0.28 |

  - **The planning-model result for κ = 10 was misleading.** Plans that rely almost
    entirely on force at a distance still work once that force doesn't exist: closed-loop
    replanning turns them into real touch-push-release cycles.
  - The cost of smoothing in execution is tracking accuracy (8× worse error at κ = 10),
    not success.
  - Residual far-torque share in the exact plant (10–16 %) is contact made *during*
    a step: CQDC's constraint φ + h·Jv ≥ 0 allows a finger starting a few mm away to
    close the gap within h = 0.1 s.
- **Caveat.** The exact plant is still quasi-dynamic and planner-consistent
  (same geometry, no actuator limits). Second-order physics is tested in 05, 06 and 08.

## Known issues

- Everything except the exact-plant κ sweep is in the planning model. Physical
  validity depends on 05, 06 and 08.

## Videos

Rendered with `experiments/make_videos.py`: an oblique view and a top view, plus timeline panels. Each case re-runs one condition of this experiment with both hands. Files are in `results/videos/<hand>_<case>.mp4`. The DG-3F-M is shown with its collision meshes, since the renderer can't read its .dae visuals.

| Case | DG-3F-M | Allegro |
|---|---|---|
| `baseline` | [video](results/videos/dg3fm_baseline.mp4): rotation 100%, min re-grasps 2, far torque 33%, mean solve 542 ms | [video](results/videos/allegro_baseline.mp4): rotation 100%, min re-grasps 0, far torque 28%, mean solve 863 ms |
| `no_homing` | [video](results/videos/dg3fm_no_homing.mp4): rotation 81%, min re-grasps 0, far torque 18%, mean solve 1664 ms | [video](results/videos/allegro_no_homing.mp4): rotation 39%, min re-grasps 0, far torque 9%, mean solve 221 ms |

- **Allegro, baseline:** rotates fully, but at least one finger never re-grasps (min 0 vs 2 for the DG-3F-M). With four fingers and a larger workspace, less gaiting is needed on the hinge.
- **Allegro, without the homing cost:** stalls much earlier, at 39 % (DG-3F-M 81 %).

## Videos: free object

The same cases re-run with the free 6-DOF sphere (gravity, no hinge), using `make_videos.py --system free`. Files: `results/videos/<hand>_free_<case>.mp4`. In these videos the third panel shows object drift. Planning model = quasi-dynamic: gravity but no inertia, and smoothed contact can hold the object from a distance. Physics plant = real gravity and inertia.

| Case | DG-3F-M | Allegro |
|---|---|---|
| `free_baseline` | [video](results/videos/dg3fm_free_baseline.mp4): held (drift 2 mm), rotation 100%, min re-grasps 7, far torque 58%, solve 1218 ms | [video](results/videos/allegro_free_baseline.mp4): held (drift 0 mm), rotation 100%, min re-grasps 4, far torque 30%, solve 1647 ms |
| `free_no_homing` | [video](results/videos/dg3fm_free_no_homing.mp4): held (drift 0 mm), rotation 100%, min re-grasps 0, far torque 23%, solve 529 ms | [video](results/videos/allegro_free_no_homing.mp4): held (drift 3 mm), rotation 100%, min re-grasps 0, far torque 16%, solve 1702 ms |

- **Different task speed.** The free object uses the run_free settings, with ω_ref = 0.29 rad/s (133° in 8 s instead of 362° on the hinge), so it isn't directly comparable to the hinge runs.
- **Planning model:** both hands hold the sphere (≤ 3 mm drift) and rotate it fully.
- **More gaiting than on the hinge:** min re-grasps 7 for the DG-3F-M (hinge 2) and 4 for the Allegro (hinge 0).
- **The DG-3F-M relies more on force at a distance:** 58 % of torque comes from fingers more than 3 mm away.
- **Without the homing cost:** 100 % rotation with no re-grasps. At the slower speed the joints don't reach their limits.
