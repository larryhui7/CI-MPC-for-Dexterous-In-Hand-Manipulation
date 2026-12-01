# 04 Trajectory initialization

Evidence tags: **[obs]** observed in our runs · **[math]** derived · **[paper]** claimed
by Jiang et al. · **[prelim]** short development runs, not the final experiment.

Setup unless stated: RotZ sphere (r = 4 cm) on a damped hinge, DG-3F-M (3 fingers ×
4 joints), κ = 100, h = 0.1 s, N = 10, u_max = 0.05 rad, ω_ref = 0.79 rad/s. "Planning
model" = MPC actions executed in the same smoothed model (planner verification only).

Cross-experiment summary: [`../../TAKEAWAYS.md`](../../TAKEAWAYS.md). Raw outputs: `results/`.

- **[obs] Open-loop trajectory optimization (N = 20, 60-iteration budget) barely
  depends on the initialization.** Starts tested: grasp, 10 mm gap, stroke-end shifted
  30°. Initializations: zero, homing, random (5 seeds), contact heuristic.
  - Every method reaches the yaw reference (90.5°), and all fingers touch.
  - Final costs fall within a narrow band per start: grasp 0.20–0.26, gap 0.28–0.49,
    stroke end 0.80–0.97.
  - The contact heuristic halves the initial cost but ends at the same final cost.
- **[obs] Multi-start is worst at equal budget.** Splitting 60 iterations over 5 starts
  leaves each start unconverged: final cost is 1.5–2× higher (stroke end 1.2–2.2), with
  occasional ~1° yaw shortfall.
- **[obs] Closed loop: every initialization succeeds** (rotation ≥ 99.6 %) and gaits in
  every run.
  - The shifted previous plan (baseline) is best on tracking (0.023°) and fastest
    (575 ms/step).
  - Re-initializing each step costs accuracy and time: zero init 0.07–0.09° and
    ~800 ms/step; contact heuristic 0.11–0.43°.
- **Conclusion:** in the smoothed model, gaiting is found from uninformative guesses.
  Warm-starting is about efficiency and smoothness, not about discovery.
- **VLM warm starts:** not implemented. A VLM can't output 12-D joint increments at
  10 Hz in any meaningful way; the contact heuristic stands in for "semantic"
  contact-aware guesses, and it gave no advantage.

## Videos

Rendered with `experiments/make_videos.py`: an oblique view and a top view, plus timeline panels. Each case re-runs one condition of this experiment with both hands. Files are in `results/videos/<hand>_<case>.mp4`. The DG-3F-M is shown with its collision meshes, since the renderer can't read its .dae visuals.

| Case | DG-3F-M | Allegro |
|---|---|---|
| `zero_init` | [video](results/videos/dg3fm_zero_init.mp4): rotation 100%, min re-grasps 1, far torque 28%, mean solve 785 ms | [video](results/videos/allegro_zero_init.mp4): rotation 75%, min re-grasps 1, far torque 4%, mean solve 1667 ms |
| `random_init` | [video](results/videos/dg3fm_random_init.mp4): rotation 100%, min re-grasps 1, far torque 31%, mean solve 746 ms | [video](results/videos/allegro_random_init.mp4): rotation 88%, min re-grasps 1, far torque 7%, mean solve 1468 ms |

- **Allegro:** initialization matters, unlike for the DG-3F-M: zero warm start 75 %, random 88%.
- So "initialization doesn't matter" is hand-specific. Caveat: one seed.

## Videos: free object

The same cases re-run with the free 6-DOF sphere (gravity, no hinge), using `make_videos.py --system free`. Files: `results/videos/<hand>_free_<case>.mp4`. In these videos the third panel shows object drift. Planning model = quasi-dynamic: gravity but no inertia, and smoothed contact can hold the object from a distance. Physics plant = real gravity and inertia.

| Case | DG-3F-M | Allegro |
|---|---|---|
| `free_zero_init` | [video](results/videos/dg3fm_free_zero_init.mp4): held (drift 2 mm), rotation 100%, min re-grasps 4, far torque 38%, solve 1601 ms | [video](results/videos/allegro_free_zero_init.mp4): held (drift 0 mm), rotation 100%, min re-grasps 3, far torque 31%, solve 1831 ms |
| `free_random_init` | [video](results/videos/dg3fm_free_random_init.mp4): held (drift 1 mm), rotation 100%, min re-grasps 5, far torque 19%, solve 1625 ms | [video](results/videos/allegro_free_random_init.mp4): held (drift 1 mm), rotation 100%, min re-grasps 3, far torque 32%, solve 1722 ms |

- **Both warm starts hold and rotate fully with both hands.** Unlike on the hinge, the Allegro here doesn't depend on initialization.
