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

## Free sphere in Drake physics (Allegro)

Every closed-loop condition of this experiment re-run on the **free 6-DOF sphere** (1 kg, gravity, held only by the fingers; run_free settings: ω_ref = 0.29 rad/s, u_max = 0.2 rad, κ = 100, N = 10, W_r = 0.1) on the **Allegro**, executed in the **Drake second-order plant** through three low-level controllers: the paper's contact controller, OSC and FF+pos. Gains are the ones tuned on the free-rotation task at the baseline (`05_planning_execution_gap/results/controller_tracking/tuned_gains_free.json`) and are **not retuned** per condition. Script: `../free_physics.py` (2026-12-09). Results: `results/free_physics/summary.csv` (one row per run) and `allegro_<ctrl>_<case>.npz`; videos: `results/videos/free_physics/allegro_<ctrl>_<case>.mp4` (one per run).

- **Drop** = ball-centre speed > 100 mm/s for 50 ms, ignoring the first 0.1 s; a run stops once the ball is 60 mm from its start. **Real release** = measured gap > 3 mm and measured force < 0.5 N for ≥ 0.1 s, before the drop and after that finger first touched. Rotation % is up to the drop (meaningless for drops within about 0.3 s). Single runs; the pipeline is deterministic.
- Table cells: hold or drop time, rotation if held, real releases ("rel."), planner failures ("pf"); each links to its video.
- The planner is not real time here: a DDP solve takes about 1.3–2.7 s (median per run) for each 0.1 s step. Drake waits for it, so the physics is unaffected, but real hardware could not.

MPC warm starts as in the hinge experiment (20 DDP iterations per step, homing reference = the nominal 1 mm grasp); only the closed-loop part has a physics counterpart.

| Condition | Contact ctrl. | OSC | FF+pos |
|---|---|---|---|
| start grasp, warm start shift | [**held 8 s**, 99%](results/videos/free_physics/allegro_contact_grasp_shift.mp4) | [**held 8 s**, 99%](results/videos/free_physics/allegro_osc_grasp_shift.mp4) | [**held 8 s**, 101%](results/videos/free_physics/allegro_ff_pos_grasp_shift.mp4) |
| start grasp, warm start zero | [**held 8 s**, 99%](results/videos/free_physics/allegro_contact_grasp_zero.mp4) | [**held 8 s**, 99%](results/videos/free_physics/allegro_osc_grasp_zero.mp4) | [**held 8 s**, 101%](results/videos/free_physics/allegro_ff_pos_grasp_zero.mp4) |
| start grasp, warm start homing | [**held 8 s**, 100%](results/videos/free_physics/allegro_contact_grasp_homing.mp4) | [**held 8 s**, 99%](results/videos/free_physics/allegro_osc_grasp_homing.mp4) | [**held 8 s**, 100%](results/videos/free_physics/allegro_ff_pos_grasp_homing.mp4) |
| start grasp, warm start random (seed 0) | [**held 8 s**, 100%](results/videos/free_physics/allegro_contact_grasp_random_seed0.mp4) | [**held 8 s**, 100%](results/videos/free_physics/allegro_osc_grasp_random_seed0.mp4) | [drop 2.36 s](results/videos/free_physics/allegro_ff_pos_grasp_random_seed0.mp4) |
| start grasp, warm start random (seed 1) | [**held 8 s**, 100%, 1 rel.](results/videos/free_physics/allegro_contact_grasp_random_seed1.mp4) | [drop 1.72 s](results/videos/free_physics/allegro_osc_grasp_random_seed1.mp4) | [drop 3.24 s, 1 rel.](results/videos/free_physics/allegro_ff_pos_grasp_random_seed1.mp4) |
| start grasp, warm start random (seed 2) | [drop 6.24 s](results/videos/free_physics/allegro_contact_grasp_random_seed2.mp4) | [drop 0.85 s](results/videos/free_physics/allegro_osc_grasp_random_seed2.mp4) | [drop 0.16 s](results/videos/free_physics/allegro_ff_pos_grasp_random_seed2.mp4) |
| start grasp, warm start multistart | [**held 8 s**, 98%](results/videos/free_physics/allegro_contact_grasp_multistart.mp4) | [**held 8 s**, 100%](results/videos/free_physics/allegro_osc_grasp_multistart.mp4) | [drop 3.15 s](results/videos/free_physics/allegro_ff_pos_grasp_multistart.mp4) |
| start grasp, warm start contact | [**held 8 s**, 94%](results/videos/free_physics/allegro_contact_grasp_contact.mp4) | [drop 2.35 s](results/videos/free_physics/allegro_osc_grasp_contact.mp4) | [drop 0.49 s](results/videos/free_physics/allegro_ff_pos_grasp_contact.mp4) |
| start gap10, warm start shift | [drop 0.21 s](results/videos/free_physics/allegro_contact_gap10_shift.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_osc_gap10_shift.mp4) | [drop 0.23 s](results/videos/free_physics/allegro_ff_pos_gap10_shift.mp4) |
| start gap10, warm start zero | [drop 0.41 s](results/videos/free_physics/allegro_contact_gap10_zero.mp4) | [drop 0.15 s](results/videos/free_physics/allegro_osc_gap10_zero.mp4) | [drop 0.22 s](results/videos/free_physics/allegro_ff_pos_gap10_zero.mp4) |
| start gap10, warm start homing | [drop 0.17 s](results/videos/free_physics/allegro_contact_gap10_homing.mp4) | [drop 0.15 s](results/videos/free_physics/allegro_osc_gap10_homing.mp4) | [drop 0.17 s](results/videos/free_physics/allegro_ff_pos_gap10_homing.mp4) |
| start gap10, warm start random (seed 0) | [drop 0.22 s](results/videos/free_physics/allegro_contact_gap10_random_seed0.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_osc_gap10_random_seed0.mp4) | [drop 0.18 s](results/videos/free_physics/allegro_ff_pos_gap10_random_seed0.mp4) |
| start gap10, warm start random (seed 1) | [drop 0.51 s](results/videos/free_physics/allegro_contact_gap10_random_seed1.mp4) | [drop 0.18 s, 1 pf](results/videos/free_physics/allegro_osc_gap10_random_seed1.mp4) | [drop 0.41 s](results/videos/free_physics/allegro_ff_pos_gap10_random_seed1.mp4) |
| start gap10, warm start random (seed 2) | [drop 0.23 s](results/videos/free_physics/allegro_contact_gap10_random_seed2.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_osc_gap10_random_seed2.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_ff_pos_gap10_random_seed2.mp4) |
| start gap10, warm start multistart | [drop 0.13 s](results/videos/free_physics/allegro_contact_gap10_multistart.mp4) | [drop 0.22 s](results/videos/free_physics/allegro_osc_gap10_multistart.mp4) | [drop 0.27 s](results/videos/free_physics/allegro_ff_pos_gap10_multistart.mp4) |
| start gap10, warm start contact | [drop 0.21 s](results/videos/free_physics/allegro_contact_gap10_contact.mp4) | [drop 0.18 s](results/videos/free_physics/allegro_osc_gap10_contact.mp4) | [drop 0.18 s](results/videos/free_physics/allegro_ff_pos_gap10_contact.mp4) |

- **[obs] From the grasp, the uninformative starts are the safe ones.** The shifted previous plan, zero and homing hold with all three controllers. Random perturbations of the shifted plan hold in 4/9 runs (contact 2/3, OSC 1/3, FF+pos 0/3), multistart with contact and OSC, the contact heuristic only with the contact controller. In the planning model initialisation barely mattered; with a free ball, a perturbed plan for one step is enough to start a drop.
- **[obs] From a 10 mm gap no method helps:** all 24 runs drop within 0.51 s, because the ball falls before any plan has closed the fingers.
- **[obs] Holds:** contact 7/16, OSC 5/16, FF+pos 3/16. Real releases in 2 runs; one whole-run hold has one (contact, random seed 1: f1 at 5.0–5.1 s).
- **[obs] Cost:** median solve 2.1–2.7 s per step (multistart and the heuristic roll out several guesses).
