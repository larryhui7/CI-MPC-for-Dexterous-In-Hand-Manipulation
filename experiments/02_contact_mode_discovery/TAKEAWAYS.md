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

## Free sphere in Drake physics (Allegro)

Every closed-loop condition of this experiment re-run on the **free 6-DOF sphere** (1 kg, gravity, held only by the fingers; run_free settings: ω_ref = 0.29 rad/s, u_max = 0.2 rad, κ = 100, N = 10, W_r = 0.1) on the **Allegro**, executed in the **Drake second-order plant** through three low-level controllers: the paper's contact controller, OSC and FF+pos. Gains are the ones tuned on the free-rotation task at the baseline (`05_planning_execution_gap/results/controller_tracking/tuned_gains_free.json`) and are **not retuned** per condition. Script: `../free_physics.py` (2026-12-09). Results: `results/free_physics/summary.csv` (one row per run) and `allegro_<ctrl>_<case>.npz`; videos: `results/videos/free_physics/allegro_<ctrl>_<case>.mp4` (one per run).

- **Drop** = ball-centre speed > 100 mm/s for 50 ms, ignoring the first 0.1 s; a run stops once the ball is 60 mm from its start. **Real release** = measured gap > 3 mm and measured force < 0.5 N for ≥ 0.1 s, before the drop and after that finger first touched. Rotation % is up to the drop (meaningless for drops within about 0.3 s). Single runs; the pipeline is deterministic.
- Table cells: hold or drop time, rotation if held, real releases ("rel."), planner failures ("pf"); each links to its video.
- The planner is not real time here: a DDP solve takes about 1.3–2.7 s (median per run) for each 0.1 s step. Drake waits for it, so the physics is unaffected, but real hardware could not.

Runs last 5 s here (50 steps), as in the hinge sweeps.

**B. Whole-hand start gap** (held for 5 s / reachable runs; each gap pools κ ∈ {30, 100, 300, 1000}, posture reference grasp / start / none, and detection tolerance 10 / 25 / 50 / 100 mm; per-run cells in `summary.csv`, videos `allegro_<ctrl>_B_gap<d>_*.mp4`):

| Start gap [mm] | 1 | 2 | 3 | 5 | 7.5 | 10 | 15 | 20 | 25 | 30, 40 |
|---|---|---|---|---|---|---|---|---|---|---|
| Contact ctrl. | 8/9 | 8/9 | 2/9 | 0/9 | 0/9 | 0/9 | 0/9 | 0/9 | 0/9 | unreachable |
| OSC | 7/9 | 7/9 | 8/9 | 1/9 | 0/9 | 0/9 | 0/9 | 0/9 | 0/9 | unreachable |
| FF+pos | 8/9 | 6/9 | 3/9 | 1/9 | 0/9 | 0/9 | 0/9 | 0/9 | 0/9 | unreachable |

- **[obs] In physics the discovery radius is set by gravity, not by the detection tolerance.** The ball is held from 1–2 mm (44/54 runs), half the time from 3 mm (13/27), and almost never from 5 mm or more (2 of 162 runs). Of the 160 drops from ≥ 5 mm, 150 happen within 0.31 s (median 0.17 s): unsupported, the ball falls about 49 mm during the first 0.1 s planner step, long before any finger can reach it. κ, the posture reference and the detection tolerance (up to 100 mm) don't change this. On the hinge in the planning model the same sweep succeeded up to 20 mm.
- **[obs] OSC catches best at 3 mm** (8/9 held, against 2/9 contact and 3/9 FF+pos), plausibly because it runs at 1 kHz instead of 100 Hz.
- **[obs]** 30 and 40 mm are unreachable: the Allegro grasp IK can't open the fingers that far (as on the hinge).

**C. One far finger** (fingers 1, 2, 4 at 1 mm hold the ball; finger 3 starts 5–40 mm away):

| Condition | Contact ctrl. | OSC | FF+pos |
|---|---|---|---|
| finger 3 at 5 mm (others 1 mm), posture ref = grasp | [**held 5 s**, 97%](results/videos/free_physics/allegro_contact_C_finger3_gap5_posture_grasp.mp4) | [drop 4.86 s](results/videos/free_physics/allegro_osc_C_finger3_gap5_posture_grasp.mp4) | [**held 5 s**, 104%](results/videos/free_physics/allegro_ff_pos_C_finger3_gap5_posture_grasp.mp4) |
| finger 3 at 5 mm (others 1 mm), posture ref = start | [**held 5 s**, 100%](results/videos/free_physics/allegro_contact_C_finger3_gap5_posture_start.mp4) | [**held 5 s**, 103%](results/videos/free_physics/allegro_osc_C_finger3_gap5_posture_start.mp4) | [**held 5 s**, 99%](results/videos/free_physics/allegro_ff_pos_C_finger3_gap5_posture_start.mp4) |
| finger 3 at 10 mm (others 1 mm), posture ref = grasp | [**held 5 s**, 99%](results/videos/free_physics/allegro_contact_C_finger3_gap10_posture_grasp.mp4) | [**held 5 s**, 99%](results/videos/free_physics/allegro_osc_C_finger3_gap10_posture_grasp.mp4) | [**held 5 s**, 99%](results/videos/free_physics/allegro_ff_pos_C_finger3_gap10_posture_grasp.mp4) |
| finger 3 at 10 mm (others 1 mm), posture ref = start | [**held 5 s**, 98%](results/videos/free_physics/allegro_contact_C_finger3_gap10_posture_start.mp4) | [**held 5 s**, 100%](results/videos/free_physics/allegro_osc_C_finger3_gap10_posture_start.mp4) | [drop 2.28 s](results/videos/free_physics/allegro_ff_pos_C_finger3_gap10_posture_start.mp4) |
| finger 3 at 20 mm (others 1 mm), posture ref = grasp | [**held 5 s**, 99%](results/videos/free_physics/allegro_contact_C_finger3_gap20_posture_grasp.mp4) | [**held 5 s**, 102%](results/videos/free_physics/allegro_osc_C_finger3_gap20_posture_grasp.mp4) | [**held 5 s**, 100%](results/videos/free_physics/allegro_ff_pos_C_finger3_gap20_posture_grasp.mp4) |
| finger 3 at 20 mm (others 1 mm), posture ref = start | [drop 3.52 s](results/videos/free_physics/allegro_contact_C_finger3_gap20_posture_start.mp4) | [drop 3.71 s](results/videos/free_physics/allegro_osc_C_finger3_gap20_posture_start.mp4) | [drop 3.52 s](results/videos/free_physics/allegro_ff_pos_C_finger3_gap20_posture_start.mp4) |
| finger 3 at 30 mm (others 1 mm), posture ref = grasp | [**held 5 s**, 100%](results/videos/free_physics/allegro_contact_C_finger3_gap30_posture_grasp.mp4) | [**held 5 s**, 100%](results/videos/free_physics/allegro_osc_C_finger3_gap30_posture_grasp.mp4) | [**held 5 s**, 100%](results/videos/free_physics/allegro_ff_pos_C_finger3_gap30_posture_grasp.mp4) |
| finger 3 at 30 mm (others 1 mm), posture ref = start | [drop 3.32 s](results/videos/free_physics/allegro_contact_C_finger3_gap30_posture_start.mp4) | [drop 3.71 s](results/videos/free_physics/allegro_osc_C_finger3_gap30_posture_start.mp4) | [drop 3.32 s](results/videos/free_physics/allegro_ff_pos_C_finger3_gap30_posture_start.mp4) |
| finger 3 at 40 mm (others 1 mm), posture ref = grasp | [**held 5 s**, 100%](results/videos/free_physics/allegro_contact_C_finger3_gap40_posture_grasp.mp4) | [**held 5 s**, 100%](results/videos/free_physics/allegro_osc_C_finger3_gap40_posture_grasp.mp4) | [**held 5 s**, 100%](results/videos/free_physics/allegro_ff_pos_C_finger3_gap40_posture_grasp.mp4) |
| finger 3 at 40 mm (others 1 mm), posture ref = start | [drop 3.62 s](results/videos/free_physics/allegro_contact_C_finger3_gap40_posture_start.mp4) | [drop 3.52 s](results/videos/free_physics/allegro_osc_C_finger3_gap40_posture_start.mp4) | [drop 3.33 s](results/videos/free_physics/allegro_ff_pos_C_finger3_gap40_posture_start.mp4) |

- **[obs] With the grasp as homing reference, finger 3 joins from every distance** (first touch 0.12–0.55 s, 14/15 runs held), but that is the homing cost pulling it in, the same confound as on the hinge.
- **[obs] With the open start pose as reference, the contact model alone brings finger 3 in from 5 and 10 mm** (first touch 0.12–0.52 s) **but not from 20, 30 or 40 mm** (it never touches; the exception is FF+pos at 40 mm, at 4.2 s). Three fingers then drop the ball at 3.3–3.7 s. 20 mm is inside the 25 mm detection tolerance, so with the free ball the planner's reach is shorter than on the hinge.

**D. Contacts shifted along the rotation (stroke end):**

| Condition | Contact ctrl. | OSC | FF+pos |
|---|---|---|---|
| contacts shifted 0 deg along the rotation, posture ref = grasp | [**held 5 s**, 98%](results/videos/free_physics/allegro_contact_D_azimuth0_posture_grasp.mp4) | [**held 5 s**, 100%](results/videos/free_physics/allegro_osc_D_azimuth0_posture_grasp.mp4) | [**held 5 s**, 107%](results/videos/free_physics/allegro_ff_pos_D_azimuth0_posture_grasp.mp4) |
| contacts shifted 0 deg along the rotation, posture ref = start | [**held 5 s**, 98%](results/videos/free_physics/allegro_contact_D_azimuth0_posture_start.mp4) | [**held 5 s**, 100%](results/videos/free_physics/allegro_osc_D_azimuth0_posture_start.mp4) | [**held 5 s**, 107%](results/videos/free_physics/allegro_ff_pos_D_azimuth0_posture_start.mp4) |
| contacts shifted 15 deg along the rotation, posture ref = grasp | [**held 5 s**, 99%](results/videos/free_physics/allegro_contact_D_azimuth15_posture_grasp.mp4) | [**held 5 s**, 104%](results/videos/free_physics/allegro_osc_D_azimuth15_posture_grasp.mp4) | [drop 0.44 s](results/videos/free_physics/allegro_ff_pos_D_azimuth15_posture_grasp.mp4) |
| contacts shifted 15 deg along the rotation, posture ref = start | [**held 5 s**, 103%](results/videos/free_physics/allegro_contact_D_azimuth15_posture_start.mp4) | [**held 5 s**, 107%](results/videos/free_physics/allegro_osc_D_azimuth15_posture_start.mp4) | [**held 5 s**, 102%](results/videos/free_physics/allegro_ff_pos_D_azimuth15_posture_start.mp4) |
| contacts shifted 30 deg along the rotation, posture ref = grasp | [**held 5 s**, 101%](results/videos/free_physics/allegro_contact_D_azimuth30_posture_grasp.mp4) | [drop 0.45 s](results/videos/free_physics/allegro_osc_D_azimuth30_posture_grasp.mp4) | [drop 0.53 s, 1 rel.](results/videos/free_physics/allegro_ff_pos_D_azimuth30_posture_grasp.mp4) |
| contacts shifted 30 deg along the rotation, posture ref = start | [**held 5 s**, 96%](results/videos/free_physics/allegro_contact_D_azimuth30_posture_start.mp4) | [**held 5 s**, 98%](results/videos/free_physics/allegro_osc_D_azimuth30_posture_start.mp4) | [**held 5 s**, 99%](results/videos/free_physics/allegro_ff_pos_D_azimuth30_posture_start.mp4) |
| contacts shifted 45 deg along the rotation, posture ref = grasp | unreachable start | unreachable start | unreachable start |
| contacts shifted 45 deg along the rotation, posture ref = start | unreachable start | unreachable start | unreachable start |
| contacts shifted 60 deg along the rotation, posture ref = grasp | unreachable start | unreachable start | unreachable start |
| contacts shifted 60 deg along the rotation, posture ref = start | unreachable start | unreachable start | unreachable start |

- **[obs]** Shifts of 0–30° hold with the start pose as reference (9/9). With the grasp as reference, the larger the shift the more drops (0°: 3/3 held, 15°: 2/3, 30°: 1/3): homing back to the nominal grasp while holding a free ball costs the hold. 45° and 60° are unreachable for the Allegro IK.

**E. Grasp centre offset × gap:**

| Condition | Contact ctrl. | OSC | FF+pos |
|---|---|---|---|
| gap 1 mm, grasp offset -10 mm, posture ref = start | [drop 0.12 s, 1 pf](results/videos/free_physics/allegro_contact_E_gap1_offset-10.mp4) | [**held 5 s**, 99%](results/videos/free_physics/allegro_osc_E_gap1_offset-10.mp4) | [**held 5 s**, 102%](results/videos/free_physics/allegro_ff_pos_E_gap1_offset-10.mp4) |
| gap 1 mm, grasp offset -5 mm, posture ref = start | [**held 5 s**, 100%](results/videos/free_physics/allegro_contact_E_gap1_offset-5.mp4) | [**held 5 s**, 101%](results/videos/free_physics/allegro_osc_E_gap1_offset-5.mp4) | [drop 4.46 s](results/videos/free_physics/allegro_ff_pos_E_gap1_offset-5.mp4) |
| gap 1 mm, grasp offset 0 mm, posture ref = start | [**held 5 s**, 98%](results/videos/free_physics/allegro_contact_E_gap1_offset0.mp4) | [**held 5 s**, 100%](results/videos/free_physics/allegro_osc_E_gap1_offset0.mp4) | [**held 5 s**, 107%](results/videos/free_physics/allegro_ff_pos_E_gap1_offset0.mp4) |
| gap 1 mm, grasp offset 5 mm, posture ref = start | [**held 5 s**, 102%](results/videos/free_physics/allegro_contact_E_gap1_offset5.mp4) | [**held 5 s**, 98%](results/videos/free_physics/allegro_osc_E_gap1_offset5.mp4) | [**held 5 s**, 99%](results/videos/free_physics/allegro_ff_pos_E_gap1_offset5.mp4) |
| gap 1 mm, grasp offset 10 mm, posture ref = start | [drop 4.01 s, 1 rel.](results/videos/free_physics/allegro_contact_E_gap1_offset10.mp4) | [drop 1.63 s](results/videos/free_physics/allegro_osc_E_gap1_offset10.mp4) | [drop 2.36 s](results/videos/free_physics/allegro_ff_pos_E_gap1_offset10.mp4) |
| gap 5 mm, grasp offset -10 mm, posture ref = start | [drop 0.12 s](results/videos/free_physics/allegro_contact_E_gap5_offset-10.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_osc_E_gap5_offset-10.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_ff_pos_E_gap5_offset-10.mp4) |
| gap 5 mm, grasp offset -5 mm, posture ref = start | [drop 0.51 s](results/videos/free_physics/allegro_contact_E_gap5_offset-5.mp4) | [drop 0.12 s, 1 pf](results/videos/free_physics/allegro_osc_E_gap5_offset-5.mp4) | [drop 0.21 s, 1 rel.](results/videos/free_physics/allegro_ff_pos_E_gap5_offset-5.mp4) |
| gap 5 mm, grasp offset 0 mm, posture ref = start | [drop 0.17 s](results/videos/free_physics/allegro_contact_E_gap5_offset0.mp4) | [drop 0.24 s](results/videos/free_physics/allegro_osc_E_gap5_offset0.mp4) | [drop 0.17 s](results/videos/free_physics/allegro_ff_pos_E_gap5_offset0.mp4) |
| gap 5 mm, grasp offset 5 mm, posture ref = start | [**held 5 s**, 99%](results/videos/free_physics/allegro_contact_E_gap5_offset5.mp4) | [**held 5 s**, 101%](results/videos/free_physics/allegro_osc_E_gap5_offset5.mp4) | [**held 5 s**, 100%, 1 rel.](results/videos/free_physics/allegro_ff_pos_E_gap5_offset5.mp4) |
| gap 5 mm, grasp offset 10 mm, posture ref = start | [**held 5 s**, 100%, 2 rel.](results/videos/free_physics/allegro_contact_E_gap5_offset10.mp4) | [drop 1.34 s](results/videos/free_physics/allegro_osc_E_gap5_offset10.mp4) | [drop 4.11 s, 1 rel.](results/videos/free_physics/allegro_ff_pos_E_gap5_offset10.mp4) |
| gap 10 mm, grasp offset -10 mm, posture ref = start | [drop 0.12 s](results/videos/free_physics/allegro_contact_E_gap10_offset-10.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_osc_E_gap10_offset-10.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_ff_pos_E_gap10_offset-10.mp4) |
| gap 10 mm, grasp offset -5 mm, posture ref = start | [drop 0.16 s](results/videos/free_physics/allegro_contact_E_gap10_offset-5.mp4) | [drop 0.21 s](results/videos/free_physics/allegro_osc_E_gap10_offset-5.mp4) | [drop 0.16 s](results/videos/free_physics/allegro_ff_pos_E_gap10_offset-5.mp4) |
| gap 10 mm, grasp offset 0 mm, posture ref = start | [drop 0.31 s](results/videos/free_physics/allegro_contact_E_gap10_offset0.mp4) | [drop 0.21 s, 1 rel.](results/videos/free_physics/allegro_osc_E_gap10_offset0.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_ff_pos_E_gap10_offset0.mp4) |
| gap 10 mm, grasp offset 5 mm, posture ref = start | [drop 0.12 s](results/videos/free_physics/allegro_contact_E_gap10_offset5.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_osc_E_gap10_offset5.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_ff_pos_E_gap10_offset5.mp4) |
| gap 10 mm, grasp offset 10 mm, posture ref = start | [drop 0.12 s](results/videos/free_physics/allegro_contact_E_gap10_offset10.mp4) | [drop 0.14 s](results/videos/free_physics/allegro_osc_E_gap10_offset10.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_ff_pos_E_gap10_offset10.mp4) |
| gap 15 mm, grasp offset -10 mm, posture ref = start | [drop 0.12 s, 10 pf](results/videos/free_physics/allegro_contact_E_gap15_offset-10.mp4) | [drop 0.26 s](results/videos/free_physics/allegro_osc_E_gap15_offset-10.mp4) | [drop 0.21 s, 41 pf](results/videos/free_physics/allegro_ff_pos_E_gap15_offset-10.mp4) |
| gap 15 mm, grasp offset -5 mm, posture ref = start | [drop 0.18 s](results/videos/free_physics/allegro_contact_E_gap15_offset-5.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_osc_E_gap15_offset-5.mp4) | [drop 0.21 s](results/videos/free_physics/allegro_ff_pos_E_gap15_offset-5.mp4) |
| gap 15 mm, grasp offset 0 mm, posture ref = start | [drop 1.91 s, 2 rel., 2 pf](results/videos/free_physics/allegro_contact_E_gap15_offset0.mp4) | [drop 0.18 s](results/videos/free_physics/allegro_osc_E_gap15_offset0.mp4) | [drop 0.15 s](results/videos/free_physics/allegro_ff_pos_E_gap15_offset0.mp4) |
| gap 15 mm, grasp offset 5 mm, posture ref = start | [drop 0.22 s](results/videos/free_physics/allegro_contact_E_gap15_offset5.mp4) | [drop 0.31 s, 24 pf](results/videos/free_physics/allegro_osc_E_gap15_offset5.mp4) | [drop 0.21 s](results/videos/free_physics/allegro_ff_pos_E_gap15_offset5.mp4) |
| gap 15 mm, grasp offset 10 mm, posture ref = start | [drop 0.12 s](results/videos/free_physics/allegro_contact_E_gap15_offset10.mp4) | [lost](results/videos/free_physics/allegro_osc_E_gap15_offset10.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_ff_pos_E_gap15_offset10.mp4) |
| gap 20 mm, grasp offset -10 mm, posture ref = start | unreachable start | unreachable start | unreachable start |
| gap 20 mm, grasp offset -5 mm, posture ref = start | [drop 0.12 s](results/videos/free_physics/allegro_contact_E_gap20_offset-5.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_osc_E_gap20_offset-5.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_ff_pos_E_gap20_offset-5.mp4) |
| gap 20 mm, grasp offset 0 mm, posture ref = start | [drop 0.21 s, 28 pf](results/videos/free_physics/allegro_contact_E_gap20_offset0.mp4) | [drop 0.27 s](results/videos/free_physics/allegro_osc_E_gap20_offset0.mp4) | [drop 0.63 s](results/videos/free_physics/allegro_ff_pos_E_gap20_offset0.mp4) |
| gap 20 mm, grasp offset 5 mm, posture ref = start | [drop 0.26 s](results/videos/free_physics/allegro_contact_E_gap20_offset5.mp4) | [drop 0.21 s, 1 rel., 1 pf](results/videos/free_physics/allegro_osc_E_gap20_offset5.mp4) | [drop 0.21 s](results/videos/free_physics/allegro_ff_pos_E_gap20_offset5.mp4) |
| gap 20 mm, grasp offset 10 mm, posture ref = start | [drop 0.12 s](results/videos/free_physics/allegro_contact_E_gap20_offset10.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_osc_E_gap20_offset10.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_ff_pos_E_gap20_offset10.mp4) |
| gap 25 mm, grasp offset -10 mm, posture ref = start | unreachable start | unreachable start | unreachable start |
| gap 25 mm, grasp offset -5 mm, posture ref = start | unreachable start | unreachable start | unreachable start |
| gap 25 mm, grasp offset 0 mm, posture ref = start | [drop 0.13 s](results/videos/free_physics/allegro_contact_E_gap25_offset0.mp4) | [drop 0.21 s](results/videos/free_physics/allegro_osc_E_gap25_offset0.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_ff_pos_E_gap25_offset0.mp4) |
| gap 25 mm, grasp offset 5 mm, posture ref = start | [drop 0.36 s](results/videos/free_physics/allegro_contact_E_gap25_offset5.mp4) | [drop 0.32 s](results/videos/free_physics/allegro_osc_E_gap25_offset5.mp4) | [drop 0.30 s](results/videos/free_physics/allegro_ff_pos_E_gap25_offset5.mp4) |
| gap 25 mm, grasp offset 10 mm, posture ref = start | [drop 0.12 s](results/videos/free_physics/allegro_contact_E_gap25_offset10.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_osc_E_gap25_offset10.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_ff_pos_E_gap25_offset10.mp4) |

- **[obs]** At 1 mm, 10/15 hold (a +10 mm offset drops with all three at 1.6–4.0 s). At 5 mm only the +5 mm offset holds (3/3), plus the contact controller at +10 mm. From 10 mm every run is lost: all drop within 0.31 s except one (contact, 15 mm, no offset: 1.91 s).

**I. Random initial controls** (σ = 0, 0.01, 0.03 rad, 5 seeds, gaps 5 / 15 / 25 mm, posture reference = start): **0 of 99 runs hold**; all drop within 1.01 s except one (1.91 s, the unperturbed 15 mm contact run). Random warm starts that rescued runs just past the cutoff on the hinge don't help: the ball is falling before the second plan. Videos `allegro_<ctrl>_I_*.mp4`.

- **[obs] Releases:** 21 of 471 reachable runs have a real release, nearly all just before a drop. Two whole-run holds have one (E: 5 mm, +5 mm offset, FF+pos, f4 at 3.5–3.8 s; 5 mm, +10 mm offset, contact, f4 at 1.9–3.9 s and 4.8–5.0 s).
- **[obs] 75 of 546 runs are unreachable starts** (Allegro grasp IK): every 30 and 40 mm gap, the 45° and 60° shifts, and some offset grasps at 20–25 mm.
