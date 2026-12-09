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

## Free sphere in Drake physics (Allegro)

Every closed-loop condition of this experiment re-run on the **free 6-DOF sphere** (1 kg, gravity, held only by the fingers; run_free settings: ω_ref = 0.29 rad/s, u_max = 0.2 rad, κ = 100, N = 10, W_r = 0.1) on the **Allegro**, executed in the **Drake second-order plant** through three low-level controllers: the paper's contact controller, OSC and FF+pos. Gains are the ones tuned on the free-rotation task at the baseline (`05_planning_execution_gap/results/controller_tracking/tuned_gains_free.json`) and are **not retuned** per condition. Script: `../free_physics.py` (2026-12-09). Results: `results/free_physics/summary.csv` (one row per run) and `allegro_<ctrl>_<case>.npz`; videos: `results/videos/free_physics/allegro_<ctrl>_<case>.mp4` (one per run).

- **Drop** = ball-centre speed > 100 mm/s for 50 ms, ignoring the first 0.1 s; a run stops once the ball is 60 mm from its start. **Real release** = measured gap > 3 mm and measured force < 0.5 N for ≥ 0.1 s, before the drop and after that finger first touched. Rotation % is up to the drop (meaningless for drops within about 0.3 s). Single runs; the pipeline is deterministic.
- Table cells: hold or drop time, rotation if held, real releases ("rel."), planner failures ("pf"); each links to its video.
- The planner is not real time here: a DDP solve takes about 1.3–2.7 s (median per run) for each 0.1 s step. Drake waits for it, so the physics is unaffected, but real hardware could not.

| Condition | Contact ctrl. | OSC | FF+pos |
|---|---|---|---|
| Baseline (W_r 0.1, kappa 100, N 10) | [**held 8 s**, 99%](results/videos/free_physics/allegro_contact_baseline.mp4) | [**held 8 s**, 99%](results/videos/free_physics/allegro_osc_baseline.mp4) | [**held 8 s**, 101%](results/videos/free_physics/allegro_ff_pos_baseline.mp4) |
| w_posture = 0 | [drop 6.91 s, 1 rel.](results/videos/free_physics/allegro_contact_w_posture0.mp4) | [drop 6.81 s, 1 rel.](results/videos/free_physics/allegro_osc_w_posture0.mp4) | [drop 6.89 s, 1 rel.](results/videos/free_physics/allegro_ff_pos_w_posture0.mp4) |
| w_posture = 0.003 | [drop 6.52 s, 1 rel.](results/videos/free_physics/allegro_contact_w_posture0.003.mp4) | [drop 5.86 s](results/videos/free_physics/allegro_osc_w_posture0.003.mp4) | [drop 5.14 s, 2 rel.](results/videos/free_physics/allegro_ff_pos_w_posture0.003.mp4) |
| w_posture = 0.01 | [**held 8 s**, 101%](results/videos/free_physics/allegro_contact_w_posture0.01.mp4) | [**held 8 s**, 97%](results/videos/free_physics/allegro_osc_w_posture0.01.mp4) | [**held 8 s**, 99%](results/videos/free_physics/allegro_ff_pos_w_posture0.01.mp4) |
| w_posture = 0.03 | [drop 5.24 s](results/videos/free_physics/allegro_contact_w_posture0.03.mp4) | [drop 6.84 s, 2 pf](results/videos/free_physics/allegro_osc_w_posture0.03.mp4) | [drop 3.54 s](results/videos/free_physics/allegro_ff_pos_w_posture0.03.mp4) |
| w_posture = 0.3 | [**held 8 s**, 99%](results/videos/free_physics/allegro_contact_w_posture0.3.mp4) | [**held 8 s**, 100%](results/videos/free_physics/allegro_osc_w_posture0.3.mp4) | [drop 4.72 s](results/videos/free_physics/allegro_ff_pos_w_posture0.3.mp4) |
| w_posture = 1 | [**held 8 s**, 100%](results/videos/free_physics/allegro_contact_w_posture1.mp4) | [drop 3.43 s](results/videos/free_physics/allegro_osc_w_posture1.mp4) | [drop 0.32 s](results/videos/free_physics/allegro_ff_pos_w_posture1.mp4) |
| w_posture = 3 | [drop 0.44 s](results/videos/free_physics/allegro_contact_w_posture3.mp4) | [drop 0.37 s](results/videos/free_physics/allegro_osc_w_posture3.mp4) | [drop 0.24 s](results/videos/free_physics/allegro_ff_pos_w_posture3.mp4) |
| kappa = 10 | [drop 0.32 s, 1 pf](results/videos/free_physics/allegro_contact_kappa10.mp4) | [drop 0.84 s](results/videos/free_physics/allegro_osc_kappa10.mp4) | [drop 0.75 s](results/videos/free_physics/allegro_ff_pos_kappa10.mp4) |
| kappa = 30 | [drop 4.93 s](results/videos/free_physics/allegro_contact_kappa30.mp4) | [drop 4.83 s](results/videos/free_physics/allegro_osc_kappa30.mp4) | [**held 8 s**, 100%](results/videos/free_physics/allegro_ff_pos_kappa30.mp4) |
| kappa = 300 | [**held 8 s**, 100%](results/videos/free_physics/allegro_contact_kappa300.mp4) | [**held 8 s**, 101%](results/videos/free_physics/allegro_osc_kappa300.mp4) | [drop 6.13 s](results/videos/free_physics/allegro_ff_pos_kappa300.mp4) |
| kappa = 1000 | [**held 8 s**, 100%](results/videos/free_physics/allegro_contact_kappa1000.mp4) | [drop 4.45 s](results/videos/free_physics/allegro_osc_kappa1000.mp4) | [drop 0.35 s](results/videos/free_physics/allegro_ff_pos_kappa1000.mp4) |
| kappa = 3000 | [drop 0.87 s, 1 pf](results/videos/free_physics/allegro_contact_kappa3000.mp4) | [drop 6.21 s, 3 rel., 2 pf](results/videos/free_physics/allegro_osc_kappa3000.mp4) | [drop 0.32 s, 1 rel., 3 pf](results/videos/free_physics/allegro_ff_pos_kappa3000.mp4) |
| omega_ref = 0.2 | [**held 8 s**, 99%](results/videos/free_physics/allegro_contact_omega_ref0.2.mp4) | [**held 8 s**, 101%](results/videos/free_physics/allegro_osc_omega_ref0.2.mp4) | [**held 8 s**, 99%](results/videos/free_physics/allegro_ff_pos_omega_ref0.2.mp4) |
| omega_ref = 0.4 | [**held 8 s**, 100%](results/videos/free_physics/allegro_contact_omega_ref0.4.mp4) | [**held 8 s**, 100%](results/videos/free_physics/allegro_osc_omega_ref0.4.mp4) | [drop 4.93 s](results/videos/free_physics/allegro_ff_pos_omega_ref0.4.mp4) |
| omega_ref = 0.79 | [drop 2.12 s, 1 rel., 4 pf](results/videos/free_physics/allegro_contact_omega_ref0.79.mp4) | [drop 0.14 s](results/videos/free_physics/allegro_osc_omega_ref0.79.mp4) | [drop 0.84 s](results/videos/free_physics/allegro_ff_pos_omega_ref0.79.mp4) |
| omega_ref = 1.2 | [drop 1.05 s, 1 rel.](results/videos/free_physics/allegro_contact_omega_ref1.2.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_osc_omega_ref1.2.mp4) | [drop 0.12 s](results/videos/free_physics/allegro_ff_pos_omega_ref1.2.mp4) |
| omega_ref = 1.6 | [drop 1.12 s](results/videos/free_physics/allegro_contact_omega_ref1.6.mp4) | [drop 0.53 s](results/videos/free_physics/allegro_osc_omega_ref1.6.mp4) | [drop 0.56 s](results/videos/free_physics/allegro_ff_pos_omega_ref1.6.mp4) |
| N = 1 | [drop 6.61 s, 2 rel.](results/videos/free_physics/allegro_contact_N1.mp4) | [drop 5.63 s, 1 rel.](results/videos/free_physics/allegro_osc_N1.mp4) | [drop 7.08 s, 3 rel.](results/videos/free_physics/allegro_ff_pos_N1.mp4) |
| N = 2 | [drop 7.62 s](results/videos/free_physics/allegro_contact_N2.mp4) | [drop 6.54 s](results/videos/free_physics/allegro_osc_N2.mp4) | [**held 8 s**, 99%](results/videos/free_physics/allegro_ff_pos_N2.mp4) |
| N = 4 | [**held 8 s**, 98%](results/videos/free_physics/allegro_contact_N4.mp4) | [drop 6.53 s](results/videos/free_physics/allegro_osc_N4.mp4) | [**held 8 s**, 100%](results/videos/free_physics/allegro_ff_pos_N4.mp4) |
| N = 6 | [**held 8 s**, 99%](results/videos/free_physics/allegro_contact_N6.mp4) | [drop 7.83 s](results/videos/free_physics/allegro_osc_N6.mp4) | [**held 8 s**, 101%](results/videos/free_physics/allegro_ff_pos_N6.mp4) |
| N = 15 | [**held 8 s**, 99%](results/videos/free_physics/allegro_contact_N15.mp4) | [**held 8 s**, 100%](results/videos/free_physics/allegro_osc_N15.mp4) | [**held 8 s**, 100%](results/videos/free_physics/allegro_ff_pos_N15.mp4) |
| w_posture_terminal_scale = 0 | [**held 8 s**, 100%](results/videos/free_physics/allegro_contact_w_posture_terminal_scale0.mp4) | [**held 8 s**, 100%](results/videos/free_physics/allegro_osc_w_posture_terminal_scale0.mp4) | [**held 8 s**, 99%](results/videos/free_physics/allegro_ff_pos_w_posture_terminal_scale0.mp4) |
| w_posture_terminal_scale = 10 | [**held 8 s**, 100%](results/videos/free_physics/allegro_contact_w_posture_terminal_scale10.mp4) | [**held 8 s**, 101%](results/videos/free_physics/allegro_osc_w_posture_terminal_scale10.mp4) | [drop 3.24 s](results/videos/free_physics/allegro_ff_pos_w_posture_terminal_scale10.mp4) |
| w_posture_terminal_scale = 30 | [**held 8 s**, 99%](results/videos/free_physics/allegro_contact_w_posture_terminal_scale30.mp4) | [drop 2.76 s](results/videos/free_physics/allegro_osc_w_posture_terminal_scale30.mp4) | [drop 3.83 s](results/videos/free_physics/allegro_ff_pos_w_posture_terminal_scale30.mp4) |
| u_max = 0.05 | [**held 8 s**, 101%](results/videos/free_physics/allegro_contact_u_max0.05.mp4) | [**held 8 s**, 101%](results/videos/free_physics/allegro_osc_u_max0.05.mp4) | [**held 8 s**, 101%](results/videos/free_physics/allegro_ff_pos_u_max0.05.mp4) |
| u_max = 0.1 | [**held 8 s**, 101%](results/videos/free_physics/allegro_contact_u_max0.1.mp4) | [**held 8 s**, 101%](results/videos/free_physics/allegro_osc_u_max0.1.mp4) | [**held 8 s**, 100%](results/videos/free_physics/allegro_ff_pos_u_max0.1.mp4) |
| u_max = 0.4 | [**held 8 s**, 100%](results/videos/free_physics/allegro_contact_u_max0.4.mp4) | [**held 8 s**, 100%](results/videos/free_physics/allegro_osc_u_max0.4.mp4) | [**held 8 s**, 97%](results/videos/free_physics/allegro_ff_pos_u_max0.4.mp4) |
| Joint limits relaxed | [**held 8 s**, 99%](results/videos/free_physics/allegro_contact_joint_limits_relaxed.mp4) | [**held 8 s**, 99%](results/videos/free_physics/allegro_osc_joint_limits_relaxed.mp4) | [**held 8 s**, 101%](results/videos/free_physics/allegro_ff_pos_joint_limits_relaxed.mp4) |
| Relaxed joint limits, W_r = 0 | [**held 8 s**, 88%, 1 rel.](results/videos/free_physics/allegro_contact_joint_limits_relaxed_w_posture0.mp4) | [drop 5.84 s, 4 pf](results/videos/free_physics/allegro_osc_joint_limits_relaxed_w_posture0.mp4) | [**held 8 s**, 92%, 1 rel.](results/videos/free_physics/allegro_ff_pos_joint_limits_relaxed_w_posture0.mp4) |

- **[obs] The baseline holds with all three controllers** (8 s, 99–101 % of the commanded 133°, drift ≤ 4 mm), with **no real release**. The ball turns by rolling and sliding.
- **[obs] Without homing the ball drops late, and joint limits are why.** W_r = 0 and 0.003 drop at 5.1–6.9 s with every controller. With relaxed joint limits and W_r = 0, the contact controller and FF+pos hold for 8 s (OSC drops at 5.84 s with 4 planner failures): the fingers run out of travel, as on the hinge (81 % stall at W_r = 0).
- **[obs] More homing drops the ball sooner, and never creates a gait.** W_r = 0.01–0.3 mostly hold (W_r = 0.03 drops at 3.5–6.8 s, single runs); W_r = 1 holds only with the contact controller; W_r = 3 drops within 0.44 s with all three. See also `05_planning_execution_gap/homing_gait.py` (W_r up to 30, five controllers): 0 real releases at any W_r.
- **[obs] κ has a narrow working range.** κ = 10 (strong force at a distance) drops within 0.84 s with all three. κ = 3000 drops with all three (0.3–6.2 s); OSC releases three fingers before its drop at 6.2 s. In between, holds depend on the controller: contact holds at 300 and 1000, OSC at 300, FF+pos only at 30.
- **[obs] The hinge speed is out of reach on the free sphere.** ω_ref = 0.2 and 0.4 rad/s hold (FF+pos drops at 4.93 s at 0.4); 0.79 rad/s (the hinge task) and faster drop within 2.1 s with every controller.
- **[obs] Short horizons fail late, long ones hold.** N = 1 and 2 drop at 5.6–7.6 s (FF+pos holds at N = 2); N = 1 drifts 6–29 mm and has 1–3 real releases before its drop. N = 15 holds with all three (see 03 for the full horizon sweep).
- **[obs] The input bound doesn't matter in this range:** u_max = 0.05, 0.1 and 0.4 rad all hold with all three controllers. A larger terminal homing weight costs holds: ×10 drops FF+pos (3.24 s), ×30 drops OSC and FF+pos (2.8–3.8 s); the contact controller holds at both.
- **[obs] Gaiting in physics: essentially none.** 14 of 93 runs have a real release, and only 2 of the 46 whole-run holds do (relaxed limits with W_r = 0: contact f3 at 6.7–7.0 s; FF+pos f2 from 5.9 s to the end).
- **[obs] Controller:** contact 19/31 holds, OSC 13/31, FF+pos 14/31. The gains were tuned only at the baseline, so part of each controller's failures elsewhere may be tuning.
