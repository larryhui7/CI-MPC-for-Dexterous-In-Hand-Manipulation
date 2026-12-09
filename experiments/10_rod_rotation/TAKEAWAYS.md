# 10 Rod rotation

Evidence tags: **[obs]** observed in our runs · **[math]** derived · **[prelim]** first runs, single seed, untuned.

Setup: Allegro, cylindrical rod (radius 20 mm, 0.1 kg), κ = 100, h = 0.1 s, N = 10, 8 s.
- **horizontal:** 140 mm rod along y across index / middle / ring, thumb opposite; spun about the vertical axis. As it turns, its ends sweep away from the fingers.
- **vertical:** 100 mm rod pinched by all four fingertips; rolled about its own axis (close to the sphere task).
- **rotz:** vertical hinge through the rod centre, ω_ref 0.79 rad/s (362° in 8 s). **free:** 6-DOF with gravity, run_free settings (ω_ref 0.29 rad/s, 133° in 8 s).
- Plants: planning model, exact (unsmoothed) CQDC, Drake physics with the contact controller and OSC.

Script: `run.py run/report/video`. Results: `results/rod.csv`, `results/log.txt`, `results/videos/allegro_rod_<system>_<axis>_<plant>.mp4`.

## Modelling

- **[obs] qsim cannot differentiate a true cylinder.** Drake has no AutoDiff signed distance for sphere–cylinder or sphere–capsule ("not supported for scalar type AutoDiffXd"); only sphere–sphere and sphere–box are usable.
- The planner's rod is therefore a row of 20 mm spheres along the axis, 5 mm apart (`scene.py`, `rod_shape="spheres"`): exactly round across the axis, 0.16 mm ridges along it, rounded ends. The Drake physics plant uses the true cylinder (flat ends).
- **[obs] Checks:** grasp IK puts every fingertip 1 mm off the rod; qsim's f_x, f_u match central finite differences (relative error ≤ 6e-6).
- **[obs] Grasp symmetry matters.** With the thumb 20 mm off-centre along the horizontal rod, the smoothed model turns the rod 12° in 1 s with zero input; centred, 0.3° (sphere: 1.1°). The thumb is centred.
- **[obs] The vertical rod drifts 4.9° in 1 s under zero input** (sphere 1.1°): each fingertip is near several spheres of the row, and the smoothed model adds force through each.

## Results (single runs)

| system | rod | planning model | exact plant | physics, contact | physics, OSC |
|---|---|---|---|---|---|
| rotz | horizontal | **100%**, 3 real releases, 69% far torque | **100%**, **16 real releases** (all 4 fingers) | 45%, 11 planner failures | 29%, 6 failures |
| rotz | vertical | 55% (stalls) | **100%**, 14 real releases | 59%, 53 failures | **97%**, 28 failures |
| free | horizontal | lost at 5.6 s (drift 30 mm) | planner crash at start ("Phase 1 cannot find a feasible solution") | lost 1.04 s | lost 0.27 s |
| free | vertical | **held 8 s**, 100%, 0 real releases | **held 8 s**, 104%, 17 real releases, drift 12 mm | lost 0.60 s | lost 0.50 s |

Percent = rotation as a share of the commanded rotation (for lost free runs: up to the loss, and meaningless there because the rod is spinning loose). Real release = gap > 3 mm and force < 0.5 N for ≥ 0.1 s. Free "lost" = rod centre > 20 mm from its start.

- **[obs] The horizontal rod on the hinge gaits for real once smoothing is removed.** In the exact plant every finger releases and re-grasps (16 releases) while the rod tracks the full 362° (mean error 1.3°). In the planning model the same task succeeds with only 3 releases, because 69% of the torque comes from fingers more than 3 mm away (force at a distance; the sphere baseline was 33%).
- **[obs] As with the sphere, the exact plant gaits more than the planning model** (rotz vertical: 55% → 100%; free vertical: 0 → 17 releases). Closed-loop replanning turns force-at-a-distance plans into real touch–push–release cycles.
- **[obs] The exact plant can produce large forces:** up to about 400 N on finger 2 near the end of the rotz horizontal run, for a 0.1 kg rod. Quasi-dynamic, no actuator limits.
- **[obs] In physics, the hinge rod turns partway with untuned gains and many planner failures:** OSC 97% on the vertical rod, 29–59% otherwise; 6–53 of 80 planner steps fail.
- **[obs] The free rod is lost within about 1 s in physics with every controller.** These are the free-sphere gains (tuned for a 1 kg ball); on the 0.1 kg rod contact forces reach about 280 N (horizontal rod, contact controller) and the rod chatters and spins in the grasp before it falls.
- **[prelim] Free horizontal is the hardest case:** even the planning model loses it at 5.6 s, and the exact plant can't start.

## Known issues / next steps

- Physics gains are not tuned for the rod; retune (as in 05 `gait_sweep.py tune`) before drawing conclusions about the free rod or the hinge physics runs.
- Planner failures in physics: check whether they are the penetrating-state CQDC failure seen in 05 / 08.
- Free horizontal exact plant: the initial state is infeasible for the unsmoothed SOCP; check the grasp gap against the row-of-spheres geometry.
- Single runs; DG-3F-M not run.
