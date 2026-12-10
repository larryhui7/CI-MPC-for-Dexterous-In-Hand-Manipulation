# CI-MPC study: takeaways

Central question: can contact-implicit MPC (box-DDP on the smoothed CQDC model)
discover distant contact modes and produce emergent finger gaiting, or does it only
adjust contacts locally (Posa's hypothesis)?

Setup unless stated: RotZ sphere (r = 4 cm) on a damped hinge, DG-3F-M (3 fingers ×
4 joints), κ = 100, h = 0.1 s, N = 10, u_max = 0.05 rad, ω_ref = 0.79 rad/s. "Planning
model" = MPC actions executed in the same smoothed model (planner verification only).

Evidence tags: **[obs]** observed in our runs · **[math]** derived · **[paper]** claimed
by Jiang et al. · **[prelim]** short development runs, not the final experiment.

Status (2026-11-30): all nine experiments have run. The 02 stroke-end and basin
fixes and the 08 delay fix have been rerun; per-hand gain tuning is done
(experiment 06), and the Allegro physics videos use the tuned gains.

---

## Headline so far

1. **[obs]** Within the planning model, finger gaiting emerges robustly and is
   anticipated by the plans. A single 8 s DDP solve (no replanning) already contains
   3–4 re-grasps per finger, so gaiting can be genuinely planned, not just produced by
   replanning.
2. **[obs]** Contact "discovery" is bounded by a hyperparameter, not by DDP.
   With the homing cost not pulling the fingers in, the method finds contact from every
   distance tested inside qsim's `contact_detection_tolerance` and from none outside
   it, for every κ. The 25 mm default becomes a cliff, and raising the tolerance to
   50–100 mm extended success to at least 40 mm.
3. **[obs]** Much of the planned "manipulation" is force at a distance (33 % of object
   torque at baseline, 97 % at κ = 10). Plans ask for ~53 N from a finger 1 mm away.
   Yet executed in the exact (unsmoothed) quasi-dynamic plant, closed-loop MPC still
   succeeds for every κ from 10 to 1000 by converting those plans into real
   touch-push-release gaits. So force at a distance distorts the *plans* more than it
   breaks the *loop*, at least while the plant matches the planner's quasi-dynamic
   assumptions.
4. **[obs]** Initialization and horizon matter far less than the cutoff:
   - every warm start finds gaiting;
   - every horizon N = 1–30 completes the task;
   - random initial controls rescue 6 of 10 runs just beyond the cutoff.
5. **[obs]** Removing constraints looks harmless in the planning model, but in the
   exact plant planar and free objects degrade or crash the planner.
6. **[obs] In second-order physics, planned joint motions alone fail (0° rotation)
   but planned forces transfer.**
   - Every controller that feeds the planned forces forward (FF+torque, FF+pos, the
     paper's contact controller, OSC) reaches the commanded speed.
   - Plan and physics agree on the contact mode in 92.5 % of finger-steps.
   - Replaying the plan open loop still gives 98 % on the hinge.
7. **[obs] The paper's contact controller has no advantage over OSC in nominal
   conditions, but a real advantage under force-map mismatch.** Rotation fraction,
   contact controller vs FF+pos:
   - low friction: 0.96 vs 0.59;
   - 4× hinge damping: 1.00 vs 0.52;
   - 3× actuator stiffness: 1.00 vs 0.65;
   - 50 ms / 0.1 s observation delay: 1.00 / 0.98 vs 0.80 / 0.70.

   It is more fragile to softer contact or a smaller object. Its force tracking
   penetrates, the CQDC planner can't start from a penetrating state, and the pipeline
   stalls. That is the only failure mode in the Monte Carlo (4 of 24 failures).
8. **[obs] Nonlocal discovery has a direct compute price.** Solve time is linear in
   the number of contact pairs inside the detection tolerance. Extending discovery from
   25 to ≥ 40 mm by raising the tolerance to 50 / 100 mm costs 3.7× / 22× (275 ms →
   1.0 s / 6.1 s per step). Model evaluations make up about 94 % of solve time.
9. **[obs] Allegro hand: the controller matters as much as the planner, depending on
   the hand** (single runs; per-hand gains from experiment 06's tuning).
   - In the planning model the Allegro also rotates the hinge fully, with less gaiting.
     It is more sensitive to horizon (N = 2: 78 %) and initialization (75–88 %).
   - In physics, with gains tuned for it, OSC reaches 100 % and the contact controller
     99 % (56–68 % untuned). FF+pos fails at every stiffness (44 %).
   - Only 10 of 51 gain settings work, versus 49 of 51 for the DG-3F-M. The DG-3F-M
     defaults used throughout were already near-optimal.
   - The contact controller's robustness to friction mismatch does not carry over: at
     μ = 0.2 the tuned Allegro reaches 18 % (DG-3F-M 96 %), mostly through planner
     failures.
10. **[obs] Free object with real gravity (videos, physics plant): the planned gait
    drops the object.**
    - The DG-3F-M holds the free sphere with a 3-finger grasp and tracks the reference
      for about 5 s, without gaiting.
    - At the first planned finger release, the sphere falls (contact controller) or
      slides onto the hand (FF+pos, OSC).
    - In the planning model the same plans hold the sphere at ≤ 3 mm drift, because
      smoothed contact supports it from a distance. With a 100 mm tolerance the
      planning model holds and turns the free sphere from 30 mm away with 100 % of the
      torque coming from fingers more than 3 mm away.
    - The Allegro, even with tuned gains, drops the sphere or lets it slide onto the
      hand (OSC holds it until about 5 s).
11. **[obs] Where the gait comes from in the cost (experiment 12, Allegro).** The cost has
    no contact term. C_o carries a finger away from q_r,ref, C_r pulls it back, and returning
    in contact would drag the object, so the finger lifts off. That happens on both systems.
    A ghost-finger test (re-solve with finger j unable to touch) shows the difference. On the
    hinge, removing a finger *lowers* the optimal cost (median −42 %), so idle fingers park far
    away, and Drake shows a real gait (9 releases at 0.79 rad/s, held). On the free sphere it
    *raises* the cost (+5 to +74 %, and the thumb loses the ball), so every finger stays
    loaded across a 3–7 mm gap and physics shows no release. Task speed and the controller's
    force weight also contribute. [12](experiments/12_gait_from_cost/TAKEAWAYS.md)
12. **Implication for Posa's hypothesis:**
   - He is right that discovery is local. DDP gets no gradient beyond the detection
     tolerance, and κ doesn't change the radius.
   - The radius is an explicit cutoff that can be widened, and inside it the smoothed
     model gives nearly full coupling, not a weak, fading gradient.
   - Gaiting is genuinely planned (long single plans contain it, and every transition
     is anticipated). It is also robust to κ, horizon and initialization, but it is
     shaped by the homing cost (no re-grasps without it).
   - Physically, what matters for execution is the planned force profile plus a
     low-level loop that tracks it; the smoothed kinematics are not what transfers.
   - So the method is "local, but the locality is tunable at linear compute cost",
     rather than "local adjustment only".

---

## Per-experiment takeaways

- [01_finger_gaiting](experiments/01_finger_gaiting/TAKEAWAYS.md)
- [02_contact_mode_discovery](experiments/02_contact_mode_discovery/TAKEAWAYS.md)
- [03_prediction_horizon](experiments/03_prediction_horizon/TAKEAWAYS.md)
- [04_trajectory_initialization](experiments/04_trajectory_initialization/TAKEAWAYS.md)
- [05_planning_execution_gap](experiments/05_planning_execution_gap/TAKEAWAYS.md)
- [06_low_level_controller](experiments/06_low_level_controller/TAKEAWAYS.md)
- [07_unconstrained_object](experiments/07_unconstrained_object/TAKEAWAYS.md)
- [08_model_mismatch](experiments/08_model_mismatch/TAKEAWAYS.md)
- [09_computational_profiling](experiments/09_computational_profiling/TAKEAWAYS.md)
- [12_gait_from_cost](experiments/12_gait_from_cost/TAKEAWAYS.md)

Known issues and videos (`results/videos/`, made by `experiments/make_videos.py`)
are listed in each experiment's file.
