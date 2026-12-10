# 12 Gait from the cost: why the hinge gaits and the free sphere doesn't

Evidence tags: **[obs]** observed in our runs · **[math]** derived · **[paper]** claimed
by Jiang et al.

Setup: Allegro, κ = 100, h = 0.1 s, N = 10, W_r = 0.1, 8 s. Hinge (rotz) vs free 1 kg sphere,
at the same task speed and input bound (0.29 rad/s, u_max 0.2: the free baseline), and each at
the hinge baseline (0.79 rad/s, u_max 0.05). Executed in the planning model, the exact (unsmoothed)
quasi-dynamic plant, and Drake physics (contact controller and OSC; hinge gains from 06's
`tuned_gains.json`, free gains from 05's `tuned_gains_free.json`; the hinge is also rerun with the
free gains). Single runs, deterministic. Script: `run.py` (`loop`, `ghost`, `physics`, `report`).
Results: `results/summary_loop.csv`, `summary_physics.csv`, `ghost.csv`, `gait_from_cost_*.png`.

**Real release** = fingertip gap > 3 mm and force < 0.5 N (one 0.1 s step in the quasi-dynamic
plants; ≥ 0.1 s in Drake, as in `../free_physics.py`). **Lift-off** = gap > 3 mm only.

**Ghost-finger test:** at every 2nd MPC step of the planning-model runs, re-solve the 1 s horizon
(50 DDP iterations, best of two warm starts: the logged plan and zeros) in the normal model and in
a model where finger j has no collision geometry (`scene` option `ghost_fingers`). J*_no j − J* is
what finger j's contact is worth to the cost, split into C_o (rotation / position), C_r, C_u.

## Mechanism

- **[math] The cost has no contact term** (C_o object tracking, C_r homing, C_u input). A gait has
  to come from C_o, C_r and the contact model together.
- **[obs] The cycle (both systems).** In a stroke the finger turns with the object (C_o), its joints
  leave q_r,ref and its posture cost climbs; in the lift-off the posture cost falls
  (`gait_from_cost_timeline.png`). Returning in contact would drag the object back: on the hinge,
  lifted fingers push against the turn in 86 % of lifted finger-steps (median −0.044 N m, strokes
  +0.28 N m). Without C_r there are no lift-offs (experiment 01, both systems).
- **[obs] Planning model, lift-offs per finger:** hinge 0.29 rad/s 1–2 (73–84 % of finger-time
  beyond 3 mm, up to 30 mm: idle fingers park away), free 0.29 rad/s 5–6 (3–7 mm), hinge 0.79 rad/s
  1–3. **No real release in any of them** (min force 3.9 / 4.8 / 1.4 N).

## Ghost-finger test (0.29 rad/s; 39 states × 4 fingers per system)

| | Hinge | Free sphere |
|---|---|---|
| median ΔJ, lifted finger | −0.15 (−42 %) | +0.04 (+39 %) |
| median ΔJ, finger in a stroke | −0.03 (−43 %) | +0.03 (+33 %) |
| removing the finger raises the cost | 1 % of lifted, 18 % of stroke states | 79 % of lifted, 88 % of stroke states |
| where it comes from | C_r only; C_o unchanged | C_r (index, middle, ring); C_o for the thumb |

- **[obs] Hinge: a finger's contact is a liability.** The hinge carries the ball and the yaw
  reference needs one pusher; removing any finger lowers the optimum, only through C_r. At 0.79 rad/s
  the pusher is needed (stroke: +28 %, in C_o), a lifted finger still isn't (−13 %).
- **[obs] Free sphere: every finger carries load.** The fingers' vertical force is 9.81 N at every
  step (hinge: anything, median 2.9 N). Removing index / middle / ring raises the cost by a median
  +20 / +5 / +74 % (positive in 87 / 59 / 92 % of states) through C_r: the others must leave their home
  posture to carry the weight and squeeze. Removing the thumb (the only opposing finger) raises it by
  a median 47 (C_o 44: the ball is lost).
- **[obs] So the free plan keeps lifted fingers loaded**: they sit above the at-rest barrier curve
  2μ/(κφ) (median 10.8 N at 3–7 mm), while the hinge's parked fingers sit on it (`gait_from_cost_evidence.png` b).
- **Caveat:** a ghost finger can also pass through the object on its way home, which lowers C_r in
  both systems alike. The free sphere's cost rises despite it.

## Execution

| | Planning model | Exact plant | Drake, contact | Drake, OSC |
|---|---|---|---|---|
| Hinge 0.29 | 6 lift-offs, 0 releases | 3 releases | held, 3 releases (max gap 4.3 mm) | held, 0 |
| Free 0.29 | 22 lift-offs, 0 releases | 14 releases, held (drift 1.1 mm) | held, 0 (max gap 1.0 mm) | held, 0 |
| Hinge 0.79 | 9 lift-offs, 0 releases | 7 releases | held, **9 releases, all four fingers** (gaps up to 32 mm) | held, 2 |
| Free 0.79 | plan fails in its own model (77 %, drift 80 mm) | 11 releases, drift 17 mm | dropped 2.32 s, 1 release | dropped 2.05 s, 1 release |

- **[obs] Exact plant: both systems gait, and the free sphere stays held.** With no force across a
  gap and no inertia, the planned lift-offs become releases. The task allows a gait; the smoothed plan
  plus physics prevent it on the free sphere.
- **[obs] Drake: the hinge gaits, the free sphere doesn't.** The hinge plan parks lifted fingers far
  away with ~5 N (planned median 5.6 N at the hinge speed), and the controller follows them off the
  ball. On the free sphere the plan keeps them close and loaded, so the force feed-forward holds them on.
- **[obs] Speed matters.** At 0.29 rad/s even the hinge barely gaits in Drake (0–3 short releases):
  133° in 8 s needs little finger travel. The free sphere can't be run at 0.79 rad/s.
- **[obs] Gains matter.** The hinge-tuned contact controller weighs force at W_F = 0.001 (free: 0.1).
  With the free gains the hinge still gaits at 0.79 rad/s, but less: contact 1 release (9 with its own
  gains), OSC 3 (2); at 0.29 rad/s, 0 and 0.
