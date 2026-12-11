# 16 Hydroelastic vs point contact in the physics plant (free sphere)

Evidence tags: **[obs]** observed in our runs · **[math]** derived / read from code.

Script: `run.py`. Results: `results/` (`summary.csv`, `summary.json`, `force_vs_depth.csv`,
raw runs in `runs/<hand>_<controller>_<contact>.npz`, figure `hydroelastic_vs_point.png`,
videos `videos/<hand>_<controller>_<contact>.mp4`).

```
.venv/bin/python experiments/16_hydroelastic_contact/run.py check run report video
```

## Question

The paper executes its plans in Drake with **hydroelastic** contact; our `core/sim.py` uses
Hunt–Crossley **point** contact (k = 3·10⁴ N/m). Do our physics results on the free sphere depend
on that choice?

## Setup

| | |
|---|---|
| Task | free 6-DOF sphere (r 40 mm, 1 kg, μ 1, gravity; no hinge, pedestal or weld), rotate about z at 0.29 rad/s for 8 s (80 MPC steps); tips start 1 mm off the ball |
| Planner | unchanged: smoothed CQDC, κ 100, N 10, h 0.1 s, u_max 0.2 rad (it never sees the physics contact model) |
| Contact models | **point**: k 3·10⁴ N/m, d 5 s/m. **hydroelastic**: every proximity geometry compliant-hydroelastic with modulus E = 10⁶, 10⁷ or 10⁸ Pa, mesh resolution hint r/8, same dissipation and μ (`sim.SIM["contact_model"]`, `hydro_modulus`, `hydro_hint_frac`) |
| Controllers | `contact` (paper; its LQ model assumes the point stiffness 3·10⁴ N/m, **left unchanged**) and `ff_torque` (no contact model inside) |
| Gains | Allegro: tuned on this task with point contact (exp. 05 `tuned_gains_free.json`: contact cc_w_f 0.1, cc_w_u 30, kp_scale 0.5; ff_torque kp_scale 0.25). DG-3F-M: exp. 06 hinge gains for contact (cc_w_f 0.03, cc_w_u 30, kp_scale 2), defaults for ff_torque. **Not retuned for hydroelastic contact** |
| Metrics | dropped: object centre > 20 mm from its start (runs stop at 50 mm); rotation and |yaw error| up to the drop; real releases (gap > 3 mm and force < 0.5 N for ≥ 0.1 s); penetration (nominal geometry) and grip while touching; slip; planner failures; wall time per simulated second |
| Machine | Apple M5 Pro, Python 3.13.2, NumPy 2.5.4, SciPy 1.18.1; code at 084db8fb + this experiment. Deterministic |

**Code changes [math].** `sim.build` gains `contact_model="hydroelastic"` (Drake
`hydroelastic_with_fallback`, compliant properties on every geometry) and `sim.contacts` sums the
hydroelastic contact surfaces into a force per finger (force on the object, torque about z including
the surface moment, slip from the relative velocity of the two bodies at the surface centroid). The
contact controller's model stiffness can now be set separately (`cc_stiffness`, default
`contact_stiffness`). With the default `contact_model="point"` every output of `sim.run` is
bit-identical to before (15 reference cases covering all controllers, open loop, delay, noise,
disturbance, fine logging, free object, stop).

## Stiffness calibration [obs] (`run.py check`, `force_vs_depth.csv`)

Static normal force of a fingertip sphere (r 11 mm DG-3F-M, 12 mm Allegro) pressed into the sphere:

| depth | point | E = 10⁶ | E = 10⁷ | E = 10⁸ |
|---|---|---|---|---|
| 0.5 mm | 15 N | 0.1 N | 0.9 N | 9 N |
| 1 mm | 30 N | 0.4 N | 4.4 N | 44 N |
| 2 mm | 60 N | 1.9 N | 19 N | 191 N |
| 5 mm | 150 N | 12 N | 120 N | 1200 N |

Point contact is linear in depth; hydroelastic sphere–sphere contact grows ≈ quadratically (the patch
grows with depth). E = 10⁸ matches the point stiffness near 0.7 mm, E = 10⁷ near 5 mm; E = 10⁶ is
rubber-soft.

## Results [obs] (`summary.csv`)

| hand | controller | contact | held / dropped | rotation (to drop) | penetration | grip | planner failures | wall / sim s |
|---|---|---|---|---|---|---|---|---|
| DG-3F-M | contact | point | dropped 5.79 s | 100 % | 1.2 mm | 107 N | 0 | 11 |
| | | hydro 10⁶ | dropped 0.07 s | – | 0.7 mm | 2 N | 1 | 31 |
| | | hydro 10⁷ | dropped 4.81 s | 96 % | 3.5 mm | 171 N | 0 | 20 |
| | | hydro 10⁸ | dropped 5.11 s | 89 % | 1.0 mm | 117 N | 0 | 10 |
| | ff_torque | point | dropped 5.67 s | 100 % | 0.8 mm | 80 N | 0 | 9 |
| | | hydro 10⁶ / 10⁷ / 10⁸ | dropped 0.07–0.08 s | – | ≤ 0.2 mm | ≤ 3 N | 79 / 0 / 0 | 8–22 |
| Allegro | contact | point | **held 8 s** | 99 % | 0.9 mm | 125 N | 0 | 8 |
| | | hydro 10⁶ | dropped 0.56 s | 0 % | 12.8 mm | 429 N | 77 | 73 |
| | | hydro 10⁷ | **held 8 s** | 98 % | 2.6 mm | 174 N | 0 | 15 |
| | | hydro 10⁸ | **held 8 s** | 100 % | 0.7 mm | 121 N | 0 | 10 |
| | ff_torque | point | **held 8 s** | 100 % | 0.7 mm | 90 N | 0 | 6 |
| | | hydro 10⁶ | in hand 8 s, but 6 % rotation | 6 % | 14.1 mm | 347 N | 76 | 41 |
| | | hydro 10⁷ | **held 8 s** | 99 % | 2.2 mm | 121 N | 0 | 13 |
| | | hydro 10⁸ | **held 8 s** | 100 % | 0.7 mm | 90 N | 0 | 9 |

No run had a real finger release before the drop (1 for DG-3F-M contact hydro 10⁸); slip on the
Allegro is ≈ 10 mm/s in every held run.

## Takeaways

- **[obs] With reasonably stiff contact the result does not depend on point vs hydroelastic.** The
  Allegro (gains tuned on this task) holds the sphere for the whole run with 98–100 % rotation and
  ≈ 1° mean yaw error under point contact and under hydroelastic E = 10⁷ and 10⁸, with both
  controllers. Penetration follows the calibration (0.7 mm at 10⁸ like point; 2–3 mm at 10⁷).
- **[obs] Very soft contact (E = 10⁶) breaks the pipeline, through the planner.** The fingertips sink
  13–14 mm into the soft sphere (grip 350–430 N), the CQDC planner cannot start from such
  penetrating measured states (76–79 of 80 solves fail, executing stale plans), and rotation stops
  (≤ 6 %). On the DG-3F-M the grip never builds and the ball drops at 0.07 s.
- **[obs] The DG-3F-M drops the ball with every contact model**, as with point contact before (no gains
  tuned for the free sphere on this hand). Point contact holds longest (5.8 s contact, 5.7 s
  ff_torque); hydroelastic 10⁸ / 10⁷ drop earlier (5.1 / 4.8 s) with the contact controller.
- **[obs] DG-3F-M ff_torque (untuned default gains) only works with point contact.** Its grip settles at
  ≈ 5.5 N per finger, barely above the ≈ 3.3 N per finger the 1 kg ball needs at μ = 1. Under point
  contact that marginal grip holds for 5.7 s; under every hydroelastic modulus it decays to zero in
  0.05 s and the ball slips out at 0.07 s. The contact controller ramps the grip to ≈ 20 N per finger
  in the same time and survives. (Mechanism of the decay not isolated.)
- **[obs] The contact controller's stiffness mismatch did not matter here.** Its internal model keeps
  k = 3·10⁴ N/m, yet on the Allegro it performs like ff_torque (which has no contact model) at
  E = 10⁷ and 10⁸.
- **[obs] Cost.** Hydroelastic at 10⁸ runs at about the point-contact speed (≈ 10 s wall per simulated
  second, dominated by the planner); 10⁷ is 1.5–2× slower; 10⁶ up to 7× slower (large, deep
  contact surfaces).

## Confounders

- Gains were tuned with point contact (Allegro) or on the hinge (DG-3F-M) and not retuned per
  contact model; the DG-3F-M ff_torque gains are untuned defaults.
- Both geometries of every pair are compliant with the same modulus; a rigid object against compliant
  fingertips (or vice versa) would behave differently.
- Mesh resolution hint r/8: the static force at 1 mm changes by ≈ 60 % between hint r/4 and r/8
  (0.27 vs 0.44 N at E = 10⁶), so absolute forces carry a discretization error.
- Penetration is measured on the nominal (rigid) geometry, so for hydroelastic contact it is the
  overlap of the undeformed shapes, not a physical deformation.
- Free sphere only; the hinge, pedestal, valve and rod cases were not run with hydroelastic contact.

## Videos

`results/videos/<hand>_<controller>_<contact>.mp4` (16 runs): oblique and top views with yaw,
fingertip gap (negative = overlap), measured force per finger and sphere drift.
