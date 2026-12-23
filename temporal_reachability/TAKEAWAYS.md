# Temporal reachability: is "When to Let Go" paper-ready?

The question was whether the proposal ("Temporal Reachability for Contact-Implicit Dexterous
Manipulation Under Intermittent Contact Loss" / "When to Let Go: Decomposed HJ Reachability")
produces results strong enough for a paper. I tested its three load-bearing claims on our system
(Allegro + free 1 kg sphere, r 40 mm, Drake physics from `core/sim.py`) and on a planar reduced
model.

**Short answer: no, not as framed.** The mathematics mostly holds; there is one sign error in the
variational inequality. The empirical premise fails on this system. Useful "temporal recovery
windows" (≥ 100 ms, long enough to reposition a finger, and as long as one CI-MPC step) appear
only in a thin band right next to static feasibility. There, static feasibility with force control
already does the job. Everywhere else the windows are 0–40 ms.

| Claim in the proposal | What I found | Verdict |
|---|---|---|
| A statically infeasible grasp can stay recoverable long enough to reposition a finger | Drake: 85 statically infeasible releases. The longest recoverable release is ≤ 40 ms in 82 of them; the other 3 reach 60–150 ms, all with LP residual ≤ 0.1 m/s² (≤ 1 % of g). Planar model: 0 of 94 robustly ≥ 100 ms | **Fails** except at the feasibility boundary |
| Recovery can be impossible both too early and too late (a window [T_lo, T_hi]) | From a held grasp the object-side window is always [0, T_hi]. The toy's T_lo comes from a target set that excludes the start state. A real T_lo comes only from finger travel time | Lower bound is not an object-dynamics effect |
| Contribution 2: the wrench-box decomposition is the strongest contribution | With a task-chosen box, the decomposition gives up **nothing** relative to the coupled problem (median ratio 1.00). The proposal's max-log-volume box keeps only 24 % (median) of the window | Works, but trivially; the specified box is the wrong one |
| The reach-avoid VI min{∂V/∂T − H, g − V} = 0 | Has no solution whenever unconstrained evolution would exceed g. The correct form is min{g − V, H − ∂V/∂T} = 0, i.e. max{∂V/∂T − H, V − g} = 0 | Sign error (easy fix) |
| 1-D toy window [0.16, 0.24] s | Reproduced exactly: open loop [0.160, 0.240]; closed-loop grid DP [0.161, 0.239]; with d = 0, [0.146, 0.266] | Correct, but closed form, and feedback adds nothing |

## 1. Toy example (`reduced.py toy`, `results/toy.png`)

- The proposal's table is right. Its 180 / 200 ms rows use a different, equally valid constant u.
- The window is closed form: T ∈ [(v0 − v_r)/(|u_lo| − d), (v0 + v_r)/(|u_hi| + d)] = [0.16, 0.24].
- A closed-loop grid DP (semi-Lagrangian reach-avoid, dt 1 ms) gives [0.161, 0.239]. Feedback cannot
  widen it, because both ends are set by an extreme control against the worst disturbance.
- A nominal (d = 0) plan would certify [0.146, 0.266]. That 14 / 26 ms over-claim at the ends is
  the only place robustness matters here.

## 2. Wrench-box decomposition (`reduced.py decomp`, `results/decomp*.png`)

**Setup.**
- Planar disk (0.5 kg, R 40 mm) under gravity. Random 3–4-finger grasps (μ 0.5 or 1, λ_n ≤ 10 N)
  that hold robustly; each finger released in turn, giving 400 releases.
- Failure: |p| > 5 mm or |θ| > 0.1 rad. Recovery: |v(T)| ≤ 0.05 m/s, |ω(T)| ≤ 0.5 rad/s.
- Disturbance: ±0.2 N and ±2 mN·m.

**Compared windows.**
- Coupled nominal LP on the full W_−i (outer bound).
- Coupled robust open-loop LP (inner bound).
- Decomposed: three 1-DoF reach-avoid problems on a wrench box, using (a) the proposal's
  max-log-volume box and (b) the best box for the window (an LP).
- The per-axis closed form matches the grid DP within 0.6–3 ms.

**Results.**
- 76 % of single-finger releases are **statically feasible**. No reachability is needed there.
- For the 94 infeasible releases:

  | window | median | ≥ 100 ms |
  |---|---|---|
  | nominal | 10 ms | 6 % |
  | robust (coupled or decomposed) | 5 ms | **0 %** |

- Task box vs coupled robust open loop: identical on every case (the scatter points overlap). Max-log-volume box: median
  0.24 of nominal and 0 certified at ≥ 100 ms.
  - The log-volume objective ignores where gravity puts the operating point, so it centres the box in
    the wrong place.
- **What sets the window is recontact speed, not drift.**
  - Raising the position tolerance from 5 to 10 to 20 mm changes nothing.
  - The binding constraint is |v(T)| ≤ v_r, so T ≈ v_r / a_res, where a_res is the residual
    acceleration of the best supporting wrench.
  - A 100 ms window needs a_res ≤ v_r / 0.1 s, i.e. 0.5 m/s² (5 % of g) at v_r = 0.05 m/s.
  - Lowering the disturbance to 0.05 N: robust ≥ 100 ms rises from 0 % to 3 % (3 of 97), both at
    5 mm and at 20 mm tolerance.
  - The sensitivity runs (`TR_FAST=1`) skip the robust open-loop LP and use a 10 ms step. In their
    logs the "coupled robust-OL" counts are therefore placeholders.

## 3. Drake: release a finger, bring it back after T (`drake_release.py`, `results/drake/windows.png`)

**Setup.**
- Hold: joint PD to the IK grasp squeezed 0.5 / 1 / 2 mm into the ball (as in experiment 13).
- Optionally `ff`: plus the feed-forward J^T F* of the LP-optimal supporting forces. The LP works on
  the measured contacts, with friction pyramids and joint torque limits, re-solved at 100 Hz.
- Plants: effort 10 N·m (repo default) or **0.7 N·m (the Allegro URDF's real limit)**; μ 1.0 or 0.5.
- Releases: each single finger and three finger pairs.
- 168 configurations probed with T = ∞; the 93 that drop (four-finger baseline holding) are then
  swept over T = 10–300 ms.

**Results.**
- **With the 10 N·m limit, every single-finger release that drops under PD is held under `ff`.**
  Those drops are controller failures, not physics.
  - "Static feasibility + force feed-forward" fixes them outright, with no window needed.
  - This is the "CI-MPC with static grasp feasibility" baseline the proposal lists. It would beat
    the method on its own target cases.
- **Static infeasibility appears with the real torque limit (0.7 N·m) or when two fingers lift.**
  - LP residual 1.5–6 m/s².
  - The reduced model predicts the drift time well: t(5 mm) ≈ √(2·5 mm / a_res). For example,
    thumb release at 0.7 N·m: 79 ms predicted, 85 ms observed.
- **But the recoverable release is much shorter than the drift time.**
  - Median T_rec / t(5 mm) = 0.24.
  - Recoverable releases by count, out of 93:

    | longest recoverable release | configurations |
    |---|---|
    | 0 ms | 30 |
    | 10 ms | 19 |
    | 20 ms | 14 |
    | 30 ms | 18 |
    | 40 ms | 7 |
    | ≥ 50 ms | 5 |

  - All 5 at ≥ 50 ms have LP residual ≤ 0.1 m/s², i.e. they are statically feasible or within 1 % of g.
  - The returning finger needs ~20 ms (median) after the return command. It can only catch the ball
    below roughly 0.15 m/s; the last-recovered and first-failed speeds overlap (0.07–0.26 m/s).
- **Implication for CI-MPC.**
  - Every window found is shorter than the planner's h = 0.1 s, so the planner cannot represent it.
  - The proposal flags this too; the data say the gap is 3–10×, not marginal.

## 4. What this means for a paper

**As proposed (IROS main track):** I would not submit it. The headline experiment would be: our method
executes grasps that static feasibility rejects, while avoiding failures that nominal optimization
permits. On this hand and object it has almost nothing to show:
- the cases static feasibility rejects are unrecoverable after 10–40 ms;
- the cases where windows are long are ones static feasibility (with torque limits and force
  control) already accepts;
- the decomposition contribution is either trivial (right box) or harmful (the proposed box).

**What is solid and could be reused:**
- A clean, controller-independent law: release window ≈ v_catch / a_res − t_return.
  - a_res comes from one LP on the supporting contacts with torque limits.
  - The LP predicts drift time in Drake within ~10–30 %.
  - It is a cheap release-duration *limit*, a safety check rather than an enabler. It also explains
    the "handoff drops 0.12–0.22 s after release" seen in experiments 05/06.
- A negative result for the gaiting study: the free-sphere handoff drops come from (i) PD holds not
  realizing feasible wrenches and (ii) the real torque limit. Neither is a missing-reachability problem.

**Where the idea might actually work (untested):**
- Regimes where a_res is small: support from the palm or a table, lighter objects, near-horizontal
  manipulation where gravity is carried by a surface.
- Hands with ~5–10 ms finger servo (direct drive), so t_return shrinks.
- Deliberately dynamic regrasps (toss and catch), where "recovery" is catching. That literature
  exists, so check novelty there first.

## Caveats

- Drake tests use a scripted lift/return with PD or `ff` holds, not the full CI-MPC + contact-controller
  pipeline. A better holding controller cannot beat the LP residual, which is the best any
  controller can do under the friction and torque limits. A faster or smarter catching controller
  could lengthen T_rec somewhat.
- The planar study's fractions depend on the grasp sampling and on the chosen tolerances (v_r especially).
  The scaling T ∝ v_r / a_res does not.
- One object (sphere), one hand. LP friction pyramids are inscribed (8 sides), so they are slightly conservative.

## Reproduce

```
.venv/bin/python temporal_reachability/reduced.py toy
.venv/bin/python temporal_reachability/reduced.py decomp --n 400
TR_FAST=1 TR_TOL_P=0.02 TR_D_FORCE=0.05 TR_TAG=_tol20_d005 .venv/bin/python temporal_reachability/reduced.py decomp
.venv/bin/python temporal_reachability/drake_release.py probe     # 168 configs, T = inf
.venv/bin/python temporal_reachability/drake_release.py baseline  # 4-finger holds, nothing released
.venv/bin/python temporal_reachability/drake_release.py sweep     # T sweep on the 93 that drop
.venv/bin/python temporal_reachability/drake_release.py figure
```
Run `drake_release.py baseline` (the four-finger hold with nothing released) before `sweep`. Its
output, `results/drake/baseline.json`, excludes configurations that drop before any release
(μ 0.5 at a 0.5 mm squeeze).
