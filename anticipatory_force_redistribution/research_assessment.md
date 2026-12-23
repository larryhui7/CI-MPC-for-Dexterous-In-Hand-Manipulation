# Research assessment: anticipatory contact-force redistribution for CI-MPC

Date: 2026-12-23. Every number below comes from `results/*.json` (via `evaluate.py` → `results/summary.txt`)
or is computed in `reachability.py`. Nothing is extrapolated from a single trial unless marked.

Evidence tags:
- **[proven]**: proof in `theoretical_formulation.md`.
- **[numerical]**: checked by `reachability.py` on random instances.
- **[empirical]**: measured in Drake, with the number of trials.
- **[conjecture]**: argued, not tested.
- **[untested]**: not run.

## 1. Verdict: NO-GO

The hypothesis is: "transitions that are statically feasible before and after a release can be dynamically
infeasible because force redistribution is too slow, and anticipation fixes this". **It is not supported
in this system, and the idea is not novel.**

- **Force redistribution is fast** **[empirical]**.
  - Fingertip force rises 10–90 % in 4–9 ms. Bandwidth is 38–80 Hz for force control at 100 Hz or 1 kHz.
  - Static (instantaneous) force models already explain 91–96 % of held-out force variance.
  - Lag only appears when a slow actuator is added. With a 20 ms first-order lag, the rise is 23 ms and static VAF 0.76.
- **With a competent reactive controller, nominal statically feasible releases do not fail** **[empirical]**.
  - Force control (gc, 100 Hz and 1 kHz) holds **230 / 230** at preparation time 0, 95 % CI [98.4, 100] %.
  - The existing reactive LP feed-forward (ffr) holds 229 / 230.
- **Anticipation never changes success on nominal transitions** **[empirical]**.
  - Ramp (E) or optimised (F) redistribution, 5–300 ms, rescues **0 / 230** with gc or ffr.
  - With PD it rescues 2 / 26 failures.
  - What it does buy is a smaller release transient: median peak object speed 6.0 → 0.6 mm/s (100 Hz) or 3.1 → 0.3 mm/s (1 kHz).
  - Post-release position error does not change (≈ 0.08–0.10 mm either way).
- **Under hardware-like limits anticipation rescues a little, and almost everything it rescues a reactive controller already holds** **[empirical]**.
  - Out of 540 stressed condition × transition pairs, ramp/opt saves 25 that reactive force control dropped.
  - The reactive ffr controller holds 20 of those 25, and 2 more are held by gc with sensing or a different wait.
  - Pairs saved *only* by anticipation (no reactive controller holds them): **3 / 540 = 0.6 % [0.2, 1.6]**. All 3 are marginal grasps (load margin 1.18–1.23) with 10–20 ms actuator delay.
- **Optimised redistribution never beats a straight ramp.** Paired Δv_max is 0 to +0.25 mm/s (opt slightly worse) at every T_prep.
  - This is predicted by Prop. 1: with fixed contact geometry the feasible force set is convex, so the straight line between feasible endpoints stays feasible **[proven]**.
- **The theory question is answered** **[proven]** **[numerical]**.
  - With fixed geometry, static feasibility of consecutive modes *does* imply finite-time feasibility at any bounded force rate.
  - T* is one LP, and the robust version adds nothing beyond robust endpoints (Props. 1–3).
  - A counterexample needs geometry that changes during redistribution; here that is sub-millimetre **[conjecture / untested]**.
- **Prior art covers the method** (`literature_review.md` §6).
  - Buss & Schlegl (ICRA 1997) do smooth grasping-force transitions for regrasping.
  - The IFAC 2008 set-point planner computes force transitions while a contact is removed or added.
  - Jia's group (IROS 2023) does gradual force removal on a Shadow hand, stating that instant removal makes other fingers slip.

Per §12 of the brief, no CI-MPC extension was built. Section 7 ranks what the data point to instead.

## 2. Setup (what was and was not modelled)

- **Plant**: the repo's Drake plant (`core/sim.build`).
  - Allegro hand palm up; free sphere r = 40 mm; point contact 3e4 N/m, Hunt–Crossley 5 s/m, dt = 1 ms.
  - Implicit joint PD, kp = 100, armature 1e-3.
  - Grasp: equatorial 4-finger, gravity carried by friction. Release = lift one finger 10 mm.
- **Sweep (Experiment B)**: masses 0.1–1.0 kg (5), μ 0.3–1.2 (5), effort limit 0.7 (URDF) / 2 / 10 (repo default) N·m, each of the 4 fingers released → 75 grasps × 4 = 300 transitions per controller.
- **Controllers**:

  | label | what it is |
  |---|---|
  | A `pd` | joint PD to a squeezed IK pose (0.5 mm squeeze) |
  | B `ffr` | PD plus Jᵀ of the support-force LP over the active set (the repo's existing reactive scheme) |
  | C `gc` | torque-mode force control at 100 Hz: gravity comp + Jᵀ(F_des + kf(F_des − F_meas)), object impedance, LP allocation |
  | D `gc` at 1 kHz | the same, at 1 kHz |
  | `sense` | gc that switches allocation only when the released finger's force < 0.5 N |
  | E `ramp` | open-loop straight line F_A → F_K over T_prep, then release |
  | F `opt` | per-tick LP with the released finger capped at (1 − s)N₀, pulled toward the plan |
  | wait | reactive with the same T_prep delay (controls for "just waiting") |

  Oracle G was implemented but not swept: F and E coincide (see §4.3), so an oracle endpoint cannot separate them.
- **Success**: object held (≤ 10 mm, ≤ 10°, not dropped) **and** physical release verified (released finger < 0.05 N with a > 1 mm gap for 50 ms). Relocation also needs recontact load > 1 N.
- **Not modelled**:
  - Real Allegro actuation (current loops, gear friction, backlash). Only the stress set approximates it, via lag / delay / slew.
  - Tactile sensing noise (force is read from the simulator).
  - Patch contact and rolling geometry changes.
  - Any planner in the loop: the CI-MPC planner was not run.

## 3. Experiment A: force identification

Inputs: internal-force steps ±1.5 N (null space of the grasp map), single-finger and tangential steps,
20 / 100 ms ramps, random step sequences (held out). Joint fits use shared dynamics and per-curve gains.
**[empirical]**, 110 trials, `results/ident/`.

| condition | rise 10–90 % [ms] | settle 5 % [ms] | overshoot | bandwidth [Hz] | held-out VAF FOPDT / SOPDT / static |
|---|---|---|---|---|---|
| gc 100 Hz, kf 0.5 (base) | 4.0 | 22.5 | 0.43 | 79.5 | 0.976 / 0.986 / 0.938 |
| gc 1 kHz | 5.0 | 6.5 | 0.04 | 71.8 | 0.997 / 0.997 / 0.956 |
| gc kf 0 | 8.0 | 9.5 | 0.02 | 47.5 | 0.993 / 0.994 / 0.928 |
| gc kf 2 | **unstable**: the zero-input hold drops the ball 75 ms after t_p | | | | |
| effort 0.7 N·m | 4.0 | 22.5 | 0.43 | 79.5 | identical to base |
| mass 0.25 kg | 4.0 | 30.5 | 0.42 | 80.5 | 0.980 / 0.989 / 0.946 |
| μ 0.5 | 4.0 | 21.5 | 0.38 | 82.4 | 0.982 / 0.988 / 0.948 |
| contact stiffness 1e4 | 9.0 | 12.5 | 0.01 | 38.0 | 0.990 / 0.990 / 0.911 |
| + 20 ms actuator lag | 23.0 | 32.5 | 0.00 | 14.9 | 0.996 / 0.997 / **0.761** |
| + 10 ms delay | 4.0 | 74.5 | 0.51 | 38.0 | 0.938 / 0.979 / **0.745** |
| pd | 5.0 | 5.5 | 0.04 | 80.1 | 0.998 / 0.999 / 0.961 (force gain 0.67) |
| pd, effort 0.7 | 3.0 | 30.5 | 0.26 | 79.5 | 0.977 / 0.977 / 0.945 (gain 0.50) |

Plant check: fingertip normal-direction mass Λ_n = 0.18 kg (index) to 0.53 kg (thumb), dominated by
armature. Contact-mode frequency is 240–435 rad/s, or 372–517 rad/s with PD.

**Reading.** Without an added actuator model, force dynamics are 10–25× faster than the 100 ms CI-MPC step,
and a static force model is adequate (VAF ≥ 0.91). λ̇ matters only once ≥ 10 ms of actuator lag or delay is
added. Those values are plausible for real Allegro current loops plus tactile filtering, but they were not
identified on hardware **[untested]**.

## 4. Experiments B and C

### 4.1 Dataset of transitions (B), reactive only, T_prep = 0

1875 trials, 0 errors. Static class is measured at t_p on the controller's own grasp (s = load margin of the
keep set: strict s ≥ 2, small ≥ 1.25, marginal ≥ 1, infeasible < 1).

| controller | 4-finger baseline hold | strict | small | marginal | infeasible |
|---|---|---|---|---|---|
| A pd | 71/75 | 185/204 (90.7 %) | 16/21 | 5/8 | 1/51 |
| B ffr | 72/75 | **204/204** | 21/21 | 6/8 | 3/55 |
| C gc 100 Hz | 72/75 | **204/204** | 21/21 | 5/5 | 2/58 |
| C gc sense | 72/75 | identical to C | | | |
| D gc 1 kHz | 72/75 | **204/204** | 21/21 | 6/6 | 3/57 |

Transients on successful feasible releases (median [95 % CI]):

| controller | v_max | p95 v_max | post-release deviation |
|---|---|---|---|
| gc 100 Hz | 6.0 [4.9, 7.3] mm/s | 39 mm/s | 0.086 mm |
| gc 1 kHz | 3.2 mm/s | 25 mm/s | 0.075 mm |
| ffr | 28 mm/s | — | 0.40 mm |
| pd | 32 mm/s | — | 0.42 mm |

The released finger is physically free 4 ms after the lift command.

- Static infeasibility predicts failure well: 1–3 holds out of 51–58 infeasible transitions, for every controller.
- **"Statically feasible but dynamically infeasible" occurs only for PD** (27 cases: thumb 13, ring 10, index 2, middle 2; 25 drops) and for ffr on 2 marginal transitions.
- Section 4.4 shows the PD cases are allocation failures, not rate failures.

Predictors of gc peak speed (Spearman ρ): released force +0.72, μ* of the keep set +0.58, released force / m
+0.49, load margin −0.33.

Prop. 4 closed-form bound, with the identified τ + d = 8 ms: ρ = 0.49 with the measured peak speed.
Measured/predicted median is 0.14 (IQR 0.06–0.29), and the bound is exceeded in 6 % of trials. It is a
conservative bound, not a predictor **[empirical]**.

### 4.2 Anticipation ablation (C), 230 statically feasible transitions × T_prep ∈ {0, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300} ms

23,920 trials, 0 errors. `figures/fig3_anticipation_ablation.png`.

| schedule | success (all T_prep) | median v_max at T = 0 / 20 / 100 / 300 ms | median post-release dev. | min friction-cone margin (median) |
|---|---|---|---|---|
| gc 100 Hz wait | 230/230 | 6.0 / 6.3 / 6.3 / 6.2 mm/s | 0.086–0.099 mm | 0.000 |
| gc 100 Hz ramp (E) | 230/230 | — / 2.6 / 0.80 / 0.62 | 0.085–0.097 | 0.005 → 0.34 |
| gc 100 Hz opt (F) | 230/230 | — / 3.1 / 1.46 / 0.93 | 0.085–0.095 | 0.008 → 0.31 |
| gc 1 kHz wait | 230/230 | 3.15 / 3.14 / 3.11 / 3.07 | 0.075–0.092 | 0.001 |
| gc 1 kHz ramp | 230/230 | — / 1.24 / 0.51 / 0.32 | 0.075–0.093 | 0.30 → 0.36 |
| gc 1 kHz opt | 230/230 | — / 1.54 / 0.75 / 0.64 | 0.075–0.093 | 0.26 → 0.33 |
| ffr wait | 229/230 | 27.9 / 27.9 / 27.8 / 27.6 | 0.40 | 0.36 |
| ffr ramp | 229/230 | — / 20.0 / 6.0 / 2.3 | 0.36–0.40 | 0.37 → 0.40 |
| pd wait | 204/230 (88.7 % [84.0, 92.2]) | 32.3 / 32.2 / 32.1 / 31.9 | 0.41 | 0.31 |
| pd ramp | 204–206/230 | — / 21.3 / 5.7 / 1.9 | 0.38–0.41 | 0.31 |

Matched (same transition) comparisons, median paired Δv_max [bootstrap 95 % CI]:

| comparison | T = 50 ms | T = 100 ms | T = 300 ms | success change |
|---|---|---|---|---|
| gc ramp − gc wait | −3.9 [−4.9, −2.8] | −4.3 [−5.2, −3.0] | −4.5 [−5.6, −3.1] | +0 / −0 |
| gc opt − gc ramp | +0.05 [0.00, 0.25] | +0.02 [0.00, 0.06] | 0.00 [−0.01, 0.00] | +0 / −0 |
| gc 1 kHz ramp − gc 1 kHz wait | −2.3 [−3.4, −1.9] | −2.4 [−3.5, −2.0] | −2.5 [−3.6, −2.2] | +0 / −0 |
| pd ramp − pd wait | −18.4 | −24.9 | −29.7 | **+2 / −0** |
| ffr ramp − ffr wait | −17.1 | −21.0 | −24.8 | +0 / −0 |
| gc 100 Hz ramp@100 − gc 1 kHz wait@0 | | −2.1 [−2.7, −1.5] | | 230 vs 230 |

- Waiting alone, without redistributing, changes nothing (gc: Δv_max ≈ −0.005 mm/s at 50 ms), so the transient gain comes from the ramp, not from the extra time.
- At 100 Hz, ramp/opt at T = 5 and 10 ms are identical to reactive: T_prep is rounded up to one 10 ms controller period, and a one-tick ramp is a step.

**Minimum preparation time.** For every controller, no transition *needs* T_prep > 0 to succeed (it succeeds
at T = 0 or never). The 2 PD rescues need ≥ 20 ms. **T_prep* = 0 for 100 % of the gc/ffr-feasible set**
**[empirical]**.

### 4.3 Why opt = ramp

- With fixed contact geometry, the set of statically admissible forces is a convex polyhedron (Prop. 1).
- Any straight line between admissible endpoints is admissible, so re-solving along the way can only move the path back toward the line.
- The data agree: opt is never better, and is slightly worse at 50 ms. A likely cause, seen in `redistribution.opt_step`: the per-tick LP minimises total normal force, so it unloads the released finger ahead of the plan as soon as the cap allows.

### 4.4 PD failures are allocation failures (`pdfix`)

The 26 transitions PD fails in Experiment C were re-run with a larger squeeze, with and without a 300 ms
unloading ramp **[empirical]**:

| squeeze | 0.5 mm (default) | 1 mm | 2 mm | 3 mm | 4 mm |
|---|---|---|---|---|---|
| reactive | 0/26 | 0/26 | 14/26 | 17/26 | 15/26 |
| + 300 ms ramp | 0/26 | 2/26 | 18/26 | 18/26 | 17/26 |

**Reading.** Under PD, the internal force set by the squeeze decides whether the keep fingers can carry the load.
Giving it more time hardly matters: the ramp adds 0–4 rescues on top of what the squeeze change achieves.

## 5. Stress set: hardware-like limits

45 feasible transitions (3 per μ × effort cell) × 12 conditions × 15 schedules = 8,100 trials, 0 errors.
`figures/fig4_stress.png`.

| condition | ffr @0 | gc wait @0 | gc ramp @20 / 50 / 100 / 200 ms | gc opt @100 | gc failures saved by ramp/opt | of those, held by ffr @0 | saved **only** by anticipation |
|---|---|---|---|---|---|---|---|
| nominal | 44 | 45 | 45 / 45 / 45 / 45 | 45 | 0/0 | – | 0 |
| lag 10 ms | 44 | 39 | 39 / 39 / 39 / 38 | 39 | 0/6 | – | 0 |
| lag 20 ms | 44 | 35 | 38 / 37 / 37 / 37 | 37 | 3/10 | 3 | 0 |
| lag 40 ms | 43 | 25 | 25 / 27 / 26 / 26 | 25 | 3/20 | 3 | 0 |
| delay 10 ms | 44 | 34 | 35 / 36 / 36 / 36 | 36 | 2/11 | 1 | **1** |
| delay 20 ms | 42 | 18 | 20 / 22 / 22 / 22 | 20 | 5/27 | 3 | **1** |
| lag 20 + delay 10 | 42 | 18 | 21 / 24 / 24 / 23 | 23 | 6/27 | 5 | **1** |
| slew 5 N·m/s | 41 | 3 | 3 / 4 / 5 / 6 | 6 | 3/42 | 3 | 0 |
| contact k 1e4 | 37 | 41 | 42 / 42 / 42 / 42 | 42 | 1/4 | 0 | 0 (held by gc sense/wait at another T) |
| disturbance 2 N | 44 | 44 | 44 / 44 / 44 / 44 | 44 | 0/1 | – | 0 |
| disturbance 5 N | 37 | 36 | 36 / 36 / 36 / 36 | 36 | 0/9 | – | 0 |
| safety factor 1.0 | 44 | 33 | 35 / 35 / 35 / 35 | 35 | 2/12 | 2 | 0 |

Saved only by anticipation (no reactive controller, wait time or sensing switch holds it): **3 / 540 = 0.6 %
[0.2, 1.6]**. All 3 are mass 0.5 kg with load margin 1.18–1.23 (small/marginal class):
- delay 10 ms, μ 0.3, effort 0.7, middle finger: needs T_prep ≥ 50 ms
- delay 20 ms, μ 0.5, effort 2, ring finger: needs T_prep ≥ 20 ms
- lag 20 + delay 10, same transition: needs T_prep ≥ 20 ms

**Reading.**
- Actuator lag and delay hurt the force-feedback controller badly (gc drops to 40 % at 20 ms delay).
- The PD-based feed-forward controller is barely affected (93 %).
- Anticipation recovers 7–30 % of gc's losses (slew 3/42 to lag 20 ms 3/10), and 20 of the 25 recovered cases are ones ffr already holds.
- So the dominant fix under actuator limits is the choice of reactive controller, not anticipation.
- Conversely, for soft contact (k 1e4) and a 5 N disturbance, gc beats ffr; ramping doesn't matter there either.

## 6. Relocation and recontact

60 feasible transitions; release, move 25° along the equator, recontact. 900 trials, 0 errors.
`figures/fig6_relocation.png`.

| controller | success | physically released | recontacted | held |
|---|---|---|---|---|
| ffr | 58/60 = 96.7 % [88.6, 99.1] | 60 | 59 | 58 |
| pd | 51/60 = 85.0 % [73.9, 91.9] | 60 | 53 | 51 |
| gc wait, any T_prep 0–200 ms | 40/60 = 66.7 % [54.1, 77.3] (41 at 200 ms) | 60 | 60 | 43 |
| gc ramp / opt, reload ramp = T_prep, any T 20–200 ms | 40/60 | 60 | 60 | 43 |

- gc failures are in the **recontact hand-off** (the released finger switching from position to force mode), not the release.
- 14 of 20 failures are thumb relocations; median peak deviation ≈ 8.5 mm.
- Anticipation and a slower reload ramp change nothing. This is a defect of my gc recontact logic **[empirical]**, not evidence about anticipation.

## 7. Theory (`theoretical_formulation.md`, checks in `results/theory_checks.json`)

| claim | status |
|---|---|
| Prop. 1: fixed geometry → admissible force set convex → straight-line transition feasible whenever endpoints are | **[proven]** |
| Prop. 2: T* = min time under a force-rate bound is one LP. The backward-reachable set is E ∩ (K_N ⊕ jΔt R) | **[proven]**. **[numerical]**: 64/64 instances feasible at ⌈T*/Δt⌉ steps, 60/60 infeasible at one step fewer |
| Prop. 3: robust version (bounded wrench disturbance) = robust endpoints + same line | **[proven]**. **[numerical]**: 0 violations / 75 |
| Prop. 4: reactive lag transient Δv ≤ \|F_i\|/m (d + τ), critical τ ≈ √(x_tol m / \|F_i\|) | **[proven]** as a bound. **[empirical]**: conservative by ~7× median, exceeded in 6 % |
| Brief's hypothesis "static feasibility of consecutive modes does not imply finite-time feasibility" | **false** for fixed geometry and any finite force-rate bound (follows from Prop. 1–2) |
| Counterexample with state-dependent F(x): geometry moving during redistribution | **[conjecture / untested]**. Motion here is ≤ 0.1 mm |
| τ_crit (x_tol 5 mm, 5 ms delay) | 47 / 29 / 20 / 13 ms for \|F_i\|/m = 2 / 5 / 10 / 20 m/s² **[numerical]**. Consistent with §5: gc failures appear at 10 ms lag/delay and grow with it |

## 8. Go / no-go questions (brief §12)

1. **Are there meaningful numbers of statically feasible transitions that fail dynamically?**
   - **Not with a competent reactive controller**: gc 0/230 at 100 Hz and 1 kHz; ffr 1/230.
   - Yes for joint PD (26/230 = 11.3 % [7.8, 16.0]), but those are allocation failures (§4.4).
   - Yes under ≥ 10 ms actuator lag/delay for gc (6–27 of 45), but ffr holds most of those. **[empirical]**
2. **Does anticipation prevent these failures?**
   - Nominal: no (0 rescues for gc/ffr, 2/26 for PD).
   - Stress: it rescues 25 gc failures out of 540 pairs, but only 3/540 (0.6 %) that no reactive controller holds. **[empirical]**
3. **Does optimized anticipation outperform a simple ramp?**
   - No. Never in success, and it is slightly worse in transient at 50 ms (+0.05 mm/s).
   - Expected from Prop. 1. **[proven + empirical]**
4. **Does the improvement persist with realistic actuator limits?**
   - The only success improvement *appears* under actuator limits, and it is small (3/540 unique).
   - The transient improvement persists: a 100 ms ramp cuts gc median v_max 2–6× under lag/delay (e.g. 35 → 6 mm/s at 20 ms delay).
   - These limits are modelled, not identified on hardware. **[empirical, simulated hardware]**
5. **Does it persist with a well-tuned force-feedback controller?**
   - Nominally there is nothing to improve.
   - The best-tuned controller here (1 kHz) gains only a transient reduction (3.1 → 0.5 mm/s at 100 ms).
   - Raising force-feedback gain (kf 2) destabilises at 100 Hz, so "more feedback" is not available either. **[empirical]**
6. **Can the minimum preparation time be predicted accurately?**
   - In nominal conditions T_prep* = 0 for every gc/ffr transition, so there is nothing to predict.
   - For the 3 stress cases, 20–50 ms is consistent with τ_crit = 13–47 ms from Prop. 4.
   - But n = 3 is too few to call it a validated predictor, and the Prop. 4 bound is loose (~7×). **[empirical, weak]**
7. **Does the method outperform conventional trajectory optimization or existing MPC formulations?**
   - **[untested]**: the repo's CI-MPC / Box-DDP planner was not run in the loop.
   - Prop. 2 implies that any trajectory optimiser with a force-rate constraint already contains this scheme as a special case, so there is no formulation advantage to measure.
8. **Does it require unrealistic knowledge of future contact events?**
   - It requires the release time and the keep set T_prep in advance.
   - CI-MPC at 10 Hz does provide a planned contact schedule.
   - But this repo's earlier experiments found the CQDC planner rarely contains a clean release: planned force stays at 8–16 N across 3–7 mm gaps (`theoretical_formulation.md` §6, exp. 06).
   - So in practice the needed foreknowledge is **not available from the current planner**. **[empirical, earlier experiment]**
9. **Is there a novel theoretical result or algorithmic contribution?**
   - No. Props. 1–3 are standard convexity/LP facts (CROC covers mode-transition feasibility as convex programs).
   - The method itself is Buss & Schlegl 1997 / IFAC 2008 / Jia IROS 2023.
   - Prop. 4 is a simple and conservative bound. **[literature]**

**Decision: no-go.**
- The practically meaningful effect is a 2–10× smaller release transient (sub-0.1 mm in position). That is a nice-to-have control detail, not an IROS contribution.
- The only success effect is 0.6 % of stressed pairs. A controller choice the repo already has removes most of the rest.

## 9. Failures, bugs and exclusions (not hidden)

- **Timing bug (fixed; first ablation superseded).**
  - First ablation run: `results/ablation_v0_tickbug.json`. A float comparison put the release one 10 ms controller tick late for some T_prep (5, 50, 75 ms). This made "wait" look worse at those values (v_max 15 mm/s at 50 ms, 156 LP fallbacks).
  - Fix: all event times are now on the 1 ms integer grid, and T_prep is rounded up to whole controller periods (`T_prep_eff` is recorded in every trial).
  - The rerun shows wait ≡ reactive at every T.
- **My edit for that fix crashed every trial on the first relaunch** (a missing `self.effort`; ~33,000 errored trials). It was caught, fixed, smoke-tested and fully rerun. The final runs have 0 errors.
- **Controllers unstable or not swept.**
  - gc with kf = 2 at 100 Hz is unstable and was not used.
  - The oracle (G) was implemented but not swept.
- **Feasible-set definition.** The feasible set is "C_gc baseline holds and class ≠ infeasible" (230 transitions); 70 of 300 were excluded. PD's own feasible count differs slightly (27 vs 26 failures between B and C).
- **The gc relocation logic is weak** (66.7 %), with failures in recontact. It does not bear on the hypothesis but limits §6.
- **Not done**:
  - hardware;
  - real Allegro actuator identification;
  - patch/rolling contact;
  - planner-in-the-loop;
  - multi-finger simultaneous releases (only single-finger);
  - object shapes other than a sphere.
- **Compute (measured, M-series laptop).** Allocation LP 0.66 ms; one opt step 0.71 ms; one 1.4 s Drake trial ≈ 0.5 s wall. The LP fits a 1 kHz loop but was run at 100 Hz for gc/opt.

## 10. Sensitivity

- **Mass, μ and effort** (B, 75 grasps): no feasible gc failures anywhere in the grid.
  - Transient grows with released force (ρ 0.72) and μ* (0.58); effort and μ alone have weak effects (|ρ| ≤ 0.22).
- **Controller rate** (100 Hz → 1 kHz): halves the transient; no success change.
- **Contact stiffness** (3e4 → 1e4): slows force rise 4 → 9 ms; gc 41/45 versus ffr 37/45; anticipation +1.
- **Actuator lag / delay / slew**: the only factor that produces gc failures in feasible transitions (§5). Failures appear at 10 ms and grow through 40 ms, consistent with τ_crit = 13–47 ms.
- **Safety factor 1.5 → 1.0**: gc 45 → 33/45 (allocation hugs the cone edge); ffr unaffected.
- **Squeeze** (PD): 0.5 → 2–3 mm fixes 14–18 of 26 PD failures.

## 11. Alternative directions, ranked

Ranked by evidence in *our* data, then novelty, depth, difficulty, hardware needs and IROS potential.

1. **Controller-aware execution validation of CI-MPC plans (a-posteriori check: will this plan's contact forces be realised?).**
   - Evidence: strong and repeated.
     - Here: λ^cmd ≠ λ^meas decides PD failures; controller choice outweighs anticipation under lag.
     - Earlier repo experiments: planned forces across 3–7 mm gaps; same-model execution confound.
   - Novelty: **threatened** by "Certified gradient-based contact-rich manipulation via smoothing-error reachable tubes" (RSS 2026), which bounds smoothed-vs-nonsmooth deviation with reachable sets. A paper must differ, for example via the low-level controller model and release/recontact events.
   - Difficulty: medium. Hardware: optional. IROS: possible if it predicts failures the RSS tubes miss.
2. **Correcting force-at-a-distance in the CQDC plan without losing gradients** (e.g. a gap-dependent force cap in the tracker, or a post-hoc projection λ^plan → E).
   - Evidence: earlier repo experiment only (exp. 06); not re-tested here.
   - Novelty: partial (contact trust region, arXiv 2505.02291, limits smoothing artefacts). Difficulty: medium. IROS: moderate.
3. **Robust reactive allocation under actuator lag/delay** (§5: gc collapses at 20 ms delay; ffr does not).
   - Evidence: strong in simulation, but lag/delay values are assumed, not identified.
   - Novelty: low (robust/passivity force control is mature). Needs hardware identification to matter.
4. **Recontact hand-off** (§6: gc recontact fails 20/60; PD 9/60).
   - Evidence: clear in simulation, but partly my implementation.
   - Novelty: low to moderate (impact-aware contact addition exists). Cheap to investigate.
5. **Contact discovery as the dominant limitation** (the repo's main 9-experiment study).
   - This study says nothing new about it: releases were prescribed here. Not ranked on this evidence.

No IROS title or abstract is proposed: none of these is justified by this study alone.

## 12. Earlier temporal-reachability results, re-checked (brief step 1)

Re-derived from `temporal_reachability/results/drake/*.json`. The conclusions there hold:
- **Recontact windows.** 82 of 85 statically infeasible releases recover only within ≤ 40 ms. The other 3 recover at 60 / 80 / 150 ms, each within 0.1 m/s² of static feasibility.
- **Robust windows.** 0 of 94 planar releases have a robust window ≥ 100 ms.
- **Max-log-volume box.** Keeps a median 24 % of the window.
- **One qualifier to TAKEAWAYS.md line 82.** "With 10 N·m, every single-finger release that drops under PD is held under ff" is true for 7 of 11 configurations. All 4 exceptions (μ 0.5, squeeze 0.5 mm) drop *before* any release: their four-finger baseline fails. Among configurations whose baseline holds, the statement is 7/7. The earlier report was not edited.

Both studies agree: **release timing and force-rate effects are fast (≤ 40 ms) relative to a 100 ms planner,
and what fails is the allocation or the plan, not the speed of redistribution.**
