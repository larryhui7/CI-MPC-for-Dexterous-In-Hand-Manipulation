# Research assessment: why CI-MPC does not discover executable finger gaits

Status labels used below:

- **[E]**: an empirical result in this reproduction, with n stated.
- **[N]**: a numerical check of a specific model, not a proof.
- **[L]**: established in the literature (see `literature_review.md`).
- **[C]**: a conjecture.

All numbers come from `results/*.json` and the logs next to them.

## 1. Verdict

**First: on the repo's actual benchmark, the free-sphere z-rotation, nothing fails.**

- The unmodified CI-MPC turns the ball 365° in Drake with zero releases and no drop.
- It does this by *sliding* its fingertips over the ball: each fingertip's contact location on the ball moves about 360° (§4).
- So the planner does not "fail to discover" gaits on a task that needs them. The task does not need them (H9). A sticking-contact rotation would be limited to 42°, but sliding removes that limit.

**On a task that asks for a relocation (Task A),** the absence of gaits is **not** due to initialization, local minima, gradient quality or the DDP solver. It has three causes that act together:

1. **The original objective gives no reason to change contact.** [E]
   - Under the repo's objective (object tracking, plus posture to the start configuration, plus effort), every relocation raises the cost.
   - Across 128 solves from 10 initialization classes, including 26 that start from executable gaits, the solver returns the hold solution, J ∈ [0.022, 0.027].
   - For rotation, the contact *location* must change (by sliding or by release) only beyond the fixed-contact limit: 42° about +z with the ball centre fixed, 56° allowing ±10 mm of centre motion [N].
   - That is 2.5 to 3.4 s of the 0.29 rad/s reference, while the horizon is 1 s.
2. **The planning model makes executable gaits expensive and hovering cheap.** [E] Even when the objective rewards relocation (O1), the oracle gait costs 36–225× the optimum at the baseline (κ 100, h 0.1). Two model artifacts cause this, and both are known [L]:
   - **(a) The Anitescu boundary layer.**
     - In the convex relaxation, a fingertip that is *separated* from the ball but moves tangentially still pushes it: the force is zero only when gap ≳ μ × tangential travel per step.
     - At h = 0.1 s a 25° fingertip traverse is 10–14 mm per step. With a 10 mm clearance this gives 42 N on the ball (index, μ 1) in the **unsmoothed** SOCP.
     - In the oracle's own qsim rollout the lifted finger carries 24–56 N while "in the air" (median over 4 fingers: 42 N at κ 100; 32 N at κ 3000).
     - This rotates the predicted ball by 2–8°, and C_quat is 88–94 % of the oracle's cost.
     - It shrinks as h → 0: at h = 0.05 the median force falls to 8 N (κ 100) and 0.3 N (κ 3000).
   - **(b) Log-barrier force at a distance.** κ 100 transmits 3.1 N at 10 mm and still 0.83 N at the 25 mm detection cutoff, so a physical release (< 0.5 N) is not representable within 25 mm. κ 3000 reaches 0.5 N at 2 mm.
3. **The objective never rewards recontact.** [E]
   - Once (a) and (b) are removed (κ 3000, h ≤ 0.05), the oracle and the "pinned gait" execute in Drake in 4/4 cases.
   - The optimum still lifts only 4–5 mm and often stays off the ball. Three fingers hold the ball, so a load-bearing return of the fourth finger is worth nothing to C_o + C_r + C_u (terminal posture weight 0.1).
   - In Drake this optimum releases but does not recontact (index and middle, κ 3000).

**Cheapest correction tested** (`closed_loop_evaluation.py`, 16 tasks, DDP from zero inputs, nothing oracle-derived). Drake-executed gaits, open loop:

| variant | Drake gaits |
|---|---|
| V0 baseline | **0/16** |
| V1 κ 3000 | 2/16 |
| V2 h 0.05 | 0/16 |
| V3 κ + h | 5/16 |
| V4 κ + h + terminal posture ×100 | **9/16** |
| V5 terminal ×100 alone | 0/16 (but 13/16 *in qsim*) |
| V6 κ 3000 + terminal ×100, h 0.1 | **9/16** |

- The two necessary ingredients are a **κ large enough that a lifted finger carries no force** and an **objective that asks for the finger back on the ball** (H10).
- Halving h helps without the terminal term (2 → 5/16) but adds nothing once the term is present (9 vs 9).
- The thumb accounts for the remaining failures: it is never held, in any variant. The repo's contact controller cannot hold the ball while the thumb is off, even for the oracle's own plan (H8).
- **Closed loop** (re-planning every step in Drake): V0 0/16, V6 only **2/16** (13 held, 2 plan failures).
  - Receding the horizon loses most of the open-loop gain.
  - Our conjecture [C] is that a recontact demanded only at the horizon's end recedes with it, so it is postponed.

**Research-novelty assessment.** The artifacts, and the knobs that remove them, are established [L]. What is not in the papers we read is a measurement:

- the boundary layer is *large*, not "mild", at the step size used for hand CI-MPC;
- it is the dominant reason an executable gait is dispreferred;
- it requires either gap ≥ μ × per-step travel or h ≈ 0.05.

This is a narrow, potentially novel **empirical finding**. It is not a new algorithm or theory, and we do not consider it a sufficient IROS contribution on its own (§6).

## 2. What each experiment showed

| Exp | Result (n) |
|---|---|
| 0 / C | Fixed-contact rotation limit: 42° (+z), 54° (−z); 56° / 74° with ±10 mm centre freedom. Limited by thumb / middle reach [N]. |
| 1a | 36/36 scripted Drake relocations succeed: release about 30 ms after lift; recontact 9–15 N; ball deviation ≤ 0.4 mm; shift about 25°. |
| 1b | None of 6 demo→input conversions makes qsim release a finger (F < 0.5 N), as Exp 6 predicts. Inverse TO tracks the demo best (0.84 mm, 0.9°) but keeps 6.4 N (median) on the lifted finger. The *absolute-target* conversion U_abs reproduces the gait kinematics in qsim (ball drift 1.5–3.9 mm, 2.9–8.6°) and in Drake with plain PD. |
| 2 | Drake replay of U_abs: gait in 4/4. qsim rollout of U_abs: gait in 3/4 (ring shift 12.7°). **One DDP iteration** from the oracle loses the gait (it 1 for index, middle, thumb) under both O0 and O1. The full solve converges to the zero-init optimum (to 3 decimals). |
| 3 | κ 100: **0/128** qsim gaits, 0/128 Drake gaits, over 10 initialization classes (incl. oracle, oracle+noise, timings, destinations, heuristic, multistart). Under O1 every solve lands at J 0.057–0.23, the hover basin. κ 3000, O1: 59/105 qsim, 29/105 Drake gaits. Zero init already gives 1/4, and the oracle init is no better (1/4). Initialization has no measurable effect at either κ. 62 solver failures are reported per group. |
| 4 | Oracle J (O1) = 2.6 / 2.5 / 14.6 / 7.3 (index / middle / ring / thumb); 88–94 % of it is C_quat. The DDP optimum is 0.06–0.20. Pinned gait (finger forced along the oracle path, other 12 joints optimised) = 0.21–0.51: compensation removes the C_quat penalty, and what remains is C_u + C_pos (lift effort, push). Reweighting w_u ×0.1, w_r ×10, terminal-only posture never makes the gait the cheapest. Spearman(J_qsim, J_Drake) = +0.41 (κ 100), +0.59 (κ 3000), n = 36. |
| 5 | In the scripted family, J at Δaz 25° *falls* with lift height (8.6 at 0 mm → 1.9 at 20 mm, index, κ 100): more clearance means less boundary-layer push. Sliding relocation (0 mm) is the most expensive and drops in Drake. The DDP optimum lies outside this family (other fingers compensate). Interpolating opt → oracle increases J monotonically at κ 100; at κ 3000 there is a small barrier (1.51 at α 0.7 vs 1.27 at α 1, index). |
| 6 | Contact gradients are accurate (FD rel. error 2–6e-3; predicted/realised displacement cosine 0.99–1.00) and do not depend on h. Force floor at κ 100: 16.6 / 3.06 / 0.83 N at 0 / 10 / 24.9 mm, 0 beyond 25 mm (cliff). Detection tolerance 50 mm adds artificial force (2.7 N at 30 mm). |
| 7 | κ 100 → 10 000: residual Σ max(φ,0)·λ 1.18 → 0.05 N m; share of support by separated contacts 85 % → 1.1 %; exact-SOCP replay deviation 4.2° → 0.5°; Drake release 1/4 → 4/4; Drake gait at most 2/4; held falls to 1/4 at κ 10 000. Continuation = direct solve. **Anitescu test**: separated tip force ≈ 0 iff gap > μ·Δt_tangential, in exact, κ 3000 and κ 100 alike (fig2). |
| 8 | Median force on the oracle's lifted finger: 42 → 8 → 7 → 5 → 3 N (κ 100) and 32 → 0.31 → 0.16 → 0.15 → 0.15 N (κ 3000) for h 0.1 → 0.01. At κ 3000, h ≤ 0.05: oracle and pinned gaits execute in Drake in 4/4, but DDP from zero still prefers no lift (J_zero 0.04 < J_pinned 0.12). κ 100 with h ≤ 0.02 is unusable: the qsim oracle rollout rotates the ball 28–151°, and 0/4 plans are held at h 0.01. |
| 9 | Box-DDP's first step from the oracle removes most of C_quat (index 2.36 → 1.00) by changing the traverse, and the qsim gait disappears at that step. **An independent optimiser (L-BFGS-B, exact adjoint gradient, FD-checked) never finds a lower cost than DDP**: within 0.01 of DDP in 13/16 runs; higher in 3 (ring κ 3000 from either start, 0.053–0.067 vs 0.042; thumb κ 3000 from the oracle stuck at 2.64 after a failed line search). Like DDP's, its solutions are mostly non-gaits: 3 of 16 are Drake gaits (index κ 3000 from zero, ring κ 3000 from the oracle, thumb κ 100 from zero), against 1 of 8 final DDP solutions (ring κ 3000). The preferred solution is a property of the problem, not of DDP. |
| 10 | See §4. |
| corr. | 0 / 2 / 0 / 5 / **9** / 0 / **9** of 16 Drake gaits, open loop, for V0 baseline / V1 κ / V2 h / V3 κ+h / V4 κ+h+term / V5 term / V6 κ+term. Closed loop: V0 0/16, V6 2/16. |

## 3. Ranked causal diagnosis (H1–H10)

The effect sizes are on Task A unless stated otherwise. In the novelty column, "est." means established.

| rank | hypothesis | supporting evidence | contradicting evidence | controlled experiment | effect size | confidence | fixing it improves Drake? | novelty |
|---|---|---|---|---|---|---|---|---|
| 1 | **H10 multiple interacting** | κ plus terminal term give 9/16 (with or without h halving); single fixes give 0–2/16. V5 (objective only) gives 13 qsim gaits, 0 in Drake. | Closed loop keeps only 2/16 | 7 variants (corr.) | open loop 0 → 9/16; closed loop 0 → 2/16 | high | yes open loop, weakly closed loop | low (est. knobs) |
| 2 | **H9 task formulation / H4 objective** | Sliding CI-MPC reaches 365° in Drake with 0 releases, so the benchmark does not need gaits. O0 never relocates (0/128). Recontact is unrewarded: the κ 3000 optimum releases without recontact. | With relocation demanded (O1) and model fixed, DDP finds gaits 5/16 without a terminal term | O0 vs O1, terminal ×100 | 5 → 9/16 (V3 → V4) | high | yes, together with the model fix | low |
| 3 | **H5 model mismatch (Anitescu boundary layer)** | Separated tip pushes with tens of N in the exact SOCP; dominates oracle cost; DDP's first step removes the gait to remove the push | Once recontact is rewarded, DDP finds *slow, low* gaits that avoid the push even at h 0.1 (V6 = V4) | anitescu_test, h sweep | oracle F_sep 32 → 0.3 N and oracle J 1.27 → 0.79 (κ 3000, h 0.1 → 0.05); discovery 2 → 5/16 without term, 9 → 9 with | high (mechanism); medium (as a cause of discovery failure) | partly | low–moderate (the magnitude is the finding) |
| 4 | **H3 smoothing (κ)** | Force floor 0.8–3 N within 25 mm; release unrepresentable; κ 3000 → Drake releases 32 → 104 / 105 | Larger κ alone gives ≤ 2/16 gaits; held drops at κ 1e4 | κ sweep, init study | Drake gait 0/128 → 29/105 | high | partly | low (est.) |
| 5 | **H6 discretization** | Same as H5: h is the boundary-layer knob | κ 100 plus small h is worse (unstable qsim drift) | h sweep with rescaling | see H5 | high (coupled to H5) | yes, with κ ≥ 3000 | low (Pang 2023 names it) |
| 6 | **H8 execution mismatch** | Thumb relocations not held by the repo contact controller even for the oracle plan; cmd-only replay drops the ball (96 mm) | Index/middle/ring oracle plans execute (Exp 2 B, 4) | same plans, ffr vs contact ctrl | thumb 0/4 in every variant | high (for thumb) | would be needed for thumb | low |
| 7 | H1 initialization / local minima | — | 10 init classes, 128 + 105 solves: same basin; oracle is not a local minimum (lost at iteration 1); L-BFGS-B agrees | init study, DDP vs L-BFGS-B | ≈ 0 | high (rejected) | no | — |
| 8 | H2 gradient locality | Gradients vanish beyond 25 mm (cliff) | Gait needs no nonlocal jump: the path opt → oracle is monotone at κ 100 | Exp 5, 6 | small | medium (rejected as primary) | no | — |
| 9 | H7 numerical optimization | 62 qsim solver failures, mostly at κ 3000 | Derivatives correct (FD); DDP = L-BFGS-B optimum | Exp 6, 9 | ≈ 0 on outcome | high (rejected) | no | — |
| 10 | H2/H6 control parameterization (relative targets, u_max) | u_max 0.2 rad splits the traverse into 2–4 steps; relative targets cannot hold a squeeze open loop | U_abs reproduces the demo in qsim and Drake: the parameterization *can* represent gaits | Exp 1b, 2 | — | high (rejected as cause) | no | — |

## 4. Experiment 10: long rotations (unmodified CI-MPC)

Setup: 22 s closed loop with the repo's free-sphere objective (ω_ref 0.29 rad/s, 365° commanded, unwrapped yaw). Results are from `task_definitions.py`, one run per row; these are deterministic simulations, so there are no seeds.

| plant (planner) | rotation | t to 90 / 180 / 360° | release events (I/M/R/T) | contact location shift on ball | min joint margin | dropped |
|---|---|---|---|---|---|---|
| qsim (κ 100) | **365.5°** | 5.5 / 10.9 / 21.7 s | 0/0/0/0 | −364/−356/−358/−357° | 0.19 | no |
| exact CQDC plant (κ 100 planner) | 365.3° | 5.4 / 10.9 / 21.7 s | 2/16/13/14 | −354/−365/−346/−368° | 0.19 | no |
| **Drake, contact controller (κ 100)** | **365.4°** | 5.5 / 10.8 / 21.6 s | **0/0/0/0** | −356/−357/−341/−361° | 0.19 | **no** (pos dev ≤ 2.9 mm) |
| Drake, OSC (κ 100) | 398° (max 408°) | 5.4 / 10.9 / 20.7 s | 2/1/1/1 | −321/−387/−450/−598° | 0.002 | yes, late (after 20 s) |
| qsim (κ 3000 planner) | 365.5° | 5.5 / 10.9 / 21.7 s | 0/0/1/1 | −315/−230/−320/−356° | −0.26 (limit exceeded) | no |
| Drake, contact controller (κ 3000 planner) | max 94.6°, then spins/drops | 2.2 / – / – s | 3/3/3/1 | — | 0.00 | **yes** |

**What this shows.**

- **[E] On the repo's benchmark, contact discovery is not necessary.** The unmodified CI-MPC turns the free sphere a full 365° in Drake.
  - It uses no finger release and stays far from the joint limits (margin ≥ 0.19).
  - Every fingertip slides over the ball by about one full turn: the object-frame contact azimuth changes by about 360° while the fingertips stay roughly fixed in the world.
  - The 42° fixed-contact limit (Task C) is a limit for *sticking* contacts only. With μ = 1 and a sphere, sliding contact is enough for unbounded z-rotation.
- **Releases** therefore appear only as model artifacts (exact plant: release events, still 365°) or controller artifacts (OSC). They are not useful contact changes.
- **[E] The Task A correction is harmful here.** A κ 3000 planner, executed in Drake, loses the ball after about 95° (one plan failure, then the ball spins away). At κ 100 the same task succeeds.
  - So "make releases representable" trades away the robustness that force-at-a-distance gives the sliding/rolling strategy.
  - The correction must not be adopted globally.
- **Not done.** Scripted gaiting and oracle-initialized CI-MPC for 360° rotation were not built (no rotation-gait oracle exists), and neither was random multistart on the rotation task. Because sliding already reaches 365°, a gait baseline could at best match the rotation; it could only win on other measures (slip, wear, non-spherical objects). Those were not measured.
- **Implication.** Finger gaits can be *necessary* only on tasks where sliding cannot work, e.g. non-spherical objects, low friction, rotation axes the fingertips cannot slide around, or joint-limited reorientation. None of these is in the repo's benchmark. Showing "discovery failure" requires such a task first [C].

## 5. Answers to Q1–Q10

1. **Can the existing CI-MPC formulation represent successful finger gaits?** Yes [E].
   - The absolute-target input sequence U_abs is within the box limits.
   - It reproduces the demo kinematics in qsim and executes as a gait in Drake with plain PD (4/4, Exp. 2 B).
2. **Can the existing qsim dynamics reproduce them?** Kinematically yes (3/4); physically no at the baseline.
   - In qsim the lifted finger keeps pushing with 15–56 N (boundary layer plus κ floor), and the ball is predicted to rotate 2–8°.
   - At κ 3000 and h ≤ 0.05 the push falls to ≈ 0.2 N and the prediction matches Drake.
3. **Does the objective prefer them?** No, under any model or weighting tested [E].
   - O0 never does.
   - Under O1 the hover / short-lift optimum is 2.5–5× cheaper than the pinned gait and 15–225× cheaper than the oracle.
   - Recontact is unrewarded unless the terminal posture weight is raised.
4. **Does Box-DDP preserve them?** No: the first iteration from the oracle destroys the qsim gait (κ 100). That step is a legitimate descent step of the specified problem, not a solver defect: L-BFGS-B goes to the same place.
5. **Can Box-DDP discover them autonomously?**
   - Baseline: 0/16 (Drake).
   - With κ 3000 and terminal posture ×100: 9/16 from zero inputs, open loop. The 7 failures are 4 thumb tasks, which the controller cannot hold, and 3 ring tasks.
   - In closed-loop MPC: 2/16.
6. **Are contact gradients physically informative?** They are accurate derivatives of the model (FD error ≤ 6e-3). They inform about the *model's* physics, and that physics includes the two artifacts.
7. **Does smoothing distort the optimizer's preferred solution?** Yes.
   - At κ 100 the preferred relocation hovers 5–6 mm off the ball and carries 8–13 N (85 % of its support from separated contacts); Drake executes it as sliding.
   - At κ ≥ 1000 the preferred solution releases physically.
   - The Anitescu boundary layer distorts the solution independently of κ.
8. **Does the low-level controller execute valid plans?**
   - Index, middle and ring: yes.
   - Thumb: no, not even the oracle plan, while the AFR force-feedforward controller executes the same relocation (Exp. 1a).
   - Command-only PD replay of optimised plans drops the ball, because the planned squeeze is too weak without force feedforward.
9. **Cheapest effective correction?**
   - κ ≥ 3000 together with h = 0.05 (stage weights × h/0.1, W_u × 0.1/h, u_max × h/0.1) together with a terminal posture weight ×100: 0 → 9/16 Drake gaits.
   - The cheaper equivalent is V6 (κ 3000 with terminal ×100 at h 0.1): 9/16, median solve 3.2 s vs 0.7 s for the baseline (from zero, ≤ 100 iterations). V4 takes 8.9 s.
   - **Closed loop, the gain mostly disappears (2/16).** So the cheapest *effective* closed-loop correction has not been found.
   - **On the rotation benchmark this correction is harmful**: the κ 3000 planner drops the ball in Drake after about 95°, while the κ 100 baseline completes 365° (§4). It is a diagnostic, not a recommended setting.
10. **Strongest IROS direction supported by the data?** See §6.
    - There is no defensible algorithmic contribution yet.
    - The free-sphere benchmark cannot show that gaits are needed, since sliding achieves 365°.
    - The strongest *findings* are:
      - (a) the quantified boundary-layer effect;
      - (b) the three-way interaction on Task A;
      - (c) the fact that the Task A fix (κ 3000) breaks the rotation task in Drake.

## 6. Paper proposal: assessment

We do **not** think there is a defensible IROS 2027 contribution in what has been established so far:

- the mechanisms are known [L];
- the correction combines named knobs;
- the main remaining failure (thumb) is a controller limitation.

A paper would need one of the following:

- **(i)** A model-level fix that removes the boundary-layer error *at h = 0.1*, for example a non-convex Coulomb projection used only in the forward rollout while CQDC gradients are kept for the backward pass. It would then need to show that DDP discovers gaits at the original computational cost (the 8.9 s solve is too slow for 10 Hz MPC). This is "separating optimization gradients from physical forward evaluation" (brief §15). It is not implemented here.
- **(ii)** A long-horizon objective (a value of future grasp capability or joint-limit margin) that makes rotation beyond 42° *require* a gait inside a 1 s horizon, with a Drake success-rate improvement over sliding/rolling CI-MPC on 180–360° rotations.

Neither has been tested. Writing a title, contributions or a formulation for them now would be speculation [C].

If either is pursued, the reviewer objections to expect are:

- "use a smaller h": this is our own V3;
- "use sampling / TrajectoTree / C3+sampling": init is shown not to matter here, but this would need to be redone on the rotation task;
- "Drake point contact is not hardware";
- "the thumb failure is your controller".

Hardware: an Allegro hand with fingertip sensing would be needed to show that the boundary-layer-free plans execute. Nothing here required hardware.

## 7. Implementation differences from Jiang et al. (audited, not judged)

- **Object.** The repo uses a free 1 kg sphere and a "free" objective (quaternion + position tracking). The paper's tasks are reorientations, and these may not require gaits within the tested horizons.
- **Physical plant.** Drake point contact (3e4 N/m) stands in for hardware. The low-level controllers and gains are the repo's (experiment 05 tuning), not the paper's.
- **Hand gravity.** qsim applies no hand gravity (checked: 2e-4 rad drift); Drake compensates it.
- **Detection tolerance.** The 25 mm contact detection tolerance creates a force cliff at 25 mm (Exp. 6). Whether the paper used the same value was not verified.
- **Conclusion.** None of these differences is shown to explain the failure. The two model artifacts are properties of CQDC at h = 0.1 and κ = 100, and the objective structure is the paper's Eqs. 3–5 as implemented in `core/mpc.py`.
