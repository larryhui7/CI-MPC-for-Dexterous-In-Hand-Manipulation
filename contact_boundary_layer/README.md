# Correcting the Anitescu boundary layer in long-horizon CI-MPC

**Question.** qsim's CQDC model makes a fingertip that travels a few mm *above* the object push on it. The previous study (`../contact_discovery_diagnosis`) found 27–32 N on lifted tips of the oracle gaits. Can this be corrected without breaking contact discovery, sliding manipulation and MPC speed? Does a correction make CI-MPC find executable finger gaits?

**Short answer.**
- The mechanism is Anitescu's convex relaxation of Coulomb friction, which qsim's CQDC solves exactly. It is not the log barrier.
- The established correction removes the artificial force and makes plans executable as planned. This is the De Saxcé term solved as a fixed point of convex problems (Acary et al. 2011).
- It does **not** make DDP find more gaits.
- It **breaks** the 365° sliding rotation, except in the eligibility variant. That variant keeps the uncorrected model for touching tips, and it also finds no gaits.
- The closed-loop "failure" of the earlier V6 setup (2/16 gaits) is mostly not a failure. In closed loop the standard planner completes the relocation on 13/16 tasks **by sliding**.

Status: *proved* = derivation, *numerical* = measured here, *conjecture* = not established. Earlier results in other folders are untouched.

## Contents

| File | What |
|---|---|
| `literature_review.md` | Phase 1. Every citation was checked against the source or an index; the verdict table is at the end. |
| `derivation.md` | Phase 2/4. qsim source → Anitescu SOCP. Prop. 1 (activation) and Prop. 2 (force law), barrier force, candidates A–F. |
| `socp.py`, `toy.py` | NumPy/Clarabel re-implementation of qsim's solve, plus the planar benchmark |
| `benchmark.py` | Phase 3: planar sweeps (gap, tangential/normal travel, μ, h, κ, finger and grasp stiffness), phase grid, gradient accuracy |
| `allegro.py`, `validate_replica.py` | Replica of qsim's step on the Allegro hand, validated against the C++ step (hand error 1e-9, force error < 1e-3 N) |
| `allegro_boundary_layer.py`, `law_check.py` | Boundary layer on the 36 oracle gaits; test of the force law and the conjectured bound |
| `forward.py` | Candidate D: corrected forward model inside the repo's DDP (patched `ccp.step`); derivatives from qsim, or FD of the corrected model |
| `gradient_mismatch.py`, `robustness_check.py` | How wrong qsim's derivatives are for the corrected model; solver failure rates |
| `phase5_ddp.py` | Phase 5: 16 relocation tasks × variants × inits (oracle, zero, oracle-init, perturbed oracle, pinned gait) |
| `phase6_tasks.py` | Phase 6: Task B (365° rotation, closed loop in Drake), hinged rod, global h/κ/Kp knobs |
| `phase7_closed_loop.py`, `phase7_summary.py` | Phase 7: receding-horizon formulations R0–R6 in closed loop |
| `tests.py` | 7 unit tests (barrier derivatives, κ→∞ limit, Prop. 1, planar law, Signorini/dual cone at the fixed point, barrier formula, replica = qsim) |
| `generate_figures.py` | `figures/fig1–6` (png + pdf) |
| `results/` | Raw JSON and logs for every run |

Reproduce from this folder: `../.venv/bin/python <script>.py`. Each script is cached and resumable; delete `results/<name>` to rerun.

## 1. Mechanism (Phase 2; proved, validated)

**The constraint.** qsim's `ForwardLogIcecream` solves `min ½vᵀQv − τᵀv` subject to `(φ_i/(hμ_i) + J_n v/μ_i, J_t v) ∈ K` (Lorentz cone). That is

    φ + h·v_n ≥ μ h ‖v_t‖ ,

i.e. Anitescu's relaxation (`derivation.md` §1, from `quasistatic_simulator.cc` / `contact_jacobian_calculator.cc`).

**Prop. 1 (activation, exact).** Contact i carries force iff the solve without it violates its cone constraint.
- An *artificial* activation is the strip `0 ≤ φ + D_n < μ‖D_t‖`: the contact would not close, but it slides tangentially further than φ/μ in one step. D_n and D_t are the contact-free normal and tangential displacements in one step.
- Every artificial activation is sliding, with the force on the cone boundary.
- Agreement: 82/82 lifted Allegro steps.

**Prop. 2 (force).** `F_n = (μ‖D_t‖ − φ − D_n)_+ / (ŵᵀCŵ)`.
- Exact in the planar case: 5e-6 N against the SOCP.
- On the Allegro, the local-stiffness version has a median error of 5.6 %.
- The conjectured cheap *bound* using the finger compliance alone is **falsified**: it holds in 96 % of contacts, with the ratio ranging 0.32–1.89.

**Scaling.** The force grows with h·speed, μ, finger stiffness (planner Kp) and grasp stiffness. It is independent of κ as κ → ∞.

**The barrier (κ) is not the cause.**
- On lifted tips, the median force is 27.1 N at κ 100, 26.6 N at κ 3000 and 26.6 N with the exact SOCP.
- The barrier adds a separate, smaller force-at-a-distance, `2/(κφ)`: 0.83 N at 24 mm and κ 100.
- Raising κ per contact therefore cannot remove the boundary layer (candidate E, rejected analytically).

Figures: `fig1_planar_sweeps`, `fig2_consistency_boundary`, `fig3_allegro_boundary_layer`.

## 2. Corrections (Phase 4)

**Planar benchmark.** "Ref" is a 400-substep exact rollout, whose force is 0 everywhere except under genuine closing motion. At the nominal point (gap 10 mm, 13.6 mm/step):

| Model | Force (N) | Object-Jacobian error vs. ref (median) |
|---|---|---|
| CQDC κ100 | 9.85 | 5.77 |
| Exact SOCP | 7.2 | 7.08 |
| De Saxcé fixed point | 0 | 6e-8 |
| De Saxcé + κ100 | 1.25 (∝ 1/κ) | 0.22 |

Under genuine closing (D_n = −15 mm, ref 15.8 N end-of-step), the fixed point gives 25 N and the one-shot shift 10 N. Corrections are not exact when contact really closes within a step.

**Allegro oracle gaits.** 684 one-step comparisons against the Drake states:
- Lifted-tip force: 27 N → 3.3 N with the fixed point + κ100, and → 0 exact.
- Median rotation error on lifted steps: 1.38° → 0.23°.
- Open-loop replay of all 36 demos: the rotation error at the end falls from 3.8° to 0.7°.

| Candidate | Convex? | Differentiable? | Discovery kept? | Extra vars / inner solve | Derivatives | Stable at h 0.1? | Result |
|---|---|---|---|---|---|---|---|
| A. De Saxcé fixed point (Acary et al. 2011) | each iterate yes; the fixed point is not | nonsmooth at stick/slip and activation | yes; removes only the strip | s ∈ ℝ^{n_c}; 2–8 solves (κ), up to 31 exact; Anderson needed (Picard cycles) | no analytic ∂ in qsim; FD or implicit | yes | **removes the force; best fidelity** |
| B. Lagged / one-shot shift (Drake `kLagged` analogue) | yes | as CQDC | yes | none; 1 solve | as CQDC | yes | exact only if the free motion is the true motion; 10 vs. 15.8 N under closing |
| C. Adaptive sub-stepping | yes | yes | yes | n× solves | yes | n/a | dominated by A (strip shrinks ∝ 1/n; A removes it) |
| D. Corrected forward + CQDC backward | — | mismatched | — | as A | qsim's ∂: 27–30 % off on lifted steps | yes | see §3 |
| E. Per-contact adaptive κ | yes | yes | — | — | — | — | **cannot work**: force → law (6) as κ → ∞, not → 0 |
| F. Eligibility (shift only if φ > 1 mm at start) | each iterate yes | heuristic hybrid | yes | as A | as D | yes | same fidelity as A on lifted tips; keeps gliding for touching tips |

No candidate zeroes forces post hoc: every corrected step re-solves the coupled problem. None uses a prescribed contact schedule.

## 3. Optimization (Phase 5; numerical)

**Setup.**
- 16 relocation tasks (4 fingers × target shifts −25/+15/+25/+35°), N = 10, h = 0.1, 100 DDP iterations, repo objective.
- "t" = terminal posture weight ×100, which is V6 of the earlier study.
- Every plan is executed open loop in Drake with the repo contact controller.
- "Gait" = held + release + recontact + ≥ 15° contact shift + load.

| Model (forward / derivative) | Oracle plan executes as gait | DDP from zero | from oracle | from perturbed oracle | pinned → free | solve (median) |
|---|---|---|---|---|---|---|
| B0 qsim κ100 | 3 | 0 | 0 | 0 | 0 | 0.6 s |
| B0t | 3 | 0 | 1 | 0 | 0 | 1.2 s |
| B1t qsim κ3000 (V6) | 7 | **9** | 9 | 8 | 10 | 3.5 s |
| K0t qsim κ100, planner Kp 30 | 13 | **10** | 11 | 10 | 9 | 2.2 s |
| K1t qsim κ3000, Kp 30 | 14 | 9 | 10 | 10 | 9 | 4.5 s |
| F1t selective κ100 / qsim ∂ | **15** | 0 | 3 | 0 | 6 | 93 s |
| F2t De Saxcé exact / qsim ∂ | 13 | 0 | 9 | 0 | 9 | 20 s |
| F3t selective κ3000 / qsim ∂ | 12 | 5 | 10 | 0 | 9 | 65 s |
| F4t selective exact / qsim ∂ | 13 | 0 | 5 | 0 | 5 | 13 s |
| G3t selective κ3000 / FD ∂ of the same model | 12 | 7 | 10 | — | — | 470 s |
| G4t selective exact / FD ∂ | 13 | 0 | 0 | — | — | 102 s |

All counts are out of 16, except that 1–2 tasks are excluded when the oracle rollout itself fails. Full table, including the non-"t" rows: `results/phase5_log.txt`.

**Findings.**
1. **Fidelity, yes; discovery, no.** With the correction, the *same* oracle input sequence executes as a gait 12–15/16 times, against 3–7/16 under qsim. No corrected variant finds more gaits from zero than the uncorrected κ3000 baseline (9/16).
2. **The artifact is also a search aid.**
   - Every model drops the ball after a 0.03 rad perturbation of the oracle (≥ 39 mm deviation within the horizon).
   - Under qsim, DDP recovers: B1t 8/16 gaits from the perturbed start. The boundary-layer and barrier forces keep producing gradients when the fingers are a few mm off the ball.
   - Under the exact corrected model there are no such forces. DDP stalls at costs of 200–1100 (0/16 from zero or from the perturbed start).
3. **Derivative mismatch is real but not the bottleneck.**
   - qsim's ∂x⁺/∂u differs from the FD derivative of the corrected model by 27–30 % (relative Frobenius error, object rows) on lifted steps. On ordinary contact steps the difference is 0.2–27 %, depending on κ.
   - Consistent FD derivatives raise F3t from 5 to 7 gaits (G3t). They do not help the exact model (G4t 0/16), and they cost 100–500 s per solve.
4. **The cheapest effective knob is planner joint stiffness** (Kp 30 instead of 100; K0t 10/16 at qsim speed). Prop. 2 predicts this: the artificial force scales with finger stiffness. It is still a global knob with costs; see §4.
5. **Implementation confound.** My Python barrier solver fails more often than qsim at κ 3000 (60 perturbed grasps):
   - qsim 2 failures;
   - replica 7;
   - replica + selective shift 26;
   - replica + full shift 41;
   - exact solves 0 everywhere.

   The κ3000 corrected rows (F3, G3) are partly limited by this, not by the model.

Figure: `fig4_phase5_gaits`.

## 4. Baseline preservation (Phase 6; numerical, closed loop in Drake)

**Task B** = continuous 365° rotation of the sphere in 22 s, replanning every step, unmodified objective. **Rod** = horizontal rod on a vertical hinge, 80 steps, 362° commanded.

| Planner | Task A: gaits from zero (/16, "t" objective) | Task B: completes 365°? | Rod rotation (share of commanded) | Solve per replan |
|---|---|---|---|---|
| B0 qsim κ100 | 0 | **yes**, 365°, no fails | 163° (45 %) | 1.2 s (Task B) |
| H0 qsim κ100, h 0.05 (N 20, rescaled) | earlier study: 0–1/4 | **yes**, 365° | — | 1.6 s |
| B1 qsim κ3000 | 9 | no, dropped at 95° | 106° (29 %) | 0.7 s |
| H1 κ3000, h 0.05 | — | no, dropped | — | 1.2 s |
| K0 κ100, Kp 30 | 10 | no, dropped at 117° | — | 0.35 s |
| K1 κ3000, Kp 30 | 9 | no, dropped | — | 0.7 s |
| F1 selective κ100 | 0 | **yes**, 366°, no fails | 157° (43 %), 54 fails | 16 s |
| F2 De Saxcé exact | 0 | no, dropped at 164° | 170° (47 %), 52 fails | 1.4 s |
| F3 selective κ3000 | 5 | no, dropped; 115 fails | 117° (32 %), 57 fails | 3.2 s |
| F4 selective exact | 0 | no, dropped at 145°; 176 fails | 44° (12 %), 74 fails | 8.8 s |

Plan failures: sim.run falls back to the shifted previous plan.

**Every setting that finds Task A gaits from zero drops the ball in Task B.**
- No point on this frontier dominates B0 on both tasks.
- The correction does not escape the trade-off.
  - The full corrections (F2, F4, F3) lose the sliding rotation that qsim's "gliding" (the boundary layer itself) makes cheap to plan.
  - The eligibility variant F1 keeps Anitescu's model for touching tips and completes 365°, exactly as B0 does. It is 14× slower per replan and finds 0 Task A gaits from zero, so it preserves the baseline without improving on it.
- This matches the earlier finding that sphere rotation needs no gaits.
- The rod does not distinguish the models; corrected variants also fail to solve on most replans.

**Timing.** The Python replica takes 2.3 ms per step against qsim's 1.3 ms. The De Saxcé fixed point costs 2–8 solves with κ, or 1 ms exact on the Allegro (median 2 iterations, max 31).
- A full 100-iteration solve takes 13–93 s, against 0.6–3.5 s for qsim (Phase 5).
- A warm-start replan (20 iterations) takes 1.4–9 s, against 0.7–1.2 s (Task B).
- Most of the gap is Python, plus the fixed-point iterations inside each of the N·iters rollouts. A C++ implementation would remove the first factor only.

Figure: `fig5_pareto`.

## 5. Closed-loop diagnosis (Phase 7; numerical, model held fixed)

**Setup.** The V6 model (qsim κ3000, terminal ×100) and 16 relocation tasks, run for 15 MPC steps in Drake. Only the receding-horizon formulation changes.
- **Task done** = held + contact moved ≥ 50 % of the target azimuth change.
- **Gait** additionally needs a release and a recontact.

| Formulation | Held | Task done | by gait | by sliding | Tasks with any planned release | Plan fails |
|---|---|---|---|---|---|---|
| R0 receding (= V6) | 13 | **13** | 2 | 11 | 3 | 2 |
| R1 fixed absolute deadline | 7 | 7 | 0 | 7 | 8 | 4 |
| R2 shrinking horizon | 10 | 10 | 1 | 9 | 5 | 3 |
| R3 time-indexed reference (oracle timing) | 11 | 11 | **8** | 3 | 15 | 8 |
| R4 running progress cost | 3 | 3 | 1 | 2 | 11 | 25 |
| R5 terminal-only | 15 | **15** | 2 | 13 | 2 | 4 |
| R6 commitment to previous plan | 10 | 10 | **8** | 2 | 16 | 17 |
| K0t R0 / R3 / R6 | 9 / 8 / 2 | 9 / 8 / 2 | 1 / 4 / 1 | 8 / 4 / 1 | 6 / 8 / 12 | 9 / 0 / 0 |
| F2t (De Saxcé exact) R0 / R3 / R6 | 0 / 0 / 0 | 0 / 0 / 0 | 0 | 0 | 16 / 16 / 16 | 23 / 21 / 23 |

**Findings.**
- **Closed-loop "2/16" is not a task failure.** The standard receding horizon moves the contact to median 96 % of the target and holds the ball on 13/16 tasks. It slides the fingertip there instead of lifting it: in all 11 sliding completions the Drake fingertip gap never exceeds 0.2 mm.
- **Only 3/16 tasks ever contain a planned release.** Open loop, the same model and objective plan a gait 9/16 times from zero.
  - *Hypothesis, not tested separately:* each 0.1 s replan sees the finger already partway along after sliding, so continuing to slide is cheaper.
  - The iteration budget also differs: 20 warm-started iterations per replan, against 100 from zero open loop.
- **Gaits appear when the formulation forces the release.** A time-indexed reference (which leaks the oracle's timing) or commitment to the previous plan gives 8/16 gaits. Task completion drops (11 and 10), and there are more plan failures.
- **Deadline and progress costs hurt.** They push hard on the remaining travel and drop the ball.
- **The physics-free objective changes alone move the gait count 0 → 8/16.** Under the brief's rule, closed-loop gait gains are not attributed to the contact model. The corrected model in closed loop (F2t row) does not help either: it plans a release in every task, but drops the ball in 13–15/16 tasks in all three formulations. The solve takes 10–15 s per replan (Python) and fails on 21–23 replans, compared with 2–17 replans for qsim.

Figure: `fig6_closed_loop`.

## 6. Answers to the brief's ten questions

1. **Exact mechanism?** Anitescu's cone relaxation `φ + h v_n ≥ μh‖v_t‖`, which qsim solves exactly. A separated contact is activated iff it would slide further than φ/μ in one step without it (Prop. 1). The force follows Prop. 2. The κ barrier only adds `2/(κφ)` on top. *Proved; validated on 82/82 Allegro steps.*
2. **Closest existing solutions?** De Saxcé's bipotential correction solved as a fixed point of convex SOCPs (De Saxcé & Feng 1991/98; Acary et al. ZAMM 2011). Drake's `kLagged` / SAP "no gliding" lagged normal impulse (Castro, Han & Masterjohn). Le Lidec et al. (2023) state that the De Saxcé correction "was ignored" in CCP-based simulators. See `literature_review.md`.
3. **Simplest effective correction?** For model fidelity: the De Saxcé fixed point with Anderson acceleration (exact; 2 iterations median). For finding Task A gaits: lowering planner joint stiffness, which is not a correction and costs Task B.
4. **Do existing methods already solve it?** For simulation fidelity, yes. The fixed point is established. Its application to CQDC-based CI-MPC was not found in the literature, but it is a direct transfer.
5. **Is a new algorithm necessary?** No, not for the boundary layer itself. Using the corrected model for *planning* exposes optimization problems: nonsmoothness, loss of guiding gradients, and slow nested solves. These are not solved here, and they are not specific to the boundary layer.
6. **Is the bound nontrivial?** No. Prop. 1/2 are elementary KKT consequences. The cheap finger-compliance bound conjectured from them is false (ratio up to 1.89).
7. **Does it persist in Drake?** Not in Drake's simulator. The Drake rollouts used as reference give ≈ 0 force on lifted tips, and SAP's `kLagged` avoids gliding by construction. It persists in qsim/CQDC, which is the planner's model.
8. **Are sliding and discovery preserved?**
   - Sliding: only with the eligibility rule (F1 completes 365°, as B0 does). Every full correction drops the ball in Task B.
   - Discovery from zero: no. 0–7/16 gaits, against 9/16 for the κ3000 baseline. The artifact is partly what makes discovery and sliding cheap.
9. **MPC overhead?** 4–30× per replan in this Python implementation (§4). At least the fixed-point factor (2–8×) would remain in C++, plus derivatives if consistent ones are wanted.
10. **Does this support an IROS paper on a new correction?** **No.** The mechanism and the fix are established. The fix does not improve the planner's closed-loop task performance on either task, and the effect it does have (plan fidelity) does not survive into task success. Defensible contributions would be:
    - a negative/diagnostic workshop result: "the Anitescu layer is a modelling error *and* a search aid in CQDC planning";
    - the closed-loop finding that sliding, not gaiting, is what the standard MPC does.

    Neither is a new correction.
