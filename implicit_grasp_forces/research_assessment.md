# Research assessment — does contact relaxation implicitly generate useful internal grasp forces?

Status labels: **[proven]** mathematical argument; **[measured]** large-sample simulation result with CIs;
**[numerical]** small-sample / single-configuration simulation; **[conjecture]**; **[untested]**.
All results: Allegro hand in Drake (point contact 3e4 N/m, 1 kHz, PT controller 100 Hz), open-loop execution of
1-s plans plus 0.5-s hold, no replanning, no delays, no hardware. CIs = cluster bootstrap over instances (95 %).

## Verdict (short)

**Yes, mechanistically — and that is the whole story, which is also why it is a modest paper.**
The Anitescu / log-barrier relaxation (M_L, κ = 100) plans a large internal squeeze through the planning gaps
(force at a distance, F ≈ C / (κ h gap), C ≈ 0.29). The PT executor feeds the planned force forward as Jᵀλ, closes
the 1-mm planning gaps and realises that squeeze almost one-to-one in Drake. That squeeze — not M_L's net wrench, not
its predicted motion — is what makes M_L plans hold a free object under gravity; the exact model (M_H) plans
too little of it. A single tuned constant squeeze added to the exact model recovers most of the effect.
Prior findings checked against the data here: the original CR / PT_L / PT_H Drake results are reproduced by the
new executor (PT_L bit-identical on all 1,087 candidates; PT_H 100 % success agreement, J within the M_H solver
tolerance); the Free M_H / PT_H failure (0 % rotation) and the large M_L artificial force (here 30–60 N planned
internal force, 53–58 N of it on tips with planned gap > 1 mm) are confirmed; reactive min-force allocation is again
weak (0.16–0.26). The multifidelity rank correlations (CR M_L −0.21 / M_H +0.55 etc.), the 132–190 lost
finger-steps, the De Saxcé ≈ 0 and 365° sliding results were **not recomputed** here (taken from the earlier
studies' result files, which this study did not modify).

## Gates (Gates 1–4 prioritised; evaluated by `evaluate.py`, `results/evaluation.txt`)

| gate | result |
|---|---|
| G1 the force reference, not the motion reference, explains PT_L vs PT_H (Free) | **PASS** — force main effect +0.48 [+0.44, +0.51] (rotation), +0.30 [+0.20, +0.40] (relocation); motion −0.03 / +0.00 |
| G2 removing M_L's internal force with its net wrench kept destroys success | **PASS** — −0.48 [−0.56, −0.41] rotation, −0.48 [−0.59, −0.35] relocation (to 0 %) |
| G3 adding M_L's internal force to M_H's plan restores success | **PASS** — +0.50 [+0.42, +0.57], +0.34 [+0.22, +0.45] |
| G4 the *planned* internal force beats a constant squeeze | **weak PASS** — 10 N squeeze −0.09 [−0.18, 0.00] / −0.08 [−0.17, −0.00]; magnitude-matched squeeze −0.07 / −0.13; but on held-out tuning (Phase 8) a tuned squeeze is within CI of PT_L |
| G5 mechanism holds on a non-spherical free object | PASS (numerical, 18 tasks): zero internal force drops the rod 100 %; 10 N squeeze 67 % at every mass |
| G6 internal force is set by κ as predicted | PASS: fixed command ∝ κ^−1 (closed form within 24 %); after re-planning ∝ ≈ κ^−0.25 (DDP partly compensates with commanded penetration), 55 → 13 N for κ 30 → 10⁴ |
| G7 gravity is why the internal force matters, not where it comes from | PASS: at g = 0 M_L still plans 29 N; M_H, CR and zero-force cells start working (D 0.42 / 0.88) |
| G8 the effect survives realistic actuator limits | **FAIL**: at 0.7 N m, PT with M_L forces drops to 0.24 / 0.00 success; constant squeeze 0.57 / 0.32 |

## Answers to the ten questions

**1. Does the relaxation generate internal forces?** **[proven + measured]** Yes. The barrier's stationarity
condition is the central path λ_i s_i = c/κ: a contact at gap s carries λ ≈ c/(κ s). Fitted on the planning model:
log F = −0.91 log gap − 0.99 log κ + 0.01 log K_p (CIs ±0.02, R² 0.97). For the repo's initial grasp (every tip
1.0 mm from the ball) a pure hold command already gives 51 N of squeeze at κ = 100 (117 / 22 / 8 / 3 N at κ =
30 / 300 / 1000 / 3000), and the 1D closed form f* = C/(κ h s*), s* = ½(δ + √(δ² + 4C nᵀJJᵀn/(κ h K_p)))
predicts it within 24 % with no fitted parameter beyond C. 97–98 % of the force difference λ_L − λ_H on Free
tasks lies in the grasp-matrix null space (r_int 0.976 rotation, 0.981 relocation; 0.82 RotZ).

**2. Is that internal force what makes M_L plans executable?** **[measured]** Yes on free objects under
gravity. Crossed execution of 1,087 candidates (same command sequence, models' own motion and force references,
identical controller): M_H motion + M_L force succeeds as often as PT_L (C − A +0.05 [+0.01, +0.11] rotation,
−0.03 relocation); M_L motion + M_H force fails (−0.45, −0.33). Independently optimised κ = 3000 plans (15–19 N
internal force) drop the ball 83 % / 44 % with their own force and 0 % with M_L's force on the same motion.

**3. Net wrench or internal force?** **[measured]** Internal. λ_w alone (β = 0) gives 0 % success on every Free
candidate. Wrench-preserving redistribution of M_L's force onto the measured contacts (internal part dropped)
drops 83–100 %. The β curve rises monotonically to β = 1 and *falls* beyond (Fig. 3).

**4. Does M_L's predicted motion matter?** **[measured]** No (motion main effect −0.03 [−0.05, −0.00] rotation,
+0.00 relocation). M_H's motion with M_L's force is as good; M_H's motion with a 10 N squeeze is as good as PT_L
(SH − A −0.06 [−0.16, +0.03], −0.01 [−0.08, +0.05]).

**5. Is the "force on separated tips closes the gap" mechanism (H6) necessary?** **[measured]** It is the
*delivery* mechanism, not the cause. Force only on separated tips: 0 % everywhere. Force only on established
contacts: unchanged for thresholds ≥ 1 mm (Free), i.e. the planning gaps of ≈ 1 mm must be closed. Replacing the
separated-tip force by an approach motion of the joint reference (Mapp) is equivalent (−0.005). In RotZ, where
most fingers are separated, the planned separated-tip force is the approach (masks < 0.5 mm: ≈ 0 %), and an
approach motion again replaces it.

**6. Where does the bias come from?** **[proven + measured]** The barrier weight κ, the clearance δ and the
finger stiffness K_p / nᵀJJᵀn — not gravity, mass or friction. Re-planned sweeps: planned internal force
55 / 38 / 28 / 20 / 15 / 13 N for κ = 30 … 10⁴ (rotation), and Drake drops rise 0 → 0.08 → 0.33 → 0.83 → 1.00 for
κ ≥ 300. K_p 50 → 400: 29 → 71 N. Mass 0.1 → 1 kg: 28 → 38 N (nearly flat: the squeeze is not sized to the load).
g = 0: 29 N (still planned); μ = 0.3: 71 N (M_L), and M_H now also plans squeeze (56 N) and works (0.58).
Analytically the relaxed step is the analytic centre of the step's feasible set; the force at a distance is the
central-path multiplier, a uniform "keep-away" rule — unrelated to friction margin (min-norm / max-margin
allocations choose different internal forces).

**7. Is there an optimal internal-force range?** **[measured, observational]** Yes, an inverted U. Instance
fixed-effects logistic fit over all ≈ 50,000 PT runs: peak at 40 N measured internal force for rotation
[38.7, 41.9] and 59 N for relocation [50.8, 70.5]; RotZ 8 N. Too much squeeze hurts relocation (squeeze 30 N:
3 % success; κ = 30 plans: 0.25) because the relocating finger cannot break contact. κ = 100 happens to land near
the optimum for a 1-kg ball; this is a coincidence of κ, δ = 1 mm and K_p, not a property of the relaxation
(the squeeze barely changes with mass, so for a 0.1–0.25 kg object it is 2–3× the optimum).

**8. Does a simple explicit squeeze do as well?** **[measured]** Mostly. Held-out tuning with equal 6-point
budgets (Fig. 10): PT_L with tuned feed-forward gain 0.66 [0.50, 0.81]; PT_L with tuned kp 0.52 [0.35, 0.70];
**M_H plan + one tuned constant squeeze (10 N) 0.46 [0.27, 0.68]**; M_L motion + squeeze 0.44 [0.25, 0.69];
M_H alone 0.00; LP min-force allocation (safety up to 6) 0.26 [0.08, 0.46]; command replay 0.00. Under realistic
torque limits the explicit squeeze is *better* than M_L's force (0.7 N m: 0.57 vs 0.24 rotation, 0.32 vs 0.00
relocation). The residual advantage of the planned internal force (≈ 8 pp on a fixed 10 N squeeze, CI touching 0)
is within what per-task tuning of one scalar recovers.

**9. Does it generalise?** **[numerical]** Free rod (cylinder; same sphere-row geometry in qsim and Drake;
0.1 / 0.3 / 1 kg; 6 tasks each): zero force, wrench-only and command replay drop it in 100 % of tasks; 10 N squeeze
67 % at every mass; PT_L 67 / 17 / 17 % (fails without dropping: 75–90 N planned squeeze hinders the rotation);
κ = 3000 plans 33 / 67 / 67 %. So on the rod κ = 100 over-squeezes and the exact-ish model is *better* —
consistent with Q7. Gravity direction (−x, +y, +z) and gravity mismatch keep the qualitative pattern. RotZ (hinged
object) shows little of the effect (force main effect +0.06) because the hinge, not friction, carries the object.

**10. Is it a paper?** See below.

## Alternative hypotheses

| H | verdict |
|---|---|
| H1 internal grasp force | **supported** (Q2, Q3, gates 1–3) |
| H2 net wrench | rejected (λ_w alone 0 %) |
| H3 motion trajectory | rejected (motion main effect ≈ 0) |
| H4 controller compatibility | partially: LQ force tracking matters (cc_w_f = 0 or ≥ 1 → 0 % rotation); tuning PT on M_H's forces never recovers (0 / 6 grid points) |
| H5 contact geometry | minor: local-frame transfer +0.09 relocation; 33–56 % of M_H's planned force is on non-tip links the executor maps to the tip |
| H6 artificial approach | delivery mechanism only (Q5) |
| H7 actuator / compliance | matters at realistic limits: the M_L force needs 4–7 N m peak torque; fails at 0.7 N m |
| H8 selection / evaluation bias | rejected: holds on 1,087 candidates incl. M_H- and κ-3000-optimised plans, perturbations, oracle demos; same controller and metric everywhere |
| H9 multiple mechanisms | yes, but subordinate: gap closing (H6) and force tracking (H4) are how H1 is delivered |

## Limitations

Simulation only (one Drake contact model; point contact; stiffness 3e4). Open-loop 1-s plans; the original CI-MPC
replans at 10 Hz, which would partly compensate. The initial grasps have a constructed 1-mm clearance that sets
the squeeze; with zero clearance the barrier force would be larger. 10 N m default effort limit is unrealistic for
an Allegro. Fair tuning used one scalar per controller; the dose-response optimum is observational (candidates
differ in quality), the β and squeeze sweeps are the causal evidence. M_H plans come from a short DDP with
κ-100 derivatives (prior study); a better exact-model planner might plan more squeeze (it does at μ = 0.3).
Gravity sweeps re-plan from scratch; the mismatch tests are single settings.

## Publishability

* **Not a method paper.** The remedy (an explicit grasp-force margin) is classical, and our own tuning shows an
  exact model + one constant squeeze recovers most of the benefit; at realistic torque limits it is better.
* **Novelty.** Force at a distance is documented (Pang et al. T-RO 2023; Suh et al. 2025); tracking the
  planner's forces is the norm in the Jiang et al. line. Not found (limited search): a causal decomposition of the
  executed benefit into internal vs wrench force, the κ-scaling law of the implicit squeeze, and the κ* threshold.
* **Best fit:** a short empirical / analytic note — RA-L letter is a stretch; a workshop paper (e.g. CoRL 2026-style
  "contact-rich manipulation" workshops) or a section in a larger CI-MPC paper is realistic. Title that the data
  support: *"The relaxation is a grasp-force margin: why smoothed contact models make CI-MPC plans executable"*.
  The working title ("inaccurate contact models can improve manipulation") over-claims: the improvement is an
  uncontrolled squeeze whose size depends on κ, clearance and K_p, not on the task, and it can be matched or
  exceeded by stating the margin explicitly.
* **What would strengthen it:** hardware (does an Allegro at 0.7 N m show the same κ dependence?), closed-loop
  replanning, and an explicit-margin CI-MPC (exact model + chance / margin constraint) compared at equal compute.
