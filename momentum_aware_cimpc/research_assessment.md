# Research assessment — momentum-aware convex contact dynamics for CI-MPC

**Verdict: NO-GO for the IROS 2027 paper as framed.** The model is standard (Anitescu time stepping with
massless impedance fingers), the regime where momentum changes the outcome almost never occurs in the tested
CI-MPC closed loop, and when the planner's damper is calibrated (or the physical mass is used) the momentum
term adds no measurable closed-loop benefit (paired median +0.01° RMS, 95 % CI [−2.4, 0.8], n = 48, p = 0.96).
What survives is a small diagnostic/analysis contribution (§13).

Evidence labels: **[proof]**, **[numerical]** (code check), **[empirical]** (Drake experiments),
**[conjecture]**, **[untested]**. All numbers are from files in results/ (named).

---

## 1. Question and hypothesis

Jiang et al. (IROS 2024) report that on the dynamic Free sphere "the rolling contacts result in highly
dynamic movements of the object, which violates the quasi-dynamic assumption", and work around it by raising
object damping. Hypothesis H: restoring object momentum in CQDC (state `[q_r, q_o, ν_o]`, `Q_u = M + hD`,
`τ_u = M ν_k`) lets the same CI-MPC handle weakly damped objects, without extra damping, while keeping CQDC's
efficiency.

## 2. Novelty audit (Phase 0) — literature_review.md, novelty_matrix.md

- Adding `M ν_prev` to CQDC **is** Anitescu's (2006) BE dynamic time step with massless impedance-controlled
  fingers [proof + numerical ≤ 4e-8]. Pang & Tedrake (2021) obtain CQDC by deleting exactly these terms; Jin
  (RSS 2025, Sec. VI-B per summary) writes the analogous dynamic extension of his complementarity-free model.
- Contact-dependent retention Γ in a fixed mode = backward Euler of the Schur-reduced (singular-perturbation)
  model [proof] — classical.
- Full-order CI-MPC for dynamic/dexterous manipulation exists (Le Cleac'h T-RO 2024, Kurtz IDTO IJRR 2025,
  Yang & Posa RSS 2024, DROP, MJPC).
- Closest paper overall: Jiang et al. 2024 (the baseline) for the problem; Anitescu 2006 for the model;
  Jin RSS 2025 for "quasi-dynamic convex model + dynamic extension in dexterous MPC".

## 3. Phase 1 — CQDC as implemented (cqdc_audit.py, mathematical_formulation.md §3)

- `is_quasi_dynamic = True`; qsim has no velocity-retaining mode. Object block
  `Q_u = b h M_u / max diag M_u` with `b = 0.5`: a **numerical damper**, not inertia. Implied Pang ε:
  78 (RotZ sphere), 29 (RotZ rod), 0.005 (Free sphere), 0.025 (Free rod). For RotZ the CQDC "mass" is
  781× the physical inertia (χ = bh/I = 781).
- Independent replica reproduces qsim to ≤ 4e-9 on 5 systems; plant mass/inertia equals the model's.

## 4. Gate 1 — does momentum change the outcome? (prediction_experiments.py, fig01–02)

519 matched pairs (+112 sweep rows), same configuration and command, different ν₀, Drake 1 ms, 1 s:
- **Any loaded contact removes momentum in ≤ 2–4 ms** (RotZ, any b down to 5e-5, ω₀ up to 10 rad/s): twin
  divergence ≤ 0.22°. Free sphere/rod in all grasps: t_e 2–32 ms, divergence ≤ 1.0° / 0.4 mm. Fraction of
  pairs with divergence > 1° among loaded grasps: **0.0 %** (RotZ, rod, Free rod), 0.5 % (Free sphere).
- Momentum matters only on DOFs **not** held by a loaded contact: free hinge (t_e = I/b, up to 398°
  divergence), unilateral rod contact (18–60°), supported sphere with zero-preload fingers (up to 172°).
- **Gate 1: PASS in principle** (the regime exists), but it is the unconstrained regime, not grasping.

## 5. Gate 2 — prediction accuracy (fig03)

- Grasped: CQDC ≈ MCQDC (median 1 s error 1.21 vs 1.21° Free, 3.86 vs 3.86° Free rod, 0.98 vs 0.99° RotZ).
  Errors are dominated by κ smoothing (exact versions 2–5× better), not momentum.
- Unconstrained hinge: CQDC p90 59.9° vs MCQDC 1.0°; at b = 5e-5 median 79.6° vs 2.0°. **PASS here.**
- Unconstrained rod with retracted fingers within 25 mm: smoothed MCQDC median 25° (exact 0.001°) —
  barrier energy accumulates once momentum is retained (Prop. 5). Smaller h at fixed κ is worse
  (Free rod 3.9° → 17.7°).
- Validation tests: T1–T8, T9, T10–T12, D1 pass (results/tests.json); T9 shows the smoothed model's 28.7°
  error on the unilateral rod vs 0.98° exact. Fast spin of an asymmetric body at h = 0.1 is poor for every
  variant (first-order predictor; T3).

## 6. Gate 3 — integration (momentum_ddp.py)

Unchanged Box-DDP; only `ccp.step` swapped. Works on all 5 systems. qsim forward-solve failures inside an
MPC step (the loop then executes the shifted previous plan) occur at similar rates for every planner: RotZ
A 3.1 %, Q0 3.0 %, Ab 4.7 %, F 3.7 % of MPC steps (Fk 5.0 %, Fv 10.3 %); Free A 15.6 %, Q0 16.8 %, F 16.9 %. Side effect: LM regularisation acts on the extra
state, so even identical dynamics change the iterates (A vs Ab at b = 0.5: median |ΔRMS| 0.06°, max 13.4° —
the closed loop is chaotic at the single-run level; single runs are not evidence).

## 7. Closed loop, RotZ (closed_loop_evaluation.py, analyze_closed_loop.py; fig08–10)

Planners A (repo CQDC, b_cfg 0.5), Ab (CQDC damper matched to the plant), Q0 (physical `M + hD`, Γ = 0),
F (MCQDC). Controllers: repo contact controller (tuned) and PD command replay. Tasks: track 0.79 rad/s,
fast 1.5 rad/s, spin-and-stop 90°, reversal, catch ω₀ = 3, impulse Δω = 3. b ∈ {0.5, 5e-3, 5e-4, 5e-5}.
384 main runs + 288 seeded replicates (6 seeds) + 52 secondary.

| paired comparison (RotZ sphere, contact ctrl, 6 seeds × 4 tasks) | b ≤ 5e-4: median Δ RMS [deg], 95 % CI, p | all b |
|---|---|---|
| A → F (original → momentum) | −1.16 [−2.18, −0.58], p = 0.013 | −0.92 [−1.28, −0.16], p = 0.014 |
| Ab → F (matched damper → momentum) | −0.79 [−11.5, −0.03], p = 0.05 | −0.30 [−0.80, 0.04], p = 0.11 |
| **Q0 → F (momentum term alone)** | **+0.01 [−2.39, 0.78], p = 0.96** | −0.04 [−0.74, 0.37], p = 0.68 |
| A → Ab (damper calibration) | −0.31 [−1.0, 2.3], p = 0.88 | −0.26 [−0.84, 0.50], p = 0.71 |

- The A → F improvement is real but comes from replacing the numerical damper with physical mass + damping
  (Q0 ≈ F). The largest effect, fast 1.5 rad/s at b = 5e-4 (A 80.7° → F 17.1°, 6/6 seeds, p = 0.031), is
  also mostly Q0 (27.6°; Q0 → F p = 0.22).
- Catch and impulse (momentum-dominated by construction): all planners 1.0–1.2° with the contact controller —
  the grasp kills the momentum within milliseconds (Gate 1), so the planner's model is irrelevant.
- PD command replay (model-independent execution): object contact-free 65 % (sphere) / 99.5 % (rod) of the
  time, every planner fails (median ~31–35° RMS; catch at b = 5e-5 ≈ 105°). F does not rescue it;
  Ab → F at low b is slightly *worse* (+0.69°, p = 0.001).
- Part B (does the loop enter the momentum regime?): with the contact controller the object is contact-free
  0.5 % (median) of the time. The planner's in-loop one-step yaw prediction error is not improved by momentum
  (RMS A 4.8°, Ab 3.0°, Q0 3.2°, F 3.4° RotZ sphere).
- Secondary: κ = 1000 (Fk) no better; velocity-reference cost (Fv) mixed; 3 rad/s tracking fails for every
  planner (> 170° RMS); inertia ×10/×100: A ≈ F (1.12 vs 1.19°, 4.7 vs 3.5°…).

## 8. Closed loop, floating objects (closed_loop_free.py, fig11)

- Free sphere (fingers only), contact controller: A / Q0 / F identical to < 0.01° on track, catch, impulse,
  push (paired A → F +0.003°). Fast 0.8 rad/s drops the ball for every planner (seeds: drops A 3, Q0 3, F 4
  of 4; median RMS A 10.2°, Q0 14.6°, F 18.9°).
- Free rod: track drops the rod for all three planners (A 3.5 s, Q0 2.7 s, F 2.4 s); catch / impulse identical.
- Supported sphere (Jiang's Free task, modified 20 mm pad because the repo pedestal intersects Allegro
  link_5): every planner loses the ball in ~1.7–2.7 s, as does the unmodified repo pipeline (28 mm drift in
  2.5 s). Not interpretable as evidence for or against H.

## 9. Gate verdicts

| gate | result |
|---|---|
| 1 limitation reproduced | partly: momentum matters on unloaded DOFs only; in grasps it vanishes in ms |
| 2 model predicts better | yes on unconstrained DOFs (exact or high κ); no in grasps; worse with κ = 100 on light unconstrained objects near fingers |
| 3 integrates with unchanged solver | yes |
| 4 closed-loop benefit vs matched baselines | **no** (Q0 → F null; Ab → F borderline, driven by fast15) |
| 5 benefit without extra physical damping | no benefit to attribute |
| 6 efficiency preserved | yes: same SOCP, +1–6 state dims, per-step cost within ~1–2× (§11) |
| 7 confound controls | done (PD replay, contact controller, matched damper, physical mass, seeds, noise floor) |
| 8 IROS-level contribution | no (§13) |

## 10. Theory (theoretical_analysis.md)

Prop. 1 matched-pair lower bound [proof]; Prop. 2 MCQDC = Anitescu [proof + numerical]; Prop. 3 fixed-mode Γ
is an M-contraction with real spectrum in [0, 1] and equals BE of the Schur-reduced model [proof; numerical
over 107 settled states]; Prop. 4 exact step dissipates energy for φ ≥ 0 [proof; numerical]; Prop. 5
log-barrier injects ≤ 2/κ J per detected contact per step (λᵀw = 2/κ exactly) [proof; numerical]; Prop. 6
fixed-mode validity bound [proof] with empirical evaluation.

## 11. Computation (computational_analysis.py, fig12)

See results/computational.json. CQDC and MCQDC solve the same SOCP; MCQDC adds 1 (RotZ) or 6 (Free) state
dimensions and one extra linear solve with the already-factorised barrier Hessian for ∂v/∂τ. Timings in that
file were measured while an unrelated parallel job loaded the machine (load ≈ 45–65 on 18 cores); only the
CQDC/MCQDC ratio is meaningful there. No real-time claim is made.

| system | dims x (CQDC → MCQDC) | fwd+grad per step, median [ms] CQDC / MCQDC | MPC solve (N = 10, 20 it.) [s] CQDC / MCQDC |
|---|---|---|---|
| RotZ sphere | 17 → 18 | 2.5 / 2.7 | 1.23 / 1.17 |
| RotZ rod | 17 → 18 | 12.7 / 12.4 | 5.1 / 3.8 |
| Free sphere | 23 → 29 | 3.8 / 3.8 | 1.36 / 1.51 |
| Free rod | 23 → 29 | 19.3 / 20.3 | 5.3 (13 it.) / 12.2 (19 it.) |

Matched 1 s horizon with finer steps (MCQDC): RotZ h = 0.05 / 0.025 → 2.3 / 4.1 s per solve; Free 7.8 / 8.4 s
(vs 1.2 / 1.5 s at h = 0.1). qsim step failure rate in the benchmark: 0 % for all.

## 12. Validity criterion (validity_criterion.py, fig06)

`ρ(Γ)·|ν₀|` from the planner's own linearisation: AUC 0.99 (train RotZ), **0.99 held-out Free systems**,
0.96 held-out RotZ sweeps; contact-blind χ = bh/I: 0.76 / 0.62 / 0.79; loaded-contact count 0.76 / 0.75 /
0.80. Residual failures: zero-preload "touching" contacts, where the smoothed/Anitescu model predicts
sticking that Drake does not show — a contact-model fidelity limit, not a momentum one.

## 13. What is (and is not) new

Not new: the model (Anitescu), Γ (BE / Schur reduction), energy dissipation of BE (standard), the observation
that quasi-dynamic models need damping (Pang 2023, Jiang 2024).
Possibly new, all modest:
1. Matched-pair quantification that, for CQDC-based in-hand CI-MPC, momentum matters only on DOFs not held by
   a loaded contact, and that a tuned contact controller keeps the closed loop out of that regime (0.5 %).
2. The explicit `2n_c/κ` energy budget and the observation that CQDC's velocity reset is what hides barrier
   energy injection; retaining momentum with κ = 100 makes light unconstrained objects drift.
3. A contact-aware adequacy criterion from the planner's linearisation (held-out AUC 0.99 vs 0.62).
4. The decomposition A → Ab → Q0 → F showing that the measurable gains of a "dynamic" CQDC come from the
   object block of Q (physical mass/damping), not from momentum.
None of these is an IROS full-paper contribution on its own; together they are a workshop paper or a
negative-results section.

## 14. Answers to the brief's questions

- **Is the limitation reproduced?** Partly. Momentum persists only on unloaded DOFs (free hinge, unilateral
  rod, supported sphere with unloaded fingers). The supported-sphere failure itself could not be cleanly
  reproduced with Allegro (geometry conflict; the original pipeline also drops the ball).
- **Is momentum important?** For prediction on unconstrained DOFs, yes (CQDC p90 60° vs 1°). For the
  CI-MPC closed loop with the repo's contact controller, no: matched-baseline difference ≈ 0.
- **Does the method reduce to standard time stepping?** Yes, exactly (Anitescu with massless impedance fingers).
- **What is new?** §13; not the model.
- **Closest paper?** Jiang et al. 2024 (problem), Anitescu 2006 (model), Jin RSS 2025 (convex QD model with a
  dynamic extension for dexterous MPC).
- **Why not full dynamic MPC?** Full-order CI-MPC already exists and runs in real time; MCQDC is a reduced
  version of it (massless fingers) and showed no benefit to justify a new method.
- **Why not stronger velocity feedback?** The tuned contact controller already removes object momentum
  (contact-free 0.5 %); with PD replay no planner helps, so execution, not prediction, is the bottleneck.
- **Why not a smaller timestep?** At fixed κ a smaller h is worse (more barrier steps; Prop. 5) and costs
  N ∝ 1/h; BE is first order (T12) but its free-decay displacement is exact asymptotically.
- **Does it work without increased physical damping?** It runs at b = 5e-5 and β = 0, but so do the
  baselines, with indistinguishable results once the damper is matched.
- **Does it preserve CQDC efficiency?** Yes (same SOCP, small state increase).
- **Strong enough for IROS?** No.

## 15. Threats to validity

Simulation only (Drake, point contact, 1 ms); one hand (Allegro); spheres and sphere-row rods; tuned
controllers from earlier repo experiments; 6 seeds per cell (wide CIs per task, pooled tests reported); the
in-loop solve times were measured under load; the supported-sphere geometry differs from the paper's;
fast 3D asymmetric spin is outside the first-order predictor's accuracy; I did not test a re-designed
momentum-exploiting objective beyond Fv / terminal KE (Phase 10 kept minimal).

## 16. If continued

The only direction with signal is *execution-side*: the PD-replay results show losing contact is what lets
momentum matter. A study of planners that reason about *when contact will be lost* (Gate-1 regime detection
via the Γ criterion inside MPC, switching to an exact/high-κ model or to a full-order local model only for
unloaded DOFs) is better posed than a momentum-augmented CQDC. Untested.

Title/abstract/contributions/theorem statements for an IROS paper are deliberately not provided: the
evidence does not support the paper as framed.
