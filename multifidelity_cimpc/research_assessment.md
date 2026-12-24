# Research assessment: multi-fidelity contact-implicit trajectory optimization

Working title from the brief: *"When Better Physics Makes Planning Worse: Adaptive Multi-Fidelity Optimization for Contact-Rich Manipulation"*.

**Evidence tags.**
- **[P]** proved (mathematical_formulation.md).
- **[E]** empirical, measured here.
- **[N]** numerical approximation or validation.
- **[C]** conjecture.
- **[U]** untested.

All numbers come from `results/`. They are reproducible with the scripts listed in README.md.

---

## 1. Executive summary

We tested whether a relaxed contact model (M_L = qsim CQDC, κ 100) and a corrected one (M_H = De Saxcé fixed point) can be combined so that physical execution improves over optimizing either one alone. Benchmarks:

| Benchmark | Instances |
|---|---|
| RotZ sphere | 8 |
| RotZ rod (non-spherical) | 8 |
| Free 6-DOF rotation (axes z / x / y / compound) | 12 |
| Free relocation | 16 |

Physical truth is Drake, using two different executors:
- **CR**, model-independent command replay;
- **PT**, the repository's contact controller tracking a model's planned states *and forces*.

**The central finding is that the answer depends on the executor, and this has not been controlled in prior work.**
- **M_H is the better predictor** of command-replay outcomes on Free and on the rod:
  - Free rotation: Spearman +0.55 vs −0.21;
  - relocation: +0.48 vs +0.09;
  - rod: +0.84 vs +0.57;
  - all paired differences have 95 % CIs excluding 0;
  - false positives in Free rotation: 5 vs 182.
- **M_L is the better predictor** of the deployed pipeline, PT tracking M_L plans:
  - Free rotation: +0.79 vs −0.08;
  - relocation: +0.61 vs +0.11.
- That pipeline is by far the most successful one:
  - 11/12 Free rotations and 11/16 relocations succeed with plain M_L DDP + PT;
  - 0/12 and 0/16 under CR.
- The relaxed model's artificial strip forces are *realized* as squeeze by the force-feed-forward controller. M_L is therefore the correct model of what the pipeline actually does.

**Sequential relaxed → corrected optimization (H3) is decisively worse on Free (primary benchmark).** Every strategy that ends on M_H, whether by switching at 10–90 % of the budget or by α-continuation, loses the object:
- Free rotation: 0–4/12 PT successes vs 11/12 for M_L-only;
- relocation: 0–3/16 vs 11/16;
- J_Drake is 10²–10⁴ times higher.

The switch removes 132–190 load-bearing finger-steps, the artificial squeeze that holds a 1 kg ball.

**On the RotZ hinge (sphere and rod), refinement lowers the physical cost but not success.** Success is unchanged. L→H refinement executed with PT lowers J_Drake vs M_L + PT: sphere −0.98 [−1.24, −0.71] log10, rod −0.21 [−0.38, −0.03].
- Against the strictest matched-wall-clock baseline (the best pure-M_L strategy × executor affordable in the same time), sphere and rod pooled (n = 16): −0.38 [−0.66, −0.10]. That is about 2.4× lower cost, better on 12/16 instances, and not corrected for the 7 strategies compared.
- On the sphere under CR the same refinement makes the cost *worse* (+0.28 [−0.04, +0.58]); on the rod CR it is better (−0.41).

**Physics continuation (α-homotopy).**
- The new α-family is well posed. Its activation strip is exactly 0 ≤ φ + D_n < (1−α)μ‖D_t‖ [P, N].
- As a *schedule* it does not beat simple switching (Gate 3 fails).
- Adaptive continuation is not better than fixed schedules (H4 fails).

**Value-weighted fidelity allocation (Phases 7–8) fails as a cost-saving device.**
- The first-order discrepancy λᵀδf predicts the sign of J_H − J_L at chance level: 0.51–0.59.
- Selecting m < N stages by value sensitivity requires δf at every stage, which costs as much as a full M_H rollout.
- The affordable lagged variant, which reuses δf from the nearest earlier plan, captures no more than random or geometric selection.
- The ordering of selection rules *does* carry over between RotZ and Free without retuning (Spearman 0.68–0.87), but all of them are ineffective at m ≤ 3.

**Verdict: NO-GO for the proposed IROS paper as framed.**
- No multi-fidelity method improves physical *success* under matched budgets on any benchmark.
- The one cost improvement (RotZ hinge, about 2.4× at matched wall-clock, n = 16, uncorrected for multiplicity) does not change success and reverses catastrophically on Free.
- The strongest defensible finding is the *executor dependence of model fidelity* (§10). It is an analysis result, not a method.

---

## 2. Go/no-go gates

| Gate | Question | Verdict | Evidence |
|---|---|---|---|
| 1 | Does M_H give better information about physical execution than M_L? | **Conditional / mixed** | Yes for CR on Free and rod (paired Δρ +0.28 to +0.76, CIs exclude 0); tie on RotZ sphere (−0.01 [−0.14, +0.14]). **No** for the deployed PT_L pipeline on Free (−0.87, −0.49). Yes for PT_H, but PT_H itself almost never succeeds on Free (0 and 3.1 successes per instance). |
| 2 | Does sequential relaxed → corrected optimization improve execution vs matched-budget relaxed optimization? | **Fail** (Free); **weak, cost only** (RotZ) | Free PT success 0–2/12 and 0–3/16 vs 11/12 and 11/16. RotZ sphere + rod: success unchanged; J_P −0.38 [−0.66, −0.10] log10 at strict matched wall-clock (C_0.5, n = 16; not multiplicity-corrected). |
| 3 | Does physics continuation beat simple switching? | **Fail** | RotZ: AC_* −0.85 to −0.96 vs C_0.5 −0.98 (log10 J_P vs A_L, PT), at 1–2× the wall time. Free: AC_lin 4/12 vs C_f 0–2/12, both ≪ A_L 11/12. Reloc: 0–2/16 vs 0–3/16. |
| 4 | Does adaptive model selection beat fixed continuation and ordinary multi-fidelity baselines? | **Fail** | AC_adapt is never better than the best fixed schedule (RotZ −0.85 vs −0.96; Free 0/12; reloc 0/16). The H-gated DDP (ρ test, §5.6) stalls early. The "ordinary" baseline, relaxed multistart + M_H selection (MS_H), is the only multi-fidelity rule with a consistent (small) gain. |
| 5 | Does value-sensitive refinement beat geometric or random refinement at the same computational budget? | **Fail** | At equal M_H cost (m stages) only the lagged variant qualifies. Its residual at m = 3 is 0.86 / 1.00 / 0.94 (RotZ / Free rotation / relocation), against random 0.90 / 1.19 / 1.00 and boundary-layer indicator 0.82 / 1.00 / 0.97. The variants that look better need N M_H steps first. |
| 6 | Does any improvement generalize beyond the tuned task and sphere geometry? | **Across geometry, yes; across benchmark formulation, no** | The RotZ cost gain of L→H refinement replicates on the rod (CR −0.41, PT −0.21, strict −0.34 [−0.71, +0.03]), and the CR ranking advantage of M_H holds on the rod (+0.28 [+0.12, +0.43]). Neither transfers from RotZ to Free, where the same refinement is catastrophic. |
| 7 | Defensible contribution relative to the literature? | **Not as a method** | Every component exists (literature_review.md): model management with trust regions (Alexandrov 1998), cascaded and adaptive fidelity MPC (Li & Wensing 2024; Norby & Johnson 2024), smoothing continuation, smoothed-gradient planning with nonsmooth-model certification (Li et al. 2026), contact trust region (Suh et al. 2025). The executor-dependence analysis is new as far as we found. |

---

## 3. Verified literature review

Full tables are in `literature_review.md`. Each entry was checked against arXiv or publisher pages with web search (search cost this session: about $0.011).

Closest prior art:
- **Li, …, Chou 2026** (arXiv 2602.09368, RSS 2026): plans with smoothed contact gradients and certifies under nonsmooth dynamics, on in-hand manipulation.
- **Suh, Pang, Zhao, Tedrake 2025** (contact trust region, same simulator family, same hand).
- **Li & Wensing 2024** (Cafe-MPC) and **Norby & Johnson 2024** (adaptive complexity MPC): stage-wise or adaptive fidelity along the horizon.
- **Alexandrov et al. 1998** and **March & Willcox 2010**: first-order-consistent multi-fidelity trust regions. The brief's corrected surrogate is exactly their model.
- **Howell et al. 2022**: accurate forward model with relaxed-central-path gradients, i.e. candidate D.

The α-dilatancy homotopy itself was not found in the literature. It is a one-parameter scaling of an established fixed point (Acary et al. 2011).

---

## 4. Mathematical formulation (summary of mathematical_formulation.md)

- **P1 [P]:** the α-homotopy activation strip is 0 ≤ φ + D_n < (1−α)μ‖D_t‖. Its width is linear in 1−α.
  - [N] agreement 1.000 on 378 planar points (threshold 0.05 N).
- **P2 [P]:** the strip force law is F_n(α) = ((1−α)μ‖D_t‖ − φ − D_n)_+ / (c_n + (1−α)μ²c_t). It is monotone in α.
  - [N] max error 1.1 × 10⁻² N, median 4 × 10⁻⁷ N.
  - Allegro lifted-tip median force vs α:

    | α | 0 | 0.25 | 0.5 | 0.75 | 1 |
    |---|---|---|---|---|---|
    | Median force (N) | 27.95 | 14.27 | 0 | 0 | 0 |

    The p90 at α = 0.5 is 16.8 N.
- **α vs κ [P]:** α scales only the spurious normal dilation v_n = (1−α)μ‖v_t‖, a physical relaxation. κ smooths complementarity. They are independent axes.
- **Uniqueness of the α fixed point: [C].** Existence follows from Brouwer. Uniqueness was observed numerically, not proved.
- **P3 [P]:** first-order cost perturbation J_H − J_L = Σ λ_{k+1}ᵀ δf_k + O(‖δf‖²) for fixed applied inputs. This is the standard adjoint identity, not a new result.
  - Empirically the remainder is not small: §5.5.
- **Brief's theory items.**
  - (2) Descent conditions: the standard inexact-gradient condition (Carter 1991) requires cos(g_L, g_H) bounded away from 0. Measured medians are −0.24, +0.04 and +0.06, so the condition fails.
  - (6) Multi-fidelity DDP convergence: we claim nothing. First-order consistency is not available, because ∇J_H costs 320 M_H rollouts per iterate and M_H's FD gradient is not even ε-consistent on Free (0.16).
  - (5) Value-weighted allocation: greedy knapsack on |ε_k|/c_k is a ½-approximation *of the estimated objective*. It is a textbook result and says nothing about the realized captured fraction.

---

## 5. Results by phase

### 5.1 Phase 1: model hierarchy (`model_hierarchy.py`, `tests.py`)

Models:
- L: qsim κ100. L3k: qsim κ3000. Lx: exact Anitescu.
- Msel: selective De Saxcé κ100. M1: one-shot shift. Hk: De Saxcé κ100. H: De Saxcé exact.
- A_α: α-homotopy.

Checks:
- 9/9 unit tests pass, including A_0 = Lx and A_1 = H on Allegro states, hybrid-rollout limits, and P3 on a smooth system.

Cost per rollout (N = 10, median):

| Benchmark | L | H |
|---|---|---|
| RotZ | 5 ms | 17 ms |
| Free | 9 ms | 79 ms |
| Rod | 18 ms | 77 ms |

**Gravity check [E].**
- With zero input, the Free 1 kg ball stays in the grasp under M_L (sinks 16 mm in 1 s).
- Under M_H it falls immediately: without squeeze, the corrected grasp cannot carry the weight.
- In Drake under CR, the M_L z-rotation plan drops the ball. PT, which uses M_L's forces as feed-forward, holds it.

### 5.2 Phase 2: candidate ranking (Gate 1) (`candidate_generation.py`, `ranking_experiment.py`, fig1)

**Candidate set.** 26–36 candidates per instance:
- hold;
- accepted and rejected DDP iterates of L, L3k and H;
- perturbations of those;
- scalings;
- for relocation, the oracle demo and its perturbations.

All are expressed as absolute joint-command sequences Q (model-independent). In total 1,080 candidates on 36 instances, plus 208 on the rod.

**Within-instance Spearman(J_model, J_Drake)**, mean over instances with 95 % cluster-bootstrap CIs; paired difference H − L:

| Executor | Group | M_L | M_H | H − L (paired) | Top-1 success L / H | FP L / H |
|---|---|---|---|---|---|---|
| CR | RotZ sphere | +0.78 [+0.69, +0.84] | +0.76 [+0.69, +0.84] | −0.01 [−0.14, +0.14] | 8/8 / 8/8 | 25 / 12 |
| CR | RotZ rod | +0.57 [+0.48, +0.67] | +0.84 [+0.70, +0.95] | **+0.28 [+0.12, +0.43]** | 7/8 / 8/8 | 21 / 2 |
| CR | Free rotation | −0.21 [−0.38, −0.06] | +0.55 [+0.45, +0.64] | **+0.76 [+0.61, +0.92]** | 0/12 / 0/12 (no candidate succeeds) | 182 / 5 |
| CR | Free relocation | +0.09 [−0.03, +0.23] | +0.48 [+0.43, +0.54] | **+0.39 [+0.23, +0.54]** | 0/16 / 8/16 | 287 / 37 |
| PT_L | RotZ sphere | +0.60 | +0.75 | +0.15 [−0.00, +0.27] | 8/8 / 8/8 | 7 / 2 |
| PT_L | RotZ rod | +0.61 | +0.67 | +0.06 [−0.14, +0.26] | 8/8 / 8/8 | 7 / 5 |
| PT_L | Free rotation | **+0.79** [+0.68, +0.86] | −0.08 [−0.24, +0.07] | **−0.87 [−1.01, −0.73]** | **11/12** / 0/12 | 36 / 4 |
| PT_L | Free relocation | **+0.61** [+0.55, +0.67] | +0.11 [+0.02, +0.22] | **−0.49 [−0.62, −0.37]** | **13/16** / 6/16 | 108 / 25 |
| PT_H | Free rotation | −0.08 | +0.63 | +0.71 [+0.57, +0.86] | 0/12 / 0/12 | 180 / 5 |
| PT_H | Free relocation | −0.03 | +0.73 | +0.75 [+0.56, +0.92] | 0/16 / 9/16 | 281 / 26 |

Drake successes per instance:

| Executor | RotZ | Free rotation | Relocation |
|---|---|---|---|
| CR | 16.8 | **0.0** | 2.2 |
| PT_L | 19.4 | **12.2** | **13.8** |
| PT_H | 18.6 | 0.0 | 3.1 |

**Interpretation [E].**
- Each model is the better predictor of executions that use its own plan (and forces) as the reference.
- M_H is better for executor-independent physics, especially false positives (Free rotation 182 → 5).
- On RotZ the intermediate Hk is the best CR ranker (+0.89).
- **Gate 1: mixed.** We proceeded to Phases 3–5 and 7, which are cheap and independent. Phase 6 was cut to an offline test plus a minimal online test (§5.6).

### 5.3 Phase 3: gradient alignment (`gradient_alignment.py`, `landscape.py`, fig3, fig4)

Setup: 12 instances × 3 nominal plans. g_L and g_H are central-FD gradients (ε = 10⁻⁴; consistency checked against ε = 10⁻³). g_D is the adjoint with qsim derivatives along the M_H trajectory (candidate D).

| Group | cos(g_L, g_H) | cos(g_D, g_H) | FD ε-consistency L / H | ‖g_H‖/‖g_L‖ | \|g_L\| share on separated fingers |
|---|---|---|---|---|---|
| RotZ | −0.24 | +0.77 | 0.99 / 0.99 | 112 | 0.12 |
| Free rotation | +0.04 | +0.09 | 1.00 / **0.16** | 3.6 × 10¹⁰ | **0.72** |
| Relocation | +0.06 | +0.92 | 1.00 / 1.00 | 97 | 0.14 |

All values are medians.

- **H1 (long-range gradients that vanish under M_H): supported on Free rotation only.**
  - 72 % of ‖g_L‖ falls on joints of separated fingers, against 22 % for g_H.
  - M_H's gradient there is not a gradient at all (FD inconsistent): drop events make J_H discontinuous. fig4 shows J_H jumping by 10¹–10⁷ along a line on which J_L is a smooth bowl.
  - On RotZ and relocation the separated-finger share is small for both models (0.10–0.14).
- **Descent:** g_L is close to orthogonal to g_H everywhere. Candidate D's gradient aligns with g_H on RotZ and relocation (0.77, 0.92). So the obstacle to "planning in M_H" is the landscape, not the derivative.
- **Line search on one DDP-L step (cases A–D, CR / PT):**

  | Group | A | B | C | D | no L decrease |
  |---|---|---|---|---|---|
  | RotZ | 2 / 4 | 5 / 0 | 0 / 5 | 5 / 3 | — |
  | Free rotation | 4 / 6 | 2 / 4 | 2 / 0 | 4 / 2 | — |
  | Relocation | 2 / 0 | 5 / 5 | 1 / 1 | 0 / 2 | 4 |

  Case C, where M_H sees no improvement but the L step improves Drake, occurs 5/12 times under PT on RotZ. Case D, where M_H improves but Drake gets worse, occurs 5/12 under CR on RotZ.
- **Landscapes (fig4).**
  - RotZ: both landscapes are smooth. M_H's line minimum is at a = −0.12, versus 0 for M_L. Drake (CR) keeps improving *beyond* the M_L optimum, down to a ≈ 0.75.
  - Relocation: M_H and Drake CR both have their minimum near "hold" (a ≈ −1), far from the DDP-L optimum.

### 5.4 Phase 4: sequential strategies (Gate 2) (`sequential_refinement.py`, `paired_sequential.py`, fig5)

Setup:
- 100 DDP iterations per strategy (each phase is a fresh box-DDP call, so DDP may stop early on its own criterion).
- Strategies: A_L, B_H, C_f (f ∈ {0.1, 0.25, 0.5, 0.75, 0.9}), D_HL, E_LL (restart control), G_kap (κ continuation), MS_L / MS_H (4 relaxed starts × 25 iterations, selected by J_L or J_H), AC_* (α-continuation).
- Successes are counted under CR / PT.
- Paired effect: log10 J_Drake(s)/J_Drake(A_L), 95 % cluster CI.

| Group | A_L succ. CR / PT | Best "ends on M_H" PT succ. | Ends-on-M_H paired log10 J_P (PT) | Strict matched wall-clock (best executor) |
|---|---|---|---|---|
| RotZ sphere (8) | 8 / 8 | 8 / 8 (all) | C_0.5 **−0.98 [−1.24, −0.71]**, AC_geo −0.96 | C_0.5 −0.42 [−0.84, +0.01]; C_0.75 −0.43 [−0.85, −0.01] |
| Free rotation (12) | 0 / 11 | AC_lin 4/12; C_f 0–2/12; B_H 0/12 | C_0.5 **+2.98 [+2.45, +3.53]** | C_0.5 +2.75 [+2.29, +3.22] |
| Free relocation (16) | 0 / 11 | C_0.1 3/16; others 0–2/16 | C_0.5 **+3.00 [+2.30, +3.60]** | C_0.5 +2.74 [+2.10, +3.38] |
| RotZ rod (8) | 7 / 8 | C_f 8/8; AC_* and B_H 7/8 | C_0.5 −0.21 [−0.38, −0.03] (CR −0.41 [−0.80, −0.00]) | C_0.5 −0.34 [−0.71, +0.03] |
| **RotZ pooled, sphere + rod (16)** | — | — | — | **C_0.5 −0.38 [−0.66, −0.10]**, better on 12/16; C_0.75 −0.38 [−0.67, −0.10]; C_0.1 −0.15 [−0.45, +0.14]; MS_H +0.08 [−0.09, +0.26] |

- **Switch diagnostics [E].** Each L→H switch removes load-bearing contacts (|F| > 1 N), counted in finger-steps:
  - RotZ: 239–241 summed over 8 instances;
  - Free rotation: 132–147;
  - relocation: 176–190;
  - Free rotation additionally has 2–4 new drops at the switch.
  - α-continuation reduces the loss on RotZ to 9–11, but not on Free (71–174).
- **Free under CR.** Refinement lowers J_Drake about 10× (C_0.1 −1.41 [−2.10, −0.76]), but CR successes stay at 0/12 (2/12 for C_0.9). The ball is dropped less violently, not held. The deployed executor (PT) loses 9–12 successes.
- **What survives on Free.** Strategies that *end on M_L* (D_HL 12/12 and 10/16; MS_L / MS_H 12/12 and 11/16) all match A_L.
- **MS_H vs MS_L** (does M_H *selection* among relaxed solutions help?):
  - RotZ PT −0.35 [−0.54, −0.16];
  - Free rotation −0.10 [−0.21, −0.00];
  - relocation −0.02 [−0.08, +0.04];
  - success unchanged everywhere.
  - Against the best pure-L strategy at matched wall-clock it is not significant (RotZ +0.16 [−0.17, +0.50] with best executor; Free −0.07 [−0.18, +0.02]).
- **Transition fraction (fig5b).** No fraction f < 1 recovers A_L's Free success. On RotZ all fractions succeed.
- **E_LL vs A_L** (restart only): no effect (Free +0.00, RotZ −0.01). So the switch effects are not caused by restarting DDP.

**H3 falsified** on the primary benchmark. On the RotZ hinge (sphere and rod pooled, n = 16), switching L → M_H halfway gives a modest physical-cost gain at matched wall-clock: about 2.4× lower J_Drake, better on 75 % of instances. Success never changes (all 8/8 or 7/8). Seven strategies were compared, so the result does not survive a Bonferroni correction (×7). It is suggestive only.

### 5.5 Phase 5: physics homotopy (Gates 3–4) (`physics_homotopy.py`, fig2)

- The derivation, P1, P2 and the force law are validated (§4).
- Schedules lin, geo, late, early and adaptive are in the §5.4 tables.
- **Gate 3 fails.**
  - RotZ: AC_* ≈ C_0.5 in physical cost (−0.85 to −0.96 vs −0.98) at 0.9–2× its wall time.
  - Free: AC_lin's 4/12 beats every C_f (0–2/12), but is far below A_L (11/12).
  - Relocation: AC 0–2/16.
- **Gate 4 fails.** AC_adapt, which advances α when DDP stalls, is the slowest (wall ×11–27 vs A_L) and never best.
- The reason is visible in the switch diagnostics. Any α that removes enough of the strip to change the physics also removes the squeeze that holds the 1 kg ball.

### 5.6 Phase 6: multi-fidelity acceptance (reduced) (`trust_region_ddp.py`)

**Offline**, on 216 recorded trial steps: ρ = ΔJ_H/ΔJ_L gating with η = 0.1.

| Group | Fraction of accepted steps that improve Drake (precision), plain DDP-L → ρ-gated | Line searches with no step accepted |
|---|---|---|
| RotZ | CR 0.09 → 0.13; PT 0.83 → 0.80 | 4/12 |
| Free rotation | CR 0.61 → 0.68; PT 0.69 → 0.84 | 1/12 |
| Relocation | CR 0.59 → 0.75; PT 0.34 → 0.50 | 8/12 |

**Online minimal test** (`trust_region_ddp.py online`, 36 instances). "H-gated DDP-L" proposes one box-DDP-L step per iteration and tries α ∈ {1, ½, ¼, 0.1}. It accepts the first α with ΔJ_L > 0 and ρ > 0.1, and otherwise stops. The control, "no gate", has identical restarts and acceptance on ΔJ_L only.

| Group | Gate: iterations (median) | Gate: M_H rollouts | PT success, gate / no gate / A_L | log10 J_P(PT), gate vs no gate |
|---|---|---|---|---|
| RotZ | 3 (vs 48) | 6 | 8 / 8 / 8 | +0.30 [−0.10, +0.80] |
| Free rotation | 5 (vs 50) | 11 | **7** / 11 / 11 | **+0.86 [+0.20, +1.62]** |
| Relocation | 4 (vs 52) | 9 | **7** / 11 / 11 | **+0.64 [+0.11, +1.22]** |

The no-gate control matches A_L (Free +0.00, relocation −0.02), so the loss is caused by the gate itself. M_H disagrees with almost every relaxed step after the first few, so a ρ test turns the optimizer off. Of the brief's decisions, "temporary increases in high-fidelity cost that may be necessary for nonlocal contact discovery" is exactly what is needed. Allowing them means not gating, and then the remaining multi-fidelity rule is "select by M_H among relaxed iterates" (MS_H, §5.4). **H5 is not supported.**

**Corrected surrogate.**
- m(U+s) needs ∇J_H. By central FD that is 2·N·NU = 320 M_H rollouts per iterate: about 5 s on RotZ, 25 s on Free, against 5–9 ms for an M_L rollout.
- On Free the FD gradient of M_H is not ε-consistent (0.16).
- First-order consistency is therefore impractical, and no convergence claim is made.

### 5.7 Phases 7–8: value-sensitive stage selection and budget allocation (`value_sensitivity.py`, fig6)

**Setup.** 1,090 candidate plans (all ranking candidates, all 36 instances), plus the rod (§5.4 row). U is the applied-input sequence of each plan's M_L rollout. Hybrid rollouts use M_H on stage set S. The residual is |J_S − J_H| / |J_H − J_L|: 0 means M_H is reproduced, 1 means nothing is captured.

**Predicting J_H − J_L** (Spearman / sign agreement):

| Group | Fixed-control λᵀδf | + ½ δfᵀSδf | DDP V_xᵀδf |
|---|---|---|---|
| RotZ | +0.47 / 0.52 | +0.48 / 0.81 | +0.20 / 0.45 |
| Free rotation | +0.16 / 0.51 | +0.32 / 0.87 | −0.03 / 0.46 |
| Relocation | +0.12 / 0.59 | +0.56 / 0.82 | +0.17 / 0.59 |

The first-order term is at chance for the sign. The second-order term gets the sign right but its magnitude is off by a factor of 0.9–5.5 (median relative error). The perturbation is outside the region where the expansion is valid: losing a contact moves the state by centimetres.

**Median residual at m = 1, 2, 3, 5 of N = 10 M_H stages** (CR target):

| Rule (M_H cost) | RotZ | Free rotation | Relocation |
|---|---|---|---|
| random (m) | .97 .95 .90 .78 | 1.00 1.00 1.19 2.24 | 1.00 1.00 1.00 1.55 |
| gap / force (m) | .98 .94 .87 .72 / .98 .94 .88 .74 | 1.00 / 1.00 at all m | 1.00 / .98–1.00 |
| boundary-layer residual, cheap (m) | .97 .91 .82 .70 | 1.00 1.00 1.00 .91 | 1.00 .99 .97 .90 |
| **lagged value λᵀδf (m)** | .96 .94 .86 .64 | 1.00 1.00 1.00 .99 | 1.00 .97 .94 .59 |
| value λᵀδf (N + m) | .95 .92 .83 .64 | 1.38 1.00 1.09 1.00 | 1.01 1.00 .92 .40 |
| value 2nd order (N + m) | .96 .92 .84 .72 | 1.70 1.19 1.18 1.00 | 1.89 1.00 .93 .33 |
| knapsack on \|ε\|/cost (N + m) | .94 .87 .80 .65 | 1.00 .99 .92 .70 | 1.00 .95 .92 .52 |
| oracle greedy (> N) | .78 .60 .49 .38 | .55 .33 .15 .14 | .59 .30 .13 .09 |

**Findings.**
- Discrepancy contributions are highly *non-additive*. Even the oracle needs 3–5 of 10 stages to capture 85 % on Free.
- No affordable rule beats random selection by a meaningful margin.
- **Gate 5 fails.**

**Generalization without retuning.** None of the rules has parameters fitted per benchmark. The gap window (25 mm), separation threshold (1 mm) and η are fixed. The *ordering* of rules by residual at m = 3 agrees across benchmarks:
- RotZ vs Free rotation: Spearman +0.76;
- RotZ vs relocation: +0.87;
- Free rotation vs relocation: +0.68;
- the rod agrees less with Free rotation: +0.65 vs RotZ sphere, +0.40 vs Free rotation, +0.81 vs relocation.

On the rod, residuals at m = 3 are: random 0.84, lagged value 0.80, cheap boundary-layer indicator 0.82, value with full δf 0.74, oracle 0.47.

So the method "generalizes" in the trivial sense: it is equally ineffective on both.

**Ranking with hybrids** (m = 3, CR):
- On RotZ, *any* hybrid ranks slightly better than M_L alone (random +0.84 vs +0.78, paired +0.06 [+0.03, +0.10]) and better than M_H alone under the increment parameterization (+0.60).
- On Free rotation every hybrid ≈ M_H (0.13–0.29 vs 0.26).
- Under PT_L every hybrid is worse than M_L on Free.

**Caveat.** With U-increments as the decision variable, "M_H alone" ranks differently than with absolute commands Q (§5.2), e.g. Free PT_L +0.45 vs −0.08. Ranking conclusions depend on how a plan is represented when handed to another model.

---

## 6. Comparison against strong baselines

The strongest baseline is plain M_L DDP + PT (the repository pipeline). On Free it succeeds:
- 11/12 rotations;
- 11/16 relocations within a 1 s window (13/16 in the earlier closed-loop study).

Nothing here beats it in success:

| Method | Free rotation PT | Relocation PT | Note |
|---|---|---|---|
| MS_L / MS_H (multistart) | 12/12 | 11/16 | +1/−0 in Free rotation, not significant |
| D_HL | 12/12 | 10/16 | ends on M_L |
| Every method that ends on M_H | 0–4/12 | 0–3/16 | — |

On RotZ every method succeeds. The baseline's cost is matched or beaten only by L→H refinement + PT, which is borderline at matched wall-clock.

---

## 7. Failed hypotheses

| Hypothesis | Status | Evidence |
|---|---|---|
| H1 | Supported only on Free rotation, as a description | 72 % separated-finger gradient share. It is not usable as a method lever. |
| H2 | Executor-dependent | Supported for CR and PT_H; falsified for PT_L, the deployed pipeline. |
| H3 | Falsified on Free (primary benchmark); cost-only and borderline on RotZ | §5.4 |
| H4 | Falsified | Adaptive ≤ fixed continuation. |
| H5 | Not supported at the level that matters | ρ-gating raises step precision on Free offline, but stalls online (§5.6). M_H selection of relaxed multistarts gives a small cost gain without a success gain. |
| H6 | Not supported | Stage-wise fidelity needs most of the stages because contributions do not add. Contact-wise fidelity (Msel) was tested in the ranking and was never the best CR ranker on Free. |
| H7 | Falsified | No method improves success at matched budget. |
| H8 | Falsified as a method contribution | §3 |

---

## 8. Numerical and implementation limitations

- **Open-loop evaluation.** Ranking and sequential plans are single 10-step plans (1 s) plus 0.5 s hold, executed open loop (CR) or with the contact controller (PT). This is not receding-horizon MPC. The earlier closed-loop study is the reference for closed-loop numbers. A closed-loop multi-fidelity MPC was **not run** [U].
- **No real-time claims.** The M_H Python replica is 3–9× slower than qsim per rollout. Sequential strategies ending on M_H cost 3–30× A_L wall-clock.
- **Plan representation matters** (§5.7 caveat). Absolute commands Q are used for ranking, applied increments U for DDP and hybrids.
- **Free rotation under CR never succeeds**, for any candidate. CR rankings there are of failure severity, not of success.
- **M_H FD gradients on Free are not ε-consistent.** Phase 3 cosines for Free rotation are therefore of limited meaning.
- **Small n.** 8 RotZ, 8 rod, 12 Free rotation, 16 relocation instances. CIs are cluster bootstrap over instances (2000 resamples). The RotZ "borderline" result rests on n = 8.
- **DDP stopping.** Each phase is a box-DDP call that may stop early ("small cost decrease"). Iteration budgets are therefore caps, not exact matches. Wall-clock is reported and used for the strict comparisons.
- **The rod uses a sphere-row planner geometry,** while Drake uses the true cylinder (as in experiments/10).

## 9. Computational feasibility

| Quantity | RotZ | Free | Rod |
|---|---|---|---|
| M_L rollout (N = 10) | 5 ms | 9 ms | 18 ms |
| M_H rollout | 17 ms | 79 ms | 77 ms |
| δf at all stages | 42 ms | 180–280 ms | — |
| Value terms λ, S, V_x | 34 ms | 43 ms | — |
| A_L (100 iterations max) | 0.8 s | 1.1–2.1 s | — |
| Strategies ending on M_H | 2–9 s | 12–76 s | — |

Gradients of M_H by FD: 320 rollouts per iterate. None of the multi-fidelity variants is within an MPC budget on Free. The one cheap multi-fidelity rule, MS_H (4 extra M_H rollouts), is.

## 10. Strongest defensible contribution

**"Model fidelity is executor-relative."** Under a force-feed-forward tracking controller, a relaxed contact model is the *more* accurate predictor of physical outcomes. Its artificial strip forces become commanded squeeze. Under joint-command replay, the corrected model is more accurate (Free rotation: false positives 182 → 5).

Consequently, "better physics makes planning worse" is not a paradox of optimization alone. On Free, refining with the corrected model removes 132–190 load-bearing finger-steps that the deployed controller would have realized. This is supported by:
- a 36 + 8 instance, 1,288-candidate ranking study with three executors;
- the paired sequential study;
- the switch diagnostics.

This is an *analysis* result, suitable for a workshop paper or as the motivation section of a different paper. It is not an IROS method contribution. The α-homotopy (P1/P2) is a small, correct, and apparently unpublished extension, but it carries no performance benefit.

## 11. Remaining experiments required for IROS (if pursued anyway)

1. Closed-loop receding-horizon versions of A_L, MS_H and L→H refinement with PT, on all Free axes, with computation delay.
2. An executor that is consistent with M_H, for example a PT variant whose force feed-forward comes from M_H plans with explicit squeeze. This tests whether the Free failures are a model problem or a controller-coupling problem.
3. More RotZ instances (n ≥ 30) to settle the borderline cost result.
4. Hardware or a second simulator, to check that "M_L + PT" success is not a Drake artifact.

## 12. Potential reviewer objections

- "The corrected model fails because the controller was tuned for the relaxed model." This is likely partly true, and we did not retune PT for M_H (item 2 above).
- "J_Drake on a 1.5 s window is not task success." The same success criteria as the earlier studies are used, but the window is short.
- "The candidate pool is generated by the planners being ranked." It includes perturbations, scalings and rejected iterates, but is not an independent distribution.
- "Hybrid / value analysis uses increments U; ranking uses commands Q." The difference is reported, and it changes the numbers.
- Novelty: §3.

## 13. Proposed title and abstract

Not proposed. The evidence does not support the method paper the working title implies. If the executor-dependence analysis is written up, a supportable title would be:

*"Which Physics Should a Contact Planner Trust? Model Fidelity Depends on the Controller That Executes the Plan."*

## 14. Verification of the 13 statements from the previous study

| # | Statement | Verified? | Source |
|---|---|---|---|
| 1 | Artificial activation region 0 ≤ φ + D_n < μ‖D_t‖ | **Yes** | Prop. 1 of contact_boundary_layer; reproduced here as α = 0 of P1, with planar agreement 1.000. |
| 2 | Lifted fingertips carry about 27 N in the unsmoothed SOCP | **Yes** | 26.6 N exact SOCP, 27.1 N κ100 (contact_boundary_layer); 27.95 N median at α = 0 here (82 steps). |
| 3 | Increasing κ alone cannot remove it | **Yes** | 27.1 → 26.6 N as κ 100 → 3000 → exact. |
| 4 | De Saxcé reduces lifted-tip force from about 27 N to 0 | **Yes, exact model only** | Exact gives 0 N (also α = 1 here). With κ100 it is 3.3 N, not 0. |
| 5 | Median lifted-step orientation error 1.38° → 0.23° | **Yes** | contact_boundary_layer README. |
| 6 | Final orientation error on oracle trajectories 3.8° → 0.7° | **Yes** | Open-loop replay of the 36 demos. |
| 7 | Corrected dynamics substantially degrade trajectory optimization in several experiments | **Yes, strengthened** | Here, every M_H-terminal strategy collapses on Free (§5.4). |
| 8 | Relaxed CQDC recovers from perturbed oracles; exact corrected stalls | **Partly** | The earlier study: *every* model drops the ball after a 0.03 rad oracle perturbation in open loop. The exact corrected model stalls (cost 200–1100, 0/16). "Relaxed recovers" holds for DDP cost, not for physical holding. |
| 9 | Original CQDC completes 365° sphere rotation by sliding | **Yes** | B0 in contact_boundary_layer (Task B). |
| 10 | Several corrected variants drop the object during rotation | **Yes** | F2 (dropped at 164°), F3, F4. F1 (eligibility) does not drop. |
| 11 | Corrected forward + uncorrected derivatives tested and insufficient | **Yes** | F-rows (contact_boundary_layer); here B_H and C_f use exactly this (candidate D). |
| 12 | FD derivatives of corrected dynamics help some cases but are too expensive | **Yes** | G3t 5 → 7 gaits at 470 s per solve. |
| 13 | Gait frequency ≠ success; closed-loop relocation 13/16 mainly by sliding | **Yes** | 13/16 held, 11 sliding completions with gap ≤ 0.2 mm (contact_boundary_layer Phase 7). Here the open-loop PT_L result is 11/16 (1 s plan). |
