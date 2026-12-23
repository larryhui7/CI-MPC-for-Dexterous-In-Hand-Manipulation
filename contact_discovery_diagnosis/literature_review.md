# Literature review: contact discovery failure in CI-MPC

Scope: this review covers the mechanisms that the experiments in this folder identified (see `research_assessment.md`):

- (i) the Anitescu convex relaxation's "boundary layer": a separated fingertip that moves tangentially still exerts force;
- (ii) log-barrier force-at-a-distance;
- (iii) an objective that does not reward re-establishing contact;
- (iv) the time-step dependence of (i).

How the citations were checked:

- Every entry was located through a web search on 2026-12-23. The URL given is the one that was found.
- Titles and venues are as the search results reported them.
- "Read" means we read the relevant passage, quoted below. "Located" means we saw only the title, abstract or search snippet.
- We do not claim anything about a paper beyond what we read or saw.

## 1. The paper we reproduce and its follow-up

- **Jiang, Yu, et al.** *Contact-Implicit Model Predictive Control for Dexterous In-hand Manipulation: A Long-Horizon and Robust Approach.* arXiv:2402.18897 (2024). Project page: https://director-of-g.github.io/in_hand_manipulation/ . **Located.**
  - This is the planner this repo reproduces: box-DDP on Pang's CQDC model, h = 0.1 s, plus a low-level controller.
  - Our reproduction differs from the paper in several ways (audited in `research_assessment.md` §7): free-sphere setup, the low-level controller, Drake as the "physical" plant, and gains.
  - Nothing here shows that the paper is wrong. The paper's tasks are reorientations, and those can be solved by rolling and sliding with persistent contact (§3.10 of the assessment).
- **Jiang et al.** *A Tactile-Informed Bi-Level Framework with Complementary Motion-Contact Planning and Tracking for Robust Model-Based In-Hand Manipulation.* arXiv:2505.04978; IJRR (2026), DOI 10.1177/02783649261511968, https://journals.sagepub.com/doi/10.1177/02783649261511968 . Project page: https://director-of-g.github.io/in_hand_manipulation_2/ . **Located.**
  - CI-MPC generates the reference finger motions and contacts at the high level.
  - A tactile-reactive local controller corrects contact at the low level.
  - This addresses execution mismatch (our H8), not the model or objective mechanisms we found.

## 2. Quasi-dynamic convex contact model, smoothing, and the boundary layer

- **Pang, Suh, Yang, Tedrake.** *Global Planning for Contact-Rich Manipulation via Local Smoothing of Quasi-dynamic Contact Models.* IEEE T-RO 39(6), 2023. arXiv:2206.10787, https://arxiv.org/abs/2206.10787 , DOI 10.1109/TRO.2023.3300230. **Read (Sec. III-B, the passage below).** From the paper:
  - "we adopt Anitescu's convex relaxation of the Coulomb friction constraints … [it] is equivalent to common LCP formulations in non-sliding contacts or in separation, and introduces a non-physical yet mild 'boundary layer' effect between relatively-sliding objects … the 'boundary layer' also disappears as h → 0. The step size therefore can serve as a knob that allows the planner to trade the dynamics model's predictive power for physical accuracy."
  - The paper also states that, for moderate κ, the log-barrier relaxation "can exert forces even though [constraints] are not active … similar to the 'force-at-a-distance'" relaxation of Posa et al.
  - **Relation to our finding.** Both artifacts and the h → 0 limit are established by this paper; we claim neither as new.
  - What our experiments add is a measurement. On the Allegro / 40 mm sphere / h = 0.1 / μ = 1 configuration of the reproduced CI-MPC, the boundary layer is *not mild for finger gaiting*:
    - a fingertip 10 mm off the ball, moved 13.6 mm tangentially in one step, exerts 42 N in the unsmoothed SOCP (`anitescu_test.py`);
    - the force is zero only when gap ≳ μ × tangential step.
  - This one effect accounts for most of the planning cost of an executable gait (`objective_analysis.py`, `discretization_analysis.py`).
- **Suh, Pang, Zhao, Tedrake.** *Dexterous Contact-Rich Manipulation via the Contact Trust Region.* IJRR (2026), DOI 10.1177/02783649251398875, https://journals.sagepub.com/doi/abs/10.1177/02783649251398875 ; arXiv:2505.02291, https://arxiv.org/abs/2505.02291 . **Read (Sec. 2 and the section on CQDC-vs-physics).** From the paper:
  - "Anitescu's relaxation … introduc[es] a mild non-physical artifact, where sliding in the tangential plane results in separation in the normal direction".
  - Later: "it also introduces a small gap between objects undergoing sliding friction … an artifact known as 'hydroplaning' (Tedrake, 2023, Appendix B)".
  - The contact trust region (CTR) restricts each iLQR step to where the linearised smoothed dynamics remain primal/dual feasible.
  - **Relation.** CTR treats the *local accuracy of a step*. Our failure is the *global ranking* of solutions: the gait is not the optimum of the specified problem, and DDP and L-BFGS-B agree on that. A trust region would not change which solution is optimal.
- **Anitescu.** *Optimization-based simulation of nonsmooth rigid multibody dynamics.* Mathematical Programming 105, 113–143 (2006), https://link.springer.com/article/10.1007/s10107-005-0590-7 . **Located.** This is the origin of the convex relaxation.
- **Castro et al.** *An Unconstrained Convex Formulation of Compliant Contact.* IEEE T-RO (2023), arXiv:2110.10107, https://arxiv.org/abs/2110.10107 , DOI 10.1109/TRO.2022.3209077. **Located.** This is Drake's SAP. It is a convex formulation that also inherits the Anitescu-type relaxation in the rigid limit; we did not read its treatment of the artifact in detail. (Our "physical" Drake plant uses point contact with a 1 ms step, where the boundary layer is about 100× smaller than at h = 0.1 s.)
- **Suh, Simchowitz, Zhang, Tedrake.** *Do Differentiable Simulators Give Better Policy Gradients?* ICML 2022, PMLR 162, https://proceedings.mlr.press/v162/suh22b.html , arXiv:2202.00817. **Located.** Gradients through stiff or discontinuous dynamics can have high bias or variance. Our Exp. 6 found the contact gradients accurate (FD relative error ≤ 6e-3), so this mechanism is not what fails here.

## 3. Certified / error-aware smoothing

- **Li et al.** *Certified (Certifiable) Gradient-Based Contact-Rich Manipulation via Smoothing-Error Reachable Tubes.* RSS 2026, paper 190, https://roboticsconference.org/2026/program/papers/190/ ; proceedings https://www.roboticsproceedings.org/rss22/p190.pdf ; arXiv:2602.09368. **Located (abstract and snippet).**
  - The paper smooths both contact dynamics and geometry, and bounds the smoothing error with reachable tubes to certify constraint satisfaction on the true hybrid dynamics.
  - The snippet notes "contact dynamics smoothing introduces a force-at-a-distance effect whose error can accumulate over time".
  - **Relation.** This is the closest principled treatment of "the smoothed model accepts plans the real system cannot execute". It addresses κ-smoothing error. We did not find whether it covers the Anitescu boundary-layer error, which persists at κ → ∞.

## 4. Global / nonlocal contact-implicit planning and contact-mode discovery

- **Posa, Cantu, Tedrake.** *A Direct Method for Trajectory Optimization of Rigid Bodies Through Contact.* IJRR 33(1), 2014. PDF: https://groups.csail.mit.edu/robotics-center/public_papers/Posa13.pdf . **Located.** The origin of contact-implicit trajectory optimization (CITO).
- **Venkatesh, Bianchini, Aydinoglu, Yang, Posa.** *Approximating Global Contact-Implicit MPC via Sampling and Local Complementarity.* IEEE RA-L (2025), arXiv:2505.13350, https://arxiv.org/abs/2505.13350 . **Located.** Sampling-based exploration of contact locations combined with local complementarity-based MPC (C3).
  - **Relation.** This method targets initialization and nonlocality (our H1/H2). Our Exp. 3 shows that initialization is not the bottleneck in our setting: 125 starts at κ = 100, including 49 that start from executable gaits, all converge to the same non-gait basin. Sampling would help only after the objective and model rank the gait first.
- **Chen et al.** *TrajectoTree: Trajectory Optimization Meets Tree Search for Planning Multi-contact Dexterous Manipulation.* IROS 2021, arXiv:2109.14088, https://arxiv.org/abs/2109.14088 . **Located.**
  - A high-level tree search finds the finger contact-switch sequence; CITO then optimises the motion under that sequence.
  - Explicit contact sequencing sidesteps implicit discovery entirely.
- **Mordatch et al.** *Contact-Invariant Optimization for Hand Manipulation.* SCA 2012, https://homes.cs.washington.edu/~zoran/MordatchSCA12.pdf . **Located.**
  - Auxiliary contact variables, with a cost that *rewards* contact consistency.
  - This is the classic example of an objective shaped so that making and breaking contact is preferred when it helps.
- **Graesdal et al.** *Towards Tight Convex Relaxations for Contact-Rich Manipulation.* RSS 2024, https://bernhardgraesdal.com/rss24-towards-tight-convex-relaxations/ . **Located.** Contact sequences as paths in a graph of convex sets; the search over modes is global.
- **Le Cleac'h et al.** *Fast Contact-Implicit Model Predictive Control.* IEEE T-RO (2024), arXiv:2107.05616. **Located.**
- *Contact-implicit Model Predictive Control: Controlling diverse quadruped motions without pre-planned contact modes or trajectories.* IJRR (2024), https://journals.sagepub.com/doi/abs/10.1177/02783649241273645 . **Located** (authors not recorded here because we did not verify them).
- **Kurtz, Castro, Önol, Lin.** *Inverse dynamics trajectory optimization for contact-implicit model predictive control.* IJRR (2025), https://journals.sagepub.com/doi/10.1177/02783649251344635 . **Located.**

## 5. Variable smoothing, solvers, and time-stepping

- **Önol et al.** *Contact-Implicit Trajectory Optimization Based on a Variable Smooth Contact Model and Successive Convexification.* ICRA 2019, arXiv:1810.10462, https://arxiv.org/abs/1810.10462 . **Located.** The smoothing is tightened over the iterations; in our terms this is κ continuation. Our Exp. 7 found that continuation gives the same optimum as solving directly at the final κ.
- **IMPACT: An Implicit Active-Set Augmented-Lagrangian approach to CITO** (MPCC with stationarity guarantees). arXiv:2605.09127 (2026), https://arxiv.org/abs/2605.09127 . **Located (abstract only).** A better solver for the complementarity-constrained problem. It does not change which solution is optimal.
- **Manchester et al.** *Contact-implicit trajectory optimization using variational integrators.* IJRR (2019), https://journals.sagepub.com/doi/10.1177/0278364919849235 . **Located.** Event and time-step accuracy in CITO.
- Event-based or adaptive-mesh CITO specifically for manipulation: the search surfaced no paper beyond the variable-step and variational-integrator lines above. We do not claim that the area is empty; we did not search it exhaustively.

## 6. What the literature already establishes, and what (if anything) is left

| Mechanism we found | Status in literature |
|---|---|
| Log-barrier force at a distance (κ = 100: 3 N at 10 mm, 0.8 N at the 25 mm cutoff) | **Established** (Pang 2023; Posa 2014; Li 2026) |
| Anitescu boundary layer: a separated, tangentially moving contact exerts force; vanishes as h → 0 | **Established** qualitatively and called "mild" (Pang 2023; Suh 2026) |
| The boundary layer is *large* for multi-finger gaiting at the step size CI-MPC uses (tens of N at 10 mm clearance; gap must exceed μ·Δt per step), and is the dominant planning cost of an executable gait | **Not found in what we read** → a potentially novel *empirical finding*, narrow in scope |
| The objective (object tracking + posture + effort) does not reward recontact or finger-gait capability; sliding and hovering relocations are cheaper | **Expected** from the cost structure; contact-invariant optimization (Mordatch 2012) rewards contact explicitly. Not new as an idea |
| Initialization / nonlocal search (sampling, trees, GCS) | **Established** research area; *not* the bottleneck here |

Classification of the cheapest correction tested here (`closed_loop_evaluation.py`): a larger κ, a smaller h with consistent rescaling, and a terminal posture term are **incremental engineering modifications** of established knobs. The κ and h knobs are named as such in Pang 2023. Whether they are *sufficient* is an empirical question, answered in `research_assessment.md`.
