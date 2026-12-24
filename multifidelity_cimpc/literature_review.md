# Phase 0: prior art for "relaxed physics for search, accurate physics for evaluation"

## How the citations were checked

- **Verified (read)** means the abstract was read on arXiv, the IEEE / SIAM / SAGE / ACM landing page, or the proceedings page, on 2026-12-23/24 (Serper search + page scrape). Titles, authors, years and URLs were checked against that page.
- **Verified (index)** means the title, authors and venue were confirmed by the search index or the publisher page, but the full text was not read.
- Statements about a method's internals go no further than what was read, plus what our earlier studies already established (`../contact_boundary_layer/literature_review.md`).

**Bottom line.**
- Every ingredient of the proposal is established:
  - optimizing a relaxed / smoothed contact model;
  - evaluating, accepting or certifying with a less-relaxed model;
  - continuation in the relaxation parameter;
  - trust regions on surrogate models;
  - varying model fidelity along the horizon.
- What we did not find is an experiment that separates *which executor* the high-fidelity model is supposed to predict. Our Phase 2 shows that this choice decides the answer.

## 1. Multi-fidelity optimization and model management (numerical optimization)

| Work | Verified | Formulation and fidelity hierarchy | Acceptance / continuation | Guarantees | Overlap with our proposal |
|---|---|---|---|---|---|
| N. M. Alexandrov, J. E. Dennis, R. M. Lewis, V. Torczon, "A trust-region framework for managing the use of approximation models in optimization", *Structural Optimization* 15 (1998). [link.springer.com/article/10.1007/BF01197433](https://link.springer.com/article/10.1007/BF01197433) | read (abstract) | A low-fidelity model is corrected to be first-order consistent with the high-fidelity one at the iterate. Steps are taken on the corrected model inside a trust region. | ρ = actual / predicted high-fidelity reduction; radius update. | Global convergence, given first-order consistency. | The surrogate m(U+s) = J_L + [J_H − J_L] + [∇J_H − ∇J_L]ᵀs in our brief **is** their first-order-consistent correction. It is not new. |
| A. March, K. Willcox, "A Provably Convergent Multifidelity Optimization Algorithm not Requiring High-Fidelity Derivatives", AIAA 2010-2912 / *AIAA J.* 2012. [arc.aiaa.org/doi/abs/10.2514/6.2010-2912](https://arc.aiaa.org/doi/abs/10.2514/6.2010-2912) | read (abstract) | Same as above, but high-fidelity gradients are replaced by a calibrated (interpolation) surrogate. | Trust region. | Convergence without high-fidelity derivatives. | Covers "directional / secant / partial corrections" without high-fidelity gradients. |
| R. G. Carter, "On the Global Convergence of Trust Region Algorithms Using Inexact Gradient Information", *SIAM J. Numer. Anal.* 28 (1991) 251–265. [epubs.siam.org/doi/10.1137/0728014](https://epubs.siam.org/doi/10.1137/0728014) | index | Trust region with inexact gradients. | ρ test. | Converges if the relative gradient error is bounded below 1. | This is the condition our "relaxed gradient as descent direction for the corrected model" question reduces to. We measured it in Phase 3 (cosines ≪ 1, often negative). |
| B. Peherstorfer, K. Willcox, M. Gunzburger, "Survey of Multifidelity Methods in Uncertainty Propagation, Inference, and Optimization", *SIAM Review* 60(3) (2018). [epubs.siam.org/doi/10.1137/16M1082469](https://epubs.siam.org/doi/10.1137/16M1082469) | read (abstract) | Taxonomy: adaptation, fusion and filtering of low- and high-fidelity models. | — | — | Our "relaxed search + high-fidelity selection" is *filtering*, and sequential refinement is *adaptation*. Both are named and studied there. |
| J. W. Bandler et al., "Space mapping technique for electromagnetic optimization", *IEEE T-MTT* 42 (1994) 2536–2544. [ieeexplore.ieee.org/document/339794](https://ieeexplore.ieee.org/document/339794/) | index | Optimizes a coarse model and maps parameters to the fine model. | — | — | Coarse-to-fine sequential optimization. |

## 2. Relaxed or smoothed contact for search, with a more exact model elsewhere (robotics)

| Work | Verified | Forward / backward | What the accurate model does | Overlap |
|---|---|---|---|---|
| W.-C. Li, …, G. Chou, "Certified Gradient-Based Contact-Rich Manipulation via Smoothing-Error Reachable Tubes", arXiv 2602.09368 (v2 May 2026; RSS 2026 proceedings p190). [arxiv.org/abs/2602.09368](https://arxiv.org/abs/2602.09368) | read (abstract) | Plans with a smoothed convex-optimization simulator (dynamics *and* geometry smoothed). The smoothed-vs-nonsmooth deviation is a set-valued discrepancy, propagated through reachable sets. | Certifies the plan for the original nonsmooth dynamics, and optimizes affine feedback policies "while relying solely on the informative gradients of the smoothed model". Tested on in-hand dexterous manipulation. | **Closest** to H1, H5 and the value-weighted discrepancy idea: they explicitly separate gradients from the smoothed model from guarantees under the true model. Our version would be a heuristic, uncertified special case. |
| H. J. T. Suh, T. Pang, T. Zhao, R. Tedrake, "Dexterous Contact-Rich Manipulation via the Contact Trust Region", arXiv 2505.02291; *IJRR* (2025), doi 10.1177/02783649251398875. [arxiv.org/abs/2505.02291](https://arxiv.org/abs/2505.02291) | read (abstract) | Uses qsim/CQDC-style smoothed local models with a trust region shaped by contact unilaterality, within MPC. Allegro hand. | The CTR limits where the smoothed local model is trusted. | "Contact trust regions" and trust-region Box-DDP on CQDC are already proposed, on the same simulator family and the same hand. |
| T. Pang, H. J. T. Suh, L. Yang, R. Tedrake, "Global Planning for Contact-Rich Manipulation via Local Smoothing of Quasi-Dynamic Contact Models", *T-RO* 39(6) 2023; arXiv 2206.10787. [arxiv.org/abs/2206.10787](https://arxiv.org/abs/2206.10787) | read (abstract) | CQDC smoothing (κ) for planning, abstracting contact modes. | — (the CQDC paper) | The source of our M_L. It argues that smoothing is useful for search. |
| H. J. T. Suh, M. Simchowitz, K. Zhang, R. Tedrake, "Do Differentiable Simulators Give Better Policy Gradients?", ICML 2022; arXiv 2202.00817. [arxiv.org/abs/2202.00817](https://arxiv.org/abs/2202.00817) | read (abstract) | Exact first-order gradients of stiff or discontinuous dynamics can be worse than smoothed or zeroth-order ones. | — | Already demonstrates that "better physics / exact gradients can make optimization worse". This is the premise of our title. |
| H. J. T. Suh, T. Pang, R. Tedrake, "Bundled Gradients through Contact via Randomized Smoothing", *RA-L* 2022; arXiv 2109.05143. [arxiv.org/abs/2109.05143](https://arxiv.org/abs/2109.05143) | read (abstract) | Randomized smoothing (gradient bundle) instead of exact contact gradients. | — | Randomized smoothing as an alternative to analytic relaxation. |
| Q. Le Lidec, F. Schramm, L. Montaut, C. Schmid, I. Laptev, J. Carpentier, "Leveraging Randomized Smoothing for Optimal Control of Nonsmooth Dynamical Systems", arXiv 2203.03986 (*NAHS* 2024). [arxiv.org/abs/2203.03986](https://arxiv.org/abs/2203.03986) | read (abstract) | Randomized smoothing in DDP-type optimal control, with a continuation (annealing) of the smoothing. | Smoothing annealed toward the true dynamics. | Smoothing continuation inside optimal control is published. |
| T. A. Howell, S. Le Cleac'h, J. Z. Kolter, M. Schwager, Z. Manchester (with V. Sindhwani), "Trajectory Optimization with Optimization-Based Dynamics", *RA-L* 2022; arXiv 2109.04928. [arxiv.org/abs/2109.04928](https://arxiv.org/abs/2109.04928) | read (abstract) | The dynamics are an optimization problem solved by an interior-point method. *Smooth gradients* come from the relaxed central path via implicit differentiation, used by iLQR. | Forward accurate (tight tolerance), gradients from a relaxed central path. | This is exactly our "candidate D" structure (accurate forward, relaxed derivatives). It is published. |
| S. Le Cleac'h, T. A. Howell, …, Z. Manchester, "Fast Contact-Implicit Model-Predictive Control", arXiv 2107.05616 (*T-RO* 2024). [arxiv.org/abs/2107.05616](https://arxiv.org/abs/2107.05616) | read (abstract) | CI-MPC with relaxed-complementarity gradients. | — | Same idea, in MPC. |
| A. Ö. Önol, P. Long, T. Padır, "Contact-Implicit Trajectory Optimization Based on a Variable Smooth Contact Model and Successive Convexification", ICRA 2019; arXiv 1810.10462. [arxiv.org/abs/1810.10462](https://arxiv.org/abs/1810.10462). Also "Tuning-Free Contact-Implicit Trajectory Optimization", ICRA 2020; arXiv 2006.06176. | read (abstract) | A variable-smoothness contact model: the relaxation (virtual forces) is penalized and driven to zero by SCvx. | Relaxation removed by penalty and successive convexification. | Per-contact, per-time variable relaxation, i.e. H6, is the core of the VSCM. |
| M. Posa, C. Cantu, R. Tedrake, "A direct method for trajectory optimization of rigid bodies through contact", *IJRR* 33(1) 2014. [groups.csail.mit.edu/robotics-center/public_papers/Posa13.pdf](https://groups.csail.mit.edu/robotics-center/public_papers/Posa13.pdf) | read (abstract) | Complementarity constraints, relaxed and then tightened. | Complementarity relaxation continuation. | Relaxation continuation (Phase 5 schedules). |
| Y. Tassa, E. Todorov, "Stochastic Complementarity for Local Control of Discontinuous Dynamics", RSS 2010. [roboticsproceedings.org/rss06/p22.pdf](https://www.roboticsproceedings.org/rss06/p22.pdf) | read (abstract) | Smoothing contact and friction to enable local (DDP-type) optimization. | — | Smoothing for DDP. |
| I. Mordatch, E. Todorov, Z. Popović, "Discovery of Complex Behaviors through Contact-Invariant Optimization", SIGGRAPH 2012. [roboti.us/lab/papers/MordatchSIGGRAPH12.pdf](https://roboti.us/lab/papers/MordatchSIGGRAPH12.pdf) | read (abstract) | Contact variables with physics-violation penalties, staged / continuation weights. | Physics weight increased over phases. | Relaxed → accurate staged optimization (Phase 4 C), for discovery. |
| V. Kurtz, H. Lin, "Contact-Implicit Trajectory Optimization with Hydroelastic Contact and iLQR", IROS 2022; arXiv 2202.13986. | index | Smooth compliant contact in iLQR. | — | An alternative smoothing. |
| Y. D. Zhong et al., "Improving Gradient Computation for Differentiable Physics Simulation with Contacts", L4DC 2023, PMLR 211; arXiv 2305.00092. [arxiv.org/abs/2305.00092](https://arxiv.org/abs/2305.00092) | read (abstract) | Shows that velocity-impulse contact models give wrong gradients, and proposes a fix. | — | Gradient-correctness issue (Phase 3). |
| A. Paulus et al., "Differentiable Simulation of Hard Contacts", ICLR 2026. [proceedings.iclr.cc/…/44039e59…-Paper-Conference.pdf](https://proceedings.iclr.cc/paper_files/paper/2026/file/44039e59aaf6a41b16f1fc5b27bcd409-Paper-Conference.pdf) | index (snippet) | Discusses "informative gradients between objects that are not in contact". | — | H1 (gradients across separated contacts) is discussed there. |
| "On the Surprising Robustness of Sequential Convex Optimization for Contact-Implicit Motion Planning" (CRISP), RSS 2025 (Robotics: Science and Systems XXI, paper 047). [roboticsproceedings.org/rss21/p047.html](https://www.roboticsproceedings.org/rss21/p047.html) | index | SCP for contact-implicit planning. | — | Successive convexification baseline family. |

## 3. Adaptive or cascaded model fidelity in MPC (legged locomotion)

| Work | Verified | Fidelity hierarchy | Selection rule | Overlap |
|---|---|---|---|---|
| H. Li, P. M. Wensing, "Cafe-Mpc: A Cascaded-Fidelity Model Predictive Control Framework with Tuning-Free Whole-Body Control", arXiv 2403.03995 (2024). [arxiv.org/abs/2403.03995](https://arxiv.org/abs/2403.03995) | read (abstract) | Model fidelity **descends along the horizon**: coarser time steps, relaxed constraints. Uses the action-value function from MPC for control. | Fixed cascade, configured. | Stage-wise fidelity allocation (H6, Phase 7–8) along the horizon is published, with value functions used downstream. |
| J. Norby, A. M. Johnson, "Adaptive Complexity Model Predictive Control", *T-RO* 2024; arXiv 2209.02849. [arxiv.org/abs/2209.02849](https://arxiv.org/abs/2209.02849) | read (abstract) | A simple model over horizon regions where it is feasible, a complex model where it is not. | Adaptive: regions identified iteratively, with feasibility / stability guarantees (template/anchor). | **Adaptive per-stage fidelity selection in MPC is published**, including guarantees. A contact-specific indicator would be a variation on this. |

## 4. Corrections and relaxations of the contact model itself

These were verified in the previous study, `../contact_boundary_layer/literature_review.md`:
- Anitescu 2006;
- the De Saxcé–Feng bipotential;
- Acary, Cadoux, Lemaréchal & Malick, ZAMM 2011 (the fixed point);
- Castro, Han & Masterjohn (ICF, Drake `kLagged`, "no gliding");
- Le Lidec et al. 2023/2024.

The α-homotopy of Phase 5 replaces the De Saxcé shift s by αs. It interpolates the normal ("dilatancy") part of the relaxation. A partial / relaxed dilatancy law of this form was not found in the sources we read. It is, however, a one-line change to an established fixed point, and its activation-strip and force law (mathematical_formulation.md §2) follow immediately from the previous study's Propositions 1–2.

## 5. Is the proposal standard practice under another name?

| Proposal component | Existing name / source |
|---|---|
| Relaxed CQDC for search, corrected model for evaluation (H2, H5) | Multi-fidelity filtering / model management (Peherstorfer et al.). For contact specifically: smoothed-gradient planning with nonsmooth-model certification (Li et al. 2026), and CTR (Suh et al.). |
| Sequential relaxed → corrected (H3) | Coarse-to-fine / space mapping / staged physics weights (Mordatch 2012), relaxation continuation (Posa 2014, Önol 2019). |
| Physics continuation α (H4) | Homotopy / continuation of complementarity relaxation (Posa 2014). Randomized-smoothing annealing (Le Lidec 2022). The specific α-dilatancy family appears not to be published. |
| Trust-region acceptance with ρ = ΔJ_H / ΔJ_L, first-order corrected surrogate (Phase 6) | Alexandrov et al. 1998; March & Willcox 2010/2012; Carter 1991. |
| Stage-specific / value-weighted fidelity (H6, Phases 7–8) | Adaptive complexity MPC (Norby & Johnson), cascaded fidelity (Li & Wensing). The use of a value-gradient-weighted dynamics discrepancy V_xᵀδf as the selection signal was not found in what we read. It is, however, the standard first-order adjoint (costate) perturbation formula of optimal control. |

**What remains genuinely unresolved (Phase 2 points to it).** Prior work evaluates the accurate model against the true dynamics *of the plant*. In our pipeline the plant's behaviour depends on what is executed:
- joint commands only (CR);
- or plan states **and planned forces** fed to a force-tracking controller (PT).

The relaxed model's artificial forces become real squeeze through the PT controller. So "which model is higher fidelity" depends on the executor. We found no paper that tests a fidelity hierarchy against more than one executor.
