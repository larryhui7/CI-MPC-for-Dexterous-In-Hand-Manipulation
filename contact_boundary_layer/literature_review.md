# Literature audit: correcting the Anitescu boundary layer

How the citations were checked:
- Searches were run on 2026-12-23 (Serper via Composio).
- **Read** means we read the passage that is quoted or paraphrased.
- **Located** means we saw only the title, abstract or search snippet.
- Author lists are given only where a page we saw showed them.

This complements `../contact_discovery_diagnosis/literature_review.md`, which covers Pang et al. 2023, Suh et al. (CTR), Li et al. RSS 2026 (smoothing-error reachable tubes), CITO / global contact-implicit MPC, and variable smoothing.

## 1. The relaxation and its artifact
- **Anitescu.** *Optimization-based simulation of nonsmooth rigid multibody dynamics.* Math. Program. 105, 113–143 (2006), https://link.springer.com/article/10.1007/s10107-005-0590-7 . **Located.**
  - The convex cone-complementarity relaxation.
  - Replacing non-penetration by the cone constraint gives eq. (2) of `derivation.md`.
- **Tasora & Anitescu.** *A matrix-free cone complementarity approach for solving large-scale, nonsmooth, rigid body dynamics* (2010/2011), https://www.osti.gov/biblio/1035452 . **Located.**
- **Castro, Han, Masterjohn.** *(A Theory of) Irrotational Contact Fields*, arXiv:2312.03908 (v3, 2025), https://arxiv.org/html/2312.03908v3 . **Read** (§I, §V-B, §VII-A, §VII-D, §XI). Verbatim:
  - "In Anitescu's formulation, as objects slip, they glide at a finite distance δt μ‖v_t‖, proportional to the time step δt, the coefficient of friction μ, and the slip speed ‖v_t‖."
  - The gliding is "inherited from the original formulation by Anitescu … and shared by Todorov's formulation … in MuJoCo".
  - For the Similar model: "the impulse goes to zero at φ_offset = μ δt ‖v_t‖ rather than at φ = 0".
  - "the Lagged approximation does not introduce gliding, since it completely eliminates the contribution of the tangential velocity in the normal force component".
  - Lagged is "a consistent first order approximation"; its lag "is noticeable only in high-energy impacts".
  - **Relation.** This is exactly our mechanism, eq. (5): the activation offset μh‖v_t‖. Our contribution on the mechanism is at most the *measurement* in a quasi-dynamic planner (27 N median on a lifted fingertip, Allegro, h = 0.1 s) and the activation test (Prop. 1).
- **Drake documentation, `DiscreteContactApproximation`**, https://drake.mit.edu/doxygen_cxx/namespacedrake_1_1multibody.html . **Read.** Verbatim:
  - "kSap and kSimilar introduce a spurious effect of 'gliding' in sliding contact … This artifact is 𝒪(δt) but can be significant at large time steps and/or large slip velocities. kLagged does not suffer from this, but introduces a 'weak' coupling of friction".
  - kLagged: "the normal force is lagged in Coulomb's law, such that ‖γₜ‖ ≤ μ γₙ₀".
  - **Relation.** This is Drake's fix in the *compliant* setting. qsim's CQDC is a *rigid* quasi-dynamic SOCP; the lagged idea maps onto a lagged gap shift (candidate B).
- **Castro, Permenter, Han.** *An Unconstrained Convex Formulation of Compliant Contact.* IEEE T-RO 39(2):1301–1320 (2023, online 2022), arXiv:2110.10107. **Located.** SAP, which inherits gliding, per the ICF paper.
- **Todorov.** *Convex and analytically-invertible dynamics with contacts and constraints.* ICRA 2014, https://ieeexplore.ieee.org/document/6907751/ . **Located.** MuJoCo's convex model, which shares the artifact per Castro et al.
- **Horak & Trinkle.** *On the Similarities and Differences Among Contact Models in Robot Simulation.* IEEE RA-L 4(2):493–499 (2019). **Located.** Compares four contact models on sliding and wedging cases. Its treatment of Anitescu was not read.
- **Le Lidec, Jallet, Montaut, Carpentier et al.** *Contact Models in Robotics: a Comparative Analysis.* arXiv:2304.06372 (IEEE T-RO 2024). **Read** (§ on NCP vs CCP).
  - The NCP is written with De Saxcé's bipotential.
  - "the De Saxcé correction was ignored in (16)" for the CCP (Anitescu) approximation.
  - The CCP is thus exactly the NCP without the De Saxcé term, which is our eq. (2) vs. the fixed point of §4A.
- **Tedrake.** *Underactuated Robotics* (2023), Appendix B, cited by Suh et al. for "hydroplaning". **Located** (via citation only).

## 2. Established exact-Coulomb corrections (the brief's "do not reinvent" list)
- **De Saxcé & Feng.** *New inequality and functional for contact with friction: the implicit standard material approach.* Mech. Struct. & Mach. 19(3):301–325 (1991), https://hal.science/hal-01433789v1/document ; and *The bipotential method …* Math. Comput. Modelling 28:225–245 (1998), https://www.sciencedirect.com/science/article/pii/S0895717798001198 . **Located.**
  - The bipotential and the "modified velocity" `u_n + μ‖u_t‖`.
  - Non-associated Coulomb friction written as a cone complementarity problem.
- **Acary, Cadoux, Lemaréchal, Malick.** *A formulation of the linear discrete Coulomb friction problem via convex optimization.* ZAMM 91(2):155–175 (2011), DOI 10.1002/zamm.201000073, HAL inria-00495734. **Read** (§3.2–3.3, Thm 3.3, §4 statement of Thm 4.6, §6).
  - The incremental Coulomb problem is the SOCP (3.15), `min ½vᵀMv + fᵀv s.t. Hv + w + Es ∈ L*`, coupled with the fixed point `s = ‖ũ_T‖`.
  - Thm 3.3: every Coulomb solution is a fixed point.
  - Existence via Brouwer under an assumption.
  - §6: successive approximations "has the advantage of being simple but its convergence is not guaranteed".
  - **Relation.** This *is* candidate A. qsim's `e_i = φ_i/(μh)` is their `w`; our shift `s_i` is their `Es`.
- **Le Lidec, Montaut, de Mont-Marin, Schramm, Carpentier.** *End-to-End and Highly-Efficient Differentiable Simulation for Robotics* (arXiv:2409.07107). **Read** (eq. (1), §III, App. A).
  - The NCP with the De Saxcé correction `Γ_μ(σ) = [0, 0, μ‖σ_T‖]`.
  - Analytic derivatives by the implicit function theorem *per contact mode* (breaking / sticking / sliding).
  - **Relation.** Exact-Coulomb derivatives exist and are cheap. They are piecewise, so they discard the smoothing that CQDC planning relies on.
- **Stewart & Trinkle.** *An implicit time-stepping scheme for rigid body dynamics with inelastic collisions and Coulomb friction.* IJNME 39(15):2673–2691 (1996). **Located.** The LCP (polyhedral-cone) formulation, without the relaxation, and non-convex.
- **Carpentier, Le Lidec, Montaut.** *From Compliant to Rigid Contact Simulation: a Unified and Efficient Approach.* RSS 2024, https://www.roboticsproceedings.org/rss20/p108.html . **Located.** An NCP/ADMM solver with De Saxcé.

## 3. Quasi-dynamic planning and different forward/backward models
- **Pang & Tedrake.** *A Convex Quasistatic Time-stepping Scheme for Rigid Multibody Systems with Contact and Friction.* ICRA 2021, https://ieeexplore.ieee.org/document/9560941/ . **Located.** The origin of the quasi-dynamic SOCP in qsim.
- **Pang, Suh, Yang, Tedrake** (T-RO 2023) and **Suh, Pang, Zhao, Tedrake** (CTR; IJRR 2026): see the earlier review.
  - Both call the boundary layer "mild" and note that it vanishes as h → 0.
  - CTR keeps Anitescu's model and limits steps to where the linearisation is valid.
- Planning with a high-fidelity forward rollout and derivatives from a simpler or smoothed model: our search ("trajectory optimization forward simulation high fidelity gradients from smoothed model mismatched derivatives iLQR contact") returned nothing specific.
  - The idea is the standard "inexact derivatives in iLQR/SQP" setting.
  - The closest established instance we know of is the repo's own CI-MPC: it plans on the CQDC and executes on a different plant.
  - We claim no novelty for candidate D.

## 4. Verdict for the brief's question "has this already been solved?"

| Piece | Status |
|---|---|
| Mechanism: Anitescu relaxation adds a slip-dependent gap offset μh‖v_t‖ | **Established** (Anitescu 2006; Castro et al.; Drake docs; Pang 2023 "boundary layer") |
| Exact correction: De Saxcé term, fixed point of convex SOCPs | **Established** (De Saxcé & Feng 1991/98; Acary et al. 2011; Le Lidec et al. 2023/24) |
| Lagging to remove gliding while staying convex | **Established** (Castro et al., Drake `kLagged`, compliant setting) |
| Derivatives of exact Coulomb | **Established** (Le Lidec et al. 2024, piecewise per mode) |
| Applying the fixed point to qsim's smoothed CQDC inside CI-MPC, with CQDC derivatives | **Not found.** An *application* of (A) + (D), not a new correction |
| The quantitative boundary-layer law (6) and activation test (Prop. 1) | Elementary from the KKT conditions; we found no paper stating it in this form, but would not call it novel |
