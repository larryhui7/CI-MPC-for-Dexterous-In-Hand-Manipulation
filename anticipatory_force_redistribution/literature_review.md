# Literature review and novelty assessment (searched 2026-12-23)

**Method.** About 25 web searches (Parallel web search via Composio) covering:
- contact-implicit MPC for hands
- finger gaiting and regrasp force transitions
- grasp force optimisation
- locomotion force distribution and contact switching
- feasible wrench sets and transition feasibility
- actuator- and controller-aware trajectory optimisation
- smoothed-contact planning
- human prehension

Every entry below was returned by a search with the URL shown. For each, I read the abstract, or the excerpt the
search returned. I did **not** read full texts. "Formulation" therefore describes what the abstract or
excerpt states, and anything beyond that is marked *(not verified)*. Author lists are given only where the
linked page shows them. The search can miss things: a negative statement ("no paper does X") means "not
found in these searches", not "does not exist".

## 1. Directly overlapping: force redistribution before removing a finger

| work | formulation / contribution (from abstract) | assumptions | validation | overlap with our hypothesis | remaining gap |
|---|---|---|---|---|---|
| M. Buss, T. Schlegl, **"Multi-fingered regrasping using on-line grasping force optimization"**, ICRA 1997, pp. 998–1003 ([TUM record](https://portal.fis.tum.de/en/publications/multi-fingered-regrasping-using-on-line-grasping-force-optimizati)) | Modifies their real-time grasping-force optimisation (positive-definite-matrix formulation of friction constraints) "to allow smooth grasping force transitions during regrasping tasks"; combined with impedance control. Per [Sundaralingam & Hermans 2018](https://robot-learning.cs.utah.edu/_media/project/sundaralingam_grasp_gaits.pdf): optimises grasp force to go from an n- to an (n−1)-finger grasp so the extra finger can break contact | quasi-static object, known grasps | simulation | **This is the proposed anticipatory redistribution (methods E/F), 29 years earlier** | no hardware, no planner integration *(not verified beyond abstract)* |
| T. Schlegl, M. Buss, **"Dextrous hand regrasping using hybrid system models"** ([TUM record](https://portal.fis.tum.de/en/publications/dextrous-hand-regrasping-using-hybrid-system-models/)) | "novel approach to force planning during multi-fingered regrasping"; hybrid discrete-continuous models generate the force references | known contact sequence | *(not verified)* | force planning across a contact-mode switch | — |
| **"Planning setpoints for contact force transitions in regrasp tasks of 3D objects"**, IFAC Proceedings 2008, [doi:10.3182/20080706-5-KR-1001.01148](https://www.sciencedirect.com/science/article/pii/S1474667016400327) (authors not shown in the excerpt) | Finds "the time variation of n contact forces that keep an object under equilibrium while one of the n contact forces is removed/added", under a constant perturbation (its weight); returns feed-forward force set-points | **no object acceleration**, known start/end grasps | numerical example | exactly our Prop. 1/2 setting (quasi-static, fixed geometry, endpoints known) | dynamics / rate limits *(not verified)* |
| **"Dynamic Finger Gaits via Pivoting and Adapting Contact Forces"**, IROS 2023, Yan-Bin Jia's group, Iowa State ([PDF](https://faculty.sites.iastate.edu/jia/files/inline-files/IROS23.pdf)) | Gait split into **removal** ("the contact force on the gaiting finger gradually decreases to zero"), relocation and addition (force ramps up). Hybrid position/impedance control with reference forces that satisfy the friction cones and are dynamically consistent with the object's motion. States: "finger removal cannot be performed in negligible time because this may cause other fingers to slip" | tool pivoting on a support plane; planned gait | Shadow hand + SCARA arm, knife and screwdriver | **the anticipation claim and the ramp baseline, on hardware** | contact-implicit planning; quantified when anticipation is needed (our Prop. 4 gives one closed-form answer) |
| **"Real-Time Force Regulation for Whole-Hand Dexterous Grasping"**, arXiv 2609.30082, Sep 2026 ([html](https://arxiv.org/html/2609.30082)) | At every control cycle, re-computes the desired contact-force distribution under friction, actuator limits and an actuation-consistency constraint; contacts can enter or leave the set | contacts geometric from proprioception + object model | simulation (pose-offset robustness), regrasp after loss | **our strongest reactive baseline (C/D)**, published | — |
| Human prehension: **"Digit force adjustments during finger addition/removal in multi-digit prehension"** ([PMC2585994](https://pmc.ncbi.nlm.nih.gov/articles/PMC2585994)); **Venkadesan & Valero-Cuevas, "Effects of neuromuscular lags on controlling contact transitions"**, 2009 ([PDF](https://mvlab.yale.edu/sites/default/files/papers/venkadesan2009a.pdf)) | Humans change the remaining digits' forces simultaneously with the removed digit's, keeping equilibrium throughout. In the second paper anticipatory torque switching (~30 ms ahead) "arises … from neuromuscular lags" | — | human experiments + model | **Anticipation is needed because of a ~30 ms lag.** This is the same mechanism as our Prop. 4 (τ_crit ≈ 13–47 ms) | robot hands with 2–5 ms force loops are far below this lag |

## 2. Grasp force optimisation (the static allocation we use)

| work | contribution | relevance |
|---|---|---|
| M. Buss, H. Hashimoto, J. B. Moore, **"Dextrous hand grasping force optimization"**, IEEE T-RA 12(3), 1996 ([PDF](https://users.cecs.anu.edu.au/~john/papers/JOUR/144.PDF)) | friction constraints as positive-definiteness, gradient flow on the PD cone, real time | the static problem (our LP with pyramids is the polyhedral version) |
| S. Boyd, B. Wegbreit, **"Fast computation of optimal contact forces"** ([PDF](https://web.stanford.edu/~boyd/papers/pdf/fast_opt_force.pdf)) | SOCP formulation, dual for lower bounds and infeasibility certificates | the SOCP variant of Prop. 2 |
| V. Lippiello, B. Siciliano, L. Villani, **"A grasping force optimization algorithm with dynamic torque constraints selection for multi-fingered robotic hands"**, ACC 2011 ([PDF](https://skoge.folk.ntnu.no/prost/proceedings/acc11/data/papers/0648.pdf)) | convex GFO with joint torque constraints, real time | the torque-limited sets F used here |
| Han, Trinkle, Li, **"Grasp analysis as linear matrix inequality problems"**, T-RA 2000 ([PDF](https://www.cse.lehigh.edu/~trink/Papers/HTLtra00.pdf)) | LMI formulation of force closure and GFO | convexity of the admissible sets (Props. 1–3) |

## 3. Locomotion and multi-contact: the same mathematics

| work | contribution | overlap |
|---|---|---|
| H. Audren, A. Kheddar, P. Gergondet, **"Stability polygons reshaping and morphing for smooth multi-contact transitions and force control of humanoid robots"** ([PDF](https://hal-lirmm.ccsd.cnrs.fr/lirmm-01256512/file/ra_letters.pdf)) | QP whole-body control with stability polygons; aims to "smoothly transition from contacts" by specifying a desired force profile on the contact being removed without endangering stability | anticipatory unloading of a contact before removal, humanoids |
| Q. Rouxel et al., **SEIKO: multi-contact whole-body force control for position-controlled robots** ([arXiv 2312.16465](https://arxiv.org/html/2312.16465v4)); SEIKO retargeting ([PDF](https://leph.io/quentinrouxel/pdf/SEIKO_Retargeting.pdf)) | "smooth multi-contact switching algorithm … for transitions in-between adding–removing new physical contacts"; explicit flexibility model to control forces indirectly | contact-removal force ramps with a compliance model (our "compliance-aware allocation") |
| Lee et al., **"Balancing of humanoid robot using contact force/moment control by task-oriented whole body control framework"**, Auton. Robots 2016 ([PDF](https://www.cs.cmu.edu/~cga/z/Lee_AURO_2016.pdf)) | contact force distribution in double support to avoid losing contact | load transfer between contacts |
| Convex MPC for quadrupeds with a gait schedule (e.g. Di Carlo et al., IROS 2018; standard, not re-verified here) | forces of legs scheduled to swing are forced to zero inside the horizon | **anticipatory redistribution emerges automatically in any MPC whose horizon contains the contact schedule**, so it is not a contribution in itself |
| R. Orsolino et al., **Actuation-consistent / Feasible Wrench Polytopes** ([arXiv 1712.02731](https://arxiv.org/pdf/1712.02731)), RA-L 2018 ([IEEE](https://ieeexplore.ieee.org/document/8358969)); **Feasible wrench set computation for legged robots** ([arXiv 2202.01628](https://arxiv.org/html/2202.01628v2)) | 6-D polytopes of wrenches realisable under friction and torque limits | our static sets E, and their projections |
| P. Fernbach, S. Tonneau, M. Taïx, **CROC** ([PDF](https://stonneau.github.io/assets/pdf/fernbach2018croc.pdf)) | "the transition feasibility problem … whether there exists a feasible" centroidal trajectory between two contact phases, solved convexly | **transition feasibility between contact modes is studied, and convex, in locomotion** |

## 4. Actuator- and controller-aware optimisation

| work | contribution | overlap |
|---|---|---|
| R. Grandia et al., **"Frequency-aware model predictive control"** ([arXiv 1809.04539](https://arxiv.org/html/1809.04539v2)), RA-L 2019 | frequency-shaped costs so plans respect "bandwidth limitations" from "compliant contacts and actuator dynamics"; ANYmal hardware | the "force-rate-aware MPC" idea, published with hardware results |
| A. Werner, R. Lampariello, C. Ott, **"Trajectory optimization for walking robots with series elastic actuators"** ([PDF](https://elib.dlr.de/94321/1/paper.pdf)) | actuator (SEA) dynamics in trajectory optimisation | actuator-aware TO |
| **"Exploiting the natural dynamics of series elastic robots by actuator-centered sequential linear programming"** ([arXiv 1802.10190](https://arxiv.org/html/1802.10190v2)) | robots "cannot instantly change their joint forces"; actuator dynamics separated, SLP | force-rate-limited TO |
| **"Operational space control under actuator bandwidth limitation"**, ICRA 2021 ([ACM](https://dl.acm.org/doi/10.1109/ICRA48506.2021.9560732)) | OSC under actuator bandwidth limits | controller-level counterpart |

## 5. Contact-implicit MPC and smoothed contact (our base method and alternative directions)

| work | contribution | relevance |
|---|---|---|
| Y. Jiang, M. Yu, X. Zhu, M. Tomizuka, X. Li, **"Contact-implicit MPC for dexterous in-hand manipulation: a long-horizon and robust approach"**, IROS 2024 ([arXiv 2402.18897](https://arxiv.org/abs/2402.18897), [IEEE](https://ieeexplore.ieee.org/abstract/document/10801751)) | CI-MPC on smoothed CQDC plus a contact-force tracking low-level controller | the reproduced baseline |
| Y. Jiang, M. Yu, X. Zhu, M. Tomizuka, X. Li, **"Robust model-based in-hand manipulation with integrated real-time motion-contact planning and tracking"** ([arXiv 2505.04978](https://arxiv.org/abs/2505.04978)); journal version **"A tactile-informed bi-level framework with complementary motion-contact planning and tracking …"**, IJRR 2026 ([doi:10.1177/02783649261511968](https://journals.sagepub.com/doi/10.1177/02783649261511968)) | tactile-informed tracking of planned contacts and forces | the 2025 follow-up. It already addresses tracking planned contact forces with feedback (overlaps our C/D) |
| T. Pang, H. J. T. Suh, L. Yang, R. Tedrake, **"Global planning for contact-rich manipulation via local smoothing of quasi-dynamic contact models"**, T-RO 2023 ([arXiv 2206.10787](https://arxiv.org/html/2206.10787v2)) | CQDC model, smoothing | the source of force at a distance |
| **"Dexterous contact-rich manipulation via the contact trust region"** ([arXiv 2505.02291](https://arxiv.org/html/2505.02291v4)) | trust region on the CQDC smoothed model | limits smoothing artefacts in planning |
| **"Certified gradient-based contact-rich manipulation via smoothing-error reachable tubes"**, RSS 2026 ([PDF](https://roboticsproceedings.org/rss22/p190.pdf)) | characterises the smoothed-vs-nonsmooth deviation "as a set-valued discrepancy" and synthesises affine feedback with reachable sets; in-hand manipulation among the tasks | **takes the "bound the execution error of smoothed plans" alternative direction (§14)**. A paper there must beat this one |
| **"Is linear feedback on smoothed dynamics sufficient for stabilizing contact-rich plans?"** ([arXiv 2411.06542](https://arxiv.org/html/2411.06542v3)) | LQR on smoothed dynamics is often insufficient; 300+ trajectories | relevant to "a-posteriori validation" |
| **"Approximating global contact-implicit MPC via sampling and local complementarity"** ([arXiv 2505.13350](https://arxiv.org/abs/2505.13350)) | sampling and local complementarity for global CI-MPC | contact discovery, which our experiments 02/11 say is the binding limitation |
| **"Complementarity-free multi-contact modeling and optimization for dexterous manipulation"** ([arXiv 2408.07855](https://arxiv.org/html/2408.07855v4)) | an alternative contact model for planning and control (Allegro, TriFinger) | an alternative to the smoothed CQDC |

## 6. Novelty verdict

- **Anticipatory force redistribution before finger removal is not novel.**
  - Hands: Buss & Schlegl 1997, the IFAC 2008 set-point planner, and Jia's group at IROS 2023 (with hardware, stating explicitly that instantaneous removal makes other fingers slip).
  - Humans: the prehension and neuromuscular-lag papers.
  - Legged robots: built into any scheduled MPC, and explicit in humanoid smooth-transition controllers.
- **Force-rate- or bandwidth-aware planning is not novel** (frequency-aware MPC, SEA trajectory optimisation).
- **Transition feasibility between contact modes as a convex problem is not novel** (CROC). Our Props. 1–3 show that, for fixed geometry, it reduces to one LP. That is standard.
- **What is not found in these searches:**
  - a closed-form criterion for when anticipation is *necessary*, of the form τ_crit ≈ √(x_tol·m/|F_i|) compared with an identified force-loop time constant. The idea is implicit in the neuromuscular-lag paper.
  - its integration into a contact-implicit planner that has no explicit schedule.
  - Our experiments show the first matters little on a hand whose force loop takes 2–10 ms. The second has nothing to prepare for, because the CQDC plans never truly release a loaded finger (experiments 06/12).
