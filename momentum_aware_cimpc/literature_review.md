# Literature review (Phase 0), searched 2026-12-23

Reading depth: **read** = full text (or the stated sections) read for this study; **abstract** = abstract /
search snippet only; **index** = located, not read. Quotes are verbatim and short. Earlier reviews in this
repository (contact_boundary_layer/, multifidelity_cimpc/, contact_discovery_diagnosis/) cover smoothing,
multi-fidelity MPC and contact discovery; they are not repeated.

## 1. The work being extended

- **Jiang et al., "Contact-Implicit Model Predictive Control for Dexterous In-hand Manipulation: A
  Long-Horizon and Robust Approach", IROS 2024, arXiv 2402.18897** — **read** (v3 HTML, all sections).
  CQDC planner, state `x = q` only; "'Quasi-dynamic' refers to manipulation under negligible inertia effects,
  in which the momentum does not accumulate" (Sec. III); h = 0.1 s, N = 10, κ = 100; Allegro, Drake
  simulation only; 20 Hz. On the supported Free sphere (Sec. IV-B2): "the rolling contacts result in highly
  dynamic movements of the object, which violates the quasi-dynamic assumption and degrades the performance.
  We temporarily increase the damping of the object." Future work: "designing special high-level objectives
  and enforcing the system to be quasi-dynamic at a low level". No momentum-aware model is proposed.
- **Jiang et al., arXiv 2505.04978 (v1 "Robust Model-Based In-Hand Manipulation with Integrated Real-Time
  Motion-Contact Planning and Tracking"; v2 "A Tactile-Informed Bi-Level Framework…", IJRR 2026, doi
  10.1177/02783649261511968)** — **read** (Sec. 3, 9 verbatim; numbers in 7–8 from summaries).
  Still quasi-dynamic (no velocity state). Limitations: "It is therefore challenging to handle tasks where
  inertia cannot be neglected"; future work replaces CQDC with "learned contact-based dynamics models … to
  enable more dynamic motions". LEAP hand hardware, ~10 Hz high level.
- **Pang, Suh, Yang, Tedrake, "Global Planning for Contact-Rich Manipulation via Local Smoothing of
  Quasi-dynamic Contact Models", T-RO 39(6) 2023, arXiv 2206.10787** — **read** (HTML v2; Secs. I, III, IX
  verbatim; IV–VII from summary). Eq. 23b: `(ε/h) M_u δq_u = h τ_u + Σ J_uᵀλ`, ε "a small regularization
  constant", ε = 1 "Mason's classical definition of quasi-dynamic". Model "approximate[s] the second-order
  dynamics well if the system considered is highly damped"; "the momentum gained at every step due to external
  impulses is discarded at the next time step"; Sec. IX-B1: "the necessary damping to uphold the quasi-dynamic
  assumption does not always exist on 3D systems". No statement that keeping `M v_l` recovers Anitescu
  stepping (we found none), though it is immediate.
- **Pang & Tedrake, "A Convex Quasistatic Time-stepping Scheme for Rigid Multibody Systems with Contact and
  Friction", ICRA 2021, arXiv 2110.10107** — **read** (text extracted from the arXiv PDF). Derives the scheme
  from `M q̈ + (D + C) q̇ + K(q − q̄) = τ_ext` by "Discarding terms related to velocity and acceleration";
  robots as impedances; Anitescu's convex relaxation; unique contact forces via robot compliance.

## 2. Dynamic (second-order) time stepping — the model MCQDC reduces to

- **Anitescu, "Optimization-based simulation of nonsmooth rigid multibody dynamics", Math. Prog. 105:113–143
  (2006), doi 10.1007/s10107-005-0590-7** — **abstract**. Convex (cone) relaxation of Coulomb friction for
  BE velocity-level stepping. MCQDC = this scheme with massless impedance fingers (our Prop. 2).
- **Stewart & Trinkle, IJNME 39(15) 1996** — **index**. LCP velocity-level stepping.
- **Tasora & Anitescu (2011), https://www.osti.gov/biblio/1035452** — **index**. Cone complementarity.
- **Castro, Permenter, Han, "An Unconstrained Convex Formulation of Compliant Contact", T-RO 2023 (Drake SAP)**
  — **read** (title/abstract and solver sections from the PDF text). Second-order convex contact used by our
  Drake plant's family of solvers.
- **Castro, Han, Masterjohn, "(A Theory of) Irrotational Contact Fields", arXiv 2312.03908** — **read**
  earlier (contact_boundary_layer/). Notes the barrier force law has "a parameter with energy units and
  non-physical action at infinite distance" (search snippet; consistent with our Prop. 5, which makes the
  energy budget of κ explicit) and Anitescu gliding ∝ h μ‖v_t‖.

## 3. Velocity-retaining convex/closed-form contact models in manipulation MPC

- **W. Jin, "Complementarity-Free Multi-Contact Modeling and Optimization for Dexterous Manipulation", RSS
  2025, arXiv 2408.07855** — **read** (Sec. III verbatim, rest summary). Quasi-dynamic model
  `ε M_o v_o = h τ_o + Σ Jᵀλ`, impedance robot "viewed as a 'spring' with stiffness K_r"; MPC 50–100 Hz.
  Sec. VI-B (summary, to verify): a **full dynamic extension** `M(q)v⁺ − M(q)v = hτ + ΣJᵀΛ` — i.e. the same
  "add the previous-velocity term" step, in a closed-form model. Full investigation "left for future work".
- **Xie, Xiang, Posa, Jin, "Where to Touch, How to Contact: A Hierarchical RL-MPC Framework…", arXiv
  2601.10930** — **read** (to Sec. VI-A). Uses the quasi-dynamic complementarity-free model with object mass
  `M_o`; no previous-velocity term; planar pushing, Franka.
- **Yang & Posa, "Dynamic On-Palm Manipulation via Controlled Sliding", RSS 2024, arXiv 2405.08731** —
  **abstract**. Full-dynamics (C3-based) contact-implicit MPC for dynamic manipulation on a palm.
- **Aydinoglu, Wei, Posa et al., C3 / "Consensus Complementarity Control"** — **index** (cited via the
  above). Full dynamic LCP models in real-time MPC.
- **Le Cleac'h, Howell, …, Manchester, "Fast Contact-Implicit Model-Predictive Control", T-RO 2024, arXiv
  2107.05616** — **abstract**. Second-order CI-MPC with relaxed complementarity.
- **Kurtz, Castro, Önol, Lin, "Inverse Dynamics Trajectory Optimization for Contact-Implicit MPC", IJRR 2025,
  doi 10.1177/02783649251344635, arXiv 2309.01813** — **abstract**. Second-order, hydroelastic-like compliant
  contact, > 100 Hz on hardware.
- **Li, Culbertson, Kurtz, Ames, "DROP", arXiv 2409.14562** — **abstract**. Sampling MPC with full MuJoCo
  dynamics, LEAP hand.
- **Howell et al., "Predictive Sampling: Real-time Behaviour Synthesis with MuJoCo" (MJPC), 2022** — **index**.
- **Shi, Woodruff, Umbanhowar, Lynch, "Dynamic In-Hand Sliding Manipulation", T-RO 2017,
  doi 10.1109/TRO.2017.2693391** — **abstract**. Explicitly dynamic in-hand manipulation (inertia used).

## 4. Quasi-dynamic planners, validity, smoothing

- **Cheng, Huang, Hou, Mason, "Contact Mode Guided Motion Planning for Quasidynamic Dexterous Manipulation in
  3D", ICRA 2022, arXiv 2105.14431** — **abstract/snippet**: "We assume accelerations do not integrate into
  significant velocities."
- **Aceituno-Cabezas & Rodriguez, "A Global Quasi-Dynamic Model for Contact-Trajectory Optimization in
  Manipulation", RSS 2020, doi 10.15607/RSS.2020.XVI.047** — **abstract**.
- **Suh, Pang, Zhao, Tedrake, "Dexterous Contact-Rich Manipulation via the Contact Trust Region", IJRR 2026,
  arXiv 2505.02291** — **read** earlier (Sec. 2). CQDC-based MPC; hydroplaning artefact.
- **"Is Linear Feedback on Smoothed Dynamics Sufficient for Stabilizing Contact-Rich Plans?", arXiv
  2411.06542** — **abstract/snippet**: smaller κ, more force-at-a-distance.
- **Li et al., "Certified Gradient-Based Contact-Rich Manipulation via Smoothing-Error Reachable Tubes", RSS
  2026, arXiv 2602.09368** — **abstract**: smoothing error "can accumulate over time"; bounds it with tubes.
  Closest prior treatment of accumulated smoothing error (our Prop. 5 is a one-line energy version of it, for
  the κ-barrier with momentum).
- **CQDC-Warp, arXiv 2610.21349** — **abstract**. GPU batched quasi-dynamic simulation for MPC; still
  quasi-dynamic.
- **Physics-Informed Eikonal Caging, arXiv 2606.22143** — **abstract** (found earlier): quasi-dynamic model
  with a velocity disturbance treated as uncertainty.
- A general search for a quantitative quasi-static validity criterion (damping/inertia ratio, contact-aware)
  found only qualitative conditions ("overdamped regime", "slow inputs", "highly damped") — arXiv 2307.10489,
  2206.10787, 2105.14431. We found no contact-aware retention-operator criterion; this is **not** a claim that
  none exists (singular-perturbation reductions of impedance-controlled contact are classical).

## 5. What the literature settles for this project

1. Adding `M ν_prev` (and physical `M` in Q) to CQDC is Anitescu's second-order step with massless impedance
   fingers. Pang & Tedrake 2021 derive CQDC by deleting exactly these terms; Jin 2025 states the analogous
   dynamic extension for his model. **Not novel.**
2. Full-dynamics CI-MPC for dexterous / dynamic manipulation exists (Le Cleac'h, Kurtz IDTO, Yang & Posa, DROP,
   MJPC). A momentum-augmented CQDC competes with these, not with nothing.
3. Jiang et al.'s remedy for the dynamic Free sphere was increased object damping; their stated future work
   is objectives/low-level enforcement, and the 2025 journal version points to learned dynamics.
4. Possible remaining novelty (assessed in research_assessment.md): (i) the matched-pair measurement of
   *when* momentum matters for CI-MPC; (ii) a contact-aware retention criterion; (iii) the explicit energy
   budget of the κ-barrier when momentum is retained. Each is modest.

Web access was available; novelty statements are bounded by the searches listed (no exhaustive database
search, Dec 2026 preprints may be missing).
