# Literature review (verified December 2026)

Verification: entries marked ✔ were checked against the arXiv abstract page or the publisher / search-index
listing this session (Composio SERPER search + scrape). Entries marked ◦ are classical references cited from the
standard literature, not re-opened this session. Nothing below is quoted beyond the abstract-level content checked.

## A. The systems studied here

* ✔ **Jiang, Y., Yu, M., …, Li, X.** (first / last authors as listed by arXiv and Semantic Scholar; the full author
  list and the conference venue were not re-checked) "Contact-Implicit Model Predictive Control for Dexterous
  In-hand Manipulation: A Long-Horizon and Robust Approach", arXiv:2402.18897 (v1 Feb 2024, v3 Nov 2024).
  High-level CI-MPC on a quasi-dynamic (CQDC) model produces contact plans tracked by a low-level controller;
  20 Hz on the 23-DoF in-hand rotation task. This is the planner this repo reimplements (`core/`).
* ✔ **Jiang, Y. et al. (with Li, X.)** "A Tactile-Informed Bi-Level Framework with Complementary Motion-Contact
  Planning and Tracking for Robust Model-Based In-Hand Manipulation", arXiv:2505.04978 (v1 May 2025, v2 Nov 2026);
  journal version in IJRR (SAGE, doi 10.1177/02783649261511968, Dec 2026). Low level tracks the CI-MPC's reference
  finger motions **and contact forces** "through a hand force-motion model and tactile feedback". This is the
  closest relative of the PT executor (`ctrl_contact`): it consumes the planner's forces. Neither abstract
  discusses *which part* of the planned force (net wrench vs internal) the low level benefits from, nor that the
  planned forces are a smoothing artefact at a distance.
* ✔ **Pang, T., Suh, H.J.T., Yang, L., Tedrake, R.** "Global Planning for Contact-Rich Manipulation via Local
  Smoothing of Quasi-dynamic Contact Models", arXiv:2206.10787; IEEE T-RO 2023. Introduces the CQDC model and its
  log-barrier analytic smoothing; explicitly interprets the barrier as "the potential of a force field whose
  strength is inversely proportional to the distance" — i.e. **force at a distance is known and documented**.
* ✔ **Pang, T.** PhD thesis, MIT 2023 ("Planning, Sensing, and Control for Contact-rich Robotic Manipulation…"):
  "smoothing introduces some form of aphysical behavior into contact dynamics (such as the 'force-at-a-distance'
  effect…)".
* ✔ **Suh, H.J.T. et al.** "Dexterous Contact-Rich Manipulation via the Contact Trust Region", arXiv:2505.02291
  (2025): states that smoothing "produces force from a distance" and constrains the model's use with a trust
  region; treats the artefact as an error to bound, not as a resource.
* ✔ Suh, Pang, Tedrake, "Bundled gradients through contact via randomized smoothing", IEEE RA-L 2022 (cited in the
  two entries above).
* ◦ Posa, Cantu, Tedrake, "A direct method for trajectory optimization of rigid bodies through contact", IJRR 2014
  (relaxed complementarity; the "force-at-a-distance" phrase traces to this line of work).
* ◦ Anitescu, "Optimization-based simulation of nonsmooth rigid multibody dynamics", Math. Prog. 2006 (the convex
  cone relaxation underlying CQDC); De Saxcé & Feng 1998 (bipotential; the exact model M_H of the previous study).

## B. Internal / squeeze forces in grasping (the vocabulary of this study)

* ◦ Kerr & Roth, "Analysis of multifingered hands", IJRR 1986; Yoshikawa & Nagai, "Manipulating and grasping
  forces in manipulation by multifingered robot hands", IEEE T-RA 1991 (decomposition into manipulating /
  grasping = internal forces, null space of the grasp matrix).
* ✔ Buss, Hashimoto & Moore, "Dextrous hand grasping force optimization", IEEE T-RA 1996 (search index:
  users.cecs.anu.edu.au … 144.PDF); Han, Trinkle & Li, "Grasp analysis as linear matrix inequality problems",
  IEEE T-RA 2000 (✔ index). Grasp-force optimisation chooses the internal force to satisfy friction with margin.
* ◦ Murray, Li & Sastry, *A Mathematical Introduction to Robotic Manipulation*, 1994; Prattichizzo & Trinkle,
  "Grasping", *Springer Handbook of Robotics* (✔ index: link.springer.com … 978-3-540-30301-5_29).
* ◦ Hanafusa & Asada, "Stable prehension by a robot hand with elastic fingers", 1977 (elastic / minimum-potential
  grasp, the exact-model limit in `mathematical_formulation.md` §4).

## C. Recent surveys / context found (2025–2026)

* ✔ Zhu, B.K. et al., "Dexterous manipulation with robotic hands: a contact-centric perspective from explicit
  contact models to learned policies", *National Science Review* 13(21) nwag618, 2026 — surveys smoothed / relaxed
  contact formulations for CI-MPC.
* ✔ Beker et al., "A Tutorial on Complementarity-Based Contact Models for Robotics", 2026 (UPenn DAIR).
* ✔ CoRL 2026 workshop "Open Problems in Contact-Rich Loco-Manipulation" (a natural workshop venue).

## D. Novelty check for the stated proposition

Proposition tested here: *"the contact relaxation of CI-MPC improves execution because its artefactual
force-at-a-distance becomes, through force feed-forward tracking, an internal grasp force that the physically
correct model does not plan."*

* The artefact itself (force at a distance ∝ 1/(κ · distance)) is **known and documented** (Pang et al. 2023,
  Pang thesis, Suh et al. 2025). Its scaling law is a textbook central-path property.
* That executors use the planner's forces is **known** (Jiang et al. 2024 low level; Jiang et al. 2025/2026 tactile
  force-motion tracking).
* I found **no** paper (searches: CI-MPC + internal force; smoothed contact + grasp force / squeeze; force at a
  distance + robustness / execution; Contact-Trust-Region and Jiang follow-ups) that (i) decomposes the planned
  CI-MPC forces into wrench and null-space parts, (ii) shows causally (crossed execution, β-interventions) that
  the null-space part is what makes relaxed plans executable under gravity, or (iii) gives the closed-form
  1/(κ h s*) squeeze and the κ* hold threshold. This is "absence of evidence" from a limited search (≈10 queries),
  not proof of novelty.
* **But** the practically equivalent remedy — command an explicit squeeze / grasp-force margin — is classical
  (BHM 1996; every grasp controller with a minimum normal force). Our own data show a constant 10 N squeeze or a
  min-force allocation with a safety factor recovers most of the effect (see `research_assessment.md`). So the
  contribution would be an **explanation** of an observed CI-MPC phenomenon, not a new capability.

Composio cost for this review: 2 batches, $0.0036.
