# Novelty matrix (Phase 0)

Columns: model order (QD = quasi-dynamic / velocity reset, 2nd = retains velocity); object momentum state;
robot model; contact model; smoothing; MPC/planner; rate & hardware; dexterous in-hand?; what it does that
this project would claim. Reading depth in literature_review.md.

| # | paper | order | object ν in state | robot | contact | smoothing | planner | rate / hw | in-hand | overlap with "momentum-aware CQDC" |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Jiang+ IROS 2024 (2402.18897) | QD | no | massless impedance | Anitescu SOCP | log barrier κ=100 | Box-DDP CI-MPC, N=10, h=0.1 | 20 Hz, Drake sim | yes (Allegro) | the baseline; identifies dynamic Free sphere as a failure, fixes by object damping |
| 2 | Jiang+ IJRR 2026 (2505.04978) | QD | no | massless impedance + tactile low level | Anitescu SOCP | κ | bi-level CI-MPC | ~10 Hz, LEAP hw | yes | limitation stated; future work = learned dynamics |
| 3 | Pang+ T-RO 2023 (2206.10787) | QD (ε M/h) | no | massless impedance | Anitescu SOCP | log barrier / randomized | RRT + smoothing | offline | yes | defines CQDC; notes highly damped requirement, momentum discarded |
| 4 | Pang & Tedrake ICRA 2021 (2110.10107) | quasistatic | no | massless impedance | Anitescu QP | none | simulator | – | – | derivation by deleting the velocity terms we restore |
| 5 | Anitescu Math. Prog. 2006 | 2nd (BE) | yes | rigid multibody | Anitescu cone | none | simulator | – | – | **MCQDC is this scheme** with massless impedance fingers |
| 6 | Castro+ T-RO 2023 (SAP) | 2nd | yes | full dynamics | compliant convex | regularised | simulator (Drake) | – | – | our execution plant family |
| 7 | Jin RSS 2025 (2408.07855) | QD + dynamic ext. (Sec. VI-B) | ext.: yes | impedance spring | complementarity-free closed form | intrinsic | CI-MPC | 50–100 Hz, sim (+hw per abstract) | yes (TriFinger, Allegro on-palm) | already writes the dynamic (M v_prev) extension of a QD contact model |
| 8 | Xie, Xiang, Posa, Jin (2601.10930) | QD (object M_o) | no | impedance | complementarity-free | intrinsic | RL + MPC | Franka | no (pushing) | – |
| 9 | Yang & Posa RSS 2024 (2405.08731) | 2nd | yes | full | LCP (C3) | ADMM | CI-MPC | real-time, hw | on-palm | dynamic manipulation by full-order CI-MPC |
| 10 | Le Cleac'h+ T-RO 2024 (2107.05616) | 2nd | yes | full | relaxed complementarity | interior-point relaxation | CI-MPC | real-time, sim/hw (legged) | no | full-order CI-MPC |
| 11 | Kurtz+ IJRR 2025 IDTO (2309.01813) | 2nd | yes | full | compliant | intrinsic | inverse-dynamics TO MPC | >100 Hz, hw | some (hand demos) | full-order CI-MPC fast enough on hw |
| 12 | Li+ DROP (2409.14562) | 2nd | yes | full | MuJoCo | sampling | sampling MPC | real-time, LEAP hw | yes | full-order sampling MPC in-hand |
| 13 | Shi+ T-RO 2017 | 2nd | yes | full | analytic sliding | – | planning | hw | yes | dynamic in-hand sliding uses inertia deliberately |
| 14 | Cheng+ ICRA 2022 (2105.14431) | QD | no | – | contact modes | – | sampling planner | offline | yes | assumes "accelerations do not integrate into significant velocities" |
| 15 | Suh+ IJRR 2026 (2505.02291) | QD | no | impedance | CQDC | κ + trust region | iLQR/MPC | sim + hw | yes | CQDC MPC, notes smoothing artefacts |
| 16 | Li+ RSS 2026 (2602.09368) | QD smoothed | no | – | smoothed | κ | certified gradient planning | – | some | bounds *accumulated* smoothing error (closest to Prop. 5) |
| 17 | CQDC-Warp (2610.21349) | QD | no | impedance | CQDC | κ | batched MPC (GPU) | GPU | yes | scales CQDC, keeps QD |
| 18 | Aceituno-Cabezas & Rodriguez RSS 2020 | QD | no | – | MI-convex | – | global MIQP | offline | – | – |

## Conclusion of the audit

- **Adding `M v_prev` to CQDC = standard Anitescu time stepping with massless actuated fingers.** Confirmed
  analytically and numerically (≤ 4e-8, cqdc_audit.py). Row 5 is the model; row 7 writes the same extension
  for a sibling model. No novelty can be claimed for the model.
- **Contact-dependent retention Γ** is, in the fixed-mode regime, backward Euler of the singular-perturbation
  (Schur-complement) reduced model — classical. Not novel as a model; it is usable as a *diagnostic*.
- **Possible true novelty** (all small; evaluated in research_assessment.md): matched-pair quantification of
  when momentum matters to CQDC planning (Prop. 1 + Gate 1); a contact-aware validity criterion from the
  planner's own linearisation (AUC 0.99 held-out vs 0.62 contact-blind); the explicit `2n_c/κ` energy budget
  showing that CQDC's velocity reset is what hides barrier energy injection; the negative closed-loop result
  that, with matched damping, momentum adds nothing measurable to the tested CI-MPC tasks.
