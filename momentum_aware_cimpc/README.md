# Momentum-aware convex contact dynamics for CI-MPC — falsification study

Question: does restoring object momentum in the CQDC model used by Jiang et al.'s CI-MPC (IROS 2024) fix
long-horizon dexterous manipulation of weakly damped objects, and is there an IROS-level contribution in it?
Verdict and answers to every question of the brief: **research_assessment.md**.

## Files

| file | phase | what |
|---|---|---|
| literature_review.md, novelty_matrix.md | 0 | sources read, 18-paper matrix, novelty audit |
| mathematical_formulation.md | 1, 3, 5, 8 | CQDC as implemented, MCQDC, derivatives, MPC |
| theoretical_analysis.md | 5–7 | Props. 1–6 with proof / numerical status |
| research_assessment.md | – | verdict, gates, answers |
| common.py | – | problem setup (RotZ sphere/rod, Free sphere/rod, supported sphere), Drake rig, helpers |
| cqdc_audit.py | 1 | parameters, replica-vs-qsim, MCQDC = Anitescu, plant-vs-model check |
| momentum_dynamics.py | 3, 8 | `Model(kind=cqdc/mcqdc/exp/gamma/qdphys)` on x = [q_r, q_o, ν_o], analytic Jacobians |
| qsim_momentum.patch | 3 | qsim C++ working-tree diff vs upstream (hunks marked `[momentum patch]` are this study's: `calc_dynamics_with_tau_u`, `get_Dv_nextDtau_h`, `get_v_star`; the others pre-date it) |
| tests.py | 4 | validation tests T1–T8, T10, T11, D1 (FD derivatives) → results/tests.json |
| prediction_experiments.py | 2 (Gate 1), 4 (Gate 2) | matched-pair Drake experiments, model predictions → results/pairs*, pairs_rows.csv |
| momentum_retention.py | 6 + theory | Γ spectrum, energy bounds (Props. 4–5), Γ variants → results/momentum_retention.json, gamma_variants.csv |
| validity_criterion.py | 7 | contact-aware criterion vs baselines, held-out → results/validity_* |
| momentum_ddp.py | 9 | unchanged Box-DDP with the augmented model; momentum-aware costs |
| closed_loop_evaluation.py | 11–14 | RotZ closed loop in Drake: planners A / Ab / Q0 / F (/Fk/Fv), controllers contact / pd, 7 tasks, seeds |
| closed_loop_free.py | 11–13 | Free sphere, supported sphere, Free rod closed loop |
| analyze_closed_loop.py | 16 | paired statistics, noise floor, in-loop one-step prediction → results/closed_loop*_summary.json |
| computational_analysis.py | 15 | single-process timing (idle machine) → results/computational.json |
| generate_figures.py | – | figures/fig01–fig12 |

Not created as separate files (content lives elsewhere): reduced_dynamics.py (Schur reduction is Prop. 3,
checked numerically in momentum_retention.py), analytical_derivatives.py (in momentum_dynamics.py, checked by
tests.py D1), momentum_tracker.py / dynamic_experiments.py (closed_loop_evaluation.py tasks), benchmarks.py
(common.py systems).

## Reproduce

    # qsim with the binding (external/quasistatic_simulator, already built here):
    #   git apply qsim_momentum.patch; cmake --build build --target qsim_cpp
    cd momentum_aware_cimpc
    ../.venv/bin/python cqdc_audit.py
    ../.venv/bin/python tests.py
    ../.venv/bin/python prediction_experiments.py run pairs sweeps && ../.venv/bin/python prediction_experiments.py analyze
    ../.venv/bin/python validity_criterion.py build
    ../.venv/bin/python momentum_retention.py && ../.venv/bin/python momentum_retention.py variants
    ../.venv/bin/python closed_loop_evaluation.py run main      # then: seeds, secondary
    ../.venv/bin/python closed_loop_free.py run main            # then: seeds, rod
    ../.venv/bin/python analyze_closed_loop.py rotz; ../.venv/bin/python analyze_closed_loop.py free
    ../.venv/bin/python computational_analysis.py               # idle machine
    ../.venv/bin/python generate_figures.py

All runs are cached by a hash of their spec (results/…/<hash>.json, trajectories/…/<hash>.npz) and resumable.
Set `OMP_NUM_THREADS=1` when running grids in parallel.

## Deviations from the original setup (all stated where used)

- Supported sphere: the repository's 30 mm pedestal intersects Allegro link_5 by 1.7 mm (qsim Phase-1
  infeasible), so a 20 × 20 × 10 mm pad is used; with it the *unmodified* repository pipeline also loses the
  1 kg ball (28 mm drift in 2.5 s). The supported closed-loop results are therefore reported but not used for
  conclusions; the fingers-only Free sphere is the floating benchmark.
- Rods use the sphere-row geometry in both qsim and Drake (`rod_shape = "spheres"`).
- Closed-loop in-loop solve times were measured under heavy parallel load; computational claims use
  computational_analysis.py only.
