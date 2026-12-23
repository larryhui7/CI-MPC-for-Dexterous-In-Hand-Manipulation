# contact_discovery_diagnosis/

**Question.** Why does the repo's CI-MPC (box-DDP on qsim CQDC, Jiang et al. 2024 reproduction) not autonomously discover physically executable finger gaits?

This folder holds diagnostic experiments only. Nothing in `core/`, `experiments/`, `temporal_reachability/` or `anticipatory_force_redistribution/` is modified; the engine and controllers are reused from there. The verdict, the ranked causal table and the answers to Q1–Q10 are in **`research_assessment.md`**. The literature, with verified citations, is in **`literature_review.md`**.

## Setup that is held fixed

- Free 1 kg sphere (r 40 mm), Allegro hand, μ 1.
- Planner baseline (`lab.make_cfg("free","allegro")`): h 0.1 s, N 10, κ 100, contact tolerance 25 mm, W_quat 400, W_pos 1e4, W_r 0.1 (terminal ×1), W_u 1, u_max 0.2 rad, Kp 100.
- Physical plant: Drake point contact (3e4 N/m, 1 ms). Low-level controllers are the repo's `core/sim.py` ones, with the free-sphere gains of experiment 05. The scripted oracle uses the AFR `ffr` controller.
- **Planner input semantics** (verified in `ccp.step`): u_k is a target *relative to the current state*, q_cmd = q_r,k + u_k, not an increment of the command. Drake equivalent: q_cmd = q_d + τ_ff / kp.

## Tasks

- **A.** Hold the ball while one finger relocates by Δaz ∈ {−25, +15, +25, +35}°.
  - *O0* = original objective (posture reference = start).
  - *O1* = posture reference = the relocated posture. This is the only change; it is what makes relocation worth anything in the cost.
- **B.** The baseline z-reorientation, ω_ref = 0.29 rad/s.
- **C.** Rotations larger than the fixed-contact limit (42°, `task_definitions.py`). The unmodified planner completes 365° in Drake by sliding, so this task does not in fact require a gait.

## Scripts (run from this folder with `../.venv/bin/python <script>`)

Listed in order of execution; each writes `results/<name>.json` and `<name>_log.txt`.

| script | experiment | what it does |
|---|---|---|
| `common.py`, `ddp_tools.py`, `drake_exec.py` | — | shared helpers. `ddp_tools.box_ddp_logged` is verified bit-identical to `mpc.box_ddp` (`python ddp_tools.py`). |
| `oracle_generation.py` | 1a | 36 scripted Drake finger relocations (4 fingers × destinations, timing, lift height) |
| `oracle_reconstruction.py` | 1b | demo → planner inputs (6 conversions) and reconstruction error |
| `stages.py` | 2 | pipeline stages A–G with the oracle; first stage that loses the gait |
| `gradient_analysis.py` | 6 | force/gradient vs gap, FD checks, κ, h, tolerance |
| `objective_analysis.py` | 4 | cost autopsy of 9 trajectory types × 5 objective variants × κ {100, 3000}; pinned-gait test |
| `anitescu_test.py` | 7b | force from a *separated*, tangentially moving tip, in exact / κ 3000 / κ 100 |
| `initialization_study.py` | 3 | 10 initialization classes (A–J), 2 objectives, 2 κ; 528 solves |
| `discretization_analysis.py` | 8 | h ∈ {0.1, 0.05, 0.025, 0.02, 0.01}, consistent rescaling + one naive variant |
| `smoothing_analysis.py` | 7 | κ sweep and continuation, complementarity residual, exact replay, rank correlation |
| `landscape_analysis.py` | 5 | J over (lift gap × Δaz) gait family, plus U(α) interpolation |
| `ddp_diagnostics.py` | 9 | per-iteration DDP from the oracle, plus an independent optimizer (L-BFGS-B, adjoint gradient) |
| `task_definitions.py` | 0 (C) / 10 | fixed-contact rotation limit; 22 s unmodified CI-MPC rotations (qsim / exact / Drake) |
| `closed_loop_evaluation.py` | 15 | the cheapest corrections, from zero inputs, on 16 tasks, open loop and closed loop in Drake |
| `generate_figures.py` | — | `figures/fig*.png/pdf` from the JSON files |

Representative trajectories are in `trajectories/*.npz`. They cover the demos, reconstructions, stage outputs, objective-autopsy trajectories and discretization solutions.

## Failures and exclusions (all reported, none dropped)

- **qsim solver failures.** Interior-point solver failures ("Back stepping line search exceeded", "Phase 1 cannot find a feasible solution") occurred in 62 of 528 initialization-study solves (8 at κ 100, 54 at κ 3000). They are mostly at κ 3000 with large smooth-random or noisy starts. They are counted per group in `results/initialization_log.txt` and are never silently dropped.
- **ctrl_dt.** Drake execution at h = 0.025 s uses ctrl_dt 5 ms, because h is not a multiple of the repo's 10 ms controller period. All other h values use 10 ms.
- **Thumb relocations with the contact controller.** Plans that release the thumb are not held by the repo's contact controller in Drake, *including the oracle's own plan*. The same relocations succeed with the AFR force-feedforward controller (Exp. 1a). This is an execution limitation (H8) and is reported, not excluded.
- **Missing pieces.** No videos were rendered. Exp. 10's "scripted gaiting for 360°" and "oracle-initialized CI-MPC for rotation" baselines were not built, because no rotation gait oracle exists in the repo (see `research_assessment.md` §4).
