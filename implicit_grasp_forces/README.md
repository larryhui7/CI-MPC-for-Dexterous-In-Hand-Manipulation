# Does contact relaxation implicitly generate useful internal grasp forces?

Falsification study of the claim that CI-MPC's relaxed contact model (qsim CQDC, log barrier κ = 100,
Anitescu cone = "M_L") makes plans executable in Drake because of the **internal (squeeze) forces** it plans,
which the physically exact model (De Saxcé fixed point = "M_H") does not. Verdict and the ten answers:
`research_assessment.md`. Equations: `mathematical_formulation.md`. Sources: `literature_review.md`.

Reuses: `multifidelity_cimpc/` (models M_L / M_H, 36 benchmark instances, 1,094 candidate command sequences, the
original CR / PT_L / PT_H Drake results), `core/sim.py` (Drake plant + PT controller), `anticipatory_force_redistribution/
static_feasibility.py` (friction-cone LP). Earlier study folders are not modified.

| file | phase | what |
|---|---|---|
| `ig_core.py` | – | shared helpers: grasp matrix, decomposition, cone projection, problem variants (κ, K_p, μ, mass, **gravity in qsim and Drake**) |
| `executor.py` | 0/1 | Drake PT with separately chosen motion reference, force reference and force policy (patches `sim.ctrl_contact`; bit-identical to the original PT when the policy is the plan) |
| `force_policies.py` | 1/3/4/5 | plan (raw / local frame), zero, LP allocation (min force / max margin), squeeze, gap masks, approach motion, wrench-preserving redistribution |
| `controller_audit.py` | 0 | data-path audit A1–A7 (`results/audit_log.txt`) |
| `crossed_execution.py` | 1 | 14 motion × force cells on all 1,087 valid candidates (`results/crossed_summary_main.txt`) |
| `independent_crossing.py` | 1b | crossing independently optimised plans (M_L, qsim κ 3000, M_H) incl. 4 force-mapping variants |
| `force_decomposition.py` | 2 | grasp-matrix decomposition of planned forces, r_int of λ_L − λ_H |
| `internal_force_intervention.py` | 3/4 | β-interventions, constant / matched squeeze, max-margin LP, gap masks 0.1–10 mm, approach (634-candidate pre-declared subset) |
| `source_sweeps.py` | 6/10 | re-planned sweeps over κ, K_p, μ, mass, gravity scale / direction / mismatch; execution sweeps over kp_scale, feed-forward gain, LQ force weight, effort limit |
| `minimal_models.py` | 7 | central-path law in qsim, 1D closed form, κ* hold threshold, Drake transmission map |
| `controller_tuning.py` | 8 | 7 controller families, equal 6-point budgets, train / held-out instance split |
| `nonspherical_benchmark.py` | 9 | free rod (cylinder, 0.1 / 0.3 / 1 kg, same sphere-row geometry in qsim and Drake + true-cylinder robustness) |
| `evaluate.py` | – | paired contrasts (cluster bootstrap), instance fixed-effects dose-response, gates |
| `generate_figures.py` | – | figures/fig1–fig10 |
| `tests.py` | 0 | 18 unit / sanity tests (`results/tests_log.txt`) |

Run order (each step resumable, seeds fixed): `tests.py`, `controller_audit.py`, `crossed_execution.py run`,
`independent_crossing.py run`, `force_decomposition.py`, `internal_force_intervention.py run`, `minimal_models.py`,
`source_sweeps.py run`, `controller_tuning.py run`, `nonspherical_benchmark.py run`, `evaluate.py`,
`generate_figures.py` — all with `../.venv/bin/python` from this folder.
All results are open-loop plan execution in simulation (Drake, 1 kHz plant, 100 Hz controller); no closed-loop
replanning, no delays, no hardware.
