# Anticipatory contact-force redistribution: a falsification study

**Question.** Can a contact transition be statically feasible before and after a finger release, yet
fail dynamically because the remaining fingers cannot redistribute force fast enough? If so, does
anticipating the release, by redistributing force beforehand, fix it?

**Answer: [`research_assessment.md`](research_assessment.md)** (go/no-go and all numbers). The derivations
are in [`theoretical_formulation.md`](theoretical_formulation.md); prior work is in [`literature_review.md`](literature_review.md).

Setup: the repo's Drake plant (`core/sim.build`):
- Allegro hand, palm up, holding a free sphere (r 40 mm)
- point contact at 3e4 N/m, time step 1 ms
- implicit joint PD, kp 100 N·m/rad, armature 1e-3 kg·m²

Varied:
- object mass and friction
- effort limit: 0.7 N·m (the URDF value), 2 N·m, or 10 N·m (the repo's default)
- optional actuator lag, delay and torque slew limit

None of the CI-MPC planner code is changed. The planner is not in the loop here; see the assessment for
why that is the right first test.

## Files

| file | contents |
|---|---|
| `static_feasibility.py` | Force allocation LP (friction pyramids, torque limits, minimum normal force, per-contact caps); load margin, minimum μ, residual acceleration. `python static_feasibility.py` runs its self-test. |
| `engine.py` | One Drake trial. Controllers: `pd` (A), `ffr` (B, existing reactive LP feed-forward), and `gc` (C/D, torque-mode force control with object impedance, allocation and force feedback). Schedules: `react`/wait, `sense`, `ramp` (E), `opt` (F), `oracle` (G). Also provides the actuator model, disturbances, relocation, identification inputs and the metrics. |
| `force_identification.py` | Experiment A. Force steps, ramps and random sequences; FOPDT/SOPDT fits; held-out validation. |
| `drake_experiments.py` | Experiment B (`dataset`), Experiment C (`ablation`), `stress`, `relocate`, `pdfix` |
| `redistribution.py` | The schedules (endpoints, ramp E, opt F, T*) as plain functions without Drake, for reuse; the tested closed-loop versions are in `engine.py`. |
| `reachability.py` | Numerical checks of Props. 1–4: T* = one LP versus the N-step trajectory LP; robust convexity; the lag transient bound. |
| `evaluate.py` | Wilson and bootstrap CIs, matched comparisons, correlations, and Prop. 4 versus Drake. Writes `results/summary.{txt,json}`. |
| `generate_figures.py` | `figures/fig1`–`fig6` |
| `results/` | Raw JSON from every trial, including failures and solver fallbacks (`lp_fail`). `ablation_v0_tickbug.json` is the first ablation run, kept but superseded: a rounding bug delayed some releases by one 10 ms controller tick (see the assessment, §9). |

## Reproduce (18-core laptop, 14 workers)

```bash
cd anticipatory_force_redistribution
../.venv/bin/python static_feasibility.py           # self-test, < 1 s
../.venv/bin/python reachability.py                 # Props. 1-4 checks, ~5 s
../.venv/bin/python force_identification.py run     # Experiment A, 110 trials, ~10 s
../.venv/bin/python drake_experiments.py dataset    # Experiment B, 1875 trials, ~2 min
../.venv/bin/python drake_experiments.py ablation   # Experiment C, 23920 trials (100 Hz and 1 kHz), ~20 min
../.venv/bin/python drake_experiments.py stress     # 45 transitions x 12 conditions x 15 schedules = 8100 trials
../.venv/bin/python drake_experiments.py relocate   # 60 transitions, release + relocate + recontact
../.venv/bin/python drake_experiments.py pdfix      # PD squeeze adjustment on PD's failures
../.venv/bin/python evaluate.py
../.venv/bin/python generate_figures.py
```

All trials are deterministic: Drake is deterministic, and the disturbance direction is drawn from `seed`.
`ablation`, `stress`, `relocate` and `pdfix` read `results/dataset.json` to select statically feasible
transitions, so run `dataset` first.
