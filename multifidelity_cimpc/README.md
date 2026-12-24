# multifidelity_cimpc: relaxed vs corrected contact physics in CI-MPC

The question tested here: can a relaxed contact model (qsim CQDC) and a corrected one (De Saxcé fixed point) be combined so that physical execution improves over optimizing either alone?

The tests cover RotZ (sphere and rod) and Free (z / x / y / compound rotation, plus finger relocation), using two Drake executors. Full verdict and numbers: **`research_assessment.md`**.

## Verdict (short)

**NO-GO as a method paper.**
- No multi-fidelity method improves physical success under matched budgets.
- On Free (the primary benchmark), every strategy that ends on the corrected model loses the object: 0–4/12 vs 11/12 for relaxed-only.
- The deciding factor is the **executor**:
  - The corrected model ranks plans better under command replay (Free rotation Spearman +0.55 vs −0.21; false positives 5 vs 182).
  - The relaxed model ranks plans better under the deployed force-feed-forward controller (+0.79 vs −0.08). That controller realizes the relaxed model's artificial squeeze.
- The α-homotopy is proved and validated, but as a continuation schedule it does not beat simple switching.
- Value-weighted stage selection is no better than random at equal M_H cost.

## Files

| File | Phase | What it does |
|---|---|---|
| `literature_review.md` | 0 | Verified prior art (multi-fidelity trust regions, cascaded and adaptive fidelity MPC, smoothing continuation, CTR, certified smoothed planning) |
| `mathematical_formulation.md` | 1, 5, 7 | Model hierarchy; α-homotopy P1 (strip) and P2 (force law); adjoint discrepancy P3; knapsack; executors; statistics |
| `model_hierarchy.py` | 1 | M_L / L3k / Lx / Msel / M1 / Hk / M_H / A_α; `step`, `rollout`, `use_model` (patch DDP's forward model) |
| `benchmarks.py` | 9 | 8 RotZ, 12 Free rotation, 16 Free relocation, 8 RotZ rod instances (`MF_SET=rod`), task metrics |
| `execution.py` | — | Drake executors: CR (joint PD command replay) and PT (contact controller tracking plan + forces) |
| `candidate_generation.py` | 2 | Candidate plans (DDP iterates of L / L3k / H, perturbations, scalings, oracle) → `trajectories/` |
| `ranking_experiment.py` | 2 | All models and executors on all candidates; within-instance rank statistics, cluster bootstrap |
| `gradient_alignment.py`, `landscape.py` | 3 | FD gradients, candidate-D adjoint, cosines, separated-finger share, line-search cases A–D, 2D/1D landscape slices |
| `sequential_refinement.py`, `paired_sequential.py` | 4, 5 | 17 strategies (A_L, B_H, C_f, D_HL, E_LL, G_kap, MS_L/H, AC_*), switch diagnostics, paired and matched-wall-clock stats |
| `physics_homotopy.py` | 5 | α-homotopy validation (planar P1/P2, two initializations, Allegro lifted steps) |
| `trust_region_ddp.py` | 6 | Offline ρ-acceptance evaluation; online H-gated DDP-L vs no-gate control |
| `value_sensitivity.py` | 7, 8 | δf, λ, S, V_x; hybrid rollouts; 11 stage-selection rules incl. knapsack and lagged value; generalization |
| `tests.py` | — | 9 unit tests (`../.venv/bin/python tests.py`) |
| `generate_figures.py` | — | `figures/fig1`–`fig6b` from `results/` |

`budget_allocation.py` and `adaptive_fidelity.py` from the brief's suggested layout are folded into `value_sensitivity.py` (the `knap` rule) and `sequential_refinement.py` (`AC_adapt`). `evaluate.py` is named `execution.py`, because `anticipatory_force_redistribution/evaluate.py` shadows that name on the shared path.

## Reproduce (from this directory, repo venv)

```
../.venv/bin/python tests.py
../.venv/bin/python physics_homotopy.py
../.venv/bin/python candidate_generation.py            # MF_SET=rod for the rod
../.venv/bin/python ranking_experiment.py run          # then: ranking_experiment.py analyze CR PT_L PT_H
../.venv/bin/python gradient_alignment.py ; ../.venv/bin/python landscape.py
../.venv/bin/python sequential_refinement.py run       # then: sequential_refinement.py analyze ; paired_sequential.py
../.venv/bin/python trust_region_ddp.py ; ../.venv/bin/python trust_region_ddp.py online
../.venv/bin/python value_sensitivity.py run ; value_sensitivity.py lag ; value_sensitivity.py analyze2 CR PT_L
../.venv/bin/python generate_figures.py
```

All scripts are resumable (per-instance JSON in `results/<phase>/`). Seeds are derived from instance names. Logs are in `results/*_log.txt`. Total compute on this laptop was about 1.5 h.

## Benchmark settings (preserved from the repository)

- **RotZ** (`lab.make_cfg("rotz", "allegro")`): h 0.1 s, N 10, κ 100, u_max 0.05 rad, ω_ref 0.79 rad/s, w_obj 100, 0.1 kg. Start states: grasp plus qsim closed-loop states at k = 10/20/30, both directions.
- **Free** (`contact_discovery_diagnosis.common.problem`): u_max 0.2, ω_ref 0.29 rad/s, w_obj [400×4, 10⁴×3], 1 kg, gravity. Rotation targets about z / x / y / (1,1,1)/√3 from 3 starts. Relocation: the 16 demo tasks with their terminal-weight objective.
- **Rod**: the experiments/10 horizontal rod (140 mm, 0.1 kg) on the RotZ hinge.
- **Success criteria:**
  - RotZ: ≥ 50 % of commanded yaw.
  - Free rotation: ≥ 50 % along the axis, ≤ 10° off-axis, ≤ 10 mm position error, not dropped.
  - Relocation: held and ≥ 50 % of the target contact shift.
  - All evaluated after a 5-step hold.

No real-time claims are made. The Python M_H replica is 3–9× slower than qsim.
