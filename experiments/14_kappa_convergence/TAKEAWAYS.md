# 14 Optimization convergence and computational cost vs κ (free sphere, Allegro)

Evidence tags: **[obs]** observed in our runs · **[math]** derived / read from code.

Script: `run.py` (experiments) and `report.py` (tables, figures, videos). Results: `results/`
(`summary_*.csv`, `summary.json`, per-solve JSON in `matched/`, `matchedB/`, `closed/`, `model/`,
figures `kappa_matched.png`, `kappa_closed.png`, videos `videos/allegro_kappa<K>.mp4`).

```
.venv/bin/python experiments/14_kappa_convergence/run.py env check matched closed matchedB model report video
```

## Setup (identical for every κ)

| | |
|---|---|
| Task | the repo's free-rotation setup: Allegro, free 6-DOF sphere (r 40 mm, 1 kg, μ 1, gravity; no hinge, pedestal or weld), rotate about z at ω_ref 0.29 rad/s for 8 s (80 MPC steps), initial grasp with tips 1 mm off the ball |
| Planner | box-DDP on the smoothed CQDC; h 0.1 s, N 10, u_max 0.2 rad, W_o = diag(400 ×4, 10⁴ ×3), W_r 0.1, W_u 1, Kp 100, contact_detection_tolerance 25 mm, budget 100 iterations (first solve) / 20 (each later solve), μ_init 1e-3, tol_step 1e-6, tol_rel_cost 1e-5, SCS |
| κ | {50, 100, 500, 1000, 2000, 5000}; only the planner's κ changes |
| Physics | `core/sim.py` Drake plant (1 kHz, point contact k 3·10⁴ N/m, d 5 s/m, effort 10 N m), paper's contact controller at 100 Hz with the gains tuned on this task at κ = 100 (cc_w_f 0.1, cc_w_u 30, kp_scale 0.5), **not retuned per κ** |
| Reset | every trial: fresh qsim model and Drake plant, U = 0 cold start, then the shifted plan as warm start (`mpc.shift`); a solve that raises at k > 0 executes the shifted previous plan (counted as a solver failure) |
| Machine | Apple M5 Pro (18 cores), 48 GB, macOS 26.7.1, Python 3.13.2, NumPy 2.5.4, SciPy 1.18.1, Drake 1.58.0; commits in `results/env.json`. Deterministic (no seeds involved). Runs sequential in one process, nothing else running; repeats interleaved across κ |

**Smoothing convention [math, obs].** qsim solves min_v κ(½vᵀQv − τ_hᵀv) − Σ log(w₀² − ‖w_t‖²)
(`quasistatic_simulator.cc`), i.e. a log barrier of weight 1/κ, with λ = 2/(κd)·[w₀, −w_t]. Larger κ = less
smoothing. Checked numerically (`run.py check`): finger 1's force on the ball from a 10 mm gap is
5.9 / 3.0 / 0.61 / 0.31 / 0.15 / 0.06 N at κ = 50 … 5000.

**Objective [math].** The DDP objective is exactly tracking + homing + effort + terminal (Eqs. 3–5,
`mpc.make_costs`); the barrier term is inside the dynamics, not in the objective. Split per solve and checked to sum
to the reported total. Because the dynamics differ with κ, the same objective is also evaluated for each plan's
controls rolled out in two common models: the exact (unsmoothed) CQDC and the κ = 100 model.

**Timing [def].** Solve time = wall-clock (`perf_counter`) of one `mpc.box_ddp` call: initial rollout, qsim
linearizations, backward passes, line-search rollouts. Excludes building the cost, contact-force extraction, the
low-level controller and the physics. CPU time recorded too. Model construction (0.07 s) is reported separately;
the first solve after building a model was no slower than later ones.

**Instrumentation.** `core/mpc.py` box_ddp now also returns `info["log"]`: per iteration the elapsed time, the
objective, whether a step was accepted, α, μ, forward rollouts tried and rollouts that raised. It doesn't change the
solve (checked: iterates identical to before).

## A. Matched initial optimization (same x₀, U = 0, budget 100; 10 timed repeats + 1 warm-up)

| κ | iterations (all accepted) | termination | solve time, median [min–max] | ms / iteration | J₀ own model | J_f own model | J_f, exact contact | J_f, κ = 100 model |
|---|---|---|---|---|---|---|---|---|
| 50 | 21 | rel. cost decrease < 1e-5 | 0.51 s [0.50–0.51] | 24.2 | 22.4 | 0.038 | 4.06 | 0.97 |
| 100 | 68 | same | 1.76 s [1.75–1.77] | 25.9 | 32.6 | 0.035 | 1.78 | 0.035 |
| 500 | 34 | same | 0.94 s [0.93–0.96] | 27.6 | 50.4 | 0.032 | 0.48 | 1.74 |
| 1000 | 48 | same | 1.34 s [1.34–1.40] | 28.0 | 58.1 | 0.030 | 0.27 | 3.09 |
| 2000 | 43 | same | 1.25 s [1.25–1.27] | 29.2 | 68.3 | 0.026 | 0.15 | 6.60 |
| 5000 | 82 | same | 3.18 s [3.17–3.26] | 38.8 | 80.7 | 0.028 | 0.077 | 5.00 |

Initial objective in the exact model: 97.1 for every κ (same x₀ and U). Every repeat reproduced the same iterates.

- **[obs] Every κ converges; iterations are not monotonic in κ** (21–82). No rejected steps, no failures.
- **[obs] Time per iteration rises monotonically with κ** (24 → 39 ms, +60 %). Consistent with the barrier-smoothed
  CQDC solve doing more work as the barrier stiffens; not profiled inside qsim.
- **[obs] The starting objective rises with κ** (22 → 81) for the same controls: with less force at a distance, the
  zero-control rollout lets the ball sag and lag.
- **[obs] Final own-model objectives are all ~0.03 and are not comparable.** The same plans scored in exact contact
  rank the opposite way from κ: κ = 5000 lowest (0.077), κ = 50 highest (4.06). Scored in the κ = 100 model, each
  plan is worse the further its κ is from 100. A plan is optimal for its own model only.

## B. Closed-loop free rotation in Drake (3 repeats; trajectories identical across repeats)

"In the hand" = before the ball centre is 30 mm below its start (the website's speed-based detector,
> 100 mm/s for 50 ms, fires earlier on transient rattles: 1.56 s at κ = 2000, 1.68 s at κ = 5000; both are reported).

| κ | outcome | rotation / mean \|yaw error\| in the hand | first (cold) solve | warm solves in the hand: n, median [p10–p90] | median iterations | at 20-iteration limit | converged | qsim failures | ms / iteration |
|---|---|---|---|---|---|---|---|---|---|
| 50 | held 8 s | 99 % / 1.66° | 0.50–0.72 s, 21 it | 237, 449 ms [287–693] | 16 | 33 % | 67 % | 0 | 28 |
| 100 | held 8 s | 99 % / 1.06° | 1.77–1.79 s, 68 it | 237, 539 ms [355–885] | 20 | 48 % | 52 % | 0 | 28 |
| 500 | held 8 s | 100 % / 0.54° | 0.91–1.11 s, 34 it | 237, 623 ms [474–745] | 20 | 56 % | 44 % | 0 | 32 |
| 1000 | held 8 s | 99 % / 0.57° | 1.33–3.31 s, 48 it | 237, 679 ms [461–1048] | 20 | 68 % | 32 % | 0 | 36 |
| 2000 | **fell at 5.0 s** | 105 % / 0.97° (to 5 s) | 1.24–1.64 s, 43 it | 147, 755 ms [615–997] | 20 | 80 % | 20 % | 0 | 38 |
| 5000 | **fell at 1.9 s** | spun +23° at 1.8 s / 2.80° | 3.14–5.16 s, 82 it | 57, 909 ms [695–1290] | 20 | 95 % | 0 % | 3 (1 per repeat) | 46 |

After the fall (not comparable, the ball is gone): κ = 2000 30 solves, median 23 ms; κ = 5000 60 solves, median
171 ms, 39 rejected iterations per repeat. Termination never hit the μ limit (no line-search failure).

- **[obs] Warm-started solves get slower and less converged as κ grows:** median 449 → 909 ms, and the share of
  solves truncated at the 20-iteration budget 33 % → 95 %. Every κ is far from real time (100 ms per step).
- **[obs] Physically, κ ≤ 1000 hold and track (best at 500–1000, 0.5–0.6°); κ ≥ 2000 lose the ball** with the
  controller gains fixed at their κ = 100 tuning — consistent with experiment 11 and the earlier κ sweep.
- **[obs] Repeats:** the same trajectory each time; timing differs. Repeat 0 (run first) was 0–45 % slower than
  repeats 1–2, which agree within 3 %. Reported as spread, not removed.

## Matched warm-started solves (states at t = 2, 4, 6 s of the κ = 100 Drake run, its warm start, budget 20)

16 of 18 solves use the full 20 iterations (exceptions: κ = 1000 at 4 s, 11; κ = 100 at 6 s, 18). Median time
445–500 ms at κ = 50 → 820–1020 ms at κ = 5000, again from time per iteration.

## Planning model as the plant (1 run per κ)

Every κ rotates ≥ 99.6 % of the reference with ≤ 2.5 mm drift and no failures (median warm solve 252–839 ms). The planning model can't
distinguish the κ that drop the ball in Drake.

## Interpretation

- Larger κ makes each iteration more expensive and the warm-started MPC problem harder to finish within its budget;
  the cold matched solve converges at every κ, with no monotonic iteration trend.
- A fast solve is not a good solve: after the drop at κ = 5000, solves take ~170 ms because there is nothing left to
  optimize.
- **A smaller planner objective does not mean better manipulation.** Own-model objectives are near-identical across κ;
  in exact contact the κ = 5000 plan scores best, yet it is the one that drops the ball in Drake, and κ = 50 scores
  worst yet holds it. The objective measures agreement with a model, not physical success.

## Caveats

One deterministic trajectory per κ (repeats only measure timing). Start with tips 1 mm off the ball (experiment 11:
from touching tips κ = 5000 holds a fixed pose). Gains tuned at κ = 100 only. Python DDP on one machine. The
convergence test is a relative-cost tolerance; "converged" means the solver stopped, not that the plan is good.
