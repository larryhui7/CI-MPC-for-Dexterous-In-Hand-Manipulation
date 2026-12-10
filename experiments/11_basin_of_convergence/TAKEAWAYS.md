# 11 Empirical finite-time basin of convergence (free sphere, Allegro, κ sweep)

Evidence tags: **[obs]** observed in our runs · **[math]** derived · **[paper]** claimed by Jiang et al.

All results are an **empirical finite-time (5 s) basin of convergence** on 2-D slices of the
initial-state space (A), a reachable-goal map (B), and a homing-reference comparison (C). They
are not a certified region of attraction, and 2-D slices say nothing about full-state volume.

Cross-experiment summary: [`../../TAKEAWAYS.md`](../../TAKEAWAYS.md). Script: `run.py`,
figures/tables: `report.py`, raw trials: `results/trials/<id>.json|.npz` (3,750 trials).

## Setup (identical for every κ)

| | |
|---|---|
| System | Allegro (16 DOF), free 6-DOF sphere r = 40 mm, 1 kg, μ = 1, gravity; no hinge, pedestal or weld |
| Object target q_o* | identity orientation at obj_center (−0.115, 0, 0.085) m, held fixed for the whole run (no rotation) |
| Nominal hand posture q_r,nom | grasp IK with all four tips **touching** the ball at the target (azimuths 110°, 180°, −110°, 30°) |
| Planner | box-DDP on smoothed CQDC; h 0.1 s, N 10, u_max 0.2 rad, W_o = diag(400 ×4 quat, 10⁴ ×3 pos), W_r 0.1 (terminal ×1), W_u 1, Kp 100, contact_detection_tolerance 25 mm, 100 DDP iterations first solve, 20 per step, μ_init 1e-3, tol_step 1e-6, tol_rel_cost 1e-5, SCS |
| κ | {50, 100, 500, 1000, 2000, 5000}; checked: larger κ = less force at a distance (≈ 1/κ, table below) |
| Plants | **drake** (primary): `core/sim.py` second-order, 1 kHz, point contact k = 3·10⁴ N/m, d = 5 s/m, effort 10 N m, armature 1e-3, paper's contact controller at 100 Hz with gains tuned at κ = 100 on free rotation (cc_w_f 0.1, cc_w_u 30, kp_scale 0.5), **not retuned per κ**; **exact**: unsmoothed CQDC SOCP (kSocpMp; κ-independent, verified bit-identical); **planning**: the smoothed model itself (diagnostic) |
| Reset / warm start | every trial: fresh plant and controller, U = 0 cold start, shifted-plan warm start; a solve that raises at k > 0 executes the shifted previous plan (counted); at k = 0 → solver failure. Velocities start at 0 (except A4). Deterministic: seed 0, no random initialization |
| Convergence | ‖p − p*‖ ≤ 5 mm, geodesic ∠(R, R*) ≤ 5°, ‖v‖ ≤ 10 mm/s, ‖ω‖ ≤ 0.1 rad/s, continuously from t_c to the end with T − t_c ≥ 1 s (dwell), no drop. Drop: centre > 30 mm below its start height or > 50 mm from the target (run stops). Velocities: central differences over ±25 ms (Drake) or per step (quasi-dynamic) |
| Admissibility | joint limits; hand–object penetration ≤ 0.2 mm over all collision spheres; IK reachable. Inadmissible starts are labelled `invalid_start`, never repaired or dropped |

Force at a distance per κ (index finger, one smoothed step, u = 0; `run.py check`) **[obs]**:

| gap | κ 50 | 100 | 500 | 1000 | 2000 | 5000 |
|---|---|---|---|---|---|---|
| 1 mm | 19.9 N | 12.8 | 4.3 | 2.6 | 1.5 | 0.74 |
| 10 mm | 6.1 N | 3.1 | 0.61 | 0.30 | 0.15 | 0.06 |
| 20 mm | 2.1 N | 1.0 | 0.20 | 0.10 | 0.05 | 0.02 |

### Start convention (a baseline change, documented)

The repo's earlier free-sphere runs start with tips 1 mm off the ball. In Drake that is a ball in
free fall at t = 0 (no contact force). From that start the nominal hold fails at κ = 5000 (the
first plan asks for 0.5–7.6 N per finger; the ball falls 30 mm in 0.2 s), while from the touching
grasp every κ holds (0.0–0.14 s to converge; `results/start_gap_test/`). **[obs]** The touching grasp
is therefore the nominal "existing grasp" here, and the 1 mm start is one point of A3's gap axis.

## Slices

| Slice | Varies | Held fixed | Kind |
|---|---|---|---|
| A1 | initial object (dx, dy) ∈ [−20, 20] mm | target, q_r,nom; fingers re-solved by IK around the displaced ball, tips touching ("grasp carried") | basin slice |
| A1f | initial object (dx, dy) ∈ [−2, 2] mm | hand joints at the nominal grasp (literal coordinate slice) | basin slice |
| A2 | initial tilt (roll, pitch) ∈ [−40°, 40°], R₀ = R_rp(roll, pitch)·R* (world-frame perturbation) | position, hand joints (a sphere's tilt changes no contact geometry) | basin slice |
| A3 | initial yaw ∈ [−60°, 60°] × symmetric opening gap ∈ {0, 1, 3, 6, 12, 24} mm | target, q_r,nom; gap > 0 = no initial force: a **capture** test, gap 0 = existing grasp | basin slice |
| A4 / A4w | initial object velocity (vx, vz) ∈ ±200 / ±800 mm/s (Drake only) | nominal grasp | basin slice |
| B1 | **target** (dx, dy) ∈ [−20, 20] mm | initial state = nominal grasp; q_r,nom stays at the nominal grasp | reachable-goal map, not an ROA |
| C | q_r,nom ∈ {grasp, start (trial's own initial joints), open5, open15 (grasp IK'd 5/15 mm outside), squeeze2 (2 mm inside)} | target; 7 starts from A1–A3; Drake + planning | homing comparison |
| A1j / A2j | A1 / A2 shifted by +0.25 mm / +0.5° | – | classification robustness |

Coarse 5×5 (A3: 5×6) grids, then 8 refinement midpoints per slice between neighbours whose
outcomes differ at the most κ (shown as small squares in the heatmaps; not used in fractions).

## Results

Success / valid coarse-grid starts **[obs]** (Wilson 95 % CIs in `results/fractions.csv`):

| Slice | Plant | κ 50 | 100 | 500 | 1000 | 2000 | 5000 |
|---|---|---|---|---|---|---|---|
| A1 offset | **Drake** | 16/23 | 11/23 | 15/23 | 15/23 | 7/23 | 9/23 |
| | exact | 22/23 | 23/23 | 23/23 | 23/23 | 23/23 | 23/23 |
| | planning | 23/23 | 23/23 | 23/23 | 23/23 | 23/23 | 23/23 |
| A2 tilt | **Drake** | 8/25 | 6/25 | 5/25 | 4/25 | 3/25 | 1/25 |
| | exact | 24/25 | 23/25 | 25/25 | 25/25 | 25/25 | 25/25 |
| | planning | 25/25 | 25/25 | 25/25 | 25/25 | 25/25 | 25/25 |
| A3 yaw × opening | **Drake** | 7/30 | 8/30 | 4/30 | 2/30 | 1/30 | 1/30 |
| | exact | 25/30 | 30/30 | 28/30 | 29/30 | 30/30 | 28/30 |
| | planning | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 27/30 |
| A4w velocity | **Drake** | 25/25 | 25/25 | 22/25 | 16/25 | 11/25 | 8/25 |
| B1 goal map | **Drake** | 14/25 | 14/25 | 14/25 | 17/25 | 9/25 | 10/25 |
| | exact | 21/25 | 23/25 | 25/25 | 24/25 | 24/25 | 24/25 |
| | planning | 25/25 | 25/25 | 25/25 | 25/25 | 25/25 | 25/25 |

A4 (±200 mm/s): 25/25 at every κ. A1f: only the origin is admissible (24/25 starts penetrate a
fingertip by 0.6–2.7 mm), so with touching tips the literal fixed-finger translation slice has no
admissible interior.

### Does κ change the physical basin? Is it monotonic?

- **[obs] Less smoothing does not enlarge the physical basin; on every slice it ends smaller.**
  Drake success at κ = 5000 is below κ = 50 on all five slices (Spearman ρ vs log κ: A1 −0.75,
  A2 −1.0, A3 −0.93, B1 −0.52, A4w −0.99).
- **[obs] Monotonic on A2 (32 % → 4 %) and A4w (100 % → 32 %); nearly so on A3 (23–27 % → 3 %).
  Not monotonic on A1 and B1** (A1: 70/48/65/65/30/39 %, B1: 56/56/56/68/36/40 %). Those low-κ
  wiggles are within classification noise (next bullet); κ ≥ 2000 is the worst on both.
- **[obs] Boundaries are ragged.** Shifting every A1 start by 0.25 mm flips success/failure in
  9–22 % of cells (per κ); shifting A2 by 0.5° flips 0–24 %. Isolated cells in the heatmaps
  should not be read individually; the per-slice fractions are the robust quantity. Physics is
  deterministic, so this is sensitivity, not noise.
- **[obs] Neither quasi-dynamic plant predicts the physical basin.** The smoothed planning model
  succeeds on 90–100 % of starts at every κ (force at a distance holds the ball: 20 % of the
  contact force comes from fingers > 3 mm away at κ = 50, 9 % at κ = 100, ≤ 4 % at κ ≥ 500). The
  exact CQDC removes force at a distance (≈ 1.5 % at every κ) but still succeeds on 83–100 %,
  including **captures from a 24 mm opening**, because a quasi-dynamic step has no momentum:
  fingers close and the ball settles within the same 0.1 s step **[math]**. In Drake an unsupported
  ball falls 49 mm in 0.1 s.

### How failures happen (Drake)

- **[obs] Almost all failures are drops, and they are early**: median drop time 0.44 s (κ 50),
  0.43 (100), 0.32 (500), 0.21 (1000), 0.20 (2000), 0.23 s (5000). `not_converged` is rare (48 of
  3,750 trials, all plants), and mostly "inside the thresholds at the end, dwell < 1 s".
- **[obs] Dropped runs are violent**: median peak measured contact force 95–184 N in drops vs
  31–90 N in successes. In drops, a median 15–62 N of *planned* force sits on fingers that are
  physically more than 3 mm off the ball (successes: ≈ 0 N). The plan's correction from a perturbed
  start assumes forces the physical grasp cannot deliver once a finger has lost contact.
- **[obs] Captures (A3) only work from small openings.** Drake succeeds from gap ≤ 3 mm (gap 0:
  1–3 of 5 yaws per κ; 1 mm: 0–3; 3 mm: 0–2), once from 6 mm (κ 100), never from 12 or 24 mm.
- **[obs] High κ costs solver robustness and time.** Mid-run CQDC failures (executed as shifted
  plans): 0, 1, 1, 5, 7 and 47 of 185 Drake runs at κ = 50 … 5000; median solve time 0.52 s → 1.97 s
  per MPC step. Torque saturation stays < 1 % of samples; joint-limit violations < 3·10⁻⁵ rad.
- **[obs] Convergence, when it happens, is fast**: median t_c 0.5–0.7 s in Drake, 0.3–0.8 s exact,
  0.2–0.3 s in the planning model.

### Do reference changes help?

- **B1 (object reference) [obs]:** from the nominal grasp, 36–68 % of targets within ±20 mm are
  reached in Drake (best at κ = 1000), vs 84–100 % exact and 100 % planning. This is a
  reachable-goal map, not an ROA, and the homing reference stays at the nominal grasp, so far
  targets also fight C_r.
- **C (nominal hand posture, homing only) [obs]:** Drake successes over 7 starts × 6 κ: grasp 17,
  start 18, open5 14, **open15 7**, squeeze2 17 of 42. Homing toward the start posture is
  equivalent to homing toward the grasp; a reference opened by 15 mm clearly shrinks the basin;
  squeezing 2 mm into the ball rescues a few cells (roll 40° at κ 500, dx −10 mm at κ 5000) and
  loses others. **No posture rescues the 6 or 12 mm captures.** In the planning model every
  posture succeeds on every start (42/42): it cannot rank homing references at all.

## Takeaway

On the free sphere, reducing contact smoothing (raising κ) removes force at a distance from the
plan, as intended, but the physical basin around a fixed grasp gets **smaller**, not larger:
monotonically for tilt and velocity perturbations, and with κ ≥ 2000 the worst on every slice.
The smoothed and exact quasi-dynamic plants both report near-complete basins and cannot be used to
predict physical convergence. Changing the homing reference does not enlarge the basin.

## Caveats and what is not done

- Gains were tuned once at κ = 100 and held fixed (as required for the main comparison). A
  separate per-κ retuned comparison was **not** run; earlier retuning (`05 .../tuned_gains_free_kappa*.json`)
  suggests retuning changes high-κ results, so the κ trend here is "planner κ with a fixed
  low-level controller".
- One low-level controller (the paper's contact controller); one object (1 kg sphere); 5 s horizon.
- Velocity perturbations only in Drake (the quasi-dynamic plants have no velocity state, and the
  planner never sees velocity).
- No random initialization was used, so there are no seed repeats; the jitter test stands in for
  a local-sensitivity estimate.
- 2-D slices through one nominal state; no claim about the full 29-D state basin or about
  asymptotic stability.

## Reproduce

```bash
.venv/bin/python experiments/11_basin_of_convergence/run.py check                       # κ convention, admissibility, postures (5 s)
.venv/bin/python experiments/11_basin_of_convergence/run.py pilot                       # baseline + a few starts
.venv/bin/python experiments/11_basin_of_convergence/run.py sweep A1 A1f A2 A3 B1 --workers 12   # ~2 h on 12 cores
.venv/bin/python experiments/11_basin_of_convergence/run.py sweep C A4 A4w A1j A2j --workers 12
.venv/bin/python experiments/11_basin_of_convergence/run.py refine A1 A2 A3 B1 --max 8 --workers 12
.venv/bin/python experiments/11_basin_of_convergence/run.py report                      # CSVs + figures
.venv/bin/python experiments/11_basin_of_convergence/run.py points A3 yaw_deg=0,gap_mm=0.5 --models drake   # ad-hoc points
```

Finished trials are never rerun (resumable). Outputs: `results/summary.csv` (one row per trial),
`fractions.csv`, `jitter.csv`, `postures.csv`, `heatmap_<slice>.png`, `fractions.png`,
`trajectories_<slice>.png`, `postures.png`.
