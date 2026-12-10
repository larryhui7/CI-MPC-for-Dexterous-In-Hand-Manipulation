# 13 When does the quasi-dynamic assumption break down? (free sphere, Allegro)

**Question.** The hypothesis was Π_rot = J/(bT): inertial relaxation time over maneuver time. Does it predict when the quasi-dynamic (QD) planning model stops describing a free sphere held by the Allegro hand? If not, what does?

**Short answer.** No, not on its own. In a held grasp the object is attached to the hand by a stiff contact/finger spring, k_θ ≈ 52 N·m/rad. The QD model is wrong by the *quasi-static lag* of that spring:

  e ≈ (J_eff·α + b_abs·ω) / k_θ  →  e/Θ ≈ 5.77·J_eff/(k_θT²) + 1.875·b_abs/(k_θT) = 5.77·Π_k + 1.875·Π_b

Here b_abs is damping against *absolute* object motion. Π_rot is only the ratio of the two lag terms, so it says which one dominates, not how large the error is.

The combined lag group Π_lag predicts the error well:
- one-step open-loop error: Spearman ρ = 0.85, spread among equal-Π trials 0.14 decades
- whole-maneuver rollout error: ρ = 0.93, spread 0.05 decades
- closed-loop tracking error: ρ = 0.93, spread 0.07 decades

Π_rot does worse on each: ρ = 0.55, 0.59 and 0.63, and its equal-Π sets differ by 3–11×.

Two further results:
- **Adding physical damping makes QD *less* valid.** The model has no physical object damping to match, so the object lags by b·ω/k_θ.
- **The planner's real error is dominated by smoothing.** At κ = 100 there is a ~0.44° per-step bias. It is unrelated to any inertial group, and it alone invalidates 39 of the 114 open-loop cases.

## 1. What the planner actually solves (qsim, read from `quasistatic_simulator.cc`)

Per step h, qsim solves min ½vᵀQv − τ_hᵀv subject to the contact constraints. The terms are:

| block | Q | τ_h | resulting force balance (f = λ/h) |
|---|---|---|---|
| hand joints (actuated) | K_p h² | K_p (q_cmd − q) h | K_p (q⁺ − q_cmd) = J_aᵀ f: a **massless spring** to the command, no damping, no link inertia, no armature, no gravity |
| object (unactuated) | M_u · s, with s = K_p h² / (max diag M_u) / ums | m g h | (b / m̂) M_u v⁺ = m g + J_uᵀ f: a **first-order damper**, with **no previous velocity** ("sum F = M (v⁺ − 0)") |

- `ccp.py` sets ums = `unactuated_mass_scale` = K_p h / b, with b = `hinge_damping` = 0.5, so s = b h / m̂.
- For the 1 kg, r = 40 mm sphere, m̂ = 1 kg. The object "damper" is therefore b_t = 0.5 N·s/m and b_r = b·I/m = 3.2e-4 N·m·s/rad.
- This damper is **numerical regularization**: it keeps Q positive definite and is sized relative to K_p h². It is not physical damping, and I do not treat it as such. It is 1/1300 of the hand's effective damping measured below.
- **Contact.** The smoothed model (κ = 100) uses log barriers on the friction cone, λ = 2/(κ d)·[w₀, −w_t], with a detection tolerance of 25 mm. The exact model (SOCP) is a rigid complementarity problem. Neither has contact compliance.
- **Neglected relative to Drake:**
  - object inertia, including the gyroscopic term
  - hand link inertia and armature (1e-3 kg·m² per joint)
  - joint damping (k_d = 2√(k_p·armature))
  - contact compliance (point contact, 3e4 N/m) and Hunt–Crossley dissipation (5 s/m)
  - any physical object damping
- **Retained:** gravity on the object, hand impedance K_p, and the contact/friction constraints.

**Drake model (the "truth" here).**
- Object: M(q)v̇ + C = τ_PD + τ_g + Jᵀf, plus an optional physical viscous wrench −b_add·ω on the object.
- The new `object_damping` option in `core/sim.py` applies this wrench explicitly at 1 kHz. Runs keep dt·b/J ≤ 0.5.
- Open-loop runs use the same impedance as the planner: PD with k_p = K_p = 100, critical k_d with armature, hand gravity compensated, effort limit 10 N·m.

## 2. Dimensional analysis

**Maneuver.** Object yaw θ(t) = Θ·s(t/T) with minimum-jerk s.
- Peak ω̂ = 1.875 Θ/T [rad/s] and peak α̂ = 5.774 Θ/T² [rad/s²].
- T is the maneuver duration, not the timestep or the MPC period.
- Main set Θ = 0.2 rad (grasp-preserving); larger set Θ = 0.6 rad; T = 0.125–4 s.

**Fixed-grasp identification (`ident`).** I applied a torque step of 0.02 N·m (and 0.1 N·m) to the held ball in Drake and fit J θ̈ + b θ̇ + k θ = τ. Result (`ident.png`, `ident.csv`):

- **k_θ = 52.3 N·m/rad**, the same for every J and b_add. This is the series stiffness of fingers (K_p) and contacts.
- **b_eff = 0.42 + b_add N·m·s/rad**. Additivity checked at b_add = 0.03, 0.3 and 1.0. The 0.42 is the fingers' PD damping reflected through the contacts.
- **J_eff = J_obj + 0.94e-3 kg·m²**, the extra being reflected finger inertia.
- The fit is good for k_J ≤ 16 (residual ~2%). At k_J ≥ 64 the grasp is lightly damped (ζ = 0.13 → 0.03) and creeps, and the fit residual reaches 5–32%. Groups use the model values (J_obj + J_hand, b_hand + b_add, k_θ).
- So effective object damping *can* be defined for a fixed grasp, but it depends on the frame. The hand's 0.42 acts on motion *relative to the commanded finger motion*: the PD tracks v_d, so it vanishes when the fingers track. b_add acts on *absolute* object motion. Only the absolute part causes a steady lag. The values hold for this grasp (4 fingers, normal-force sum ≈ 45 N) and stick contact. They change with grasp configuration, normal force and contact mode: when sliding, k_θ → 0 for that direction.

**Linearized error dynamics.** With e = θ − θ_QD and the QD solution θ_QD = θ_c (the object instantly at its spring equilibrium):

  J_eff ë + b_eff ė + k_θ e = −J_eff θ̈_c − b_add θ̇_c

This gives these dimensionless groups:

| group | meaning |
|---|---|
| Π_k = J_eff/(k_θT²) = (T_n/2πT)² | inertial lag; resonance when T ≈ T_n (T_n = 2π√(J/k) = 37–340 ms here) |
| Π_b = b_add/(k_θT) | viscous lag from physical (absolute) damping |
| **Π_rot = J/(bT)** (with b = b_add: Π_rot = Π_k/Π_b) | **ratio** of inertial to viscous lag. It is the right group only when no restoring stiffness exists (k_θ → 0: a free or sliding DOF where QD predicts v = τ/b). |
| ζ = b_eff/(2√(k_θJ_eff)) | ringing after the maneuver (decay time 2J/b_eff) |
| Π_lag = (b_add ω̂ + J_eff α̂)/(k_θ Δθ_h) | predicted one-step error ÷ largest commanded increment over a planner window h. Directly comparable to ε. |
| Π_lag,Θ = (b_add ω̂ + J_eff α̂)/(k_θ Θ) | the same, normalized by the maneuver angle |
| Π_μ = (J_eff α̂ + b_add ω̂)/τ_μ, τ_μ = μ Σf_n r ≈ 1.8 N·m | torque demand vs the friction limit (slip). ∝ Π_lag,Θ here because k_θ and τ_μ are fixed. |
| Π_slip = ω₀√(J_eff k_θ)/τ_μ | initial-velocity test: peak spring torque of the coasting object vs the friction limit |

- **Translational counterpart:** m/(k_x T²), b_t/(k_x T), and gravity sag m g/k_x. QD omits contact compliance, so it misses the static sag; we measured 0.08 mm. The yaw maneuvers here excite translation only through the asymmetric finger layout (110°, 180°, −110°, 30°): position errors ≤ 1 mm when valid, up to 2.5 mm when not.
- **Why a scalar is limited:** the grasp is a coupled 6-DOF system (M_eff, B_eff, K_eff). The proper criterion is per mode, using the generalized eigenvalues of (M, K) and (B, K) against the maneuver's spectral content. A scalar works here because the maneuver excites essentially one mode (yaw).

## 3. Experiments

**Shared setup.**
- Nominal touching grasp (as in exp 11).
- Planner κ = 100, h = 0.1, N = 10, 20 iterations per step. Tuned contact controller (`tuned_gains_free.json`), effort limit 10 N·m, plant dt = 1 ms.
- None of these are retuned per trial.
- Planner model: always the nominal 1 kg sphere.

**Inertia isolation (k_J).** Drake's object inertia is scaled by k_J ∈ {1, 4, 16, 64, 256} with mass, radius, centre of mass, friction and contact kept fixed. This is a **numerical isolation experiment**. k_J > 1.67 is not realizable by redistributing mass inside the sphere. No coupled mass/geometry sweep was run.

**Damping.** b_add ∈ {0, 0.03, 0.3, 1.0} N·m·s/rad of physical viscous damping on the object. Combinations with dt·b/J > 0.5 are skipped.

**Validity metric.** Defined after the 2-case pilot but before the sweep.
- Per window of h = 0.1 s (and 0.02 s), every 20 ms: start QD from the matched Drake state, apply the same command q_cmd(t + h), and compare yaw with Drake at t + h.
- **ε_rot** = max |yaw error| / max commanded increment per window.
- **ε_dyn** = the same with the static bias subtracted. The bias is the median error over windows before the maneuver.
- **Valid** if ε ≤ 0.2 (also checked at 0.1 and 0.5) and the position error is ≤ 1 mm.
- The pilot showed the smoothed model has a constant 0.44° per-step bias even at rest; exact CQDC has 0.10°. ε_dyn removes it.

| set | trials | what |
|---|---|---|
| `ident` | 38 | grasp J_eff, b_eff, k_θ per (k_J, b_add) |
| `open main` | 114 | prescribed command: IK of the tips rotated rigidly with the ball, 1 mm squeeze. Θ = 0.2, all (k_J, b_add, T). QD one-step, smoothed and exact. |
| `roll` | 114 | whole-maneuver QD rollout (h = 0.1) from the settled Drake grasp vs Drake |
| `vel` | 57 | settled grasp, constant command, object kicked to ω₀ ∈ {0.3, 1, 3} rad/s |
| `open dt` | 12 | dt = 0.5 and 0.25 ms on the 6 hardest cases: ε changes < 5%, final yaw < 10% (slip cases) |
| `open large` | 60 | Θ = 0.6 rad |
| `closed main` | 44 | CI-MPC tracking the same minimum-jerk yaw (Θ = 0.2), k_J ∈ {1, 16, 64, 256}, b_add ∈ {0, 0.3, 1}, T ∈ {0.25, 0.5, 1, 2} |
| `closed large` | 16 | Θ = 0.6 |
| `closed kappa` | 24 | κ ∈ {50, 100, 500, 1000, 2000, 5000} at k_J ∈ {1, 256}, T ∈ {0.25, 1} (secondary) |

## 4. Results

**Open loop: which group collapses the error?** Main set, exact CQDC, so the inertial and damping terms are isolated from smoothing (`collapse_exact.png`, `group_scores.csv`):

| group | Spearman ρ | equal-Π spread (median \|Δlog₁₀ e\|) | balanced accuracy at ε 0.1 / 0.2 / 0.5 |
|---|---|---|---|
| Π_rot = J_eff/(b_eff T) | 0.55 | 0.41 dec | 0.74 / 0.77 / 0.91 |
| Π_k | 0.53 | 0.30 | 0.73 / 0.74 / 0.97 |
| **Π_lag** | **0.85** | **0.14** | **0.92 / 0.91 / 0.88** |
| Π_lag,Θ | 0.71 | 0.28 | 0.80 / 0.80 / 0.95 |

**Explicit equal-Π sets** (b_add = 0, `equal_pi.png`):
- equal Π_rot (k_J ×4, T ×4): errors differ **3–11×** within a set
- equal Π_k (k_J ×4, T ×2): 1.7–36×

Neither collapses by itself. Π_k fails at long T, where the static floor and damping lag dominate. Π_rot fails because adding damping moves Π_rot down while the error goes *up*. At b_add = 1 and T = 1 s the error is 0.50° (vs 0.05° at b_add = 0). The lag estimate b·ω̂/k_θ = 0.41°.

**Whole-maneuver rollout** (`rollout.png`): the error is flat at ~2% of Θ (the static/compliance floor) up to Π_lag,Θ ≈ 0.02. It rises steeply past 0.1·Θ at Π_lag,Θ ≈ 0.08. The QD rollout reproduces Drake's 1.40× rotation (the tips roll on the ball) to 0.2° at k_J = 1. It misses by 6° at k_J = 64 / T = 0.25 and at k_J = 256 / T = 0.5, where Drake overshoots to 21°.

**Failure mechanisms** (open main, threshold 0.2 on the planner's smoothed ε_rot; `thresholds.csv`):

| mechanism | count (of 114) |
|---|---|
| valid | 25 |
| smoothing (exact CQDC valid) | 39 |
| contact loss / slip | 27 |
| damping lag (stick) | 16 |
| inertial lag (stick) | 7 |
| saturation | 0 |
| QD solver failure | 0 |

Sensitivity:
- **exact** valid: 55 / 64 / 92 at ε 0.1 / 0.2 / 0.5
- **smoothed** valid: 8 / 25 / 53

The smoothed planner model is therefore invalid in most slow, low-inertia cases because of its smoothing bias. No inertial group predicts that (ρ ≈ 0).

**Slip.** Slip above 10 mm/s starts at Π_μ ≈ 0.15–0.2: the peak inertial torque is a fifth of the friction limit once resonance amplification is included.

**Large rotation.** The rigid-rotation command for Θ = 0.6 is not grasp-preserving. The tips roll off and the ball drops in 23 of 60 runs, even at slow T. These are contact-loss failures of the command, not QD failures.

**Momentum** (`velocity.png`).
- QD has no velocity state, so it predicts zero coasting after a kick.
- In Drake the held ball coasts ≈ ω₀√(J/k_θ) and returns, so QD's end state is right, while the ball sticks.
- For Π_slip > 1, the spring torque of the coasting ball exceeds the friction limit. The ball then spins in the grasp, by up to 56°, and the QD one-step error reaches 15°.
- Below Π_slip ≈ 0.3 the QD error stays at its static floor (0.1°).

**Closed loop: CI-MPC + contact controller in Drake** (`closed_maps.png`, `closed_traj.png`):

| set | tracked | poor tracking | drops | planner failures |
|---|---|---|---|---|
| main | 40 / 44 | 4 (T = 0.25 at k_J = 256 for every b_add; k_J = 64 at b_add = 1) | 0 | 0 |
| large | 13 / 16 | 3 (k_J ≥ 64 at T ≤ 0.5) | 0 | 0 |

- In the main set there was no saturation.
- The worst large-set run had 285 mm/s slip, 10 mm sag, 80 N of planned force on fingers more than 3 mm away, and 1.7% torque saturation: several mechanisms at once.
- **The closed-loop max tracking error is ≈ the planner's own one-step prediction error** (median ratio 0.9). The object lags exactly as much as QD fails to predict. Replanning corrects the position afterwards (final errors < 1°) but cannot anticipate the lag.
- Closed-loop error collapses on **Π_lag,Θ: ρ = 0.93, spread 0.07 dec** (one-step prediction error ρ = 0.97), vs Π_rot ρ = 0.63 and Π_k ρ = 0.82.
- **A successful closed-loop trial does not validate QD.** 36 of the 40 tracked main-set runs had planner one-step ε > 0.2.

**κ (secondary, `kappa.png`).**
- At k_J = 256 and T = 0.25 the tracking error is 6.8–8.0° for every κ ∈ {50 … 5000}. That failure is inertial, not smoothing.
- Slip grows with κ: 7 → 38 mm/s at k_J = 1, T = 0.25.

## 5. Caveats

- **Inertia scaling** above k_J ≈ 1.7 is a numerical isolation, not a physical object.
- **The planner model is never told k_J.** QD has no inertia; its regularizer b_r ∝ I would reach 0.08 N·m·s/rad at k_J = 256, still 5× below b_hand.
- **One grasp, one maneuver axis (yaw), one controller and one plant stiffness.** k_θ, b_hand and the thresholds are specific to them. A different K_p, normal force or contact stiffness shifts k_θ.
- **Thresholds.** Absolute thresholds (Π_lag,Θ ≈ 0.02 for onset, ≈ 0.08 for 10% error) are empirical for this setup and are **not universal**. No claim is made that Π = 1 is a boundary.
- **Identification** at k_J ≥ 64 is a poor linear fit, because of lightly damped creep.
- **Open-loop metric.** ε normalizes by the commanded increment per window, so at long T a fixed static floor (≈0.05°) inflates ε. That is why ε_dyn and the absolute errors are reported too.
- **Contact modes.** Larger rotations and contact changes leave the stick regime that the lag model assumes. There, slip/friction (Π_μ, Π_slip) and contact loss govern.

## Reproduce

```bash
.venv/bin/python experiments/13_quasi_dynamic_validity/run.py check
.venv/bin/python experiments/13_quasi_dynamic_validity/run.py ident
.venv/bin/python experiments/13_quasi_dynamic_validity/run.py open --set main
.venv/bin/python experiments/13_quasi_dynamic_validity/run.py open --set roll
.venv/bin/python experiments/13_quasi_dynamic_validity/run.py open --set vel
.venv/bin/python experiments/13_quasi_dynamic_validity/run.py open --set dt
.venv/bin/python experiments/13_quasi_dynamic_validity/run.py open --set large
.venv/bin/python experiments/13_quasi_dynamic_validity/run.py closed --set main
.venv/bin/python experiments/13_quasi_dynamic_validity/run.py closed --set large
.venv/bin/python experiments/13_quasi_dynamic_validity/run.py closed --set kappa
.venv/bin/python experiments/13_quasi_dynamic_validity/run.py report
```

Results go to `results/trials/<kind>_<hash>.json` (+ `.npz`). Finished trials are skipped, so every command is resumable. CSVs are `open.csv`, `closed.csv`, `ident.csv`, `velocity.csv`, `rollout.csv`, `group_scores.csv`, `equal_pi.csv` and `thresholds.csv`. Total compute was ~25 min on 12 workers.
