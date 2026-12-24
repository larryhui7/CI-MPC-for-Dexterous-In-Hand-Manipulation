# Mathematical formulation

Notation: hand joints q ∈ R^16 (Allegro), object pose q_o, step h = 0.1 s, joint stiffness K_p (planner), command
Q_k = q_k + u_k. Per finger f: tip contact point p_f (tip sphere point facing the object), unit normal n_f
(object → tip), signed gap φ_f, translational Jacobian J_f (3 × 16) at the **measured** configuration.
F_f = force **on the object** exerted by finger f (world frame), summed over that finger's links.

## 1. The executed data path (Phase 0, audited in `controller_audit.py`, tests in `tests.py`)

Planner (qsim CQDC, log-barrier κ, Anitescu cone):
hand equilibrium K_p (Q_k − q_{k+1}) = Σ_f J_fᵀ F_f (residual 3–8 % for M_L, check A4; the rest is non-tip links).
Plan force F_k = λ_k / h (impulse / step), on the start-of-step geometry (A6).

PT executor (`core/sim.py`, controller `contact`), every 10 ms tick:

    τ = k_p (ξ_d − ξ) + k_d (u − ξ̇) + g_c(ξ) + Σ_f J_f(ξ)ᵀ F_ref,f          (clipped to ±10 N m)
    u = argmin_LQ  W_q |ξ − ξ_ref|² + W_F |F − F_ref|² + W_u |u − v_ref|²   (10-tick horizon, soft-contact model)

with ξ_ref = planned joint positions X_k → X_{k+1} (**no command offset**: in PT the squeeze is not encoded in the
position target, only in τ_ff), F_ref = F_k held over the 10 ticks of step k (last value held during the hold),
k_p = 0.5 K_p (Free tuned gains). τ_ff is applied to **every** finger, separated or not (no contact gating).
Checks: virtual work τ_ff · δq = Σ F_f · J_f δq (exact), Jacobian vs finite differences 1.6e-5 rel., force signs
(planned forces on the object point inward, min cos 0.88), gravity compensation identical in all cells.
A2: 8–25 % (M_L) and 33–56 % (M_H) of the planned per-finger force acts on NON-tip links in the model, but the
executor applies it at the tip. A3: 59–82 % of M_L's loaded finger-steps have a planned gap > 1 mm.

Physical transmission (A7 / minimal model 4; Drake, gravity off, grasp held, constant inward command s):
F_meas = A s + b per finger with A = 1.00, 0.99, 1.05, 1.20 and b ≈ −0.4…−0.6 N.
**On established contacts the PT executor realises the planned normal force almost one-to-one**: λ_phys ≈ λ_plan.

## 2. Grasp-matrix decomposition (Phase 2)

G = [I … I; [r_1]× … [r_n]×] (6 × 3n), r_i = p_i − c. Net wrench w = G λ.
λ_w = G⁺ G λ (wrench-producing), λ_int = (I − G⁺G) λ (null space: internal / squeeze).
Weighted variant G_W⁺ = W⁻¹Gᵀ(GW⁻¹Gᵀ)⁺ (tests: G λ_int = 0 for both; an antipodal squeeze is purely internal).
Contacts outside the active set are reported as "unmatched" and are never decomposed or transferred.
For Δλ = λ_L − λ_H on a common geometry: r_int = |Δλ_int| / |Δλ|.

## 3. Where the internal force comes from: the central path of the log barrier (Phase 7, proven + measured)

qsim's analytic smoothing solves the convex step problem with a log barrier of weight 1/κ on each contact's cone
constraint. Its stationarity conditions are the central path of the corresponding interior-point method:

    λ_i ∘ s_i = (1/κ) e        (per cone; at a contact without sliding: λ_n s_n = c / κ)

so a contact at gap s carries a non-zero impulse λ_n = c / (κ s): **force at a distance**, decreasing
as 1/(κ · gap). Measured on the real planning model (1,440 finger samples, 3 grasps, κ 30–3000, K_p 50–400, commands
that do not penetrate):

    log F = 1.55 − 0.91 log gap' − 0.99 log κ + 0.01 log K_p        (95 % CI on exponents ±0.01–0.02; R² 0.97)
    F · gap' · κ · h ≈ C = 0.29 (median)

i.e. F ≈ C / (κ h gap'), independent of K_p at a given gap (central-path prediction: exponents −1, −1, 0).

**1D two-finger closed form.** A finger with Cartesian normal stiffness k = K_p / (nᵀ J Jᵀ n), commanded at
clearance δ behind the surface (u = −δ), settles where spring and barrier balance, k (s − δ) = C / (κ h s):

    s* = ½ (δ + √(δ² + 4C / (κ h k))),     f* = C / (κ h s*)  →  C / (κ h δ)   (stiff hand)

Exact model (κ → ∞): f = k max(0, d − δ), zero without commanded penetration. For the repo's initial grasp
(δ = 1 mm by construction, nᵀJJᵀn = 0.0078 / 0.0115 / 0.0078 / 0.0062 m²) the closed form predicts qsim's planned
hold squeeze within 24 % over κ ∈ {30 … 3000}, K_p ∈ {50 … 400} (mean log error +0.13): e.g. K_p 100:
predicted 115 / 55 / 25 / 9.6 / 3.6 N vs qsim 117 / 51 / 22 / 8.0 / 2.9 N at κ = 30 / 100 / 300 / 1000 / 3000.

**Planar antipodal disk against gravity**: a hold needs 2 μ f ≥ m g. The relaxed model holds with **zero commanded
penetration** iff κ ≤ κ* = 2 μ C / (m g h δ) (= 587 for 1 kg, μ = 1, δ = 1 mm; 5874 for 0.1 kg). Above κ*, a
planner must command penetration explicitly to squeeze; below κ*, the barrier supplies the squeeze for free.

**Map to the physical force.** With PT, λ_phys ≈ A λ_plan + b, A ≈ I, b ≈ −0.5 N on established contacts (§1). Planned
force on separated tips becomes joint torque Jᵀ F that drives the tip into contact (gap closes within one or two
ticks for the 1–2 mm planning gaps), after which it is realised as a real squeeze. Composition:

    F_int,phys ≈ Σ_f C / (κ h s_f*)  (+ the deliberately planned part)

The relaxation therefore acts as an **implicit grasp-force margin ∝ 1/κ**, independent of the object's mass, of
μ, of gravity and of the task.

## 4. Analytic links (Phase 6)

* **Analytic centre / central path.** The barrier solution is the analytic centre of the feasible set of the step
  QP; the force at distance is exactly the central-path multiplier (proven above, standard interior-point theory).
* **Minimum-energy / elastic grasp.** The exact quasi-static step with a spring hand is the minimum-potential-energy
  configuration (Kp springs + contacts) — the classical elastic / compliant grasp (Hanafusa–Asada 1977 style):
  squeeze exists only if the commanded configuration penetrates. The relaxed step adds the barrier potential
  −(1/κ) log s, i.e. a **repulsive potential of a fixed clearance-dependent strength**, which an elastic hand then
  pushes against: a constant-structure squeeze proportional to √(k/κ h)… C/(κ h δ) (both limits in §3).
* **Min-norm / max-margin allocation.** BHM-type grasp-force optimisation chooses λ_int to maximise a margin under
  friction constraints; the barrier chooses it to keep every active contact at the same complementarity product
  c/κ — a uniform "keep-away" rule, not a friction-margin rule (its internal force is not aligned with friction
  needs: the wrench-preserving re-allocation in §5 shows that the *magnitude* matters, not the structure).

## 5. Interventions (Phase 3)

λ(β) = λ_w + β λ_int, decomposed at run time on the measured geometry (active set = fingers with commanded force);
F_ref and τ_ff both receive λ(β). β = 1 reproduces PT exactly (checked). Constant squeeze: λ_w + s n_in.
Magnitude-matched squeeze: λ_w + |λ_int,f| n_in. Wrench-preserving redistribution: re-allocate the source's net
wrench G_src λ_src onto measured established contacts with the min-normal-force LP (internal force dropped).
