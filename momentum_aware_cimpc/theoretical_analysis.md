# Theoretical analysis

Labels: **[proof]**, **[numerical]**, **[empirical]**, **[conjecture]**. Notation as in mathematical_formulation.md.
None of the statements below is a new mathematical result in isolation; their combination is what explains
the experiments. Prior art for each is named.

## Prop. 1 — configuration-only invariance (matched-pair lower bound)  [proof]

CQDC's step is a function of `(q, q̄)` only. Hence for two plant states `(q, ν_a)`, `(q, ν_b)` under the same
command sequence, CQDC makes one prediction `x̂(t)`, and for any norm
`max(‖x_a(t) − x̂(t)‖, ‖x_b(t) − x̂(t)‖) ≥ ½ ‖x_a(t) − x_b(t)‖`.
So half the plant's *twin divergence* lower-bounds CQDC's worst-case error from that configuration, whatever
the CQDC parameters. This is the Gate-1 measurement (prediction_experiments.py). Trivial, but it separates
"momentum matters" from "the model is otherwise wrong" without fitting anything.

## Prop. 2 — MCQDC = Anitescu time stepping with massless impedance fingers  [proof + numerical]

Term-by-term identity (formulation §4); numerically ≤ 4e-8 (cqdc_audit.py). Consequences inherited from the
literature rather than new: convex SOCP; for `Q ≻ 0` (true when `M_o ≻ 0` and `K_r ≻ 0`) the primal velocity
is unique (strictly convex objective over a convex set); impulses need not be unique (Pang & Tedrake 2021 make
contact forces unique through the impedance model, which still holds).

## Prop. 3 — fixed-mode momentum retention is an M-contraction; it is backward Euler of the reduced model  [proof + numerical]

Assume the step's active set is fixed and every active contact is sticking or a bilateral equality
`J_S v = c` (separated contacts inactive; sliding excluded). Let `Z` span `null(J_S)`, `E` select object rows,
`B = Eᵀ Z`. The QP solution is affine in `τ`, and with `τ_o = M_o ν_k + …`

    Γ := ∂ν⁺/∂ν_k = W M_o,     W = B (Zᵀ Q Z)⁻¹ Bᵀ.

Because `Q ⪰ E M_o Eᵀ` (the finger block `h²K_r ⪰ 0`, `hD_o ⪰ 0`), `ZᵀQZ ⪰ Bᵀ M_o B`, so
`M_o^{1/2} W M_o^{1/2} ⪯ M_o^{1/2} B (Bᵀ M_o B)⁺ Bᵀ M_o^{1/2}` = an orthogonal projection. Hence

    S := M_o^{1/2} Γ M_o^{-1/2} is symmetric with spectrum in [0, 1],  i.e.  Γᵀ M_o Γ ⪯ M_o,  ‖Γ‖_{M_o} ≤ 1,

with eigenvalue 1 only on object directions that are unconstrained and undamped (no contact, `D_o v = 0`).
Without constraints, eliminating the finger velocities gives the Schur complement
`Γ = (M_o + h D_o + h² K_eff)⁻¹ M_o`, `K_eff = J_oᵀ(...)J_o` the finger stiffness seen through the contacts —
*exactly the implicit-Euler step of the reduced linear model* `M ν̇ = −D ν − K_eff (q − q*)`.
So "contact-dependent momentum retention" in the fixed-mode regime is **equivalent to backward Euler** and is
not new (standard singular-perturbation / Schur reduction).
Numerical: over 107 Drake-settled states (all Gate-1 conditions, κ = 1e4 linearisation), the eigenvalues of
the linearised Γ are real and in [5.1e-6, 1 + 5e-13] (momentum_retention.py). Loaded grasps: ρ(Γ) ≤ 0.004;
unloaded hinge ρ = (1 + χ)⁻¹ with χ = bh/I.

## Prop. 4 — discrete energy dissipation of the exact momentum step  [proof + numerical]

Fixed command `q̄`, exact Anitescu SOCP (no smoothing), `φ_i ≥ 0` for all detected contacts, sphere or hinge
(no gyroscopic predictor), `D_o ⪰ 0`. With `E = ½νᵀM_oν + ½‖q_r − q̄‖²_{K_r} + U_g(q_o)`:

    E_{k+1} − E_k = −½‖ν⁺ − ν‖²_M − ½‖q_r⁺ − q_r‖²_K − h ν⁺ᵀD_oν⁺ + Σ_i λ_iᵀ G_i v  ≤ 0,

because the polarisation identity gives the first two terms, the linear potential is integrated exactly by
`p⁺ = p + hv⁺`, and Anitescu complementarity gives `λ_iᵀ G_i v = −λ_{n,i} φ_i/(μ_i h) ≤ 0`. The hypothesis
`φ ≥ 0` is where `v = 0` is feasible; it is necessary — from a penetrating (Drake-settled) state the `φ/h` term
injects energy. This is the standard BE/Anitescu dissipation argument, restated for the hand model.
Numerical (momentum_retention.py, 40 random commands/velocities × 4 systems): touching starts max ΔE < 0
(e.g. −0.05 J RotZ); penetrating starts up to +0.11 J, always below the penetration term.

## Prop. 5 — the log-barrier injects at most 2/κ per detected contact per step  [proof + numerical]

qsim's smoothed step minimises `½vᵀQv − τᵀv − (1/κ)Σ_i log(w_{i,0}² − ‖w_{i,t}‖²)`, `w_i = G_i v + e_i`,
`e_i = (φ_i/(μ_i h), 0, 0)`. Stationarity defines `λ_i = (2/(κ d_i)) (w_{i,0}, −w_{i,t})` with
`λ_iᵀ w_i = 2/κ` exactly (barrier parameter of a 3-D Lorentz cone). Repeating Prop. 4:

    E_{k+1} − E_k ≤ 2 n_c / κ + Σ_i λ_{n,i} max(−φ_i, 0)/(μ_i h),

`n_c` = contacts *detected* (within 25 mm, loaded or not). In qsim's units the objective is in joules, so
κ = 100 allows 0.02 J per detected contact per step. Numerical: `λᵀw = 2/κ` to 1e-16; the bound is never
violated; RotZ rod from a touching start at κ = 100 shows ΔE = +0.19 J (bound 2.0 J: its sphere-row geometry
yields ~100 detected pairs).
Consequence (**the one finding here that is specific to combining CQDC smoothing with momentum**): CQDC resets
the object velocity each step, so the barrier's injected energy is discarded; with momentum it is *retained and
accumulates* on unconstrained DOFs of light objects (RotZ sphere KE at 1 rad/s is 3.2e-5 J, three orders below
one contact's 0.02 J budget). Empirically this is the failure we observe: unconstrained RotZ rod with fingers
retracted but within 25 mm — smoothed MCQDC median 1 s error 25° vs exact MCQDC 0.001° (prediction_experiments).
Remedy implied: κ ≫ 2 n_c K / E_tol over a K-step horizon, or exclude unloaded contacts — at odds with the
small κ CI-MPC needs for gradient information (Jiang et al. Fig. 5: κ ≥ 1000 degrades convergence).

## Prop. 6 — validity criterion (fixed mode)  [proof of the bound; empirical evaluation]

Under Prop. 3's assumptions and a fixed command, the momentum-induced extra displacement over K steps is
`Δq_K = h Σ_{k=1..K} Γ^k ν_0` with `‖Δq_K‖_M ≤ h ρ (1−ρ^K)/(1−ρ) ‖ν_0‖_M`, `ρ = ‖Γ‖_M ≤ 1`.
The configuration-only model is adequate to tolerance ε when this is below ε. This is not a global guarantee —
it fails exactly when the contact mode changes (slip onset, separation) within the horizon, or when the
model's own contact state is wrong (zero-preload "touching" contacts that the smoothed/Anitescu model treats as
sticking). Evaluated against 619 Gate-1 twin divergences (validity_criterion.py): `ρ(Γ)·|ν₀|` AUC 0.99
(train RotZ) / 0.99 (held-out Free) / 0.96 (held-out RotZ sweeps); contact-blind `χ = bh/I` AUC 0.76 / 0.62;
loaded-contact count 0.76 / 0.75; residual false negatives: supported sphere with zero-preload touching fingers.

## Time-step / smoothing consistency  [empirical]

Under BE a free decay retains `(1+χ)^{-k}` per step (exact: `e^{-kχ'}`), and the total displacement
`Σ_{k≥1} hω₀(1+χ)^{-k} = ω₀I/b` equals the exact one, so BE's error is transient only, first order in h
(tests T4, T12: order 1.0 at b = 5e-5).
At fixed κ, smaller h is *worse* in contact (more barrier steps; Prop. 5 scales as `n_c K/κ` with `K = T/h`):
Free rod median 1 s error 3.9° (h = 0.1) vs 17.7° (h = 0.025). Timestep refinement is not a substitute.

## What is not proven

No closed-loop stability or recursive-feasibility result; no bound across contact-mode switches; no result for
sliding contacts (the Anitescu relaxation adds a normal-velocity "boundary layer" there — see
contact_boundary_layer/); the implicit gyroscopic predictor conserves world angular momentum exactly but is
first order and not energy-exact.
