# Mathematical formulation

Status labels used throughout: **[proof]** derived here, short and checkable; **[numerical]** verified by code
(file named); **[empirical]** observed in Drake experiments; **[conjecture]** / **[untested]**.

## 1. Notation

| symbol | meaning | units |
|---|---|---|
| `q_r ∈ R^16` | Allegro joint angles (actuated) | rad |
| `q_o` | object configuration: hinge yaw (RotZ, 1) or `[quaternion wxyz; position]` (Free, 7) | rad / –, m |
| `v_r`, `ν_o` | joint velocities; object velocity (RotZ: ω_z; Free: `[ω_W; v_W]`, world frame) | rad/s, m/s |
| `M_r`, `M_o` | finger / object mass matrices (`M_o = blkdiag(R I_B Rᵀ, m I₃)` or `I_zz`) | kg m², kg |
| `K_r = K_p I` | joint impedance stiffness (K_p = 100) | N m/rad |
| `D_r`, `D_o` | finger / object viscous damping | N m s/rad, N s/m |
| `h` | planning step (0.1 s) | s |
| `ū = q̄` | commanded joint position (`q̄ = q_r + u`, `|u| ≤ u_max`) | rad |
| `φ_i`, `J_i`, `μ_i` | signed distance, contact Jacobian (normal `n_i`, tangents `T_i`), friction | m, –, – |
| `λ_i` | contact impulse over one step (Anitescu cone) | N s |
| `κ` | log-barrier weight (100); `1/κ` has units of energy in qsim's objective | 1/J |

## 2. Second-order (dynamic) time stepping, the reference

Backward-Euler velocities with Anitescu's convex relaxation (Anitescu 2006) for the whole hand–object system:

    min_v   ½ vᵀ Q_dyn v − τ_dynᵀ v      s.t.   φ_i/h + n_iᵀ J_i v ≥ μ_i ‖T_iᵀ J_i v‖     ∀ i
    Q_dyn = blkdiag( M_r + h D_r + h² K_r ,  M_o + h D_o )
    τ_dyn = [ M_r v_r,k + h K_r (q̄ − q_r) + h τ_r,ext ,   M_o ν_k − h ν_k × (M_o ν_k)|_rot + h τ_o,ext ]

The KKT conditions are Newton–Euler with impulses λ_i ∈ K_i (dual cone), complementarity with the
relaxed gap `φ_i/h + n_iᵀJ_i v − μ_i‖T_iᵀJ_i v‖`.

## 3. CQDC as implemented (qsim; Pang et al. T-RO 2023 Eq. 27; Jiang et al. 2024 Eq. 2)

Drop the finger inertia and damping (`M_r = D_r = 0`, *massless impedance-controlled fingers*), drop the
object momentum `M_o ν_k`, and replace the object block by a regulariser:

    Q_CQDC = blkdiag( h² K_r ,  Q_u ),    τ_CQDC = [ h K_r (q̄ − q_r) ,  h τ_o,ext ]
    Q_u = (K_p h² / max diag(M_o) / ums) M_o = (ε/h) M_o         (Pang Eq. 27c, ε "small regularization")

The repository sets `ums = K_p h / b` with `b = hinge_damping = 0.5`, so `Q_u = b h M_o / max diag M_o`, i.e.
**the object block is a viscous damper of coefficient b scaled by the normalised mass shape, not the physical
inertia** **[numerical: cqdc_audit.py]**:

| system | M_o (diag) | Q_u (diag) | implied ε = b h²/max M | physical M/Q_u |
|---|---|---|---|---|
| RotZ sphere | I = 6.4e-5 | 0.05 | 78.1 | 1.3e-3 |
| RotZ rod | 1.73e-4 | 0.05 | 28.8 | 3.5e-3 |
| Free sphere | (6.4e-4 ×3, 1 ×3) | (3.2e-5 ×3, 0.05 ×3) | 0.005 | 20 |
| Free rod | (2.6e-4, 4e-5, 2.6e-4, 0.2 ×3) | (6.5e-5, 1e-5, 6.5e-5, 0.05 ×3) | 0.025 | 4 |

`is_quasi_dynamic = True` in the repository (qsim's `False` means quasi-*static*, ΣF = 0). qsim has no mode
that retains velocity; the only "dynamic" knob is `unactuated_mass_scale`. qsim's integration:
`q_r⁺ = q_r + h v_r`, hinge `θ⁺ = θ + hω`, Free `Q⁺ = normalize(Q + h ½E(Q) ω)`, `p⁺ = p + h v`.
Verified: an independent Python replica (`contact_boundary_layer/allegro.py`) reproduces qsim's next state to
≤ 4e-9 on all five systems **[numerical: results/cqdc_audit.json]**.

## 4. Momentum-augmented CQDC (MCQDC): the baseline of Phase 3

State `x = [q_r, q_o, ν_o]` (RotZ 18, Free 29). Keep the CQDC fingers (massless impedance), restore the
object's physical inertia, damping, momentum and (non-spherical Free) gyroscopic term:

    Q_u = M_o(q) + h D_o,        τ_u = M_o(q) Γ ν̃_k + h τ_o,ext        (Γ = I for MCQDC)
    ν̃_k = ν_k (hinge, sphere);   ν̃_k = ω̂ with  I_W(q⊕hω̂) ω̂ = I_W(q) ω_k  (non-spherical Free, "implicit gyro")
    ν_{k+1} = v*_o (the object part of the SOCP solution);   q⁺ from qsim's integrator.

**This is exactly Section 2 with `M_r = D_r = 0`** **[proof: term-by-term; numerical: MCQDC vs replica with
`Q_u = M + hD`, `τ_u += Mν` agrees to ≤ 4e-8 on all systems, cqdc_audit.py]**. In other words, adding
`M ν_prev` to CQDC *is* standard Anitescu dynamic time stepping with massless actuated fingers. It is not a
new model and is not claimed as one.

Implementation: one qsim solve per step through an additive C++ binding
`calc_dynamics_with_tau_u(q, q̄, τ_u, params)` (`qsim_momentum.patch`); `Q_u` is set through qsim's own
`unactuated_mass_scale`. Regression: `τ_u = 0` is bit-identical to `calc_dynamics` (0.0 difference).

Variants (`momentum_dynamics.Model(kind=…)`): `cqdc` (original), `qdphys` (`Q_u = M + hD`, Γ = 0),
`mcqdc` (Γ = I), `gamma` (scalar/matrix Γ), `exp` (`Q_u = M`, `Γ = exp(−M⁻¹Dh)`, exact free decay).

## 5. Derivatives

`f(x,u) = [q⁺; ν⁺]`. qsim supplies `A = ∂q⁺/∂q`, `B = ∂q⁺/∂q̄` (held τ fixed) and — through the patch —
`∂v*/∂τ_h = κ H⁻¹` (H = barrier Hessian, already factorised by qsim's Newton solve; no extra factorisation).
Then (with `I_q, I_v` the integrator Jacobians)

    ∂ν⁺/∂q   = I_v⁺ (A − I_q) + (∂v*/∂τ_u) ∂τ_u/∂q      (∂τ_u/∂q ≠ 0 only for non-spherical Free: M_o(q), ω̂(q))
    ∂ν⁺/∂q̄   = I_v⁺ B
    ∂ν⁺/∂ν   = (∂v*/∂τ_u) M_o Γ ∂ν̃/∂ν                   (∂ω̂/∂ω by implicit differentiation of the predictor)
    ∂q⁺/∂ν   = I_v ∂v*/∂ν

FD check (tests.py D1): ν-columns rel. error ≤ 8.3e-6; overall `f_x` up to 2.4 % — inherited from qsim's own
`A` (CQDC's `A` shows ~0.8 % against FD as well). Gradient cost: fwd+grad 1.7 ms (RotZ sphere) to 18.8 ms
(Free rod) per step on this machine (unloaded, single thread).

## 6. MPC (unchanged solver)

`core/mpc.py` Box-DDP (control-limited iLQR, Tassa box-QP, LM regularisation `μI` on `V_xx`, line search,
warm start by shift, `max_iter` 100 first / 20 later, N = 10, h = 0.1) with the repository's costs (Eqs. 3–5)
on the configuration part, zero-padded on ν (`momentum_ddp.augment_cost`); optional Phase-10 terms
`w_v‖ν − ν_ref‖²` and terminal `w_KE ½νᵀMν`. The only code change is the forward model (`ccp.step` is
swapped inside `momentum_ddp.use_model`).
Note: the LM term `μI` acts on all of `V_xx`, so even with identical dynamics the augmented state changes the
iterates (observed max|ΔU| = 5.6e-3 rad on the first solve) — used below as a numerical-noise floor.
