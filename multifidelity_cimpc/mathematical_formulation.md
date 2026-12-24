# Mathematical formulation

**Status labels.**
- **[P]** proved here.
- **[P-prev]** proved in `../contact_boundary_layer/derivation.md`.
- **[N]** numerically validated.
- **[E]** empirical.
- **[C]** conjecture.

## 1. Model hierarchy

Every model shares the same objects and the same per-step convex program:
- the qsim quasi-dynamic step: hand impedance K_p, object mass, h = 0.1 s;
- contact Jacobians J_n, J_t, gap φ, friction coefficient μ.

Write G for the stacked contact Jacobian. The per-contact displacement maps are D_n = h J_n v and D_t = h J_t v.

| id | model | per-contact constraint | solver |
|---|---|---|---|
| M_L = `L` | CQDC, log-barrier κ = 100 (repo planner model) | φ + D_n ≥ μ‖D_t‖ (Anitescu), barrier-smoothed | qsim SOCP, interior point |
| `L3k` | CQDC, κ = 3000 | same, less smoothing | qsim |
| `Lx` | CQDC, exact | φ + D_n ≥ μ‖D_t‖ | replica SOCP |
| `Msel` | selective De Saxcé, κ = 100 | correction only on contacts with φ > 0 | replica + fixed point |
| `M1` | one-shot De Saxcé (2 iterations, no Anderson) | — | intermediate cost |
| M_H = `H` | De Saxcé fixed point, exact | φ + D_n + μh‖v̂_t‖ ≥ μ h ‖v_t‖, v̂_t the fixed-point tangential velocity | Anderson-accelerated fixed point (Acary et al. 2011) |
| `Hk` | same, κ = 100 | — | — |
| `A<α>`, `Ak<α>` | α-homotopy (§2) | φ + D_n + α μ h‖v̂_t‖ ≥ μ h‖v_t‖ | fixed point |
| M_P | Drake MultibodyPlant (hydroelastic / point contact, 1 kHz), executed by CR or PT (§5) | — | — |

## 2. α-homotopy

The constraint, with s = α μ h‖v̂_t‖ (the De Saxcé shift scaled by α ∈ [0, 1]), is

  φ + h v_n + α μ h ‖v̂_t‖ ≥ μ h ‖v_t‖.

At α = 0 this is Anitescu (M_L without smoothing). At α = 1 it is the De Saxcé fixed point (M_H).

**Proposition P1 [P] (activation strip).** Consider a contact with gap φ ≥ 0. Let D = (D_n, D_t) be its unconstrained displacement, meaning the minimizer of the step's quadratic with that contact removed. The contact is inactive at a fixed point (force 0) iff

  φ + D_n ≥ (1 − α) μ ‖D_t‖.

*Proof.* If the contact force is 0, the step equals the unconstrained one and v̂_t = D_t / h. The fixed-point constraint then reads φ + D_n + αμ‖D_t‖ ≥ μ‖D_t‖. Conversely, if the inequality holds, then λ = 0 together with the unconstrained step satisfies the KKT conditions of the step with shift s = αμ‖D_t‖. That step is the convex program, so it is the solution; therefore it is a fixed point. ∎

The *artificial* activation strip, meaning contacts that are geometrically separating along the normal but still carry force, is therefore

  0 ≤ φ + D_n < (1 − α) μ ‖D_t‖.

Its width is linear in (1 − α). It vanishes at α = 1, which is the previous study's Proposition 1 [P-prev], and it equals the Anitescu strip at α = 0.

**Proposition P2 [P] (force law in the strip, single-contact decoupled approximation).** Take a contact with diagonal compliance (c_n, c_t), meaning normal and tangential displacements respond to the contact impulse as D_n + c_n λ_n and D_t − c_t λ_t, inside the strip. The fixed-point normal impulse is

  F_n(α) = ((1 − α) μ ‖D_t‖ − φ − D_n)_+ / (c_n + (1 − α) μ² c_t).

*Derivation.* In the strip the contact is sliding, so λ_t = μλ_n along −D_t. The constraint holds with equality:
- φ + D_n + c_n λ_n + αμ‖v̂_t‖h = μ‖D_t − c_t μ λ_n‖;
- at the fixed point h‖v̂_t‖ = ‖D_t‖ − c_t μ λ_n.

Substituting gives φ + D_n + c_nλ_n = (1 − α) μ (‖D_t‖ − c_t μ λ_n). Solving for λ_n gives the formula, and it is clipped at 0 by P1. ∎

[N] Planar validation (`physics_homotopy.py`, toy planar finger–object system, 200 random states × 6 values of α):
- P2 vs the fixed-point solution: max error 1.1 × 10⁻² N, median 4 × 10⁻⁷ N;
- the P1 activation prediction agrees with the solver in 100 % of cases (activation threshold 0.05 N);
- two different initializations give the same fixed point (max difference 7 × 10⁻⁶ N).

**Physical interpretation [P].** Anitescu's relaxation implies a spurious normal dilation v_n = μ‖v_t‖ during sliding. The α-family scales it to v_n = (1 − α)μ‖v_t‖. Neither the dual cone (the friction cone), nor the maximal-dissipation direction, nor the friction direction depends on α; only the dilatancy does.

So α is a *physical* homotopy. It is independent of the barrier κ, which smooths complementarity and is a numerical homotopy. The two can be scheduled separately (`Ak<α>`: α with κ = 100).

**Existence and uniqueness.** For each fixed v̂_t the step is a strictly convex SOCP (hand impedance > 0), so it has a unique solution. The fixed point exists by Brouwer: the map v̂_t ↦ v_t is continuous on a compact ball. Uniqueness of the fixed point is **not proved** [C]. Numerically it was unique in every planar test [N], and in the 82 Allegro lifted steps convergence took a median of 1–5 iterations, max 10.

**Continuity in α.** Away from the strip boundary, F_n(α) is continuous and monotonically decreasing in α (P2, [P]). Across the boundary it is continuous because the expression goes to 0 there. The *solution map* (x, u, α) ↦ x⁺ is therefore piecewise smooth, with the same kink structure as M_L. Increasing α does not smooth anything.

## 3. Candidate representation (decision variable shared by all models)

Plans are represented by absolute joint command sequences Q ∈ ℝ^{N×16}. Under model M the rollout is

  x_{k+1} = f_M(x_k, u_k),  u_k = clip(Q_k − q_k(x_k)),

with the benchmark's own input bounds, applied as in `mpc.input_bounds`.

The model-predicted cost J_M(Q) = Σ_k ℓ(x_k, u_k) + ℓ_N(x_N) uses each benchmark's own cost: `mpc.make_costs(cfg, q_r_ref, ref)`.

**Why absolute commands.** The same Q is what the CR executor replays on Drake. This makes "ranking candidates" well defined across models. Each model's closed-loop interpretation of Q differs, through q_k(x_k), and that difference is part of the model.

## 4. Value-weighted dynamics discrepancy (Phase 7)

Fix a plan, meaning the inputs U applied along an M_L rollout X^L. Define the local discrepancy

  δf_k := f_H(x^L_k, u_k) − f_L(x^L_k, u_k),

which costs one M_H step per stage.

**Proposition P3 [P] (first-order cost perturbation with fixed controls).** Let x^H be the M_H rollout under the same applied inputs U. Use the costate λ_N = ∇ℓ_N(x_N), λ_k = ∇_xℓ_k + A_kᵀ λ_{k+1}, where A_k = ∂f_L/∂x at (x^L_k, u_k). Then

  J_H(U) − J_L(U) = Σ_k λ_{k+1}ᵀ δf_k + O(‖δf‖²).

*Proof.* Write e_k = x^H_k − x^L_k, with e_0 = 0. Then e_{k+1} = A_k e_k + δf_k + O(‖e‖² + ‖e‖‖δf‖) (Taylor expansion of f_H = f_L + δf). The cost difference is Σ ∇ℓ_kᵀ e_k + O(‖e‖²). The standard adjoint summation-by-parts gives Σ_k λ_{k+1}ᵀ δf_k. ∎

The second-order (Gauss–Newton) version adds ½ δf_kᵀ S_{k+1} δf_k, with S_k = ∇²ℓ_k + A_kᵀ S_{k+1} A_k. This is still a *local* expansion: the cross terms between stages are dropped.

With DDP feedback (the optimized value function), the analogous quantity is V_{x,k+1}ᵀ δf_k, where V_x comes from the Box-DDP backward pass with feedback K. This predicts the change of the *re-optimized* cost to first order, not of the fixed-control cost.

**Where P3 fails (and why the experiment is needed).**
- f_L and f_H are nonsmooth, and A_k is the κ-100 smoothed derivative.
- In the strip, ‖δf_k‖ is O(contact displacement × stiffness), which is not small. Losing a load-bearing contact changes x_{k+1} by centimetres and the object can drop.
- The expansion is then outside its validity region. Phase 7 measures how often this happens (`value_sensitivity.py`).

**Hybrid model and captured fraction.** For a stage set S, define

  f_S(x_k, u_k) = f_H if k ∈ S, else f_L,

and the captured fraction

  c(S) = (J_S − J_L) / (J_H − J_L).

The oracle selection is greedy on actual hybrid rollouts.

**Budget allocation (Phase 8).** Let c_k be the M_H cost of stage k (fixed-point solves) and B the budget. Then

  max_S Σ_{k∈S} |ε_k|  s.t.  Σ_{k∈S} c_k ≤ B

is a 0-1 knapsack, solved greedily by |ε_k| / c_k. If ε is additive, the greedy solution is within the classical ½-approximation once the best single item is also considered. That guarantee is about the *estimated* objective only; the realized c(S) is not additive, because stages interact through e_k.

## 5. Executors (definition of "physical truth")

- **CR (command replay):** Drake runs a joint PD controller toward Q_k, then holds Q_{N−1} for 5 steps. It is model-independent.
- **PT (plan tracking):** the repository's contact controller tracks a model's planned states X and **planned contact forces F**, using force feed-forward. It is model-dependent, because the forces of M_L include the artificial strip forces.

J_P is evaluated with the benchmark's cost on Drake states sampled on the planning grid. Success uses the benchmark-specific criteria in `benchmarks.py`.

**Remark [E].** Under PT_L, M_L's artificial strip forces are physically realized as squeeze, through force feed-forward on fingers that M_L predicts to be in contact. This is why the relaxed model can be the *correct* predictor of PT_L outcomes (Phase 2).

## 6. Statistics

- Within-instance rank statistics: Spearman, Kendall τ, pairwise accuracy.
- Cluster bootstrap over instances (2000 resamples) for 95 % CIs of the across-instance mean.
- Paired differences are computed per instance and then bootstrapped.
- Proportions: top-1 and top-3 success, false positives, false negatives (predicted success vs. Drake success).
