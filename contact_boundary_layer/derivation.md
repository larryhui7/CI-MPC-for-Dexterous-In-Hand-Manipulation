# The Anitescu boundary layer in qsim's CQDC: mechanism, law, and corrections

Status labels used below:
- **[source]**: read from the qsim C++ (file:line, read 2026-12-23).
- **[proved]**: short proof given here.
- **[numerical]**: checked numerically, with the script named.
- **[conjecture]**: stated but not proved, and the scope of testing given.

## 1. The model qsim actually solves [source]

`external/quasistatic_simulator/quasistatic_simulator_cpp/qsim/`:

- **Contact Jacobian rows** (`contact_jacobian_calculator.cc:248-250`, `CalcJacobianAndPhiSocp`):
  - `J_i = [nᵀJc/μ ; t1ᵀJc ; t2ᵀJc]`.
  - `Jc = J_A(p_ACa) − J_B(p_BCb)` (lines 113-120).
  - `n = nhat_BA_W`.
  - `t1, t2` are columns 0 and 1 of `RotationMatrix::MakeFromOneUnitVector(n, 2)`.
- **Smoothed forward** (`quasistatic_simulator.cc:744-772`, `ForwardLogIcecream`):
  - `e_i = φ_i/(h μ_i)` (line 761).
  - The solver call is `Solve(Q, −τ_h, −J, e, κ)`.
  - The barrier objective is

        κ (½ vᵀQv − τ_hᵀv) − Σ_i log(w_{i0}² − ‖w_{it}‖²),   w_i = J_i v + [e_i, 0, 0]ᵀ          (1)

  - The implicit dual (impulse) is `λ_i = 2/(κ d_i) (w_0, −w_1, −w_2)`, with `d_i = w_0² − ‖w_t‖²`.
  - Newton uses κ-continuation 1, 2, 4, …, κ (`log_barrier_solver.cc`, `SolveMultipleNewtonSteps`) with Armijo back-tracking (α 0.4, β 0.5).
  - Convergence: Newton decrement / 2 < 1e-12.
- **Unsmoothed** (`kSocpMp`, `ForwardSocp`): the same objective with the hard constraints `w_i ∈ L` (Lorentz cone).
- **Q and τ_h** (`CalcQAndTauH`, lines 332-380):
  - Hand: `Q_a = K_p h² I`, `τ_a = K_p (q_cmd − q) h`. There is no gravity on the hand (`CalcTauExt` applies gravity only to unactuated models, line 1442).
  - Object: `Q_u = M_u · min(K_a) h² / (max diag M_u · ums)` (`CalcScaledMassMatrix`, lines 1605-1635), `τ_u = m g h`.
  - With `ums = K_p h / b` (`core/ccp.py`), `Q_u = b h M_u / max diag M_u`.
  - For the 1 kg, 40 mm sphere, `Q_u = b h diag(I/m, I/m, I/m, 1, 1, 1)`, with `I/m = 6.4e-4 m²`.
  - So the object is a viscous body with damping b = 0.5 that rotates very easily (rotational "mass" 6.4e-4 of the translational one).
- **Force reported**: `f_A = (n λ_0/μ + T λ_t)/h` (`CalcContactResultsSocp`, line 441).

**Replica.** `allegro.py` re-implements (1) in numpy on the repo's pydrake plant (`socp.py` holds the solver). `validate_replica.py` compared it with qsim on 30 states (12 random commands and 18 states from the oracle demos):

| | κ 100 | exact |
|---|---|---|
| hand state error | 1.3e-9 rad | 3.4e-6 rad |
| object position error | < 1e-6 mm | 0.002 mm |
| force error (forces up to 284 N) | < 1e-3 N | 0.004 N |

Status: [numerical].

Writing `Ĝ_i = [nᵀJc ; Tᵀ Jc]` (unscaled), the cone constraint `w_i ∈ L` reads

    φ_i + h nᵀJc v  ≥  μ_i h ‖Tᵀ Jc v‖                                                          (2)

This is Anitescu's relaxation (2006): the non-penetration condition is replaced by the cone constraint (2).

## 2. KKT and when a separated contact carries force

Let `Δ_i = h Ĝ_i v` be the relative displacement of contact i over the step. `Δ_n` is the normal component (> 0 means separating) and `Δ_t` the tangential one. With impulses `λ_i ∈ L*`, the KKT conditions of the exact problem are:

    Q v − τ_h = Σ_i J_iᵀ λ_i,     L ∋ w_i ⊥ λ_i ∈ L*                                           (3)

This gives the force on the cone boundary, opposing slip (maximum dissipation), whenever the contact is active.

**Proposition 1 (activation; exact, any number of contacts) [proved].**
- Let `v^(−i)` be the solution of the problem with contact i removed, and `D^(−i) = h Ĝ_i v^(−i)` the displacement it implies at contact i.
- Then contact i carries a nonzero impulse if and only if

      φ_i + D_n^(−i) < μ_i ‖D_t^(−i)‖.                                                            (4)

- *Proof.* The objective is strictly convex (Q ≻ 0). If `v^(−i)` satisfies constraint i, it is feasible for the full problem and optimal for a relaxation of it, hence optimal for the full problem, and λ_i = 0 is a valid multiplier. If it violates constraint i, the full optimum differs from `v^(−i)`, so constraint i must be active with λ_i ≠ 0. ∎
- Check: 82/82 lifted gaiting-tip contacts on the Allegro (`law_check.py`), activation agreement 1.000.

**Corollary (boundary layer vs. genuine closing).**
- The *true* (Signorini–Coulomb) step activates contact i iff the contact would penetrate: `φ_i + D_n^(−i) < 0`.
- Anitescu's model additionally activates it in the strip

      0 ≤ φ_i + D_n^(−i) < μ_i ‖D_t^(−i)‖      (artificial, "boundary-layer" activation)        (5)

  - In velocities: `φ < h (μ‖v_t‖ − v_n)`.
  - The strip's thickness `μ h ‖v_t‖` is the "gliding distance" of Castro et al. (2023/2025).
- **Legitimate closing**: `φ + D_n < 0`. The fingertip's own motion would reach the object within the step.
- **Artificial**: the tip would stay ≥ 0 away, yet slides past the object fast enough that `μ‖D_t‖` exceeds the remaining gap.
- For the oracle gaits: median μ‖D_t‖ = 12.2 mm against a median gap of 8.7 mm (`law_check.py`). That is why every traversal step is active.

**Proposition 2 (force law, one contact) [proved in the planar case, approximate in 3-D].**
- Free displacement `D = h Ĝ v_ref`. Relative compliance `C = h² Ĝ Q⁻¹ Ĝᵀ` (3×3, m/N).
- If contact i is the only contact affected, the slip direction `ŝ = D_t/‖D_t‖` does not rotate (always true in 2-D), and the contact slides, then

      F_n = (μ‖D_t‖ − φ − D_n)_+ / (ŵᵀ C ŵ),   ŵ = (1, −μŝ),   F_t = −μ F_n ŝ                    (6)

- *Proof (planar).*
  - The force lies on the cone boundary opposing slip: `F = F_n ŵ`.
  - The displacement is then `Δ = D + C ŵ F_n`.
  - Activity, `φ + Δ_n = μ ŝᵀΔ_t`, is linear in F_n and gives (6).
  - Sliding (not sticking) holds whenever `φ + D_n > 0`. A sticking contact has `Δ_t = 0` and therefore requires `φ + D_n + c_n F_n = 0` with `F_n ≥ 0`, impossible when `φ + D_n > 0`. ∎
- So *every* artificial activation is a sliding activation with the force on the cone boundary. It drags the object tangentially by `μ F_n`.
- Numerical checks:
  - Planar benchmark (`benchmark.py`): (6) matches the exact SOCP to 5e-6 N over 40 sweep points.
  - Allegro (`law_check.py`, 82 lifted contacts, 68 active): with the a priori free motion (all other contacts removed) the force *scale* is wrong, because the free object is ≈ 0.9 m/N compliant. Activation from free motion agrees in 83 %. Use the leave-one-out motion instead.

**Dependence on h, μ, velocity, stiffness and inertia** (from (5)–(6) and §1):

    F_n ≈ ( h(μ‖v_t‖ − v_n) − φ )_+ / ( c_hand + c_obj(h) ),
    c_hand ≈ ŵᵀ J_f K_p⁻¹ J_fᵀ ŵ  (independent of h),   c_obj = (h/b) ŵᵀ Ĵ_o M̂⁻¹ Ĵ_oᵀ ŵ  (∝ h)

- **h**: the strip thickness grows ∝ h. The object's compliance also grows ∝ h, which softens the force for an unheld object.
- **μ**: the thickness is ∝ μ, and ŵᵀCŵ grows by about (1 + μ²).
- **Joint stiffness** K_p: F_n ∝ K_p while the finger compliance dominates. That is the regime for a held object; the median effective stiffness on the Allegro is 3.6 kN/m.
- **Effective inertia** (via b and M_u): a lightly held, easily rotated object yields, and gets *rotated* rather than pushed.
- Planar sweep (`benchmark.py`, `fig1`): with K = 1e3, 3e3, 1e4, 3e4, 1e5 N/m the force is 1.6, 3.7, 7.2, 9.8, 11.3 N; the object compliance saturates it. The grasp stiffness k_s changes the force from 0.01 N (free object) to 11 N.

**Allegro estimate (Prop. 3, [conjecture], falsified as a strict bound).**
- Conjecture: `F_n ≤ (−margin^(−i))_+ / (ŵᵀ C_finger ŵ)`, where C_finger is the compliance of the gaiting finger's four joints alone (the object held rigid).
- Over the 68 active contacts it holds in 96.3 % of cases; F/estimate ranges from 0.32 to 1.89 (median 0.58). It is **not** a bound: other contacts can load the gaiting tip.
- The same expression with the local stiffness `k = −∂F_n/∂φ` (finite differences of the exact solve) predicts F_n to a 5.6 % median error.
- So the law is quantitatively right. A cheap *a priori* bound would need the effective stiffness of the coupled grasp, which is a solve in itself.

Assessment: Prop. 1 and (6) are elementary consequences of the KKT conditions. They are useful because they say *exactly* which contacts the CQDC activates spuriously and how hard. They are not a deep result, and we do not claim the bound as a contribution.

## 3. The log-barrier (κ) component [proved for (1)]

With `w_0 = (φ+Δ_n)/(μh)` and `‖w_t‖ = ‖Δ_t‖/h`, the barrier impulse gives a normal force

    F_n^κ = λ_0/(μh) = 2(φ + Δ_n) / ( κ [ (φ+Δ_n)² − μ²‖Δ_t‖² ] )                             (7)

- Units: κ in 1/(N·m).
- With Δ = 0: `F^κ = 2/(κφ)`. At κ = 100 this is 0.83 N at 24 mm, which matches the 0.83 N measured at 24.9 mm in the previous study's Exp. 6.
- (7) diverges as the contact approaches the Anitescu boundary (`φ + Δ_n → μ‖Δ_t‖`). The barrier therefore *smooths the boundary layer*; it does not remove it. The exact boundary-layer force (6) is reached as κ → ∞:
  - At the planar nominal point the force is 14.2, 9.9, 8.2, 7.5, 7.3, 7.2 N at κ = 30, 100, 300, 1000, 3000, 10⁴.
  - On the Allegro, the median lifted-tip force is 27.1 N (κ 100), 26.6 N (κ 3000) and 26.6 N (exact).
  - So **the 27 N is not smoothing. It is the relaxation.**
- With a De Saxcé shift s = μ‖Δ_t‖ in the gap, (7) becomes `2(φ+Δ_n+s)/(κ(φ+Δ_n)(φ+Δ_n+2s))`, which is ≤ `2/(κ(φ+Δ_n))`. Only the ordinary force-at-a-distance remains: 3.3 N median on lifted Allegro tips at κ 100, and 0 with the exact solve.

## 4. Corrections and what they converge to

**(A) De Saxcé / Acary et al. fixed point.**
- Add `s_i ≥ 0` to the gap, `e_i = (φ_i + s_i)/(μ_i h)`. Solve the convex problem (1) or (2) for `v(s)`. Iterate `s_i ← μ_i h ‖T_iᵀJc v(s)‖`.
- This is exactly Acary, Cadoux, Lemaréchal & Malick (ZAMM 91(2), 2011): `ũ = Hv + w + Es`, `s = ‖ũ_T‖`, problem (3.15), with the De Saxcé correction `Γ_μ(σ) = [0, 0, μ‖σ_T‖]` (De Saxcé & Feng 1991/1998).
- At a fixed point the cone constraint becomes `φ + Δ_n ≥ 0`, with friction on the cone opposing slip. This is the discrete Signorini–Coulomb law with maximum dissipation.
- Theorem 3.3 of Acary et al. (*every* Coulomb solution is a fixed point) was read. The converse (a fixed point is a solution) and existence (their Thm 4.6) hold under their assumptions; we did not check those assumptions for the hand. Coulomb solutions need not be unique (Painlevé).
- *Iteration*: Acary et al. note that successive approximation "has the advantage of being simple but its convergence is not guaranteed". We observed cycling and slow convergence: plain Picard needed 50–200+ iterations on hard steps and some did not converge. Anderson acceleration (memory 5, projected onto s ≥ 0) brings this to 2–8 iterations with κ (median 4) and 2–31 exact. See `socp.solve_desaxce`; the iteration counts are logged.
- Each iterate is a convex solve. The fixed-point problem itself is **not** convex, and its map is nonsmooth at stick/slip and activation transitions.

**(B) Lagged tangential terms.**
- Drake's `kLagged` (Castro, Han & Masterjohn) lags the *normal impulse* in Coulomb's law (‖γ_t‖ ≤ μγ_{n0}). The tangential velocity then never enters the normal component, so there is "no gliding" (Drake docs; ICF paper §VII-A).
- In a rigid quasi-dynamic SOCP the analogue is a *one-step-lagged shift*: `s_i^k = μ h‖T'Jc v^{k−1}‖` taken from the previous time step, or from the previous DDP iterate at the same step. That is one fixed-point iteration per step warm-started across steps.
- We tested the closely related "one-shot" shift from the contact-free motion (`oneshot`, planar benchmark):
  - It removes the force exactly in the planar sweep, but only because the free motion is the true motion there.
  - When the finger *does* close, it under-predicts the force (10 N vs. 25 N fixed point vs. 15.8 N reference at D_n = −15 mm).

**(C) Adaptive sub-stepping.**
- The strip (5) scales with h. Sub-stepping the forward model n times shrinks it n-fold, at n× the cost.
- The previous study already showed that a global h = 0.05 cuts the oracle force from 32 N to 0.15–0.3 N at κ 3000.
- Contact-specific sub-stepping (only when (4)–(5) hold) needs the same Prop. 1 test as (A). Since sub-stepping only reduces the strip while (A) removes it at comparable cost (2–4 solves), (A) dominates (C) for this purpose.

**(D) Corrected forward rollout + CQDC backward derivatives.** States and plan forces come from (A). The DDP linearisation comes from qsim's own CQDC at the same (x, u) (`forward.py`). The derivative is then the derivative of a *different* model; §5 measures the mismatch.

**(E) Contact-specific adaptive barrier.** Raising κ per contact cannot remove the boundary layer: (7) → (6), not → 0, as κ → ∞. Rejected on the analysis above; not run.

**(F) Eligibility rule** (`selective`).
- Apply the shift of (A) only to contacts with φ > ε at the start of the step (ε = 1 mm). Contacts already touching keep Anitescu's model, including its gliding, which the previous study found to be how the planner achieves continuous sliding rotation.
- This is a heuristic hybrid, not a consistent friction law. It is listed because the brief asks whether approaching and traversing tips can be distinguished:
  - **Approaching** (φ + D_n < 0) is genuine.
  - **Traversing** (0 ≤ φ + D_n < μ‖D_t‖) is artificial.
- The exact test is Prop. 1, which needs the leave-one-out solve. The start-of-step gap is a cheap proxy.

## 5. What is and is not established here
- **Established.** The mechanism is Anitescu's relaxation (2). The artificial force is a sliding, cone-boundary force predicted by (5)–(6), and it is *not* caused by the log barrier. The exact fixed point removes it on the oracle gaits (27 N → 0 N), and the one-step prediction of Drake's object motion improves on lifted steps from 1.38° to 0.23° (median rotation error).
- **Not established by the derivation**: that planning with the corrected model finds better *executable* plans. That is an optimization question; see `README.md` §5.
