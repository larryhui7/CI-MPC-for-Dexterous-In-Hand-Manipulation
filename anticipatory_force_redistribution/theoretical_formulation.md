# Theoretical formulation: contact-force redistribution at a finger release

Evidence tags: **[proof]** mathematically proven here · **[num]** numerically verified (script named) ·
**[obs]** empirical observation in Drake · **[conj]** conjecture · **[untested]**.

## 1. Full dynamics and what Drake actually integrates

Hand (16 joints) and free object, with λ_c the force finger c exerts **on the object**:

    (M_r(q) + B) q̈ + h_r(q, q̇) = τ − Σ_c J_cᵀ λ_c              (B = armature 1e-3 kg m² per joint)
    M_o ν̇ + h_o(ν)            = G(q, x) λ + w_g + w_ext         (G: grasp map, w_g gravity wrench)
    τ = sat_{±τ_max}( K_p (q_d − q) − K_d q̇ + τ_ff )            (implicit PD in the plant; τ_max = effort limit)

Contact law in `core/sim.build` (point contact, "similar" discrete approximation, dt 1 ms): per pair, with
penetration δ = max(−φ, 0) and penetration rate δ̇,

    λ_n = k_c δ (1 + d_HC δ̇)            k_c = 3e4 N/m, d_HC = 5 s/m
    λ_t = −μ λ_n · v_t / max(|v_t|, v_s) (regularised Coulomb; stiction needs a small slip speed v_s)

**Contact force is not a state; it is a function of relative position and velocity.** Differentiating,

    λ̇_n = k_c (1 + d_HC δ̇) δ̇ + k_c d_HC δ δ̈  ≈  K_c v_rel + D_c a_rel,    K_c = k_c, D_c = k_c d_HC δ

so the first candidate model in the brief is just the time derivative of the compliance law. It is exact,
but useless as a control model unless v_rel is known. v_rel comes from the finger dynamics. For one finger
in torque mode (τ_ff = J_cᵀ λ_cmd, PD target following the finger), projected on the contact normal, with
task-space inertia Λ_n = (n J (M_r+B)^{-1} Jᵀ n)^{-1} and the object momentarily still:

    Λ_n δ̈ + b_n δ̇ + k_c δ = λ_cmd,n        ⇒   λ_n(s)/λ_cmd,n(s) = ω² / (s² + 2ζω s + ω²),  ω = √(k_c / Λ_n)

With PD stiffness the spring is k_c + K_PD,n and the static force gain drops to k_c / (k_c + K_PD,n).

**[num]** From the plant at the nominal grasp (`force_identification.py`, plant Jacobians):
Λ_n = 0.16–0.53 kg (dominated by the armature: B / L², L ≈ 50–75 mm), so ω = 240–435 rad/s in torque mode
and 372–517 rad/s with the PD (K_PD,n = 1.2–4.3e4 N/m). **[obs]** The identified values are ω = 343–511 rad/s
(gc) and 517–549 rad/s (pd), and the PD force gain 0.67 vs the predicted k_c/(k_c + K_PD,n) ≈ 0.69 (index).
The second candidate model, λ̇ = (λ_cmd − λ)/τ_f, is the first-order reduction of this second-order loop.
τ_f ≈ 1.1–3.5 ms plus 1–2 ms delay (Table A in the research assessment).

### What sets the redistribution timescale, in Drake

| limitation | in Drake? | size here |
|---|---|---|
| contact compliance k_c with finger/armature inertia | yes | ω ≈ 250–550 rad/s → rise 4–9 ms |
| controller update (100 Hz allocation, ZOH) | yes (engine) | up to 10 ms latency; force-feedback gain ≥ 2 unstable at 100 Hz |
| torque magnitude (0.7 N m URDF) | yes | binds static feasibility (fewer feasible transitions), not the rate |
| joint inertia | yes (armature) | part of Λ_n |
| PD stiffness | yes | shunts 30–60 % of feed-forward force, raises ω |
| torque slew rate, motor electrical / current-loop bandwidth | **no** | ideal torque source; emulated with `act_slew`, `act_lag` |
| communication latency (Allegro CAN 333–500 Hz) | **no** | emulated with `act_delay` |
| gear friction / backlash / torque ripple | **no** | would need an actuator model; not added |
| force estimation (no tactile sensors on the stock Allegro) | **no** (we read exact contact forces) | measurement delay / noise would act like `act_delay` |
| slip | yes (regularised friction) | slip during transients measured |
| model mismatch planner ↔ plant | yes (CQDC vs Drake), not used in these trials | see §6 |

## 2. Five kinds of contact force

| symbol | meaning | where it lives |
|---|---|---|
| λ^plan | force in the CI-MPC plan (smoothed CQDC, κ = 100) | includes force across positive gaps ("force at a distance"), up to 53 N at 1 mm (exp. 01) |
| λ^cmd | force the low-level controller requests (τ_ff = Jᵀ λ^cmd) | engine `F_cmd` |
| λ ∈ E | statically feasible: friction pyramids, unilateral, torque limits, G λ = w_req | `static_feasibility.allocate` |
| λ ∈ R_T(λ_0) | dynamically achievable within T from λ_0 under the force dynamics above | P2 / P4 |
| λ^meas | measured in Drake (`contact_results`) | engine `F` |

The gaps that showed up in this repo are λ^plan ∉ E (force at a distance, exp. 01/05/06) and
λ^cmd ≠ λ^meas (PD shunting, 1.4–1.9 N RMS tracking error for the torque-mode controller). The
λ ∈ E vs λ ∈ R_T gap — the subject of this study — turns out to be the smallest of the three (§5).

## 3. Temporal wrench feasibility (quasi-static, fixed geometry)

Let F = {λ : λ_c ∈ C_c (friction pyramid), 0 ≤ n_c·λ_c ≤ f_max,c, |J_cᵀ λ_c| ≤ τ_avail,c}, E = F ∩ {Gλ = w},
K_N = E ∩ {λ_i = 0} (released finger i), and a per-contact force-rate set R (a box |λ̇_c|_∞ ≤ r_c, or any
convex symmetric set).

**Proposition 1 (convex interpolation) [proof].** If λ_0 ∈ E and λ_N ∈ K_N, then λ(s) = (1−s)λ_0 + sλ_N ∈ E
for all s ∈ [0,1], and λ(1) ∈ K_N. *Proof:* E is an intersection of convex sets (cones, half-spaces, an
affine subspace); K_N ⊂ E. ∎

**Proposition 2 (minimum preparation time) [proof] [num].** With rate set R, the backward reachable sets
K_k = E ∩ Pre(K_{k+1}), Pre(K) = {λ : ∃ λ' ∈ K, λ' − λ ∈ dt·R}, satisfy K_{N−j} = E ∩ (K_N ⊕ j·dt·(−R))
(no recursion needed), and the minimum preparation time is

    T*(λ_0) = min_{λ_N ∈ K_N}  g_R(λ_N − λ_0),     g_R = gauge of R  (box: max_c |λ_N,c − λ_0,c|_∞ / r_c)

an LP for polyhedral R (SOCP for Euclidean R). *Proof:* ⊆: any admissible sequence has λ_N − λ_0 ∈ j·dt·R
by summing increments (R convex). ⊇: given λ_N with λ_N − λ_0 ∈ j·dt·R, the straight line in j equal
steps has increments in dt·R and stays in E (Prop. 1). ∎
`reachability.py`: on 64 random grasps with feasible endpoints, the N-step trajectory LP is feasible at
N = ⌈T*/dt⌉ in 64/64 and infeasible at N − 1 in 60/60 (the other 4 have N = 1).

**Proposition 3 (robust version) [proof] [num].** With a wrench disturbance d ∈ D and quantifier order
∃ policy λ(d) ∀ d (the controller sees d), the robust static set is an intersection of convex sets, so
Props. 1–2 hold verbatim on robust endpoint policies. `reachability.py`: 0 violations on 75 grasps.
With the order ∀ d ∃ λ chosen *before* d (open loop) the set shrinks to E ⊖ D but stays convex: same result.

**Answer to the target hypothesis.** "Static feasibility of consecutive contact modes does not imply
finite-time feasibility of the transition under bounded force dynamics" is **false** for convex,
geometry-fixed admissible sets and bounded force rates: T* is finite whenever both endpoints are feasible
(Prop. 2). What is true, and trivial, is that the transition can be infeasible within a *prescribed*
time T < T* (e.g. an instantaneous release, T = 0). That is the standard minimum-time result for a
rate-limited system between two equilibria; it is not a new result.

**Under first-order lag** λ̇ = (u − λ)/τ, u ∈ E: λ(t) = e^{−t/τ}λ_0 + (1 − e^{−t/τ})ū for constant u, a convex
combination, so λ(t) ∈ E for all t (no transient infeasibility); λ_i reaches 0 only asymptotically
(|λ_i(T)| = e^{−T/τ}|λ_i(0)|), so "finite-time feasible" needs a tolerance ε: T* = τ ln(|λ_i(0)|/ε). Trivial.

**When can endpoint feasibility fail to imply transition feasibility? [proof sketch] [conj for relevance].**
Only when the admissible set depends on the state that the force change itself moves: F = F(x), with the
object/finger displacement x = x_0 + C λ through compliance (C = contact + PD compliance). Then
E = {λ : λ ∈ F(x_0 + Cλ), Gλ = w} is generally non-convex and can be disconnected.
*Simplest counterexample:* object of mass m pressed down on a fingertip that rests near the edge of a
groove (or a finger at a torque/joint limit whose lever arm varies with position): supporting load moves
the contact through compliance; if the contact point crosses a region where f_max(x) < required load,
the straight line (and, if the region separates the endpoints, every path) is infeasible although both
endpoints are feasible. In this repo's system the compliance displacements during redistribution are
0.1–0.3 mm (median 0.09 mm, Experiment B), so F(x) is effectively constant; this mechanism is
**[untested]** here and would need objects with edges / near-limit fingers.

**Is force-space reachability meaningful without the joint and object state? [proof] [obs].** Not in
general: λ is an output of the (q, x) state through the contact law, so Pre(·) in λ-space is a projection
of the true backward reachable set, valid only when the object stays quasi-static (small x) and the
finger loop is fast (identified VAF ≥ 0.98 for the reduced model on held-out inputs). It is an adequate
reduced model for *this* hand in Drake precisely because the effect it is meant to capture is small.

## 4. Reactive release under force dynamics: a closed-form transient bound

**Proposition 4 [proof].** Reactive release: at t = 0 finger i's force F_i vanishes (in Drake within 2–4 ms),
and the remaining forces follow the new allocation with delay d and first-order lag τ. The net wrench
deficit is |F_i| for t < d and ≈ |F_i| e^{−(t−d)/τ} after. For a free object (no restoring stiffness; the
grasp springs only reduce this):

    Δv ≤ (|F_i|/m)(d + τ),      Δx ≤ (|F_i|/m)(d²/2 + dτ + τ²)

So anticipation can matter only when Δx reaches the task tolerance x_tol or Δv the catch / friction limit:

    τ_crit ≈ √(x_tol m / |F_i|)   (d = 0);   with d = 5 ms, x_tol = 5 mm: 47 / 29 / 20 / 13 ms for |F_i|/m = 2 / 5 / 10 / 20 m/s²

**[obs]** Identified τ + d in Drake is 2–5 ms (ideal actuators, 1 kHz) to ~10 ms (100 Hz controller),
3–20× below τ_crit; it reaches τ_crit only with an added 20–40 ms actuator lag. Experiments C/stress test
exactly that regime.

## 5. The proposed optimisation (§8 of the brief), reduced to what it is

    min Σ_k ‖G_k λ_k − w_req,k‖²_Q + ‖λ_k − λ_nom,k‖²_R + ‖λ_{k+1} − λ_k‖²_S
    s.t. λ_k ∈ F_k, λ_{k+1} ∈ Reach(λ_k, x_k, dt), λ_N,i = 0

With F_k constant and Reach a rate box this is a convex QP whose optimum, for fixed endpoints and Q → ∞
(exact balance), is the constant-speed straight line (minimises Σ‖Δλ‖²_S between fixed endpoints), with
the endpoint chosen by the LP/QP of Prop. 2. So: "instantaneous static allocation" (endpoints) +
"linear interpolation" (path) is already optimal; the trajectory QP adds nothing unless F_k varies along
the horizon (moving contacts, changing Jacobians), which is the only case worth a sequential convex
approximation. Experiment C (`gc_ramp` = interpolation, `gc_opt` = closed-loop re-solve with the nearest
endpoint) tests whether that distinction matters.

## 6. Where the real gaps are (from this repo's data, not from the hypothesis)

1. λ^plan ∉ E: the CQDC planner loads fingers across 3–7 mm gaps (exp. 06: planned force never below
   8–16 N during "lift-offs"), so the plan never contains a release for a redistribution scheme to prepare.
2. λ^cmd ≠ λ^meas under PD-style holds: the PD squeeze, not force dynamics, decides where the load goes
   after a release (Experiment B: PD fails 27 feasible releases; in Experiment C an unloading ramp of up to 300 ms rescues
   2 of the 26 that fail there, whereas raising the squeeze from 0.5 mm to 2–3 mm rescues 14–18 of 26).
3. Controller sampling: force feedback above kf ≈ 1 at 100 Hz destabilises the stiff contact loop.
