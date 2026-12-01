# 08 Model mismatch

Evidence tags: **[obs]** observed in our runs · **[math]** derived · **[paper]** claimed
by Jiang et al. · **[prelim]** short development runs, not the final experiment.

Setup unless stated: RotZ sphere (r = 4 cm) on a damped hinge, DG-3F-M (3 fingers ×
4 joints), κ = 100, h = 0.1 s, N = 10, u_max = 0.05 rad, ω_ref = 0.79 rad/s. "Planning
model" = MPC actions executed in the same smoothed model (planner verification only).

Cross-experiment summary: [`../../TAKEAWAYS.md`](../../TAKEAWAYS.md). Raw outputs: `results/`.

Planner fixed at the nominal model; the true physics plant varied one parameter at a
time, then all at once (24 Monte-Carlo samples). Controllers: contact (paper) and
ff_pos (best simple baseline). Success means rotation ≥ 80 % of commanded in 8 s.

## One at a time (rotation fraction: contact / ff_pos)

| Parameter | Nominal | Tested | Outcome |
|---|---|---|---|
| object mass | 1× | 0.25–16× | 1.00 / 1.00 throughout: **insensitive** |
| object inertia | 1× | 10–1000× | ≥ 0.98 / 1.00: **insensitive** |
| dissipation | 5 s/m | 0.5–50 | ≥ 0.997: **insensitive** |
| disturbance torque | 0 | 0.1–1 N·m | ≥ 0.995: **insensitive** |
| friction μ | 1.0 | 0.2–1.5 | μ = 0.2: **0.96 / 0.59** |
| hinge damping | 0.5 N·m·s | 0.125–2 | ×4: **1.00 / 0.52** |
| joint stiffness | 1× | 0.3×, 3× | 3×: **1.00 / 0.65** |
| state noise | 0 | 0.005–0.03 rad | 0.03: 1.00 / 0.92 |
| delay | 0 | 0.02 s | 1.00 / 1.00 |
| delay | 0 | 0.05 s (half a planner step) | 1.00 / **0.80** |
| delay | 0 | 0.1 s (one step) | **0.98 / 0.70** |
| delay | 0 | 0.2 s | 0.81 / 0.55 |
| effort limit | 10 N·m | 0.5–5 | 2 N·m (real): 0.99 / 1.00; 1 N·m: 0.80 / 0.78; 0.5: 0.25 / 0.17 |
| object radius | 40 mm | 36–44 mm | 36 mm: **0.02 / 0.69**; 38 mm: 1.00 / 1.00 |
| contact stiffness | 3e4 N/m | 3e3–3e5 | 1e4: **0.03 / 1.00**; 3e3: 0.90 / 0.99 |

## Simultaneous (contact controller)

**20 of 24 samples succeed.**
- All 4 failures stall near 0 % with **75–76 planner failures out of 80 steps.**
- All 4 have a true contact stiffness ≤ 2.5e4 N/m, below the 3e4 nominal.
- No failure correlates with mass, inertia, μ, damping or K_p within the sampled ranges.

## Takeaways

- **[obs] H1 partly confirmed.** The method is insensitive to object mass, inertia,
  dissipation and moderate disturbances. These enter only through dynamics the
  quasi-dynamic planner ignores, and replanning absorbs them. It is sensitive to the
  force-to-motion map (friction, hinge damping, actuator stiffness) and to torque limits.
- **[obs] The contact controller is clearly more robust to force-map errors than
  FF+pos:**
  - low friction: 0.96 vs 0.59;
  - 4× hinge damping: 1.00 vs 0.52;
  - 3× joint stiffness: 1.00 vs 0.65;
  - 0.05 s delay: 1.00 vs 0.80; 0.1 s delay: 0.98 vs 0.70;
  - 3× noise: 1.00 vs 0.92.

  This is the regime where its measured-force feedback earns its keep. It's consistent
  with the paper's motivation, and it is the advantage 06 didn't see under nominal
  conditions.
- **[obs] ...but it is more fragile to geometry and contact-stiffness errors, through
  the planner.**
  - With softer true contact (1e4 N/m) or a smaller object (36 mm), its force tracking
    pushes fingertips *into* the object.
  - The measured state then penetrates in the planner's model. The CQDC solve becomes
    infeasible ("Phase 1"), and the pipeline falls back to stale plans and stalls.
  - FF+pos penetrates less and keeps working.
  - This failure mode is a property of the *pipeline* (a quasi-dynamic planner that
    can't start from penetration), not of either controller alone. It is the only
    failure seen in the Monte Carlo.
- **[obs] The real 2 N·m actuator limit is not binding on the hinge.** Rotation is still
  99 % even though plans ask for up to 7 N·m (see 05). It breaks at 1 N·m (80 %) and
  0.5 N·m (17–25 %).
- **[obs] Delay hurts FF+pos much more than the contact controller.**
  - Neither is affected at 20 ms.
  - FF+pos falls behind from 50 ms (half a planner step): 80 %, and −73° behind the
    reference at the end.
  - The contact controller stays at ≥ 98 % up to 0.1 s and degrades only at 0.2 s
    (81 %).
  - Its measured-force loop at 100 Hz compensates for a stale planner state.
- **[obs] H3 (simultaneous mismatches shrink the envelope multiplicatively): not
  supported** within moderate ranges. Failures came from one parameter crossing a
  threshold (contact stiffness), not from compounding.

## Known issues

- Delay is applied to the planner's observation only (the low-level loop uses current
  measurements), at 10 ms resolution. Fixed: the first run quantized every delay
  to whole 0.1 s planner steps.
- The non-monotone contact-stiffness result (3e3 works better than 1e4 with the contact
  controller) needs inspection. It is likely a different penetration and feasibility
  pattern, not a real sweet spot.
- Single seed per one-at-a-time point.

## Videos

Rendered with `experiments/make_videos.py`: an oblique view and a top view, plus timeline panels. Each case re-runs one condition of this experiment with both hands. Files are in `results/videos/<hand>_<case>.mp4`. The DG-3F-M is shown with its collision meshes, since the renderer can't read its .dae visuals.

| Case | DG-3F-M | Allegro |
|---|---|---|
| `mu0.2_contact` | [video](results/videos/dg3fm_mu0.2_contact.mp4): rotation 96%, slip 10.2 mm/s, planner failures 0/80 | [video](results/videos/allegro_mu0.2_contact.mp4) (**tuned gains**): rotation 18%, slip 6.0 mm/s, planner failures 63/80 [untuned: 12%] |
| `mu0.2_ff_pos` | [video](results/videos/dg3fm_mu0.2_ff_pos.mp4): rotation 59%, slip 13.9 mm/s, planner failures 0/80 | [video](results/videos/allegro_mu0.2_ff_pos.mp4) (**tuned gains**): rotation 10%, slip 3.4 mm/s, planner failures 0/80 [untuned: 12%] |
| `soft_contact_contact` | [video](results/videos/dg3fm_soft_contact_contact.mp4): rotation 3%, slip 1.9 mm/s, planner failures 75/80 | [video](results/videos/allegro_soft_contact_contact.mp4) (**tuned gains**): rotation 24%, slip 21.9 mm/s, planner failures 67/80 [untuned: 49%] |

- **Allegro, tuned gains:** the mismatch cases still fail.
  - μ = 0.2: contact controller 18 % (63 planner failures), FF+pos 10 %.
  - Soft contact: 24 % (67 failures).
- The robustness of the contact controller seen on the DG-3F-M (μ = 0.2: 96 %) does not transfer to the Allegro even with tuned gains.
- The tuned Allegro operating point (soft joints, low force weight) penetrates more, and the planner can't start from a penetrating state, so the failures are planner failures.

## Videos: free object

The same cases re-run with the free 6-DOF sphere (gravity, no hinge), using `make_videos.py --system free`. Files: `results/videos/<hand>_free_<case>.mp4`. In these videos the third panel shows object drift. Planning model = quasi-dynamic: gravity but no inertia, and smoothed contact can hold the object from a distance. Physics plant = real gravity and inertia.

| Case | DG-3F-M | Allegro |
|---|---|---|
| `free_mu0.2_contact` | [video](results/videos/dg3fm_free_mu0.2_contact.mp4): **dropped** at ≈ 1.5 s; slip 41.8 mm/s, planner failures 0/80 | [video](results/videos/allegro_free_mu0.2_contact.mp4) (**tuned gains**): **dropped** at ≈ 0.2 s; slip 197.0 mm/s, planner failures 0/80 [untuned: dropped] |
| `free_mu0.2_ff_pos` | [video](results/videos/dg3fm_free_mu0.2_ff_pos.mp4): **dropped** at ≈ 1.8 s; slip 43.0 mm/s, planner failures 0/80 | [video](results/videos/allegro_free_mu0.2_ff_pos.mp4) (**tuned gains**): **dropped** at ≈ 0.1 s; slip 116.0 mm/s, planner failures 0/80 [untuned: dropped] |
| `free_soft_contact_contact` | [video](results/videos/dg3fm_free_soft_contact_contact.mp4): **slid down onto the hand** (drift 105 mm), rotation 136%; slip 5.3 mm/s, planner failures 1/80 | [video](results/videos/allegro_free_soft_contact_contact.mp4) (**tuned gains**): **dropped** at ≈ 2.8 s; slip 9.9 mm/s, planner failures 10/80 [untuned: dropped] |

- **μ = 0.2:** both hands drop the sphere with both controllers, tuned or not.
- **Soft contact:** the DG-3F-M's sphere slides onto the hand (105 mm) with only 1 planner failure. The tuned Allegro drops it at about 2.8 s.
