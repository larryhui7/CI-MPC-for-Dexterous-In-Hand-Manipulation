# Contact-implicit MPC for dexterous in-hand manipulation: when does it discover nonlocal contact?

Reproduction and analysis of Jiang et al., *Contact-Implicit Model Predictive
Control for Dexterous In-hand Manipulation* (IROS 2024), on a Tesollo DG-3F-M
(3 fingers × 4 joints) and an Allegro hand (4 × 4) rotating a sphere. The
planner is the paper's high level: box-DDP (Tassa et al., ICRA 2014) over the
smoothed quasi-dynamic CQDC contact model (qsim), with no Crocoddyl.

**Research question** (following a discussion with Prof. Michael Posa): to what
extent can contact-implicit MPC with DDP and a smoothed compliant contact model
discover distant contact modes and produce emergent finger gaiting, rather than
only adjust existing contacts locally? Both Posa's intuition ("only near
existing contacts") and the method's claims are treated as hypotheses.

**Findings:** see [`TAKEAWAYS.md`](TAKEAWAYS.md) for the cross-experiment summary,
and `experiments/<nn>/TAKEAWAYS.md` for each experiment. Evidence is tagged as
paper claim, mathematical derivation or experimental observation.

## Setup

```bash
./setup.sh      # venv + Drake 1.58.0 + build qsim_cpp (~1-2 min)
```

## Baseline (planning model only)

The original scripts now live in `core/`. Their algorithms are unchanged; see
[Changes to the baseline](#changes-to-the-baseline). MPC actions are executed
in the **same smoothed quasi-dynamic model** used for planning.

```bash
# RotZ system (paper Fig. 4a): sphere on a damped vertical hinge
.venv/bin/python core/run_rotz.py scene    # Step 1: inspect the scene, show it in Meshcat
.venv/bin/python core/run_rotz.py step     # Step 2: single smoothed contact-model steps
.venv/bin/python core/run_rotz.py grad     # Step 3: f_x, f_u vs. central finite differences
.venv/bin/python core/run_rotz.py traj     # Step 4: one DDP solve (N = 10), plot
.venv/bin/python core/run_rotz.py mpc      # Step 5: closed-loop MPC + baseline + repro check + Meshcat
# Free system (paper Fig. 4b): free 6-DOF sphere held only by the fingers
.venv/bin/python core/run_free.py mpc
# Valve: spoked valve on a vertical hinge
.venv/bin/python core/run_valve.py mpc
# Any of the above on the Allegro hand (default --hand dg3fm)
.venv/bin/python core/run_rotz.py mpc --hand allegro
```

Meshcat is at **http://localhost:7123** while a command runs (`--no-meshcat`
skips it). Parameters are in the `CONFIGURATION` / `HAND_CFG` blocks at the top
of `core/run_rotz.py`; `core/run_free.py` overrides only the Free-specific ones.
Baseline outputs go to `results/`.

## Experiments

Each experiment is one script with its parameters at the top. It runs on its
own, uses fixed seeds, and writes CSVs, plots and `log.txt` to its `results/`.
The question, math, hypotheses and variables are in the script's docstring;
results, analysis and confounders are in its `TAKEAWAYS.md`.

```bash
.venv/bin/python experiments/01_finger_gaiting/run.py
```

| # | Experiment | Plant(s) | Runtime* | Key finding |
|---|---|---|---|---|
| 01 | Finger-gaiting mechanisms: homing, limits, κ, objective, horizon; planned vs replanned | planning model, exact CQDC | ~8 min | Gaiting is planned (a single N = 80 plan has 3–4 re-grasps per finger, every transition is anticipated), but it is driven by the homing cost |
| 02 | Contact-mode discovery and basin of attraction | planning model | ~32 min | Discovery reaches exactly as far as qsim's 25 mm `contact_detection_tolerance`, for every κ; the tolerance, not DDP, sets the radius |
| 03 | Prediction horizon | planning model | ~4 min | Any N completes the hinge task; gaiting is well formed from about 1 s of horizon; the step size h matters on its own |
| 04 | Trajectory initialization (VLM warm starts: not implemented, see its takeaways) | planning model | ~2 min | In the smoothed model every warm start finds the gait; warm starts buy speed, not discovery |
| 05 | Planning–execution gap | Drake physics plant | ~4 min | Planned joint motions alone give 0° (they assume force at a distance); planned forces transfer (92.5 % contact-mode agreement) |
| 06 | Low-level controller vs OSC (derivation in its takeaways) | Drake physics plant | ~8 min | The force feed-forward matters, not the feedback structure; the paper's contact controller has no nominal advantage over OSC |
| 07 | Object freedom: fixed axis → slide → planar → supported → free | planning model, exact CQDC | ~6 min | Removing constraints looks harmless in the planning model, but in the exact plant planar and free objects degrade or crash the planner |
| 08 | Model mismatch and operating envelope | Drake physics plant | ~15 min | The contact controller is robust to force-map errors (friction, damping, stiffness, delay) but fragile to softer contact through planner infeasibility |
| 09 | Computational profiling | planning model, physics | ~6 min | ~94 % of solve time is contact-model evaluation; time is linear in N and in contact pairs, so a wider discovery radius costs linearly more compute |

\*On an 18-core laptop, using all cores but two through `lab.pmap`.
`experiments/02_contact_mode_discovery/run.py C D E` reruns only those sections, and
`experiments/06_low_level_controller/run.py tune` runs the per-hand gain tuning
(same grid for both hands; writes `results/tuned_gains.json`, ~20 min).

### Videos

```bash
.venv/bin/python experiments/make_videos.py                 # 26 cases x 2 hands (hinge + experiment 07's levels)
.venv/bin/python experiments/make_videos.py --system free   # the same cases with the free 6-DOF sphere
.venv/bin/python experiments/make_videos.py 05 06           # only some experiments
.venv/bin/python experiments/make_videos.py --physics --tuned --hand allegro   # physics cases with tuned gains
```

These re-run representative cases of every experiment with **both hands** and
render them offscreen to `experiments/<nn>/results/videos/<hand>_[free_]<case>.mp4`.
Each video shows an oblique and a top view, with dots on fingertips in contact,
plus timeline panels (yaw vs reference, fingertip gaps, and force, drift or
solve time). The per-run results are in `experiments/videos_summary[_free].csv`
and in each experiment's takeaways.

## Repository structure

| Path | Contents |
|---|---|
| `core/ccp.py` | Contact model, Eq. (2): smoothed CQDC (log barrier) via `qsim_cpp`; returns `f`, `f_x`, `f_u` and contact forces. *Unchanged.* |
| `core/mpc.py` | Costs (Eqs. 3–5), control-limited box-DDP (Tassa 2014), joint-limit-aware bounds, warm-start shift. *Unchanged.* |
| `core/scene.py` | Hand models (`HANDS`), generated planning/visual models, pydrake inspection plant, grasp IK, Meshcat. *Generalized; see below.* |
| `core/run_rotz.py`, `run_free.py`, `run_valve.py` | Original baseline CLIs. *Unchanged.* |
| `core/lab.py` | Shared experiment helpers: configs for every system and hand, setup, fully logged closed-loop MPC with hooks (plant, warm start, observation, perturbation), metrics (gait, anticipation, far-field torque), parallel map, plotting. |
| `core/sim.py` | Second-order physics plant (Drake MultibodyPlant) and the low-level controllers: PD, FF+torque, FF+pos, the paper's contact controller (Eqs. 6–19), and OSC. |
| `core/render.py` | Offscreen 3-D rendering (Drake VTK) of logged trajectories to MP4. |
| `experiments/01_…/ … 09_…/` | One `run.py`, a `TAKEAWAYS.md` and `results/` each. `experiments/make_videos.py` makes the videos. |
| `models/` | Hand descriptions: `dg3fm/` (Tesollo DG-3F-M) and `allegro/` (Allegro right hand from Drake, mounted palm up). Formerly `URDFs/`. |
| `papers/` | The paper and Tassa et al. 2014. |
| `setup.sh`, `requirements.txt`, `qsim_drake1.58.patch` | Dependencies. qsim is pinned to commit `c917755` and patched to build on Drake 1.58 (plus a fix for a crash when computing gradients with no contacts). |

## Changes to the baseline

**Unchanged:** `ccp.py`, `mpc.py` and `run_*.py` are byte-identical to the
original commit, apart from moving into `core/`. After the move,
`core/run_rotz.py traj` still gives 54 iterations, cost 0.0906 and 45.236°, as
before.

**Moved:**
- the scripts to `core/`;
- `URDFs/` to `models/`. `scene.py` resolves paths from the repo root.

**Generalized in `core/scene.py`.** No change to the RotZ or Free models:
- **Object systems:** `OBJECT_JOINTS` adds `slide` (x + yaw), `planar`
  (x, y, yaw) and `supported` (free body on a static pedestal, written as a
  separate `support.sdf` because qsim allows one body per floating object).
  `is_free`, `n_q_object`, `n_v_object` and `object_center` follow from it.
- **Grasp IK:** `initial_grasp` accepts a per-finger `grasp_gap` and a
  `grasp_center_offset`.
- **New helper:** `x_to_q` maps states to plant positions.

**New code** (no change to the algorithms above):
- **`core/lab.py`:** `closed_loop` reproduces the original `run_mpc` exactly
  (difference 0.0) and adds logging and hooks.
- **`core/sim.py`:** a physics plant the original repo didn't have. It deviates
  from the paper in these ways:
  - point contact (Hunt–Crossley), not hydroelastic;
  - contact stiffness 3e4 N/m, chosen so measured states rarely penetrate;
  - dt = 1 ms, low-level control at 100 Hz, reflected inertia 1e-3;
  - **effort limit 10 N·m nominal**, while the DG-3F-M URDF says 2 N·m. Plans imply
    3–7 N·m; experiment 08 sweeps the limit, and 2 N·m still works on the hinge;
  - contact-controller weights tuned once on the nominal DG-3F-M case
    (W_F = 0.01, W_u = 30). The paper's model (17) omits the feed-forward
    term that its control law (19) applies;
  - if qsim cannot plan from a penetrating measured state, the shifted
    previous plan is used and the failure is counted;
  - URDF-declared actuators (the Allegro's) are replaced, so every hand gets the
    same actuators;
  - observation delay is resolved at 100 Hz.
- **`core/render.py`:** Drake's VTK renderer can't read COLLADA, so the DG-3F-M is
  drawn with its official collision meshes (`*_c.STL`, same frames), converted to
  OBJ. The Allegro uses its own meshes.

## Known limitations

- Results in 01–04 and 07 come from qsim's quasi-dynamic model, smoothed or exact.
  Only 05, 06 and 08 (and the physics videos) use second-order physics, and only on
  the hinge. Free-object physics exists only as single video runs.
- **Gains:** the DG-3F-M experiments (05, 06, 08) use hand-picked gains, which
  tuning showed are near-optimal. The Allegro is covered only by the tuning and
  by single video runs with its tuned gains; there is no full Allegro sweep.
- **Allegro setup:** its grasp IK can't open the fingers 30 mm, and with the
  pedestal its first state is infeasible.
- The physics plant shares the planner's geometry; it's a simulator, not hardware.
- VLM warm starts (experiment 04) were not implemented; the reason is in that
  experiment's takeaways.

Generated, git-ignored: `build/lab/` (experiment models), `.venv/`. Note that
`build/models`, `build/free`, `build/allegro`, `build/valve` and `external/`
(Drake headers, qsim; about 2,000 files) are currently **tracked** in git.
