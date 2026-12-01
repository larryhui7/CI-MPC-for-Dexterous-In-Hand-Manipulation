# Contact-implicit MPC for Dexterous In-hand Manipulation using DG3F-M for constrained rotation

Reproducing high-level contact-implicit MPC of Jiang et al.,
*Contact-Implicit Model Predictive Control for Dexterous In-hand Manipulation*
(IROS 2024), on a Tesollo DG-3F-M hand rotating a sphere about a fixed vertical
hinge by some angle. We have made some modifications namely not using Croccodyl. 

> MPC actions are executed through the **same smoothed quasi-dynamic model** used for planning.

## Setup and run

```bash
./setup.sh                          # venv + Drake 1.58.0 + build qsim_cpp (~1-2 min)
# RotZ system (paper Fig. 4a): object on a damped vertical hinge
.venv/bin/python run_rotz.py scene       # Step 1: inspect the scene, show it in Meshcat
.venv/bin/python run_rotz.py step        # Step 2: single smoothed contact-model steps
.venv/bin/python run_rotz.py grad        # Step 3: f_x, f_u vs. central finite differences
.venv/bin/python run_rotz.py traj        # Step 4: one DDP solve (N = 10), plot
.venv/bin/python run_rotz.py mpc         # Step 5: closed-loop MPC + baseline + repro check + Meshcat animation

# Free system (paper Fig. 4b): free 6-dof object held only by the fingers (no support), rotate about the vertical axis
.venv/bin/python run_free.py scene       # inspect the Free scene, show it in Meshcat
.venv/bin/python run_free.py traj        # one DDP solve (N = 10)
.venv/bin/python run_free.py mpc         # closed-loop MPC + zero-input baseline + Meshcat animation
```

You can acess Meshcat at **http://localhost:7123** only while the command is running; press Enter if you want to quit. `--no-meshcat` skips the viewer (and the "press Enter" prompt). All parameters are in the `CONFIGURATION` block at the top of `run_rotz.py`; `run_free.py` overrides only the Free-specific ones. Outputs go to `results/`.

## Reference-posture sweep (Free system)

Keep physical initial grasp and object target fixed; vary only fixed hand posture
reference in the cost. This tests reference sensitivity, not different initial grasps.

```bash
# Smoke test: one perturbed reference, 10 MPC steps
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -u sweep_free_refs.py --steps 10 --seeds 0 --amplitudes 0.05

# Full sweep: 3 seeds x 3 amplitudes, 200 steps each
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -u sweep_free_refs.py
```

Nominal baseline is skipped by default; add `--nominal` to include it.
Each seed produces a random unit-RMS 12-joint direction, reused at each amplitude
(default 0.02, 0.05, 0.1 rad RMS). References are clipped to joint limits; requested
and actual offsets are recorded. These posture targets need not be valid grasps.
Runs are sequential and headless. Solver settings remain unchanged.

### Sweep posture weights and initial ball position

```bash
# Three separate one-factor-at-a-time sweeps. Remove --dry-run to execute.
.venv/bin/python -u sweep_free_refs.py --w-posture 0.1 0.5 1.0 --dry-run

.venv/bin/python -u sweep_free_refs.py --w-posture-terminal 0.1 0.5 1.0 --dry-run

.venv/bin/python -u sweep_free_refs.py \
  --ball-offset 0 0 0 --ball-offset 0 0 0.005 --ball-offset 0 0 0.01 --dry-run
```

`--w-posture-terminal` specifies **absolute terminal posture weights**, not
`w_posture_terminal_scale`. Stage-weight sweeps hold the **absolute terminal
weight fixed** at its baseline value (normally baseline `w_posture` times
`w_posture_terminal_scale`), rather than changing both weights together.
Terminal-weight sweeps hold stage weight fixed. Zero weights are allowed.

Repeat `--ball-offset DX DY DZ` for positions in **meters**, relative to the
nominal grasp. Offsets are applied **after** nominal grasp IK: finger positions
and hand references stay fixed across ball positions. Positive DZ raises the
ball without moving fingers to follow it; this can create initial contact gaps,
though actual clearance depends on geometry. The ball position target is its
shifted initial position, not the original nominal center. No settling phase is
inserted; MPC starts immediately from the shifted state.

Choose **one** of `--w-posture`, `--w-posture-terminal`, or `--ball-offset` per
invocation; combining axes is rejected. These sweeps automatically use the
**nominal, unperturbed hand reference**, with one run per supplied value/position.
Random posture offsets are disabled; supplying `--seeds` or `--amplitudes` is
rejected. All other parameters remain at baseline values.

Without a weight/ball flag, the original random-reference sweep remains available
with `--seeds`, `--amplitudes`, and optional `--nominal`. Explicit weight/ball
sweeps include weights, position offsets, and a condition index in filenames.
Each NPZ records effective weights, ball offset, initial state, and serialized
per-case config; `summary.csv` and top-level `config.json` also record conditions.
Preview run count with `--dry-run` first.

Outputs: timestamped `results/free_refs_*/` containing `config.json`, per-case
compressed trajectories (`x`, `u`, contacts, timing, `q_r_ref`, initial state), and
`summary.csv` updated after every case. Metrics include yaw tracking, position,
tilt, drop, joint limits, contact proximity, and solve time. Failed cases are
recorded and sweep continues; interrupted cases do not have partial trajectories.
Use `--output PATH` to choose a new output directory (existing directories refused).

### Replay saved controls in inertial Drake dynamics

`exact=True` in `ccp.step` selects qsim's **unsmoothed quasi-dynamic SOCP**;
it does not integrate Drake `MultibodyPlant` dynamics.

```bash
uv run --python 3.12 --with drake --with scipy python replay_drake.py \
  results/free_refs_20261128_200440/nominal_cond_1_wp_0.1_wt_0.2_ball_0_0_0.05.npz
```

`replay_drake.py` needs Drake, NumPy, SciPy, and Matplotlib, but not qsim.
It starts from saved `x0` with **zero velocities** and applies saved increments
without replanning. Default commands are `q_Drake + u_saved`, held for each
saved MPC interval; `--command-mode recorded` instead uses fixed absolute
`q_saved + u_saved` targets. These differ once trajectories diverge.

The plant uses gravity, the same simplified sphere collision geometry, SAP
point contact, 1 ms dynamics steps, and implicit joint PD control. Default Kp is
saved `Kp`; Kd is 1 N m s/rad and actuator effort limit is 2 N m (source URDF
limit). Override via `--kp`, `--kd`, `--effort-limit`, and `--dt`. This introduces
inertia, actuator saturation, and servo dynamics absent from the quasi-dynamic
model; it is a model-transfer diagnostic, not an isolated smoothing comparison
or a closed-loop MPC test. No floor or artificial object damping is added.

Outputs are `<trajectory>_drake_replay.npz` and a 12-panel comparison PNG;
use `--output STEM` to choose another name (existing outputs refused). Contact
forces are sampled at MPC boundaries, not averaged over the interval. Fingertip
gaps beyond the diagnostic query's 1 m range are NaN. Yaw computed from quaternion
z-twist becomes ill-conditioned near upside-down poses, so interpret it together
with tilt and position after loss of grasp.

### Plot reference perturbations

Standalone NumPy/Matplotlib script; no Drake or simulation required:

```bash
~/.virtualenvs/uci-ridd/bin/python plot_free_perturbations.py \
  results/free_refs_20261118_023122 results/free_refs_20261118_024127 \
  --output results/free_perturbations.png --csv results/free_perturbations.csv
```

Accepts sweep directories or individual sweep `.npz` files. Heatmap shows signed
`q_r_ref - x0[:12]` offsets, grouped by finger; magnitude panel compares actual RMS,
maximum absolute offset, and requested pre-clipping RMS from `summary.csv` when
available. These are cost-reference changes, not changes to physical initial grasp
or executed joint trajectories. Labels include source directory to distinguish seeds
reused across runs. Default output: `results/free_perturbations.png`.

Saved experiments and provenance limits: [`results/README.md`](results/README.md).
Historical posture-weight comparison and limitations: [`report.md`](report.md).

Multi-trajectory analysis features and comparison rules are specified in
[`docs/free_trajectory_analysis_plan.md`](docs/free_trajectory_analysis_plan.md);
analysis script is not implemented yet.

## Files

| File | Purpose |
|---|---|
| `scene.py` | Generates the planning models from the official URDF (sphere collision geometry covering finger links 2, 3, 4 and the tip, object SDF, qsim model directive). Contacts in Eq. (2): hand-object and finger-finger, so fingers cannot pass through each other (links of the same finger are filtered). Builds a pydrake plant of the same scene for inspection, grasp IK, signed distances and Meshcat visualization/animation. |
| `ccp.py` | Contact-model interface: equation (2) CCP, smoothed with a log barrier, solved by `qsim_cpp`. Converts the paper's joint-increment input to qsim's position command, returns `f`, `f_x`, `f_u`, and smoothed contact forces. |
| `mpc.py` | Costs (eqs. 3–5) with exact derivatives, control-limited DDP (box-QP backward pass, LM regularization, line search) from Tassal's paper ICRA 2014, joint-limit-aware input bounds, MPC warm-start shift. |
| `run_rotz.py` | RotZ system: configuration block, CLI for Steps 1–5, logging, plots. |
| `run_free.py` | Free system: the object is a free body (q_o = quaternion + position, nx = 19) held only by the three fingers, with no support. Input bound 0.2 rad (paper), W_o diagonal over q_o, object mass 1 kg so the fingers must actually grip it. |
| `setup.sh`, `requirements.txt` | Dependency build/spec. `setup.sh` pins qsim to commit `c917755` and verifies the Drake tarball's SHA-256. |
| `qsim_drake1.58.patch` | Minimal patch so qsim (written for Drake 1.21) builds and runs on Drake 1.58, plus a fix for qsim crashing when it computes gradients with no contacts. |

Generated (git-ignored): `build/models/*`, `build/free/models/*` (planning URDF/SDF/directives), `external/` (Drake headers, qsim), `.venv/`.
