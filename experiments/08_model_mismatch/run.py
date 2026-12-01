"""08 Robustness to model mismatch.

Question  Within which envelope of true-plant parameters (planner nominal model
          fixed) does CI-MPC + low-level control still rotate the object?
Math      The planner assumes a quasi-dynamic object with hinge damping d_h
          (object velocity = torque / d_h), no inertia, smoothed contact, joint
          springs K_p without torque limits, perfect state, no delay. Errors in
          d_h scale the realized rotation per unit planned force; inertia adds a
          lag tau = I / d_h; friction below the planned tangential/normal ratio
          causes slip; torque limits cap the achievable contact force.
Hypothesis H1: the method is most sensitive to parameters that change the
          force-to-motion map the planner relies on (hinge damping, friction,
          torque limits) and insensitive to object mass / inertia while I / d_h
          << h. H2: closed-loop replanning absorbs moderate state noise and
          delays below one planner step h. H3: simultaneous mismatches shrink the
          envelope multiplicatively.
Independent one at a time: object mass, inertia, mu, contact stiffness,
          dissipation, radius, hinge damping, effort limit, joint stiffness
          (actuator), disturbance torque, state noise, delay; then random joint
          mismatch (log-uniform within the moderate ranges).
Dependent  rotation ratio (success: >= 0.8), slip, final error, planner failures.
Controlled planner = baseline RotZ DG-3F-M; physics plant core/sim.py; 8 s.
Controllers: contact (paper) and ff_pos (best baseline from exp. 06).

  .venv/bin/python experiments/08_model_mismatch/run.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "core"))
import numpy as np

import lab
import sim

# ============================ PARAMETERS =====================================
STEPS = 80
SUCCESS = 0.8
CONTROLLERS = ["contact", "ff_pos"]
SWEEPS = {   # name -> (true-plant key or run() kwarg, values, nominal)
    "object mass x": ("obj_mass_scale", [0.25, 4.0, 16.0], 1.0),
    "object inertia x": ("inertia_scale", [10.0, 100.0, 1000.0], 1.0),
    "friction mu": ("mu", [0.2, 0.4, 0.7, 1.5], 1.0),
    "contact stiffness [N/m]": ("contact_stiffness", [3e3, 1e4, 1e5, 3e5], 3e4),
    "dissipation [s/m]": ("dissipation", [0.5, 50.0], 5.0),
    "object radius [mm]": ("obj_radius", [0.036, 0.038, 0.042, 0.044], 0.04),
    "hinge damping [N m s]": ("hinge_damping", [0.125, 0.25, 1.0, 2.0], 0.5),
    "effort limit [N m]": ("effort_limit", [0.5, 1.0, 2.0, 5.0], 10.0),
    "joint stiffness x": ("kp_scale", [0.3, 3.0], 1.0),
    "disturbance [N m]": ("disturbance", [0.1, 0.3, 1.0], 0.0),
    "state noise x (0.01 rad hand, 0.01 rad object)": ("noise", [0.5, 1.0, 3.0], 0.0),
    "delay [s]": ("delay", [0.02, 0.05, 0.1, 0.2], 0.0),
}
MC_SAMPLES = 24
MC_RANGES = {"obj_mass_scale": (0.5, 2.0), "inertia_scale": (1.0, 10.0), "mu": (0.6, 1.4),
             "contact_stiffness": (1e4, 1e5), "obj_radius": (0.038, 0.042), "hinge_damping": (0.3, 0.8),
             "kp_scale": (0.7, 1.4)}
# =============================================================================
OUT = lab.results_dir(__file__)


def run_kwargs(key, val):
    """(true-plant overrides, sim.run kwargs) for one parameter value."""
    if key == "disturbance":
        return {}, dict(disturbance=(3.0, 3.5, -val)) if val else {}
    if key == "noise":
        return {}, dict(noise=(0.01 * val, 0.01 * val)) if val else {}
    if key == "delay":
        return {}, dict(delay=val)
    return {key: val}, {}


def job(spec):
    controller, name, value, true, kw, seed = spec
    cfg = lab.make_cfg("rotz")
    P = lab.setup(cfg)
    row = dict(controller=controller, sweep=name, value=value, **true)
    try:
        out = sim.run(P, controller, STEPS, true=true, seed=seed, **kw)
    except RuntimeError as e:
        return dict(row, error=str(e)[:80], ratio=0.0, success=False)
    m = sim.metrics(cfg, out)
    return dict(row, success=bool(m["ratio"] >= SUCCESS), **m)


def main():
    jobs = [(c, "nominal", np.nan, {}, {}, 0) for c in CONTROLLERS]
    for name, (key, vals, nom) in SWEEPS.items():
        for v in vals:
            true, kw = run_kwargs(key, v)
            jobs += [(c, name, v, true, kw, 0) for c in CONTROLLERS]
    rng = np.random.default_rng(0)
    for i in range(MC_SAMPLES):
        true = {k: float(np.exp(rng.uniform(np.log(a), np.log(b)))) for k, (a, b) in MC_RANGES.items()}
        jobs.append(("contact", "monte carlo", i, true, {}, i))
    rows = lab.pmap(job, jobs)
    lab.save_csv(os.path.join(OUT, "metrics.csv"), rows)

    nominal = {r["controller"]: r for r in rows if r["sweep"] == "nominal"}
    plt, fig, ax = lab._fig(3, 4, w=17, h=11)
    for a, (name, (key, vals, nom)) in zip(ax, SWEEPS.items()):
        for i, c in enumerate(CONTROLLERS):
            pts = [(nom, nominal[c]["ratio"])] + [(r["value"], r["ratio"]) for r in rows
                                                  if r["sweep"] == name and r["controller"] == c]
            pts.sort()
            a.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=lab.SERIES[i], label=c)
        a.axvline(nom, color=lab.MUTED, lw=1, ls=":")
        a.axhline(SUCCESS, color=lab.MUTED, lw=1, ls="--")
        a.set_ylim(-0.1, 1.2)
        if key in ("obj_mass_scale", "inertia_scale", "contact_stiffness", "dissipation", "hinge_damping",
                   "effort_limit", "kp_scale"):
            a.set_xscale("log")
        a.set_title(name, loc="left", fontsize=9)
        a.set_ylabel("rotation / commanded")
    ax[0].legend(fontsize=7)
    lab.finish(fig, os.path.join(OUT, "one_at_a_time.png"), plt)

    mc = [r for r in rows if r["sweep"] == "monte carlo"]
    plt, fig, ax = lab._fig(2, 4, w=17, h=7)
    for a, k in zip(ax, MC_RANGES):
        a.scatter([r[k] for r in mc], [r["ratio"] for r in mc], c=[lab.SERIES[0] if r["success"] else lab.SERIES[1]
                                                                    for r in mc], s=18)
        a.axhline(SUCCESS, color=lab.MUTED, lw=1, ls="--")
        a.set_title(k, loc="left")
        if k in ("contact_stiffness",):
            a.set_xscale("log")
    ax[-1].axis("off")
    ax[-1].text(0, 0.8, f"simultaneous mismatch (contact ctrl):\n{sum(r['success'] for r in mc)}/{len(mc)} "
                        f"successful (ratio >= {SUCCESS})", fontsize=10, va="top")
    lab.finish(fig, os.path.join(OUT, "monte_carlo.png"), plt)

    # operating envelope: tested values with success, per parameter and controller
    env = []
    for name, (key, vals, nom) in SWEEPS.items():
        for c in CONTROLLERS:
            rr = sorted([r for r in rows if r["sweep"] == name and r["controller"] == c],
                        key=lambda r: r["value"])
            env.append(dict(parameter=name, controller=c, nominal=nom,
                            successful_values=" ".join(f"{r['value']:g}" for r in rr if r["success"]),
                            failed_values=" ".join(f"{r['value']:g}" for r in rr if not r["success"]),
                            min_ratio=min(r["ratio"] for r in rr)))
    lab.save_csv(os.path.join(OUT, "envelope.csv"), env)


if __name__ == "__main__":
    main()
