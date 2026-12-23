"""Experiments B and C (and the stress / relocation sets) in Drake. Every trial is engine.Trial; raw
results are JSON lists of trial outputs in results/<set>.json.

  B  dataset     every (mass, mu, effort, released finger) with T_prep = 0 under the reactive controllers
                 pd, ffr, gc (100 Hz, allocation switches with the lift command) and gc-sense (switches
                 when the released finger's force is seen to vanish); plus the no-release baseline hold.
                 Static feasibility of the start (4 fingers) and end (3 fingers) is measured at t_p.
  C  ablation    statically feasible transitions: schedules wait / ramp / opt (and oracle) over
                 T_prep in {0,5,10,20,30,50,75,100,150,200,300} ms, matched everything else.
     stress      the reactive-vs-anticipatory comparison under hardware-like actuator lag / delay,
                 softer contact, slower PD, external disturbance, light objects.
     relocate    temporary release: the finger moves 25 deg along the equator and re-contacts.

  ../.venv/bin/python drake_experiments.py dataset   [--workers 14]
  ../.venv/bin/python drake_experiments.py ablation
  ../.venv/bin/python drake_experiments.py stress
  ../.venv/bin/python drake_experiments.py relocate
"""
import argparse
import itertools
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np

import engine as E

RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)

MASSES = [0.1, 0.25, 0.5, 0.75, 1.0]
MUS = [0.3, 0.5, 0.7, 1.0, 1.2]
EFFORTS = [0.7, 2.0, 10.0]          # URDF, intermediate, repo default (diagnostic)
RELEASES = [(0,), (1,), (2,), (3,)]
T_PREPS = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3]
REACTIVE = {
    "A_pd": dict(ctrl="pd"),
    "B_ffr": dict(ctrl="ffr"),
    "C_gc": dict(ctrl="gc"),
    "C_gc_sense": dict(ctrl="gc", sched="sense"),
    "D_gc_1k": dict(ctrl="gc", rate=1000.0),
}


def plant(mass, mu, eff):
    return dict(obj_mass_scale=mass, mu=mu, effort_limit=eff)


def key(sp):
    p = sp["plant"]
    return (p["obj_mass_scale"], p["mu"], p["effort_limit"], tuple(sp["release"]))


def cmd_dataset(a):
    jobs = []
    for m, mu, eff in itertools.product(MASSES, MUS, EFFORTS):
        for name, c in REACTIVE.items():
            jobs.append(dict(c, plant=plant(m, mu, eff), release=(), label=name, T_after=0.5))
            for rl in RELEASES:
                jobs.append(dict(c, plant=plant(m, mu, eff), release=rl, label=name))
    print(len(jobs), "trials")
    rows = E.pool(E.run_trial, jobs, a.workers)
    E.dump(os.path.join(RES, "dataset.json"), rows)
    print("errors:", sum("error" in r for r in rows))


def feasible_transitions(rows, cls=("strict", "small", "marginal")):
    """Configurations whose 4-finger start holds under every reactive force controller's baseline and
    whose 3-finger end state is statically feasible (load margin class in cls), from the C_gc rows."""
    import static_feasibility as sf
    base = {}
    for r in rows:
        if "error" in r or r["spec"]["release"]:
            continue
        base[(key(r["spec"])[:3], r["spec"]["label"])] = r["held"]
    out = []
    for r in rows:
        if "error" in r or not r["spec"]["release"] or r["spec"]["label"] != "C_gc":
            continue
        k = key(r["spec"])
        if not base.get((k[:3], "C_gc"), False):
            continue
        if sf.margin_class(r["margin_keep"]["s"]) in cls:
            out.append(r["spec"])
    return out


def cmd_ablation(a):
    rows = json.load(open(os.path.join(RES, "dataset.json")))
    specs = feasible_transitions(rows)
    print(len(specs), "feasible transitions")
    jobs = []
    for sp in specs:
        base = dict(plant=sp["plant"], release=tuple(sp["release"]), ctrl="gc")
        for T in T_PREPS:
            for sched in ("react", "ramp", "opt"):
                if T == 0 and sched != "react":
                    continue
                jobs.append(dict(base, sched=sched, T_prep=T, label=f"gc_{sched}"))
                jobs.append(dict(base, sched=sched, T_prep=T, rate=1000.0, label=f"gc1k_{sched}"))
            # PD family: wait vs ramp of the released finger's target (unloading)
            jobs.append(dict(base, ctrl="pd", sched="react", T_prep=T, label="pd_wait"))
            jobs.append(dict(base, ctrl="ffr", sched="react", T_prep=T, label="ffr_wait"))
            if T > 0:
                jobs.append(dict(base, ctrl="pd", sched="ramp", T_prep=T, label="pd_ramp"))
                jobs.append(dict(base, ctrl="ffr", sched="ramp", T_prep=T, label="ffr_ramp"))
    print(len(jobs), "trials")
    out = E.pool(E.run_trial, jobs, a.workers)
    E.dump(os.path.join(RES, "ablation.json"), out)
    print("errors:", sum("error" in r for r in out))


STRESS = {   # name: spec overrides applied to every controller (hardware-like or adverse conditions)
    "nominal": dict(),
    "lag10": dict(act_lag=0.01),
    "lag20": dict(act_lag=0.02),
    "lag40": dict(act_lag=0.04),
    "delay10": dict(act_delay=0.01),
    "delay20": dict(act_delay=0.02),
    "lag20_delay10": dict(act_lag=0.02, act_delay=0.01),
    "slew5": dict(act_slew=5.0),          # N m / s on the feed-forward torque
    "k1e4": dict(plant_over=dict(contact_stiffness=1e4)),
    "dist2N": dict(dist=(2.0, 0.0, 0.1)),
    "dist5N": dict(dist=(5.0, 0.0, 0.1)),
    "safety1": dict(safety=1.0, f_min=0.2),   # allocation with no friction margin
}


def cmd_stress(a):
    rows = json.load(open(os.path.join(RES, "dataset.json")))
    specs = feasible_transitions(rows)
    rng = np.random.default_rng(0)
    # stratified subset: every (mu, effort) combination, random mass and finger
    by = {}
    for sp in specs:
        by.setdefault((sp["plant"]["mu"], sp["plant"]["effort_limit"]), []).append(sp)
    sub = []
    for k in sorted(by):
        idx = rng.choice(len(by[k]), size=min(3, len(by[k])), replace=False)
        sub += [by[k][i] for i in idx]
    print(len(sub), "transitions x", len(STRESS), "conditions")
    jobs = []
    for sp in sub:
        for sn, so in STRESS.items():
            so = dict(so)
            pl = dict(sp["plant"], **so.pop("plant_over", {}))
            base = dict(plant=pl, release=tuple(sp["release"]), stress=sn, seed=1, **so)
            for T in (0.0, 0.02, 0.05, 0.1, 0.2):
                jobs.append(dict(base, ctrl="gc", sched="react", T_prep=T, label="gc_wait"))
                if T > 0:
                    jobs.append(dict(base, ctrl="gc", sched="ramp", T_prep=T, label="gc_ramp"))
                    jobs.append(dict(base, ctrl="gc", sched="opt", T_prep=T, label="gc_opt"))
            jobs.append(dict(base, ctrl="gc", sched="sense", T_prep=0.0, label="gc_sense"))
            jobs.append(dict(base, ctrl="ffr", sched="react", T_prep=0.0, label="ffr"))
    print(len(jobs), "trials")
    out = E.pool(E.run_trial, jobs, a.workers)
    E.dump(os.path.join(RES, "stress.json"), out)
    print("errors:", sum("error" in r for r in out))


def cmd_relocate(a):
    rows = json.load(open(os.path.join(RES, "dataset.json")))
    specs = feasible_transitions(rows)
    rng = np.random.default_rng(1)
    sub = [specs[i] for i in rng.choice(len(specs), size=min(60, len(specs)), replace=False)]
    jobs = []
    for sp in sub:
        base = dict(plant=sp["plant"], release=tuple(sp["release"]), relocate=np.radians(25), T_away=0.15,
                    T_after=0.5)
        for T in (0.0, 0.02, 0.05, 0.1, 0.2):
            jobs.append(dict(base, ctrl="gc", sched="react", T_prep=T, label="gc_wait"))
            if T > 0:
                jobs.append(dict(base, ctrl="gc", sched="ramp", T_prep=T, label="gc_ramp", reload_T=T))
                jobs.append(dict(base, ctrl="gc", sched="opt", T_prep=T, label="gc_opt", reload_T=T))
        jobs.append(dict(base, ctrl="pd", sched="react", label="pd"))
        jobs.append(dict(base, ctrl="ffr", sched="react", label="ffr"))
    print(len(jobs), "trials")
    out = E.pool(E.run_trial, jobs, a.workers)
    E.dump(os.path.join(RES, "relocate.json"), out)
    print("errors:", sum("error" in r for r in out))


def cmd_pdfix(a):
    """Does a plain PD squeeze adjustment (no force control, no anticipation) fix PD's failures on feasible
    transitions? Every feasible transition that A_pd failed, re-run at squeeze 0.5-4 mm, reactive and with a
    300 ms unloading ramp."""
    rows = json.load(open(os.path.join(RES, "dataset.json")))
    feas = {key(sp) for sp in feasible_transitions(rows)}
    fails = [r["spec"] for r in rows if "error" not in r and r["spec"]["label"] == "A_pd" and r["spec"]["release"]
             and not r["success"] and key(r["spec"]) in feas]
    print(len(fails), "PD failures on feasible transitions")
    jobs = []
    for sp in fails:
        for sq in (0.0005, 0.001, 0.002, 0.003, 0.004):
            base = dict(plant=sp["plant"], release=tuple(sp["release"]), ctrl="pd", squeeze=sq)
            jobs.append(dict(base, sched="react", T_prep=0.0, label=f"pd_sq{1e3 * sq:.1f}"))
            jobs.append(dict(base, sched="ramp", T_prep=0.3, label=f"pd_sq{1e3 * sq:.1f}_ramp300"))
    out = E.pool(E.run_trial, jobs, a.workers)
    E.dump(os.path.join(RES, "pdfix.json"), out)
    import collections
    c = collections.defaultdict(lambda: [0, 0])
    for r in out:
        if "error" in r:
            continue
        c[r["spec"]["label"]][0] += r["success"]; c[r["spec"]["label"]][1] += 1
    for k in sorted(c):
        print(k, c[k])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dataset", "ablation", "stress", "relocate", "pdfix"])
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    dict(dataset=cmd_dataset, ablation=cmd_ablation, stress=cmd_stress, relocate=cmd_relocate,
         pdfix=cmd_pdfix)[a.cmd](a)
