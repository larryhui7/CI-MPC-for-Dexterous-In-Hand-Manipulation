"""Phase 2 data: a diverse set of candidate plans per benchmark instance.

A candidate is an ABSOLUTE joint-command sequence Q (N = 10, 16) — the quantity sent to the robot — so every
model and Drake evaluate the same decision variables (model_hierarchy.rollout(Q=...)).
Sources (seeded, recorded in meta):
  ddpL      box-DDP on M_L (qsim kappa 100) from zero, 100 iterations: accepted iterates (<= 8, evenly spaced
            incl. first/last) and rejected line-search candidates (<= 4, random)
  ddpL3k    box-DDP on qsim kappa 3000 from zero: final + 2 iterates
  ddpH      box-DDP with the M_H forward model (De Saxce exact) and qsim kappa-100 derivatives
            (contact_boundary_layer candidate D), 40 iterations: final + 2 iterates
  oracle    relocation only: the Drake demo's commands; its DDP-L refinement (final + 1 iterate)
  pert      smooth Gaussian perturbations (gaussian_filter1d, sigma 2 steps) of the oracle (0.01/0.03/0.06 rad,
            2 seeds), of the ddpL / ddpH finals (0.01/0.03/0.06 rad), and of the hold command (0.02/0.05 rad)
  scale     Q_hold + beta (Q_ddpL - Q_hold), beta in {0.5, 1.5} (under- and over-shoot: near failure boundaries)
  ../.venv/bin/python candidate_generation.py            (cached per instance in trajectories/cand_<name>.npz)
"""
import json
import os
import sys
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_hierarchy as MH  # noqa: E402
import benchmarks as B  # noqa: E402
import forward  # noqa: E402
import lab  # noqa: E402
import mpc  # noqa: E402

NU, N = MH.NU, B.N
OUT = os.path.join(HERE, "trajectories")
H_SPEC = dict(model="desaxce", exact=True, grad_kappa=100.0)


class Recorder:
    """Wrap mpc.rollout during box_ddp: every forward rollout = a candidate (applied inputs, states, cost)."""

    def __init__(self):
        self.rows = []

    def __enter__(self):
        self._orig = mpc.rollout
        rec = self

        def wrapped(m, x0, U, cost, cfg=None, q_lim=None, X_ref=None, K=None, k_ff=None, alpha=1.0):
            X, Ua, J = rec._orig(m, x0, U, cost, cfg, q_lim, X_ref, K, k_ff, alpha)
            rec.rows.append(dict(X=X, U=Ua, J=J, alpha=alpha if K is not None else None))
            return X, Ua, J
        mpc.rollout = wrapped
        return self

    def __exit__(self, *a):
        mpc.rollout = self._orig


def ddp_candidates(P, inst, U0, iters, tag, n_acc, n_rej, rng, spec=None):
    """Run box-DDP (optionally with a forward-model spec) and return candidates from its rollouts."""
    t0 = time.perf_counter()
    with forward.use_forward(P, spec), Recorder() as rec:
        try:
            X, U, info = mpc.box_ddp(P.m, inst.x0, U0, inst.cost(), inst.cfg, P.q_lim, iters)
        except RuntimeError:
            return [], dict(error=True, time=time.perf_counter() - t0)
    el = time.perf_counter() - t0
    costs = info["costs"]
    D = [costs[0]] + [c for p_, c in zip(costs[:-1], costs[1:]) if c < p_]     # nominal cost after each accept
    nominal, j = [0], 1
    for i, r in enumerate(rec.rows[1:], 1):
        if j < len(D) and r["alpha"] is not None and np.isclose(r["J"], D[j], rtol=1e-12, atol=0.0):
            nominal.append(i)
            j += 1
    rejected = [i for i in range(1, len(rec.rows)) if i not in nominal and np.isfinite(rec.rows[i]["J"])]
    pick = nominal if len(nominal) <= n_acc else [nominal[int(round(k))] for k in np.linspace(0, len(nominal) - 1, n_acc)]
    rej = list(rng.choice(rejected, size=min(n_rej, len(rejected)), replace=False)) if rejected else []
    out = []
    for i in pick:
        r = rec.rows[i]
        out.append(dict(Q=MH.commands(r["X"], r["U"]), source=tag, it=nominal.index(i), accepted=True,
                        final=(i == nominal[-1]), J_gen=float(r["J"])))
    for i in rej:
        r = rec.rows[int(i)]
        out.append(dict(Q=MH.commands(r["X"], r["U"]), source=tag, it=None, accepted=False, final=False,
                        J_gen=float(r["J"]), alpha=r["alpha"]))
    return out, dict(time=el, iters=info["iters"], J=float(costs[-1]), n_rollouts=len(rec.rows))


def smooth_noise(rng, sigma):
    n = gaussian_filter1d(rng.standard_normal((N, NU)), 2, axis=0)
    return n * sigma / max(n.std(), 1e-12)


def generate(inst):
    path = os.path.join(OUT, f"cand_{inst.name}.npz")
    if os.path.exists(path):
        return json.loads(str(np.load(path, allow_pickle=True)["meta"]))
    rng = np.random.default_rng(sum(map(ord, inst.name)))        # deterministic across runs
    P = inst.P
    P3 = B.problem(inst.system, kappa=3000.0)
    Q_hold = np.repeat(inst.x0[None, :NU], N, 0)
    cands, log = [dict(Q=Q_hold, source="hold", it=None, accepted=None, final=None, J_gen=None)], {}
    c, log["ddpL"] = ddp_candidates(P, inst, np.zeros((N, NU)), 100, "ddpL", 8, 4, rng)
    cands += c
    c, log["ddpL3k"] = ddp_candidates(P3, inst, np.zeros((N, NU)), 100, "ddpL3k", 3, 0, rng)
    cands += c
    c, log["ddpH"] = ddp_candidates(P, inst, np.zeros((N, NU)), 40, "ddpH", 3, 0, rng, spec=H_SPEC)
    cands += c
    finals = {s: [x for x in cands if x["source"] == s and x["final"]] for s in ("ddpL", "ddpH")}
    if inst.kind == "relocation":
        Qo = B.oracle_Q(inst)
        cands.append(dict(Q=Qo, source="oracle", it=None, accepted=None, final=None, J_gen=None))
        r = MH.rollout(P, "L", inst.x0, Q=Qo, cfg=inst.cfg)
        c, log["ddpL_oracle"] = ddp_candidates(P, inst, r["U"], 100, "ddpL_oracle", 2, 0, rng)
        cands += c
        for sg in (0.01, 0.03, 0.06):
            for _ in range(2):
                cands.append(dict(Q=Qo + smooth_noise(rng, sg), source=f"pert_oracle_{sg}", it=None,
                                  accepted=None, final=None, J_gen=None))
    for s in ("ddpL", "ddpH"):
        if finals[s]:
            for sg in ((0.01, 0.03, 0.06) if s == "ddpL" else (0.03,)):
                cands.append(dict(Q=finals[s][0]["Q"] + smooth_noise(rng, sg), source=f"pert_{s}_{sg}",
                                  it=None, accepted=None, final=None, J_gen=None))
    for sg in (0.02, 0.05):
        cands.append(dict(Q=Q_hold + smooth_noise(rng, sg), source=f"pert_hold_{sg}", it=None, accepted=None,
                          final=None, J_gen=None))
    if finals["ddpL"]:
        for beta in (0.5, 1.5):
            cands.append(dict(Q=Q_hold + beta * (finals["ddpL"][0]["Q"] - Q_hold), source=f"scale_{beta}", it=None,
                              accepted=None, final=None, J_gen=None))
    meta = [{k: v for k, v in c.items() if k != "Q"} for c in cands]
    np.savez_compressed(path, Q=np.array([c["Q"] for c in cands]), meta=json.dumps(dict(cands=meta, log=log)))
    return dict(cands=meta, log=log)


def job(i):
    inst = B.run_set()[i]
    t = time.perf_counter()
    m = generate(inst)
    return inst.name, len(m["cands"]), time.perf_counter() - t


def main():
    B.run_set()                  # builds the RotZ start-state cache once
    n = len(B.run_set())
    for nm, k, t in lab.pmap(job, list(range(n))):
        print(f"{nm:40s} {k:3d} candidates  {t:6.1f} s")


if __name__ == "__main__":
    main()
