"""Phase 3 landscape slices: J_L and J_H on a 2D slice of the DDP decision variable U (applied input increments).

Nominal U0 = applied inputs of the M_L rollout of the final accepted DDP-L candidate. Directions:
  d1 = U_final - U_hold (the direction DDP-L travelled), d2 = a fixed smooth random direction, Gram-Schmidt
  orthogonalised to d1 and scaled to the same norm. Grid a in [-1.5, 1.0] (a = -1: hold), b in [-1, 1], 21 x 21.
Also the 1D slice along d1 at 101 points (both models), the CR Drake cost on an 11-point subset of it.
  ../.venv/bin/python landscape.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_hierarchy as MH  # noqa: E402
import benchmarks as B  # noqa: E402
import ranking_experiment as RK  # noqa: E402
import execution as EX  # noqa: E402
import lab  # noqa: E402

N, NU = B.N, MH.NU
CASES = ["rotz_+_k0", "free_z_grasp", "reloc_index_d+25_t200_g10"]
OUT = os.path.join(HERE, "results", "landscape")
os.makedirs(OUT, exist_ok=True)


def J_U(inst, name, U):
    r = MH.rollout(inst.P, name, inst.x0, U=U, cfg=inst.cfg)
    return MH.J_of(inst.cost(), r["X"], r["U"]) if r["ok"] else np.inf, r


def job(name):
    inst = {i.name: i for i in B.all_instances()}[name]
    path = os.path.join(OUT, f"{name}.npz")
    if os.path.exists(path):
        return name
    Q, meta = RK.load_cands(inst)
    fin = max((k for k, m in enumerate(meta) if m["source"] == "ddpL" and m["accepted"]), key=lambda k: meta[k]["it"])
    hold = [k for k, m in enumerate(meta) if m["source"] == "hold"][0]
    U0 = MH.rollout(inst.P, "L", inst.x0, Q=Q[fin], cfg=inst.cfg)["U"]
    Uh = MH.rollout(inst.P, "L", inst.x0, Q=Q[hold], cfg=inst.cfg)["U"]
    d1 = U0 - Uh
    rng = np.random.default_rng(0)
    d2 = np.cumsum(rng.standard_normal(U0.shape), 0)
    d2 -= (d2 * d1).sum() / (d1 * d1).sum() * d1
    d2 *= np.linalg.norm(d1) / np.linalg.norm(d2)
    A, Bv = np.linspace(-1.5, 1.0, 21), np.linspace(-1.0, 1.0, 21)
    grid = {m: np.zeros((len(A), len(Bv))) for m in ("L", "H")}
    for i, a in enumerate(A):
        for j, b in enumerate(Bv):
            for m in grid:
                grid[m][i, j] = J_U(inst, m, U0 + a * d1 + b * d2)[0]
    a1 = np.linspace(-1.5, 1.0, 101)
    line = {m: np.array([J_U(inst, m, U0 + a * d1)[0] for a in a1]) for m in ("L", "H")}
    a_cr = a1[::10]
    cr = []
    for a in a_cr:
        _, r = J_U(inst, "L", U0 + a * d1)
        e = EX.execute(inst, Q=MH.commands(r["X"], r["U"]), executor="CR")
        cr.append(e.get("J_P", np.nan))
    np.savez(path, A=A, B=Bv, JL=grid["L"], JH=grid["H"], a1=a1, lineL=line["L"], lineH=line["H"], a_cr=a_cr,
             cr=np.array(cr), dnorm=np.linalg.norm(d1))
    return name


if __name__ == "__main__":
    print(lab.pmap(job, CASES))
    for c in CASES:
        z = np.load(os.path.join(OUT, f"{c}.npz"))
        for m in ("L", "H"):
            ln = z[f"line{m}"]
            tv = float(np.sum(np.abs(np.diff(np.where(np.isfinite(ln), ln, np.nan)))))
            loc = int(np.sum((ln[1:-1] < ln[:-2]) & (ln[1:-1] < ln[2:])))
            print(f"{c:28s} {m}: line min at a = {z['a1'][np.nanargmin(ln)]:+.2f}, J(-1 hold) {ln[20]:.3g}, "
                  f"J(0 final) {ln[60]:.3g}, local minima on line {loc}, total variation {tv:.3g}")
        print(f"{'':28s} CR: " + " ".join(f"{a:+.2f}:{v:.3g}" for a, v in zip(z['a_cr'], z['cr'])))
    json.dump(CASES, open(os.path.join(OUT, "cases.json"), "w"))
