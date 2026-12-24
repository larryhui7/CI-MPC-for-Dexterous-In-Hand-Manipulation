"""Phase 2: grasp-matrix decomposition of the planned forces of M_L and M_H (same command sequence Q).

Per candidate and step k, forces on the object per finger (qsim impulse / h, world), decomposed on four geometries:
  'L'      M_L's own predicted state X_L[k] (contact points = tip-sphere points facing the object)
  'H'      M_H's own state X_H[k]
  'common' the common start state of the step under the SAME geometry: x_k of M_L (both forces mapped there)
  'drake'  measured Drake state at t_k in the original PT_L execution (cell A)   [optional, needs a rollout]
Active set: fingers with |F| > 0.05 N in either model. Euclidean and normal-weighted (W = 1 / (n_f + 1)) pinv.
Metrics per step:  |F|_sum, |F_w|, |F_i|, r_int(Delta) = |Delta_i| / |Delta| with Delta = F_L - F_H on the
common geometry, net force z, friction utilisation |F_t| / (mu F_n), share of force on fingers with planned
gap > 1 mm, minimum normal force over loaded fingers, grasp-matrix rank, sigma_min(G).
../.venv/bin/python force_decomposition.py
"""
import json
import os
from multiprocessing import Pool

import numpy as np

import ig_core as IG

OUT = os.path.join(IG.RES, "decomposition")
os.makedirs(OUT, exist_ok=True)


def geo_of(S, inst, x):
    import scene
    IG.sim.set_x(S, x)
    g = IG.sim.tip_geometry(S, inst.cfg, x)
    return np.array([a["p"] for a in g]), np.array([a["n"] for a in g]), np.array([a["phi"] for a in g]), \
        scene.object_center(inst.cfg, x)


def step_metrics(F, pts, nrm, phi, c, mu, act):
    d = IG.decompose(F, pts, c, act)
    Fn = np.array([-(F[f] @ nrm[f]) for f in range(4)])             # compressive normal (n points object -> tip)
    Ft = np.linalg.norm(F + Fn[:, None] * nrm, axis=1)               # F - (F.n) n
    loaded = np.linalg.norm(F, axis=1) > 0.5
    util = np.clip(Ft[loaded] / np.maximum(mu * Fn[loaded], 1e-6), 0, 10) if loaded.any() else np.array([np.nan])
    outc = float(np.mean(Ft[loaded] > mu * Fn[loaded] + 1e-9)) if loaded.any() else np.nan
    G = IG.grasp_matrix(pts[act], c) if act.any() else np.zeros((6, 1))
    sv = np.linalg.svd(G, compute_uv=False)
    return dict(sum=float(np.linalg.norm(F, axis=1).sum()), w=float(np.linalg.norm(d["Fw"])),
                i=float(np.linalg.norm(d["Fi"])), fz=float(d["w"][2]),
                util=float(np.nanmedian(util)), outcone=outc, sep=float(np.sum(np.linalg.norm(F, axis=1) * (phi > 1e-3))),
                nmin=float(Fn[loaded].min()) if loaded.any() else 0.0, rank=int(d["rank"]),
                smin=float(sv[min(5, len(sv) - 1)]) if act.sum() >= 2 else 0.0, Fn_sum=float(Fn[loaded].sum()))


def run_instance(name):
    path = os.path.join(OUT, f"{name}.json")
    if os.path.exists(path):
        return name
    inst = [i for i in IG.instances("rod" if name.startswith("rod") else "main") if i.name == name][0]
    Q, meta = IG.candidates(inst)
    S = IG.sim.build(inst.P)
    mu = inst.cfg["mu"]
    rows = []
    for c in range(len(Q)):
        rL, rH = IG.model_plan(inst, "L", Q=Q[c]), IG.model_plan(inst, "H", Q=Q[c])
        if not (rL["ok"] and rH["ok"]):
            continue
        st = []
        for k in range(IG.N):
            FL, FH = rL["F"][k], rH["F"][k]
            act = (np.linalg.norm(FL, axis=1) > 0.05) | (np.linalg.norm(FH, axis=1) > 0.05)
            gL, gH = geo_of(S, inst, rL["X"][k]), geo_of(S, inst, rH["X"][k])
            mL = step_metrics(FL, *gL, mu, np.linalg.norm(FL, axis=1) > 0.05)
            mH = step_metrics(FH, *gH, mu, np.linalg.norm(FH, axis=1) > 0.05)
            D = FL - FH
            dC = IG.decompose(D, gL[0], gL[3], act)        # common geometry = M_L state
            dH = IG.decompose(D, gH[0], gH[3], act)
            nD = np.linalg.norm(D)
            Wn = 1.0 / (1.0 + np.maximum(-np.einsum("fi,fi->f", FL, gL[1]), 0))
            dW = IG.decompose(D, gL[0], gL[3], act, W=Wn)
            st.append(dict(L=mL, H=mH, dnorm=float(nD),
                           r_int_common=float(np.linalg.norm(dC["Fi"]) / nD) if nD > 1e-6 else np.nan,
                           r_int_H=float(np.linalg.norm(dH["Fi"]) / nD) if nD > 1e-6 else np.nan,
                           r_int_W=float(np.linalg.norm(dW["Fi"]) / nD) if nD > 1e-6 else np.nan,
                           dw=dC["w"].tolist()))
        rows.append(dict(idx=c, source=meta[c]["source"], steps=st))
    IG.dump(path, dict(name=name, rows=rows))
    return name


def analyze(which="main"):
    import crossed_execution as CX
    lines, out = [], {}
    allrows = []
    for i in IG.instances(which):
        p = os.path.join(OUT, f"{i.name}.json")
        if not os.path.exists(p):
            continue
        for r in json.load(open(p))["rows"]:
            r["inst"], r["group"] = i.name, IG.group_of(i.name)
            allrows.append(r)
    for g in sorted(set(r["group"] for r in allrows)) + ["all"]:
        R = [r for r in allrows if g == "all" or r["group"] == g]
        cl = [r["inst"] for r in R]

        def agg(fn):
            return CX.cluster_boot([np.nanmean([fn(s) for s in r["steps"]]) for r in R], cl)
        res = {}
        for m in ("sum", "w", "i", "fz", "util", "outcone", "sep", "nmin", "Fn_sum", "smin"):
            res[f"L_{m}"] = agg(lambda s, m=m: s["L"][m])
            res[f"H_{m}"] = agg(lambda s, m=m: s["H"][m])
        res["r_int_common"] = agg(lambda s: s["r_int_common"])
        res["r_int_H"] = agg(lambda s: s["r_int_H"])
        res["r_int_W"] = agg(lambda s: s["r_int_W"])
        res["dnorm"] = agg(lambda s: s["dnorm"])
        # energy-weighted r_int: |sum Delta_i|^2 / |sum Delta|^2 pooled over steps
        out[g] = res
        lines.append(f"== {g} ({len(R)} candidates, {len(set(cl))} instances)")
        for m, lab in (("sum", "sum |F| [N]"), ("w", "|F_w| [N]"), ("i", "|F_i| [N]"), ("fz", "net F_z [N]"),
                       ("util", "friction utilisation (median, clip 10)"), ("outcone", "loaded fingers outside tip cone"), ("sep", "force on tips with gap > 1 mm [N]"),
                       ("nmin", "min normal (loaded) [N]"), ("smin", "sigma_6(G)")):
            a, b = res[f"L_{m}"], res[f"H_{m}"]
            lines.append(f"   {lab:36s} M_L {a[0]:8.2f} [{a[1]:.2f}, {a[2]:.2f}]   M_H {b[0]:8.2f} [{b[1]:.2f}, {b[2]:.2f}]")
        for k in ("dnorm", "r_int_common", "r_int_H", "r_int_W"):
            lines.append(f"   {k:36s} {res[k][0]:.3f} [{res[k][1]:.3f}, {res[k][2]:.3f}]")
    IG.dump(os.path.join(IG.RES, f"decomposition_summary_{which}.json"), out)
    open(os.path.join(IG.RES, f"decomposition_summary_{which}.txt"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "main"
    if not (len(sys.argv) > 2 and sys.argv[2] == "analyze"):
        with Pool(4) as p:
            for n in p.imap_unordered(run_instance, [i.name for i in IG.instances(which)]):
                print("done", n, flush=True)
    analyze(which)
