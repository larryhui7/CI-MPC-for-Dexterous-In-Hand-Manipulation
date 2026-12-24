"""Phase 3: why is the relaxed model easier to optimize?  Gradient alignment and line-search outcomes.

Subset of 12 instances (4 RotZ, the 4 Free rotations from the initial grasp, 4 relocations: one per finger, +25 deg).
Nominal plans per instance: hold (zero input), the middle and final accepted DDP-L iterates (candidate_generation).
For each nominal U (DDP decision variable, u-increments; the L rollout defines Q):
  g_L   finite-difference gradient of J_L(U) (central, eps 1e-4; also eps 1e-3 to expose nonsmoothness)
  g_H   finite-difference gradient of J_H(U) (same)
  g_D   the gradient DDP uses when planning with the M_H forward model and qsim derivatives (adjoint of J along
        the H trajectory with qsim kappa-100 f_x, f_u) = "candidate D"
  measures: norms, cosines, FD consistency between eps, gradient share on joints of separated fingers
            (gap > 3 mm in the H rollout at that step).
Line search: dU = one box-DDP step on L from U (alpha = 1 forward rollout, open-loop difference); evaluate
U + a dU, a in {1, .5, .25, .1, .03, .01}: J_L, J_H, J_P(CR), J_P(PT-L). Cases (alpha = the DDP-accepted or 1):
  A all improve | B L improves, H and Drake worsen | C H sees no local improvement (|dJ_H| tiny or worse) but
  the L step improves Drake | D H improves, Drake worsens. (Drake = CR and PT-L reported separately.)
  ../.venv/bin/python gradient_alignment.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_hierarchy as MH  # noqa: E402
import benchmarks as B  # noqa: E402
import candidate_generation as CG  # noqa: E402
import execution as EX  # noqa: E402
import lab  # noqa: E402
import mpc  # noqa: E402

NU, N = MH.NU, B.N
SUBSET = ["rotz_+_k0", "rotz_-_k10", "rotz_+_k20", "rotz_-_k30", "free_z_grasp", "free_x_grasp", "free_y_grasp",
          "free_c_grasp", "reloc_index_d+25_t200_g10", "reloc_middle_d+25_t200_g10", "reloc_ring_d+25_t200_g10",
          "reloc_thumb_d+25_t200_g10"]
ALPHAS = [1.0, 0.5, 0.25, 0.1, 0.03, 0.01]
OUT = os.path.join(HERE, "results", "gradient")
os.makedirs(OUT, exist_ok=True)


def J_U(inst, name, U):
    r = MH.rollout(inst.P, name, inst.x0, U=U, cfg=inst.cfg)
    return MH.J_of(inst.cost(), r["X"], r["U"]), r


def fd_grad(inst, name, U, eps):
    g = np.zeros(U.size)
    for j in range(U.size):
        d = np.zeros(U.size)
        d[j] = eps
        jp, _ = J_U(inst, name, U + d.reshape(U.shape))
        jm, _ = J_U(inst, name, U - d.reshape(U.shape))
        g[j] = (jp - jm) / (2 * eps) if np.isfinite(jp) and np.isfinite(jm) else np.nan
    return g.reshape(U.shape)


def adjoint_grad(inst, X, U):
    """dJ/dU along trajectory X (inputs applied U) with qsim kappa-100 derivatives (box clipping ignored)."""
    cost = inst.cost()
    lam = cost(X[-1], None, N, True)[1]
    g = np.zeros_like(U)
    for k in range(N - 1, -1, -1):
        _, A, Bm = MH._CCP_STEP(inst.P.m, X[k], U[k], grad=True, kappa=100.0)
        l, lx, lxx, lu, luu = cost(X[k], U[k], k)
        g[k] = lu + Bm.T @ lam
        lam = lx + A.T @ lam
    return g


def cos(a, b):
    a, b = np.ravel(a), np.ravel(b)
    m = np.isfinite(a) & np.isfinite(b)
    na, nb = np.linalg.norm(a[m]), np.linalg.norm(b[m])
    return float(a[m] @ b[m] / (na * nb)) if na > 0 and nb > 0 else np.nan


def ddp_direction(inst, U):
    with CG.Recorder() as rec:
        try:
            mpc.box_ddp(inst.P.m, inst.x0, U, inst.cost(), inst.cfg, inst.P.q_lim, 1)
        except RuntimeError:
            return None
    trials = [r for r in rec.rows if r["alpha"] is not None]
    if not trials:
        return None
    return trials[0]["U"] - U        # alpha = 1 forward rollout (feedback included), as an open-loop step


def run_instance(name):
    path = os.path.join(OUT, f"{name}.json")
    if os.path.exists(path):
        return json.load(open(path))
    inst = [i for i in B.run_set() if i.name == name][0]
    z = np.load(os.path.join(HERE, "trajectories", f"cand_{name}.npz"), allow_pickle=True)
    meta = json.loads(str(z["meta"]))["cands"]
    acc = [i for i, m in enumerate(meta) if m["source"] == "ddpL" and m["accepted"]]
    noms = {"hold": 0, "mid": acc[len(acc) // 2], "final": acc[-1]}
    rows = []
    for tag, ci in noms.items():
        rL = MH.rollout(inst.P, "L", inst.x0, Q=z["Q"][ci], cfg=inst.cfg)
        U = rL["U"]
        JL, _ = J_U(inst, "L", U)
        JH, rH = J_U(inst, "H", U)
        gL4, gL3 = fd_grad(inst, "L", U, 1e-4), fd_grad(inst, "L", U, 1e-3)
        gH4, gH3 = fd_grad(inst, "H", U, 1e-4), fd_grad(inst, "H", U, 1e-3)
        gD = adjoint_grad(inst, rH["X"], rH["U"]) if rH["ok"] else np.full_like(U, np.nan)
        gA = adjoint_grad(inst, rL["X"], rL["U"])
        sep = rH["phi"] > 0.003 if rH["ok"] else np.zeros((N, 4), bool)
        mask = np.zeros_like(U, bool)
        for k in range(N):
            for f in range(4):
                if sep[k, f]:
                    mask[k, 4 * f:4 * f + 4] = True
        share = lambda g: float(np.linalg.norm(np.nan_to_num(g)[mask]) / max(np.linalg.norm(np.nan_to_num(g)), 1e-12))  # noqa: E731
        row = dict(nominal=tag, J_L=JL, J_H=JH, norm_L=float(np.linalg.norm(gL4)), norm_H=float(np.nanmax([np.linalg.norm(np.nan_to_num(gH4)), 0])),
                   cos_LH=cos(gL4, gH4), cos_DH=cos(gD, gH4), cos_LA=cos(gL4, gA), cos_DL=cos(gD, gL4),
                   fd_consist_L=cos(gL4, gL3), fd_consist_H=cos(gH4, gH3), sep_frac=float(mask.mean()),
                   sep_share_L=share(gL4), sep_share_H=share(gH4), sep_share_D=share(gD))
        dU = ddp_direction(inst, U)
        ls = []
        if dU is not None:
            J0P = {}
            base = MH.commands(rL["X"], rL["U"])
            J0P["CR"] = EX.execute(inst, Q=base, executor="CR")["J_P"]
            J0P["PT"] = EX.execute(inst, plan=rL, executor="PT").get("J_P", np.nan)
            for a in ALPHAS:
                Ua = U + a * dU
                jl, ra = J_U(inst, "L", Ua)
                jh, _ = J_U(inst, "H", Ua)
                Qa = MH.commands(ra["X"], ra["U"])
                cr = EX.execute(inst, Q=Qa, executor="CR")
                pt = EX.execute(inst, plan=ra, executor="PT") if ra["ok"] else dict(J_P=np.inf)
                ls.append(dict(alpha=a, dJ_L=jl - JL, dJ_H=jh - JH, dJ_CR=cr.get("J_P", np.inf) - J0P["CR"],
                               dJ_PT=pt.get("J_P", np.inf) - J0P["PT"], pred=-float(np.sum(gL4 * a * dU))))
        row["line_search"] = ls
        rows.append(row)
    out = dict(name=name, rows=rows)
    json.dump(out, open(path, "w"), default=float)
    return out


def classify(ls, which):
    """Case A-D at the largest alpha where L improves (DDP would accept); which = 'CR' or 'PT'."""
    acc = [r for r in ls if r["dJ_L"] < 0]
    if not acc:
        return "noL"
    r = acc[0]
    dH, dP = r["dJ_H"], r[f"dJ_{which}"]
    tol = 1e-6
    if dH < -tol and dP < -tol:
        return "A"
    if dH >= -tol and dP >= -tol:
        return "B"
    if dH >= -tol and dP < -tol:
        return "C"
    return "D"


def analyze():
    res = [json.load(open(os.path.join(OUT, f))) for f in sorted(os.listdir(OUT)) if f.endswith(".json")]
    grp = lambda n: "rotz" if n.startswith("rotz") else ("reloc" if n.startswith("reloc") else "free_rot")  # noqa: E731
    summ = {}
    for g in ("rotz", "free_rot", "reloc"):
        R = [r for d in res if grp(d["name"]) == g for r in d["rows"]]
        if not R:
            continue
        m = lambda k: float(np.nanmedian([r[k] for r in R]))  # noqa: E731
        cases = {w: [classify(r["line_search"], w) for r in R if r["line_search"]] for w in ("CR", "PT")}
        summ[g] = dict(n=len(R), cos_LH=m("cos_LH"), cos_DH=m("cos_DH"), cos_DL=m("cos_DL"), cos_LA=m("cos_LA"),
                       fd_L=m("fd_consist_L"), fd_H=m("fd_consist_H"), norm_L=m("norm_L"), norm_H=m("norm_H"),
                       sep_frac=m("sep_frac"), sep_share_L=m("sep_share_L"), sep_share_H=m("sep_share_H"),
                       cases={w: {c: cases[w].count(c) for c in ("A", "B", "C", "D", "noL")} for w in cases})
        s = summ[g]
        print(f"{g:8s} n={s['n']:2d} | cos(gL,gH) {s['cos_LH']:+.2f} cos(gD,gH) {s['cos_DH']:+.2f} cos(gD,gL) {s['cos_DL']:+.2f} "
              f"cos(gL_fd,gL_adj) {s['cos_LA']:+.2f} | FD eps-consistency L {s['fd_L']:.2f} H {s['fd_H']:.2f} | |g| L {s['norm_L']:.3g} "
              f"H {s['norm_H']:.3g} | separated share of |g|: L {s['sep_share_L']:.2f} H {s['sep_share_H']:.2f} (frac {s['sep_frac']:.2f}) "
              f"| cases CR {s['cases']['CR']} PT {s['cases']['PT']}")
    json.dump(summ, open(os.path.join(HERE, "results", "gradient_summary.json"), "w"), indent=1)


def main():
    if sys.argv[1:2] == ["analyze"]:
        analyze()
        return
    lab.pmap(run_instance, SUBSET)
    analyze()


if __name__ == "__main__":
    main()
