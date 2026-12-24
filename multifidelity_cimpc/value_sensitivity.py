"""Phases 7-8: where does model fidelity matter?  Value-weighted discrepancy, stage selection, budget allocation.

For a plan U (applied inputs of its M_L rollout X^L), per stage k:
  df_k = f_H(x^L_k, u_k) - f_L(x^L_k, u_k)            (one M_H step at the M_L state)
  fixed-control adjoint  lam_N = l_x(x_N), lam_k = l_x(x_k) + A_k' lam_{k+1}   (qsim kappa-100 A_k)
      eps1_k = lam_{k+1}' df_k ,  eps2_k = eps1_k + 1/2 df_k' S_{k+1} df_k,
      S_N = l_xx(x_N), S_k = l_xx + A_k' S_{k+1} A_k   (Gauss-Newton, fixed controls)
  optimized value function (DDP backward pass, feedback K, mu = 0): epsV_k = V_x,{k+1}' df_k
  Prediction of J_H(U) - J_L(U): sum_k eps_k (first-order perturbation of the cost-to-go with fixed controls;
  exact to first order in df, mathematical_formulation.md Sec. 4).
Hybrid model with stage set S: x_{k+1} = f_H(x_k, u_k) if k in S else f_L(x_k, u_k). Captured fraction
  c(S) = (J_S - J_L) / (J_H - J_L). Selection strategies at m in {1, 2, 3, 5} M_H stage evaluations:
  rand  random stages (5 draws averaged)          gap   stages with the smallest positive finger gap (< 25 mm)
  force largest M_L contact force on separated fingers (phi > 1 mm)
  blr   boundary-layer residual: sum over active contacts with phi > 0 of the artificial end-of-step separation
        mu h |v_t| (from the M_L state change and contact Jacobians; no extra solve)
  disc  ||df_k||_W (needs M_H at every stage)      val1  |eps1_k|   val2 |eps2_k|   valV |epsV_k|   (need df_k)
  knap  budget allocation: greedy on |eps1_k| / c_k, c_k = M_H fixed-point solves of that stage (Sec. Phase 8)
  orac  greedy on actual hybrid rollouts (exhaustive M_H evaluation)
Candidates: the ranking-experiment candidates (all instances). Ranking with the hybrid model vs Drake is in
analyze().
  ../.venv/bin/python value_sensitivity.py run | analyze
"""
import json
import os
import sys
import time

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_hierarchy as MH  # noqa: E402
import benchmarks as B  # noqa: E402
import lab  # noqa: E402
import mpc  # noqa: E402
import ranking_experiment as RK  # noqa: E402

NU, N = MH.NU, B.N
MS = (1, 2, 3, 5)
STRATS = ["rand", "gap", "force", "blr", "disc", "val1", "val2", "valV", "knap", "orac"]
OUT = os.path.join(HERE, "results", "value")
os.makedirs(OUT, exist_ok=True)


def hybrid(inst, U, S, name_hi="H"):
    """Rollout with M_H on stages S, M_L elsewhere (inputs U applied as given, clipped as usual)."""
    P = inst.P
    X = np.zeros((N + 1, len(inst.x0)))
    X[0] = inst.x0
    Ua = np.zeros_like(U)
    for k in range(N):
        Ua[k] = np.clip(U[k], *mpc.input_bounds(inst.cfg, X[k], *P.q_lim))
        try:
            X[k + 1] = MH.step(P, name_hi if k in S else "L", X[k], Ua[k])[0]
        except Exception:      # noqa: BLE001
            return np.inf
    return MH.J_of(inst.cost(), X, Ua)


def value_terms(inst, X, U):
    cost = inst.cost()
    P = inst.P
    A, Bm = [], []
    for k in range(N):
        _, a, b = MH._CCP_STEP(P.m, X[k], U[k], grad=True, kappa=100.0)
        A.append(a)
        Bm.append(b)
    _, lx, lxx = cost(X[N], None, N, True)
    lam, S = [None] * (N + 1), [None] * (N + 1)
    lam[N], S[N] = lx, lxx
    for k in range(N - 1, -1, -1):
        _, lx, lxx, lu, luu = cost(X[k], U[k], k)
        lam[k] = lx + A[k].T @ lam[k + 1]
        S[k] = lxx + A[k].T @ S[k + 1] @ A[k]
    # optimized value function: DDP backward pass with feedback (box-QP), mu = 0, storing V_x
    Vx = [None] * (N + 1)
    _, V_x, V_xx = cost(X[N], None, N, True)
    Vx[N] = V_x
    from scipy.linalg import cho_solve
    for i in range(N - 1, -1, -1):
        _, l_x, l_xx, l_u, l_uu = cost(X[i], U[i], i)
        Q_x, Q_u = l_x + A[i].T @ V_x, l_u + Bm[i].T @ V_x
        Q_xx = l_xx + A[i].T @ V_xx @ A[i]
        Q_uu = l_uu + Bm[i].T @ V_xx @ Bm[i]
        Q_ux = Bm[i].T @ V_xx @ A[i]
        lo, hi = mpc.input_bounds(inst.cfg, X[i], *P.q_lim)
        res = mpc.box_qp(Q_uu, Q_u, lo - U[i], hi - U[i], np.zeros(NU))
        Kf = np.zeros((NU, len(X[i])))
        kff = np.zeros(NU)
        if res is not None:
            kff, free, chol = res
            if chol is not None:
                Kf[free] = -cho_solve(chol, Q_ux[free])
        V_x = Q_x + Kf.T @ Q_uu @ kff + Kf.T @ Q_u + Q_ux.T @ kff
        V_xx = Q_xx + Kf.T @ Q_uu @ Kf + Kf.T @ Q_ux + Q_ux.T @ Kf
        V_xx = 0.5 * (V_xx + V_xx.T)
        Vx[i] = V_x
    return lam, S, Vx


def blr_indicator(inst, X, U, k):
    """Artificial end-of-step separation sum_i mu h |v_t,i| over contacts active in M_L with phi > 0 (start)."""
    R = MH.rep(inst.P)
    Q, tau, G, phi, mu, info = R.data(X[k], X[k, :NU] + U[k])
    if not len(phi):
        return 0.0
    # generalized velocity of the M_L step (hand: dq/h; object: from the replica's integrate inverse = finite diff)
    h = inst.cfg["h"]
    v = np.zeros(G.shape[1])
    v[:NU] = (X[k + 1, :NU] - X[k, :NU]) / h
    if inst.system.startswith("rotz"):
        v[NU:] = (X[k + 1, NU:] - X[k, NU:]) / h
    else:
        q0, q1 = X[k, NU:NU + 4], X[k + 1, NU:NU + 4]
        import common as C
        v[NU:NU + 3] = C.quat_err(q1, q0) / h            # world-frame angular velocity
        v[NU + 3:NU + 6] = (X[k + 1, NU + 4:] - X[k, NU + 4:]) / h
    dt = MH.socp.tangential_disp(G, mu, h, v)
    dn = MH.socp.normal_disp(G, mu, h, v)
    act = (phi > 0) & (phi + dn > 1e-4)                    # stays separated at the end of the step
    return float(np.sum(np.where(act, mu * dt, 0.0)))


def candidate_row(inst, Q, rng):
    P = inst.P
    rL = MH.rollout(P, "L", inst.x0, Q=Q, cfg=inst.cfg)
    if not rL["ok"]:
        return None
    X, U = rL["X"], rL["U"]
    t0 = time.perf_counter()
    df, cH = np.zeros((N, len(inst.x0))), np.zeros(N)
    for k in range(N):
        try:
            xh, _, it = MH.step(P, "H", X[k], U[k])
        except Exception:      # noqa: BLE001
            return None
        df[k], cH[k] = xh - X[k + 1], it
    t_df = time.perf_counter() - t0
    t0 = time.perf_counter()
    lam, S, Vx = value_terms(inst, X, U)
    t_val = time.perf_counter() - t0
    e1 = np.array([lam[k + 1] @ df[k] for k in range(N)])
    e2 = np.array([e1[k] + 0.5 * df[k] @ S[k + 1] @ df[k] for k in range(N)])
    eV = np.array([Vx[k + 1] @ df[k] for k in range(N)])
    W = np.r_[np.full(NU, 1.0), np.full(len(inst.x0) - NU, 10.0)]
    disc = np.linalg.norm(df * W, axis=1)
    t0 = time.perf_counter()
    blr = np.array([blr_indicator(inst, X, U, k) for k in range(N)])
    t_blr = time.perf_counter() - t0
    gap = np.where((rL["phi"] > 0) & (rL["phi"] < 0.025), rL["phi"], np.inf).min(1)
    Fsep = np.where(rL["phi"] > 0.001, np.linalg.norm(rL["F"], axis=-1), 0.0).sum(1)
    JL = MH.J_of(inst.cost(), X, U)
    JH = hybrid(inst, U, set(range(N)))
    score = dict(gap=-gap, force=Fsep, blr=blr, disc=disc, val1=np.abs(e1), val2=np.abs(e2), valV=np.abs(eV))
    sel = {}
    for s, sc in score.items():
        order = list(np.argsort(-sc, kind="stable"))
        sel[s] = {m: hybrid(inst, U, set(order[:m])) for m in MS}
    sel["rand"] = {m: float(np.mean([hybrid(inst, U, set(rng.choice(N, m, replace=False))) for _ in range(5)])) for m in MS}
    # knapsack: greedy |eps1| / cost (cost = fixed-point solves), budget = m * median stage cost
    ratio = np.abs(e1) / np.maximum(cH, 1)
    order = list(np.argsort(-ratio, kind="stable"))
    sel["knap"] = {}
    for m in MS:
        Bud, Ssel, used = m * np.median(cH), set(), 0.0
        for k in order:
            if used + cH[k] <= Bud:
                Ssel.add(k)
                used += cH[k]
        sel["knap"][m] = hybrid(inst, U, Ssel)
    # oracle greedy
    sel["orac"], Ssel = {}, set()
    for m in range(1, max(MS) + 1):
        best = min((k for k in range(N) if k not in Ssel), key=lambda k: abs(JH - hybrid(inst, U, Ssel | {k})))
        Ssel.add(best)
        if m in MS:
            sel["orac"][m] = hybrid(inst, U, Ssel)
    return dict(J_L=JL, J_H=JH, pred1=float(e1.sum()), pred2=float(e2.sum()), predV=float(eV.sum()),
                e1=e1.tolist(), eV=eV.tolist(), stage_cost_H=cH.tolist(), sel=sel,
                t_df=t_df, t_val=t_val, t_blr=t_blr, t_L=rL["time"])


def run_instance(i):
    inst = B.run_set()[i]
    path = os.path.join(OUT, f"{inst.name}.json")
    if os.path.exists(path):
        return inst.name
    Q, meta = RK.load_cands(inst)
    rng = np.random.default_rng(sum(map(ord, inst.name)))
    rows = []
    for c in range(len(Q)):
        r = candidate_row(inst, Q[c], rng)
        rows.append(dict(meta[c], idx=c, **(r or dict(error=True))))
    json.dump(dict(name=inst.name, rows=rows), open(path, "w"), default=lambda v: v.item() if hasattr(v, "item") else (
        float(v) if isinstance(v, (int, float)) else str(v)))
    return inst.name


def analyze():
    grp = lambda n: n.split("_")[0].replace("free", "free_rot")  # noqa: E731  rotz / free_rot / reloc / rod
    data = [json.load(open(os.path.join(OUT, f))) for f in sorted(os.listdir(OUT)) if f.endswith(".json")]
    rank = {d["name"]: d for d in (json.load(open(os.path.join(RK.OUT, f))) for f in os.listdir(RK.OUT) if f.endswith(".json"))}
    summ = {}
    for g in ("rotz", "free_rot", "reloc", "rod"):
        D = [d for d in data if grp(d["name"]) == g]
        R = [r for d in D for r in d["rows"] if "error" not in r and np.isfinite(r["J_H"]) and np.isfinite(r["J_L"])]
        if not R:
            continue
        dJ = np.array([r["J_H"] - r["J_L"] for r in R])
        out = dict(n=len(R))
        for p in ("pred1", "pred2", "predV"):
            pr = np.array([r[p] for r in R])
            out[p] = dict(spearman=float(stats.spearmanr(pr, dJ)[0]), sign=float(np.mean(np.sign(pr) == np.sign(dJ))),
                          rel_med=float(np.median(np.abs(pr - dJ) / np.maximum(np.abs(dJ), 1e-9))))
        big = np.abs(dJ) > 1e-3
        cap = {}
        for s in STRATS:
            cap[s] = {}
            for m in MS:
                fr = [(r["sel"][s][str(m)] - r["J_L"]) / (r["J_H"] - r["J_L"]) for r, b in zip(R, big) if b
                      and np.isfinite(r["sel"][s][str(m)])]
                cap[s][m] = float(np.median(np.clip(fr, -2, 3))) if fr else np.nan
        out["captured_median"] = cap
        out["time_ms"] = {k: 1e3 * float(np.median([r[k] for r in R])) for k in ("t_L", "t_df", "t_val", "t_blr")}
        # ranking with hybrid models vs Drake CR (within instance), m = 3
        rk = {s: [] for s in STRATS + ["L", "H"]}
        for d in D:
            rr = [r for r in d["rows"] if "error" not in r]
            rd = {r["idx"]: r for r in rank[d["name"]]["rows"]}
            jp = np.array([rd[r["idx"]]["CR"]["J_P"] for r in rr])
            for s in STRATS:
                rk[s].append(stats.spearmanr(RK._fin([r["sel"][s]["3"] for r in rr]), RK._fin(jp))[0])
            rk["L"].append(stats.spearmanr(RK._fin([r["J_L"] for r in rr]), RK._fin(jp))[0])
            rk["H"].append(stats.spearmanr(RK._fin([r["J_H"] for r in rr]), RK._fin(jp))[0])
        out["rank_CR_m3"] = {s: RK.boot(v) for s, v in rk.items()}
        summ[g] = out
        print(f"\n== {g}: {len(R)} candidates; |J_H - J_L| > 1e-3 in {int(big.sum())}")
        for p in ("pred1", "pred2", "predV"):
            print(f"  {p}: Spearman with J_H - J_L {out[p]['spearman']:+.2f}, sign agreement {out[p]['sign']:.2f}, "
                  f"median relative error {out[p]['rel_med']:.2f}")
        print("  captured fraction of J_H - J_L (median) at m = " + ", ".join(map(str, MS)) + " stages:")
        for s in STRATS:
            print(f"    {s:5s} " + "  ".join(f"{cap[s][m]:+.2f}" for m in MS) + f"   | ranking vs Drake CR (m=3): Spearman {out['rank_CR_m3'][s][0]:+.2f}")
        print(f"    (L alone {out['rank_CR_m3']['L'][0]:+.2f}, H alone {out['rank_CR_m3']['H'][0]:+.2f}) | time per plan [ms]: {out['time_ms']}")
    json.dump(summ, open(os.path.join(HERE, "results", "value_summary.json"), "w"), indent=1)


def main():
    if sys.argv[1:2] == ["run"]:
        n = len(B.run_set())
        lab.pmap(run_instance, list(range(n)))
    analyze()


if __name__ == "__main__" and sys.argv[1:2] not in (["lag"], ["analyze2"]):
    main()


# ---------------------------------------------------------------- lagged (affordable) value-guided selection
def run_lag(i):
    """'lag': stage scores |eps1| / |eps2| taken from the nearest *other* candidate of the same instance (nearest
    applied-input sequence in the M_L rollout), i.e. discrepancies reused from a previously evaluated plan
    (as an iterative optimizer or a receding-horizon MPC would have them). Costs m M_H stages, not N."""
    inst = B.run_set()[i]
    path = os.path.join(OUT, f"{inst.name}.json")
    d = json.load(open(path))
    if any("lag" in r.get("sel", {}) for r in d["rows"]):
        return inst.name
    Q, _ = RK.load_cands(inst)
    Us = {}
    for r in d["rows"]:
        if "error" in r:
            continue
        rL = MH.rollout(inst.P, "L", inst.x0, Q=Q[r["idx"]], cfg=inst.cfg)
        Us[r["idx"]] = rL["U"]
    rows = {r["idx"]: r for r in d["rows"] if "error" not in r}
    for k, r in rows.items():
        nb = min((j for j in rows if j != k), key=lambda j: np.linalg.norm(Us[j] - Us[k]))
        r["lag_from"], r["lag_dist"] = nb, float(np.linalg.norm(Us[nb] - Us[k]))
        for tag, e in (("lag", np.abs(rows[nb]["e1"])), ):
            order = list(np.argsort(-e, kind="stable"))
            r["sel"][tag] = {str(m): hybrid(inst, Us[k], set(order[:m])) for m in MS}
    json.dump(d, open(path, "w"))
    return inst.name


def analyze2(target="CR"):
    """Residual |J_S - J_H| / |J_H - J_L| (0 = M_H reproduced), H-step cost per strategy, ranking vs Drake with
    cluster-bootstrap CIs and paired differences to the L and H rankings; RotZ <-> Free generalization."""
    grp = lambda n: n.split("_")[0].replace("free", "free_rot")  # noqa: E731
    data = [json.load(open(os.path.join(OUT, f))) for f in sorted(os.listdir(OUT)) if f.endswith(".json")]
    rank = {}
    for f in os.listdir(RK.OUT):
        if f.endswith(".json"):
            dd = json.load(open(os.path.join(RK.OUT, f)))
            rank[dd["name"]] = dd
    strats = STRATS + ["lag"]
    cost_H = dict(rand="m", gap="m", force="m", blr="m", lag="m", knap="N+m", disc="N+m", val1="N+m", val2="N+m",
                  valV="N+m", orac=">N")
    summ, order_by_group = {}, {}
    for g in ("rotz", "free_rot", "reloc", "rod"):
        D = [d for d in data if grp(d["name"]) == g]
        if not D:
            continue
        out = dict(residual={}, rank={})
        print(f"\n== {g} ({len(D)} instances), target {target}")
        print("strategy | M_H steps | median residual at m=1,2,3,5 | Spearman vs Drake (m=3) [CI] | paired vs L | paired vs H")
        per_inst = {s: [] for s in strats + ["L", "H"]}
        for d in D:
            rr = [r for r in d["rows"] if "error" not in r and np.isfinite(r["J_H"]) and "lag" in r["sel"]]
            rd = {r["idx"]: r for r in rank[d["name"]]["rows"]}
            rr = [r for r in rr if target in rd[r["idx"]] and "error" not in rd[r["idx"]][target]]
            jp = RK._fin([rd[r["idx"]][target]["J_P"] for r in rr])
            for s in strats:
                per_inst[s].append(stats.spearmanr(RK._fin([r["sel"][s]["3"] for r in rr]), jp)[0])
            per_inst["L"].append(stats.spearmanr(RK._fin([r["J_L"] for r in rr]), jp)[0])
            per_inst["H"].append(stats.spearmanr(RK._fin([r["J_H"] for r in rr]), jp)[0])
        R = [r for d in D for r in d["rows"] if "error" not in r and np.isfinite(r["J_H"]) and "lag" in r["sel"]
             and abs(r["J_H"] - r["J_L"]) > 1e-3]
        for s in strats:
            res = {m: float(np.median([min(abs(r["sel"][s][str(m)] - r["J_H"]) / abs(r["J_H"] - r["J_L"]), 10.0)
                                       if np.isfinite(r["sel"][s][str(m)]) else 10.0 for r in R])) for m in MS}
            out["residual"][s] = res
            sp = RK.boot(per_inst[s])
            dl = RK.boot(np.array(per_inst[s]) - np.array(per_inst["L"]))
            dh = RK.boot(np.array(per_inst[s]) - np.array(per_inst["H"]))
            out["rank"][s] = dict(spearman=sp, d_L=dl, d_H=dh)
            print(f"  {s:5s} | {cost_H[s]:4s} | " + " ".join(f"{res[m]:.2f}" for m in MS) +
                  f" | {sp[0]:+.2f} [{sp[1]:+.2f},{sp[2]:+.2f}] | {dl[0]:+.2f} [{dl[1]:+.2f},{dl[2]:+.2f}] | "
                  f"{dh[0]:+.2f} [{dh[1]:+.2f},{dh[2]:+.2f}]")
        for s in ("L", "H"):
            out["rank"][s] = dict(spearman=RK.boot(per_inst[s]))
            print(f"  {s} alone: Spearman {out['rank'][s]['spearman'][0]:+.2f} [{out['rank'][s]['spearman'][1]:+.2f},"
                  f"{out['rank'][s]['spearman'][2]:+.2f}]")
        lagd = [r["lag_dist"] for d in D for r in d["rows"] if "lag_dist" in r]
        print(f"  lag: median ||U - U_nearest|| {np.median(lagd):.3f}")
        summ[g] = out
        order_by_group[g] = [out["residual"][s][3] for s in strats]
    # generalization: does the strategy ordering (residual at m = 3) carry over between groups without retuning?
    gs = list(order_by_group)
    for a in range(len(gs)):
        for b in range(a + 1, len(gs)):
            rho = stats.spearmanr(order_by_group[gs[a]], order_by_group[gs[b]])[0]
            print(f"strategy-order agreement (residual, m=3) {gs[a]} vs {gs[b]}: Spearman {rho:+.2f}")
            summ[f"gen_{gs[a]}_{gs[b]}"] = rho
    json.dump(summ, open(os.path.join(HERE, "results", f"value_summary2_{target}.json"), "w"), indent=1)


if __name__ == "__main__" and sys.argv[1:2] == ["lag"]:
    lab.pmap(run_lag, list(range(len(B.run_set()))))
if __name__ == "__main__" and sys.argv[1:2] == ["analyze2"]:
    for t in (sys.argv[2:] or ["CR", "PT_L"]):
        analyze2(t)
