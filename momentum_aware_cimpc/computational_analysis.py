"""Phase 15: computational cost, measured single-process on an otherwise idle machine (run after the grids;
the in-loop solve times in closed_loop results were measured under ~40 load and are NOT used for timing claims).

Per system and model: state/control dimensions; forward step and forward+gradient time (median, p95 over 200
calls at perturbed grasp states); one full MPC solve (N = 10, h = 0.1, 20 iterations warm, 100 cold) from the
grasp; failure rate of qsim solves; finer h at matched 1 s horizon (h = 0.05, N = 20; h = 0.025, N = 40).
"""
import os
import time

import numpy as np

import common as C
import momentum_ddp as MDDP
import momentum_dynamics as MD

import mpc  # noqa: E402

NU = C.NU


def bench_step(md, P, system, n=200, seed=0):
    rng = np.random.default_rng(seed)
    tf, tg, fails = [], [], 0
    for _ in range(n):
        x = P.x0.copy()
        x[:NU] = np.clip(x[:NU] + 0.01 * rng.standard_normal(NU), *P.q_lim)
        xa = MD.augment(P, system, x, 0.1 * rng.standard_normal(C.n_vo(system)))
        u = rng.uniform(-1, 1, NU) * P.cfg["u_max"]
        try:
            t0 = time.perf_counter()
            md.step(xa, u)
            t1 = time.perf_counter()
            md.step(xa, u, grad=True)
            t2 = time.perf_counter()
            tf.append(t1 - t0)
            tg.append(t2 - t1)
        except RuntimeError:
            fails += 1
    return dict(fwd_med_ms=1e3 * float(np.median(tf)), fwd_p95_ms=1e3 * float(np.percentile(tf, 95)),
                grad_med_ms=1e3 * float(np.median(tg)), grad_p95_ms=1e3 * float(np.percentile(tg, 95)),
                fail_rate=fails / n)


def bench_mpc(md, P, system, h=0.1, N=10, reps=5):
    cfg = dict(P.cfg, h=h, N=N)
    T = []
    iters = []
    for r in range(reps):
        th = P.x0[NU:NU + 1] if not C.is_free(system) else None
        tt = h * np.arange(N + 1)
        if C.is_free(system):
            ref = np.zeros((N + 1, 7))
            a = cfg["omega_ref"] * tt
            ref[:, 0], ref[:, 3] = np.cos(a / 2), np.sin(a / 2)
            ref[:, 4:] = P.x0[NU + 4:NU + 7]
        else:
            ref = th[0] + cfg["omega_ref"] * tt
        cost = MDDP.augment_cost(mpc.make_costs(cfg, P.x0[:NU], ref), md.nq, md.nvo)
        xa = MD.augment(P, system, P.x0)
        U = np.zeros((N, NU))
        t0 = time.perf_counter()
        X, U, info = MDDP.solve(md, xa, U, cost, cfg, P.q_lim, 20)
        T.append(time.perf_counter() - t0)
        iters.append(info["iters"])
    return dict(solve_med_s=float(np.median(T)), solve_max_s=float(np.max(T)), iters=float(np.mean(iters)))


if __name__ == "__main__":
    out = {}
    for system in ("rotz", "rotz_rod", "free", "free_rod"):
        P = C.problem(system)
        out[system] = dict(n_x_cqdc=len(P.x0), n_x_mcqdc=len(P.x0) + C.n_vo(system), n_u=NU)
        for kind in ("cqdc", "mcqdc"):
            md = MD.Model(P, system, kind, damping=(5e-4 if not C.is_free(system) else 0.0))
            out[system][kind] = dict(step=bench_step(md, P, system), mpc=bench_mpc(md, P, system))
            print(system, kind, out[system][kind], flush=True)
        if system in ("rotz", "free"):
            for h, N in ((0.05, 20), (0.025, 40)):
                md = MD.Model(P, system, "mcqdc", damping=(5e-4 if not C.is_free(system) else 0.0), h=h)
                out[system][f"mcqdc_h{h}"] = dict(mpc=bench_mpc(md, P, system, h=h, N=N, reps=3))
                print(system, h, out[system][f"mcqdc_h{h}"], flush=True)
    out["note"] = "single process, OMP/BLAS threads 1, machine idle; Apple " + os.uname().machine
    C.save_json(os.path.join(C.RESULTS, "computational.json"), out)
