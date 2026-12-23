"""Experiment 1b: can the CI-MPC control parameterisation + qsim dynamics represent the Drake demos?

For each demo (2 s from t0, 20 planner steps of h = 0.1 s), five conversions into planner inputs U (N, 16):
  cmd_end   u_k = q_cmd(end of step k) - q_demo,k          (q_cmd = q_d + tau_ff / kp, Drake -> qsim target)
  cmd_mean  u_k = mean_{step k} q_cmd - q_demo,k
  meas      u_k = q_demo,k+1 - q_demo,k                    (measured joint increments: no contact deflection)
  ls        teacher-forced least squares per step: u_k = argmin |W (f(x_demo,k, u) - x_demo,k+1)|, |u| box
  invto     box-DDP on a demo-tracking cost sum_k |x_k - x_demo,k|^2_Q (+ 1e-3 |u|^2), init = ls
  fine      ls at h = 10 ms (qsim with h = 0.01) on the 100 Hz demo, then coarsened to h = 0.1:
            u_k = (q_fine + u_fine at the last fine step of k) - q_demo,k
Each U is rolled out OPEN LOOP through qsim from x_demo,0 (inputs clipped into input_bounds exactly as the
planner does). Reconstruction errors are measured before any optimisation of the task objective.

  ../.venv/bin/python oracle_reconstruction.py
"""
import glob
import os

import numpy as np
from scipy.optimize import least_squares

import common as C
import ccp
import lab
import mpc
from common import NU, TRAJ

H = 0.1
WRES = np.r_[np.full(NU, 1 / 0.01), np.full(4, 1 / 0.01), np.full(3, 1 / 0.001)]   # rad, quat, m
Q_TRACK = WRES ** 2


def demo_grid(d, h=H):
    """Demo states at the planner grid of step h (starting at t0)."""
    g0 = d["grid"][0]
    stride = int(round(h / 1e-3))
    n = int(round((len(d["grid"]) - 1) * H / h))
    idx = g0 + stride * np.arange(n + 1)
    idx = idx[idx < len(d["R_t"])]
    return idx


def conv_cmd(d, idx, mode):
    X = d["R_x"][idx]
    U = np.zeros((len(idx) - 1, NU))
    for k in range(len(idx) - 1):
        if mode == "end":
            qc = d["q_cmd"][idx[k + 1] - 1]
        else:
            qc = d["q_cmd"][idx[k]:idx[k + 1]].mean(0)
        U[k] = qc - X[k, :NU]
    return U


def conv_meas(d, idx):
    X = d["R_x"][idx]
    return X[1:, :NU] - X[:-1, :NU]


def ls_fit(P, Xd, cfg, U0=None, m=None):
    m = m or P.m
    N = len(Xd) - 1
    U = np.zeros((N, NU))
    res_norm = np.zeros(N)
    for k in range(N):
        lo, hi = mpc.input_bounds(cfg, Xd[k], *P.q_lim)
        u0 = np.clip(U0[k] if U0 is not None else Xd[k + 1, :NU] - Xd[k, :NU], lo, hi)

        def fun(u):
            return WRES * (ccp.step(m, Xd[k], u) - Xd[k + 1])

        def jac(u):
            _, fx, fu = ccp.step(m, Xd[k], u, grad=True)
            return WRES[:, None] * fu
        try:
            r = least_squares(fun, u0, jac=jac, bounds=(lo - 1e-12, hi + 1e-12), max_nfev=50, xtol=1e-10)
            U[k], res_norm[k] = r.x, np.linalg.norm(r.fun)
        except RuntimeError:
            U[k], res_norm[k] = u0, np.nan
    return U, res_norm


def track_cost(Xd, w_u=1e-3):
    def stage(x, u, i, terminal=False):
        e = x - Xd[i]
        l = e @ (Q_TRACK * e)
        l_x = 2 * Q_TRACK * e
        l_xx = np.diag(2 * Q_TRACK)
        if terminal:
            return l, l_x, l_xx
        return l + w_u * u @ u, l_x, l_xx, 2 * w_u * u, 2 * w_u * np.eye(len(u))
    return stage


def metrics(P, cfg, d, Xd, ro, finger, h=H):
    X, F, phi_end = ro["X"], ro["F"], ro["phi_end"]
    meta = d["meta"].item()
    out = dict(ok=ro["ok"])
    if not ro["ok"]:
        return out
    Fn = np.linalg.norm(F, axis=2)
    gap_next = phi_end[1:]                            # gap at the end of each step
    ev = C.release_events(gap_next, Fn, finger)
    pe = np.linalg.norm(X[:, NU + 4:] - Xd[:, NU + 4:], axis=1)
    re = np.array([np.linalg.norm(C.quat_err(a[NU:NU + 4], b[NU:NU + 4])) for a, b in zip(Xd, X)])
    sl = slice(4 * finger, 4 * finger + 4)
    others = [j for j in range(NU) if not (4 * finger <= j < 4 * finger + 4)]
    az0 = C.contact_azimuth(P, X[0], finger)
    az1 = C.contact_azimuth(P, X[-1], finger)
    # Drake per-step mean force of the released finger and its gap at the end of each step
    idx = demo_grid(d, h)
    Fd = np.array([np.linalg.norm(d["R_F"][idx[k]:idx[k + 1], finger], axis=1).mean() for k in range(len(idx) - 1)])
    out.update(obj_pos_max_mm=1e3 * pe.max(), obj_pos_end_mm=1e3 * pe[-1], obj_rot_max_deg=np.degrees(re.max()),
               q_rel_rmse=float(np.sqrt(((X[:, sl] - Xd[:, sl]) ** 2).mean())),
               q_keep_rmse=float(np.sqrt(((X[:, others] - Xd[:, others]) ** 2).mean())),
               released=ev["released"], release_steps=ev["n_steps"], recontact=ev["recontact"],
               max_gap_mm=1e3 * float(np.nanmax(gap_next[:, finger])),
               min_force_rel=float(Fn[:, finger].min()), force_rel_qsim=Fn[:, finger].tolist(),
               force_rel_drake=Fd.tolist(), gap_rel_qsim=(1e3 * gap_next[:, finger]).tolist(),
               gap_rel_drake=(1e3 * d["R_phi"][idx[1:], finger]).tolist(),
               contact_shift_deg=float(np.degrees((az1 - az0 + np.pi) % (2 * np.pi) - np.pi)),
               fn_end=float(Fn[-1, finger]), clipped_frac=float(np.mean(np.abs(ro["U"] - ro["U_req"]) > 1e-9)),
               u_absmax=float(np.abs(ro["U_req"]).max()))
    return out


def run_one(path):
    nm = os.path.basename(path)[:-4]
    d = dict(np.load(path, allow_pickle=True))
    meta = d["meta"].item()
    f = meta["finger"]
    P = C.problem()
    cfg = C.hold_cfg(P)
    idx = demo_grid(d)
    Xd = d["R_x"][idx]
    x0 = Xd[0]
    U = {}
    U["cmd_end"] = conv_cmd(d, idx, "end")
    U["cmd_mean"] = conv_cmd(d, idx, "mean")
    U["meas"] = conv_meas(d, idx)
    U["ls"], ls_res = ls_fit(P, Xd, cfg, U0=U["cmd_end"])
    try:
        _, U["invto"], info = mpc.box_ddp(P.m, x0, U["ls"], track_cost(Xd), cfg, P.q_lim, 100)
    except RuntimeError:
        U["invto"] = U["ls"]
    # fine: h = 10 ms qsim, LS at 100 Hz, then coarsen
    Pf = C.problem(h=0.01)
    cfg_f = C.hold_cfg(Pf)
    idx_f = demo_grid(d, 0.01)
    Xf = d["R_x"][idx_f]
    Uf, _ = ls_fit(Pf, Xf, cfg_f, U0=None, m=Pf.m)
    rof = C.rollout_diag(Pf, Xf[0], Uf, cfg_f)
    Uc = np.zeros_like(U["cmd_end"])
    for k in range(len(Uc)):
        j = 10 * (k + 1) - 1
        Uc[k] = (Xf[j, :NU] + Uf[j]) - Xd[k, :NU]
    U["fine"] = Uc
    rows = {}
    for meth, Um in U.items():
        ro = C.rollout_diag(P, x0, Um, cfg)
        ro["U_req"] = Um
        mm = metrics(P, cfg, d, Xd, ro, f)
        if ro["ok"]:
            mm["cost"] = C.cost_terms(P, cfg, ro["X"], ro["U"], q_r_ref=x0[:NU], x_ref0=x0)
        rows[meth] = mm
        np.savez_compressed(f"{TRAJ}/recon_{nm}_{meth}.npz", U=Um, X=ro["X"], Ua=ro["U"], F=ro["F"],
                            phi_end=ro["phi_end"])
    # the fine (h = 10 ms) rollout itself, before coarsening
    ro_f = dict(rof, U_req=Uf)
    mf = metrics(Pf, cfg_f, d, Xf, ro_f, f, h=0.01)
    rows["fine@10ms"] = {k: mf.get(k) for k in ("ok", "obj_pos_max_mm", "obj_rot_max_deg", "released", "recontact",
                                                "max_gap_mm", "min_force_rel", "contact_shift_deg", "fn_end")}
    rows["_ls_residual"] = ls_res.tolist()
    rows["_demo"] = dict(name=nm, **{k: meta[k] for k in ("finger", "daz", "t_rel", "gap_out", "success",
                                                         "n_trav")})
    return rows


def main():
    paths = sorted(glob.glob(f"{TRAJ}/demo_*.npz"))
    res = lab.pmap(run_one, paths)
    C.save_json("reconstruction.json", res)
    meths = ["cmd_end", "cmd_mean", "meas", "ls", "invto", "fine", "fine@10ms"]
    print("Experiment 1b: open-loop qsim reconstruction of the Drake demos (n = %d)" % len(res))
    for meth in meths:
        rr = [r[meth] for r in res]
        ok = [r for r in rr if r.get("ok")]
        print(f"  {meth:9s} qsim ok {len(ok)}/{len(rr)}  released {sum(r['released'] for r in ok):2d}  "
              f"recontact {sum(r['recontact'] for r in ok):2d}  obj pos max med "
              f"{np.median([r['obj_pos_max_mm'] for r in ok]):6.2f} mm  rot max med "
              f"{np.median([r['obj_rot_max_deg'] for r in ok]):5.2f} deg  min rel. force med "
              f"{np.median([r['min_force_rel'] for r in ok]):5.2f} N  max gap med "
              f"{np.median([r['max_gap_mm'] for r in ok]):5.1f} mm  shift med "
              f"{np.median([r['contact_shift_deg'] for r in ok]):+5.1f} deg")
    nom = [r for r in res if r["_demo"]["t_rel"] == 0.2 and abs(np.degrees(r["_demo"]["daz"]) - 25) < 1
           and abs(r["_demo"]["gap_out"] - 0.01) < 1e-6]
    print("nominal demos, per finger (ls / invto):")
    for r in nom:
        for meth in ("cmd_end", "ls", "invto"):
            m = r[meth]
            if m.get("ok"):
                print(f"  {r['_demo']['name']:28s} {meth:8s} rel {m['released']!s:5s} recon {m['recontact']!s:5s} "
                      f"gap {m['max_gap_mm']:5.1f} mm minF {m['min_force_rel']:5.2f} N pos {m['obj_pos_max_mm']:6.2f} mm "
                      f"shift {m['contact_shift_deg']:+5.1f} cost {m['cost']['total']:.3f}")


if __name__ == "__main__":
    main()
