"""Drake execution with separately chosen motion reference, force reference and force policy.

PT (plan tracking) = core/sim.py controller "contact" (audited in controller_audit.py):
  every 10 ms tick, with measured joints xi, PD target xi_d (controller memory), measured tactile forces F_meas,
  tip geometry (contact point p_f, normal n_f object->tip, Jacobian J_f at the MEASURED configuration):
    u          = first input of an LQ (batch least squares, horizon 10 ticks) on the linear model
                 [xi, xi_d, F] with K_c J (soft contact stiffness, zero when separated), cost
                 W_q |xi - xi_ref|^2 + W_F |F - F_ref|^2 + W_u |u - v_ref|^2
    xi_d      += u * ctrl_dt
    Drake actuator: tau = kp (xi_d - xi) + kd (u - v) + gc + sum_f J_f^T F_ref,f   (clipped to the effort limit)
  F_ref enters twice: torque feed-forward (all fingers, separated or not) and the LQ force-tracking term.
This module replaces F_ref per tick by policy(ctx) -> F (4, 3) (the same F feeds both paths unless the policy
returns (F_ff, F_lq)), optionally offsets the joint reference (approach motion), and logs commanded vs measured.

CR (command replay) = controller "pd" to the absolute commands Q (as multifidelity_cimpc/execution.py).
Both run N plan steps + HOLD steps; during the hold the plan's last state and last force are held (as the
original PT executor).
"""
import contextlib
import time
from types import SimpleNamespace

import numpy as np

import ig_core as IG
from ig_core import MH, NU, sim, mpc, scene

_ORIG_CTRL = sim.ctrl_contact
_ORIG_BUILD = sim.build


@contextlib.contextmanager
def _patched(policy, log, inst, gravity=None):
    """Patch sim.ctrl_contact with the policy wrapper and (optionally) sim.build with a gravity vector."""
    def ctrl(S, cfg, ref, meas, state):
        tick = state.get("_tick", 0)
        state["_tick"] = tick + 1
        k = tick // ref.n_sub
        ctx = SimpleNamespace(k=k, j=ref.j, ref=ref, meas=meas, S=S, cfg=cfg, inst=inst, state=state)
        F_ff = F_lq = ref.F
        dq = None
        if policy is not None:
            out = policy(ctx)
            if isinstance(out, dict):
                F_ff, F_lq, dq = out.get("F_ff", ref.F), out.get("F_lq", ref.F), out.get("dq")
            elif isinstance(out, tuple):
                F_ff, F_lq = out
            else:
                F_ff = F_lq = out
        F_ff, F_lq = np.asarray(F_ff, float), np.asarray(F_lq, float)
        meas.tau_ff = sum(g["J"].T @ F_ff[f] for f, g in enumerate(meas.geo))
        ref2 = SimpleNamespace(**vars(ref))
        ref2.F = F_lq
        if dq is not None:
            ref2.X = ref.X.copy()
            ref2.X[:, :NU] += dq
        if log is not None:
            log["F_cmd"].append(F_ff.copy())
            log["F_meas"].append(meas.F.copy())
            log["phi"].append([g["phi"] for g in meas.geo])
            log["p"].append([g["p"] for g in meas.geo])
            log["n"].append([g["n"] for g in meas.geo])
            log["tau_ff"].append(meas.tau_ff.copy())
            log["c"].append(scene.object_center(cfg, sim.get_x(S)))
        return _ORIG_CTRL(S, cfg, ref2, meas, state)

    def build(P, true=None):
        S = _ORIG_BUILD(P, true)
        if gravity is not None:
            S["plant"].mutable_gravity_field().set_gravity_vector(np.asarray(gravity, float))
        return S

    sim.ctrl_contact = ctrl
    if gravity is not None:
        sim.build = build
    try:
        yield
    finally:
        sim.ctrl_contact = _ORIG_CTRL
        sim.build = _ORIG_BUILD


def execute(inst, X=None, F=None, executor="PT", policy=None, Q=None, U=None, true=None, gravity=None,
            hold=IG.HOLD, keep_log=False):
    """X (N+1, nx) motion reference, F (N, 4, 3) force reference (forces on the object, world). CR: Q commands.
    Returns success / task metrics / J_P / mechanistic summaries (and the tick log if keep_log)."""
    P0 = inst.P
    P = SimpleNamespace(**{**vars(P0), "x0": inst.x0, "cfg": inst.cfg})
    n = len(Q) if executor == "CR" else len(F)
    log = {k: [] for k in ("F_cmd", "F_meas", "phi", "p", "n", "tau_ff", "c")}
    if executor == "CR":
        Xr = np.zeros((n + hold + 3, len(inst.x0)))
        Xr[:] = inst.x0
        Xr[1:n + 1, :NU] = Q
        Xr[n + 1:, :NU] = Q[-1]
        Fr = np.zeros((n + hold + 3, 4, 3))
        ctrl, tr = "pd", dict(true or {})
    else:
        Xr = np.vstack([X, np.repeat(X[-1:], hold + 2, 0)])
        Fr = np.vstack([F, np.repeat(F[-1:], hold + 2, 0)])
        ctrl, tr = "contact", {**IG.gains(inst), **(true or {})}
    t0 = time.perf_counter()
    try:
        with _patched(policy, log, inst, gravity):
            o = sim.run(P, ctrl, steps=n + hold, true=tr, replan=False, plan=dict(X=Xr, F=Fr))
    except Exception as ex:      # noqa: BLE001
        return dict(error=repr(ex)[:300], wall=time.perf_counter() - t0)
    xs = np.array(o["x"])
    Xg = xs[:n + 1]
    Qc = Q if Q is not None else (MH.commands(X, U) if U is not None else X[1:, :NU])
    Ug = np.array([np.clip(Qc[k] - Xg[k, :NU], *mpc.input_bounds(inst.cfg, Xg[k], *P0.q_lim)) for k in range(n)])
    met = inst.metrics(xs)
    out = dict(J_P=MH.J_of(inst.cost(), Xg, Ug), success=bool(met.get("success")), metrics=met,
               metrics_T=inst.metrics(Xg), wall=time.perf_counter() - t0)
    tau = np.asarray(o["ll_tau_cmd"])
    eff = sim.SIM["effort_limit"] if "effort_limit" not in tr else tr["effort_limit"]
    out["peak_tau"] = float(np.abs(tau).max())
    out["sat_frac"] = float(np.mean(np.abs(tau) >= 0.98 * eff))
    if executor == "PT":
        out.update(summaries(inst, log, np.asarray(o["ll_F"]), np.asarray(o["ll_phi"])))
    else:
        out.update(summaries(inst, None, np.asarray(o["ll_F"]), np.asarray(o["ll_phi"])))
    out["drop_t"] = drop_time(inst, np.asarray(o["ll_x"]))
    if keep_log:
        out["log"] = {k: np.asarray(v) for k, v in log.items()}
        out["ll_x"] = np.asarray(o["ll_x"])
        out["ll_F"] = np.asarray(o["ll_F"])
        out["ll_phi"] = np.asarray(o["ll_phi"])
    return out


def drop_time(inst, llx):
    """First time [s] the free object centre is > 30 mm from its start (None: never / RotZ)."""
    if inst.system != "free":
        return None
    d = 1e3 * np.linalg.norm(llx[:, NU + 4:NU + 7] - inst.x0[NU + 4:NU + 7], axis=1)
    i = np.where(d > 30.0)[0]
    return float(0.01 * (i[0] + 1)) if len(i) else None


def summaries(inst, log, F_meas, phi, sep=1e-3):
    """Mechanistic per-run summaries over the plan window (first N steps) and the whole run.
    commanded force: total |F_cmd|, share on fingers separated (phi > 1 mm) at that tick
    realized: total normal-ish |F_meas|, internal part of the measured forces (measured geometry, active set =
    fingers with |F| > 0.2 N), number of fingers in contact."""
    out = {}
    Fm = np.linalg.norm(F_meas, axis=-1)
    out["n_contact_mean"] = float(np.mean(np.sum(Fm > 0.2, axis=1)))
    out["F_meas_sum_mean"] = float(np.mean(Fm.sum(1)))
    if log is None or not len(log["F_cmd"]):
        return out
    Fc = np.asarray(log["F_cmd"])
    Fcn = np.linalg.norm(Fc, axis=-1)
    ph = np.asarray(log["phi"])
    out["F_cmd_sum_mean"] = float(np.mean(Fcn.sum(1)))
    tot = Fcn.sum()
    out["F_cmd_sep_share"] = float(np.sum(Fcn * (ph > sep)) / tot) if tot > 0 else 0.0
    P_, Cc = np.asarray(log["p"]), np.asarray(log["c"])
    Fmz = np.asarray(log["F_meas"])
    fi, fw, net = [], [], []
    for t in range(0, len(Fmz), 2):
        act = np.linalg.norm(Fmz[t], axis=1) > 0.2
        d = IG.decompose(Fmz[t], P_[t], Cc[t], act)
        fi.append(np.linalg.norm(d["Fi"]))
        fw.append(np.linalg.norm(d["Fw"]))
        net.append(d["w"][:3])
    out["F_int_meas_mean"] = float(np.mean(fi))
    out["F_w_meas_mean"] = float(np.mean(fw))
    out["net_force_z_mean"] = float(np.mean([w[2] for w in net]))
    return out
