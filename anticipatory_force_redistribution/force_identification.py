"""Experiment A: identify the contact-force response of the existing robot-controller-contact system.

From a settled 4-finger grasp of the free sphere (engine.py: 0.4 s PD squeeze, then 0.4 s in the
controller under test), a commanded force input starts at t_p + 50 ms:
  internal   all four normal forces along a zero-net-force pattern alpha (LP), amplitude +-1.5 N (min grasp force 4 N)
  single     thumb normal force +1.5 N (unbalanced: the object accelerates, impedance loop responds)
  tangential index finger vertical tangential force +1 N
  ramps      internal, 20 ms and 100 ms ramps                       (held out)
  seq        internal, random steps every 40 ms, two seeds           (held out)
  qstep      PD hold: thumb joint target 0.5 mm deeper               (position-commanded force)
Controllers: gc (torque-mode force control, allocation at 100 Hz, force feedback kf) and pd (joint PD
squeeze, force fed forward open loop as J^T dF).
Conditions: base (effort 10 N m, 1 kg, mu 1, 3e4 N/m, 100 Hz, kf 0.5) and one-at-a-time variations.

Fits on the training steps (mean normalised response of the four fingers):
  FOPDT  y = K (1 - exp(-(t - d)/tau)),  SOPDT  K, omega_n, zeta, d.
Validation: the fitted model driven by the commanded held-out inputs vs the measured response (VAF).

  ../.venv/bin/python force_identification.py run      # ~1 min on 14 workers
  ../.venv/bin/python force_identification.py report
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import cont2discrete, lfilter

import engine as E

OUT = os.path.join(HERE, "results", "ident")
os.makedirs(OUT, exist_ok=True)
T0 = 0.0495        # input start after t_p (just before the 100 Hz tick at t_p + 50 ms)
TW = 0.35          # analysis window after t_p

CONDITIONS = {
    "base": dict(),
    "rate1k": dict(rate=1000.0),
    "kf0": dict(kf=0.0),
    "kf2": dict(kf=2.0),
    "effort0.7": dict(plant=dict(effort_limit=0.7)),
    "mass0.25": dict(plant=dict(obj_mass_scale=0.25)),
    "mu0.5": dict(plant=dict(mu=0.5)),
    "k1e4": dict(plant=dict(contact_stiffness=1e4)),
    "lag20ms": dict(act_lag=0.02),
    "delay10ms": dict(act_delay=0.01),
    "pd": dict(ctrl="pd"),
    "pd_effort0.7": dict(ctrl="pd", plant=dict(effort_limit=0.7)),
}

INPUTS = {   # name: (ident dict, role)
    "null": (dict(kind="internal", shape="step", amp=0.0), "null"),
    "int+2": (dict(kind="internal", shape="step", amp=1.5), "train"),
    "int-2": (dict(kind="internal", shape="step", amp=-1.5), "train"),
    "single+2": (dict(kind="single", finger=3, shape="step", amp=1.5), "coupling"),
    "tang+1": (dict(kind="tangential", finger=0, shape="step", amp=1.0), "coupling"),
    "ramp20": (dict(kind="internal", shape="ramp", amp=1.5, T_ramp=0.02), "test"),
    "ramp100": (dict(kind="internal", shape="ramp", amp=1.5, T_ramp=0.1), "test"),
    "seq0": (dict(kind="internal", shape="seq", amp=1.5, hold=0.04, seed=0), "test"),
    "seq1": (dict(kind="internal", shape="seq", amp=1.5, hold=0.04, seed=1), "test"),
}
PD_INPUTS = {"qstep": (dict(kind="qstep", finger=3, shape="step", amp=1.0, dq=0.0005), "train_q")}


def jobs():
    out = []
    for cn, cs in CONDITIONS.items():
        inputs = dict(INPUTS)
        if cs.get("ctrl") == "pd":
            inputs.update(PD_INPUTS)
        for iname, (idp, role) in inputs.items():
            idp = dict(idp, t0=T0)
            spec = dict(release=(), sched="react", T_prep=0.0, T_end=E.T_SETTLE + E.T_HOLD + TW,
                        log=True, ident=idp, f_min=4.0)   # 4 N floor keeps +-1.5 N steps unilateral-safe
            spec.update({k: v for k, v in cs.items()})
            out.append(dict(cond=cn, input=iname, role=role, spec=spec))
    return out


def _run(job):
    r = E.run_trial(job["spec"])
    if "error" in r:
        return dict(job, error=r["error"], tb=r.get("tb"))
    lg = r.pop("log")
    t = np.array(lg["t"])
    t_p = E.T_SETTLE + E.T_HOLD
    k = t >= t_p - 1e-9
    F = np.array(lg["F"])[k]
    phi = np.array(lg["phi"])[k]
    vo = np.array(lg["vo"])[k]
    u = np.array(lg["u"]) if lg.get("u") else np.zeros(k.sum())
    return dict(cond=job["cond"], input=job["input"], role=job["role"], t=(t[k] - t_p).tolist(),
                F=F.tolist(), phi=phi.tolist(), vo=vo.tolist(), u=u.tolist(),
                dropped=r["dropped"], sat_frac=r["sat_frac"], slip=r["slip_dist"], id_pat=r.get("id_pat"),
                spec={kk: vv for kk, vv in job["spec"].items() if kk != "ident"}, ident=job["spec"]["ident"])


# ------------------------------------------------------------------ analysis
def normal_forces(row):
    """Per-finger normal force (N, 4) using the pre-input mean force direction as the normal. If the
    condition's zero-input run is attached (row["_null"]), its force history is subtracted first (the
    simulation is deterministic, so this removes the drift of the hold itself) and the pre-input level
    is added back."""
    F = np.array(row["F"])
    t = np.array(row["t"])
    if row.get("_null") is not None:
        F0 = np.array(row["_null"]["F"])
        n = min(len(F), len(F0))
        F = F[:n] - F0[:n] + F0[:n][t[:n] < T0].mean(0)
        t = t[:n]
    pre = t < T0
    nrm = F[pre].mean(0)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    return np.einsum("tfk,fk->tf", F, nrm), nrm


def pattern_normal(row):
    """Commanded normal-force change per unit u, per finger (alpha_c = pattern_c . n_c)."""
    _, nrm = normal_forces(row)
    pat = np.array(row["id_pat"])
    return np.einsum("fk,fk->f", pat, nrm)


def fopdt(p, t):
    K, tau, d = p
    s = np.clip(t - d, 0, None)
    return K * (1 - np.exp(-s / max(tau, 1e-5)))


def sopdt(p, t):
    K, wn, z, d = p
    s = np.clip(t - d, 0, None)
    if z < 1:
        wd = wn * np.sqrt(1 - z * z)
        y = 1 - np.exp(-z * wn * s) * (np.cos(wd * s) + z / np.sqrt(1 - z * z) * np.sin(wd * s))
    else:
        r1 = -wn * (z - np.sqrt(z * z - 1)); r2 = -wn * (z + np.sqrt(z * z - 1))
        y = 1 - (r2 * np.exp(r1 * s) - r1 * np.exp(r2 * s)) / (r2 - r1 + 1e-12)
    return K * y


def step_metrics(t, y, K):
    """rise 10-90 %, 5 % settling, overshoot relative to the final value K."""
    if abs(K) < 1e-6:
        return dict(rise=np.nan, settle=np.nan, overshoot=np.nan)
    yn = y / K
    try:
        t10 = t[np.argmax(yn >= 0.1)]; t90 = t[np.argmax(yn >= 0.9)]
        rise = t90 - t10 if yn.max() >= 0.9 else np.nan
    except Exception:
        rise = np.nan
    out = np.abs(yn - 1) > 0.05
    settle = t[np.where(out)[0][-1]] if out.any() else 0.0
    return dict(rise=float(rise), settle=float(settle), overshoot=float(max(0.0, yn.max() - 1)))


def _train_data(rows):
    """Per training step and finger with |alpha_c| >= 0.3: response dN_c(t) / (alpha_c amp)."""
    ys, ts = [], None
    for r in rows:
        if r["role"] != "train":
            continue
        N, _ = normal_forces(r)
        t = np.array(r["t"])
        al = pattern_normal(r)
        amp = r["ident"]["amp"]
        pre = N[t < T0].mean(0)
        m = t >= T0
        ts = t[m] - T0
        for c in range(4):
            if abs(al[c]) >= 0.3:
                ys.append((N[m, c] - pre[c]) / (al[c] * amp))
    return ts, np.array(ys)


def fit_condition(rows):
    """Shared dynamics, per-curve gain: FOPDT (tau, d) and SOPDT (wn, zeta, d) fitted jointly to every
    finger's normalised response to the internal steps."""
    ts, Y = _train_data(rows)
    nC = len(Y)
    K0 = np.clip(Y[:, -50:].mean(1), -4.9, 4.9)

    def r1(p):
        return np.concatenate([fopdt([p[2 + k], p[0], p[1]], ts) - Y[k] for k in range(nC)])

    p1 = least_squares(r1, np.r_[0.003, 0.001, K0], bounds=(np.r_[1e-4, 0, -5 * np.ones(nC)],
                                                           np.r_[0.5, 0.05, 5 * np.ones(nC)])).x
    best = None
    for wn0 in (100, 300, 1000):
        for z0 in (0.2, 0.7, 1.2):
            def r2(p):
                return np.concatenate([sopdt([p[3 + k], p[0], p[1], p[2]], ts) - Y[k] for k in range(nC)])
            r = least_squares(r2, np.r_[wn0, z0, 0.001, K0], bounds=(np.r_[10, 0.02, 0, -5 * np.ones(nC)],
                                                                    np.r_[5000, 5, 0.05, 5 * np.ones(nC)]))
            if best is None or r.cost < best.cost:
                best = r
    p2 = best.x
    Kc = p2[3:]
    yn = (Y / Kc[:, None]).mean(0)                    # mean response normalised by each curve's gain
    met = step_metrics(ts, yn, 1.0)
    wn, z, d = p2[:3]
    w = np.logspace(0, 4.5, 4000)
    H = np.abs(wn ** 2 / (-(w ** 2) + 2j * z * wn * w + wn ** 2))
    bw = float(w[np.argmax(H < 1 / np.sqrt(2))] / (2 * np.pi))
    tot = np.var(Y)
    vaf1 = 1 - np.var(r1(p1)) / tot
    vaf2 = 1 - np.var(best.fun) / tot
    return dict(K=float(np.median(Kc)), K_curves=Kc.tolist(),
                fopdt=dict(K=1.0, tau=p1[0], d=p1[1], vaf_train=vaf1),
                sopdt=dict(K=1.0, wn=wn, zeta=z, d=d, vaf_train=vaf2), bw_hz=bw, **met,
                t=ts.tolist(), y=yn.tolist())


def finger_gains(rows):
    """Steady-state gain per finger from the training steps (dN_c / (alpha_c amp))."""
    g = np.full(4, np.nan)
    acc = [[] for _ in range(4)]
    for r in rows:
        if r["role"] != "train":
            continue
        N, _ = normal_forces(r)
        t = np.array(r["t"])
        al = pattern_normal(r)
        pre = N[t < T0].mean(0)
        post = N[t > t[-1] - 0.05].mean(0)
        for c in range(4):
            if abs(al[c]) >= 0.3:
                acc[c].append((post[c] - pre[c]) / (al[c] * r["ident"]["amp"]))
    for c in range(4):
        if acc[c]:
            g[c] = np.mean(acc[c])
    return np.where(np.isnan(g), np.nanmedian(g), g)


def simulate(model, params, u, dt=1e-3):
    """Response of a fitted model to an arbitrary command u (per unit) sampled at dt."""
    if model == "fopdt":
        K, tau, d = params["K"], params["tau"], params["d"]
        num, den = [K], [tau, 1]
    else:
        K, wn, z, d = params["K"], params["wn"], params["zeta"], params["d"]
        num, den = [K * wn ** 2], [1, 2 * z * wn, wn ** 2]
    b, a, _ = cont2discrete((num, den), dt, method="zoh")
    nd = int(round(d / dt))
    ud = np.r_[np.zeros(nd), u][:len(u)]
    return lfilter(b.ravel(), a, ud)


def validate(rows, fit):
    out = {}
    gain = finger_gains(rows)
    for r in rows:
        if r["role"] != "test":
            continue
        N, _ = normal_forces(r)
        t = np.array(r["t"])
        al = pattern_normal(r)
        pre = N[t < T0].mean(0)
        u = np.array(r["u"])
        meas = (N - pre)                               # (T, 4)
        res = {}
        for model in ("fopdt", "sopdt"):
            pred = np.outer(simulate(model, fit[model], u), al * gain)
            err = meas - pred
            res[model] = dict(vaf=float(1 - err.var() / meas.var()), rmse=float(np.sqrt((err ** 2).mean())))
        # static (instantaneous) model: N = K u
        pred0 = np.outer(u, al * gain)
        res["static"] = dict(vaf=float(1 - (meas - pred0).var() / meas.var()),
                             rmse=float(np.sqrt(((meas - pred0) ** 2).mean())))
        out[r["input"]] = res
    return out


def coupling(rows):
    """Single-finger and tangential steps: response of the commanded finger vs the others, and the
    object acceleration."""
    out = {}
    for r in rows:
        if r["role"] != "coupling":
            continue
        N, _ = normal_forces(r)
        t = np.array(r["t"])
        pre = N[t < T0].mean(0)
        post = N[(t > T0 + 0.15) & (t < T0 + 0.25)].mean(0)
        F = np.array(r["F"])
        dF = F[(t > T0 + 0.15) & (t < T0 + 0.25)].mean(0) - F[t < T0].mean(0)
        vo = np.array(r["vo"])
        a = np.gradient(vo, 1e-3, axis=0)
        out[r["input"]] = dict(dN=(post - pre).tolist(), dF_norm=np.linalg.norm(dF, axis=1).tolist(),
                               peak_obj_acc=float(np.linalg.norm(a[t >= T0], axis=1).max()),
                               peak_obj_v=float(np.linalg.norm(vo[t >= T0], axis=1).max()),
                               slip=r["slip"], dropped=r["dropped"])
    return out


def qstep_fit(rows):
    for r in rows:
        if r["input"] != "qstep":
            continue
        N, _ = normal_forces(r)
        t = np.array(r["t"])
        pre = N[t < T0].mean(0)
        m = t >= T0
        y = N[m, 3] - pre[3]
        ts = t[m] - T0
        K = float(y[-50:].mean())
        p = least_squares(lambda p: fopdt(p, ts) - y, [K, 0.005, 0.0], bounds=([-50, 1e-4, 0], [50, 0.5, 0.05])).x
        return dict(dN_thumb=K, dN_others=(N[m][-50:].mean(0) - pre).tolist(), tau=p[1], d=p[2],
                    **step_metrics(ts, y, K), stiffness_N_per_mm=K / 0.5)
    return None


def cmd_run(a):
    js = jobs()
    rows = E.pool(_run, js, a.workers)
    errs = [r for r in rows if "error" in r]
    for r in errs:
        print("ERROR", r["cond"], r["input"], r["error"])
    json.dump(rows, open(os.path.join(OUT, "raw.json"), "w"))
    print(f"{len(rows)} runs, {len(errs)} errors -> {OUT}/raw.json")
    cmd_report(a)


def cmd_report(a):
    rows = [r for r in json.load(open(os.path.join(OUT, "raw.json"))) if "error" not in r]
    by = {}
    for r in rows:
        by.setdefault(r["cond"], []).append(r)
    summary = {}
    lines = ["cond         K     tau_fo[ms] d[ms]  wn[rad/s] zeta  rise[ms] settle5%[ms] overshoot bw[Hz]"
             "  VAF(test) fopdt/sopdt/static  coupling: thumb+2N -> others dN, obj acc"]
    for cn, rs in by.items():
        if any(r["dropped"] for r in rs if r["input"] == "null"):
            summary[cn] = dict(unstable=True, drop_t_ms=len(rs[0]["t"]))
            lines.append(f"{cn:12s} UNSTABLE: the zero-input hold itself drops the ball "
                         f"({len(rs[0]['t'])} ms after t_p); no fit")
            continue
        null = [r for r in rs if r["input"] == "null"]
        for r in rs:
            r["_null"] = null[0] if null else None
            n = min(len(r["t"]), len(null[0]["t"])) if null else len(r["t"])
            r["t"], r["u"] = r["t"][:n], r["u"][:n]
        fit = fit_condition(rs)
        val = validate(rs, fit)
        fit["finger_gains"] = finger_gains(rs).tolist()
        cp = coupling(rs)
        qs = qstep_fit(rs)
        summary[cn] = dict(fit={k: v for k, v in fit.items() if k not in ("t", "y")}, curve=dict(t=fit["t"], y=fit["y"]),
                           validation=val, coupling=cp, qstep=qs,
                           any_drop=any(r["dropped"] for r in rs), sat_max=max(r["sat_frac"] for r in rs))
        v = [np.mean([val[k][m]["vaf"] for k in val]) for m in ("fopdt", "sopdt", "static")]
        s1 = cp.get("single+2", {})
        lines.append(f"{cn:12s} {np.mean(fit['finger_gains']):5.2f}  {1e3 * fit['fopdt']['tau']:6.1f}  {1e3 * fit['fopdt']['d']:5.1f}  "
                     f"{fit['sopdt']['wn']:8.0f} {fit['sopdt']['zeta']:5.2f}  {1e3 * fit['rise']:6.1f}   "
                     f"{1e3 * fit['settle']:6.1f}      {fit['overshoot']:5.2f}   {fit['bw_hz']:6.1f}   "
                     f"{v[0]:.3f}/{v[1]:.3f}/{v[2]:.3f}   "
                     f"{np.round(s1.get('dN', [np.nan] * 4), 2).tolist()} {s1.get('peak_obj_acc', np.nan):.2f} m/s^2"
                     + (f"   qstep: {qs['dN_thumb']:.2f} N per 0.5 mm, tau {1e3 * qs['tau']:.1f} ms" if qs else "")
                     + ("  DROP" if summary[cn]["any_drop"] else ""))
    json.dump(summary, open(os.path.join(OUT, "fits.json"), "w"), indent=1, default=float)
    txt = "\n".join(lines)
    open(os.path.join(OUT, "ident_log.txt"), "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)
