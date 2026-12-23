"""Experiment 1a: executable oracle demonstrations (scripted release, relocation, recontact) in Drake.

Re-uses the anticipatory_force_redistribution engine's plant, IK and the reactive LP feed-forward controller
(`ffr`: joint PD to the 1 mm-squeezed IK grasp + tau_ff = sum_f J_f^T F_alloc,f over the active fingers;
it held 58/60 scripted relocations there), but with a timeline on the planner's 0.1 s grid and full 1 kHz
logging (engine.py is not modified).

Timeline (s): 0 - 0.4 settle (PD squeeze), 0.4 - 0.8 hold (ffr), t0 = 0.8 = planner start (k = 0).
Relative to t0, released finger f: lift (to `gap_out` outside, same azimuth) over [t_rel, t_rel + 0.1],
traverse at gap_out to azimuth + daz over n_trav planner steps, approach to the 1 mm-squeezed IK at the
new azimuth over 0.1 s; f rejoins the allocation when the approach ends. Other fingers hold. Joint-space
linear interpolation at 1 kHz; n_trav = ceil(max |dq| / 0.16 rad) so that every 0.1 s segment needs
|q_cmd - q| <= 0.8 u_max (planner input bound 0.2 rad).

  ../.venv/bin/python oracle_generation.py            # nominal demos + variants -> trajectories/
"""
import argparse
import itertools

import numpy as np

from common import FINGERS, NU, POS_OK, ROT_OK, TRAJ, quat_err, quat_rot, save_json
import common as C
import engine as E
import lab
import scene
import sim

T0 = E.T_SETTLE + E.T_HOLD          # 0.8 s
H = 0.1


def segments(finger, daz, gap_out, squeeze, t_rel, n_trav=None):
    P = E.problem()
    az = P.cfg["finger_azimuth"][finger]
    others = np.where(np.arange(4) == finger, gap_out, -squeeze)
    q_hold = E.grasp(-squeeze)
    q_lift = E.grasp(others)
    q_out = E.grasp(others, {finger: az + daz})
    q_in = E.grasp(np.where(np.arange(4) == finger, -squeeze, -squeeze), {finger: az + daz})
    sl = slice(4 * finger, 4 * finger + 4)
    if n_trav is None:
        n_trav = max(1, int(np.ceil(np.abs(q_out[sl] - q_lift[sl]).max() / 0.16)))
    times = [t_rel, t_rel + H, t_rel + H + n_trav * H, t_rel + 2 * H + n_trav * H]
    return q_hold, [q_hold[sl], q_lift[sl], q_out[sl], q_in[sl]], times, n_trav


def demo(finger=3, daz=np.radians(25), gap_out=0.010, squeeze=0.001, t_rel=0.2, n_trav=None, T=2.0,
         plant=None, rate=100.0):
    """Run one scripted relocation; returns dict of 1 kHz records + 0.1 s grid samples + metrics."""
    plant = plant or {}
    tr = E.Trial(dict(release=(finger,), plant=plant, ctrl="ffr", squeeze=squeeze))
    S, P = tr.S, tr.P
    q_hold, wps, wt, n_trav = segments(finger, daz, gap_out, squeeze, t_rel, n_trav)
    sl = slice(4 * finger, 4 * finger + 4)
    kp = S["kp"]
    dt = 1e-3
    n = int(round((T0 + T) / dt))
    n_tick = int(round(1000 / rate))
    net = S["plant"].get_net_actuation_output_port()
    R = {k: [] for k in ("t", "x", "v", "q_d", "tau_ff", "gc", "tau_net", "F", "phi", "n", "p_tip", "p_obj",
                         "phase", "active")}
    tau_ff = np.zeros(NU)
    c_ref = quat_ref = None
    sep_run, released_at, back_at = 0, None, None
    stats = dict(dev=0.0, ang=0.0, dropped=False)
    for i in range(n):
        t = i * dt
        r = t - T0
        M = tr.measure()
        if c_ref is None and r >= 0:
            c_ref, quat_ref = M["c"].copy(), M["quat"].copy()
        # released-finger target
        q_d = q_hold.copy()
        phase = "settle" if t < E.T_SETTLE else "hold"
        if r >= wt[0]:
            if r >= wt[-1]:
                q_d[sl] = wps[-1]
                phase = "back"
            else:
                s = int(np.searchsorted(wt, r, side="right")) - 1
                a = (r - wt[s]) / (wt[s + 1] - wt[s])
                q_d[sl] = (1 - a) * wps[s] + a * wps[s + 1]
                phase = ["lift", "traverse", "approach"][s]
        active = [f for f in range(4) if f != finger] if phase in ("lift", "traverse", "approach") \
            else list(range(4))
        if i % n_tick == 0 and t >= E.T_SETTLE:
            Fa, ok, _ = tr.alloc(M, active, E.sf.required_wrench(tr.m, tr.I))
            F_des = np.zeros((4, 3))
            F_des[active] = Fa
            tau_ff = sum(M["geo"][f]["J"].T @ F_des[f] for f in active)
        if phase in ("lift", "traverse", "approach"):
            tau_ff[sl] = 0.0
        tr.des.FixValue(S["pctx"], np.r_[np.clip(q_d, *P.q_lim), np.zeros(NU)])
        tr.act.FixValue(S["pctx"], np.clip(M["gc"] + tau_ff, -tr.effort, tr.effort))
        # records
        geo = M["geo"]
        R["t"].append(t); R["x"].append(M["x"]); R["v"].append(M["v"]); R["q_d"].append(np.clip(q_d, *P.q_lim))
        R["tau_ff"].append(tau_ff.copy()); R["gc"].append(M["gc"]); R["tau_net"].append(net.Eval(S["pctx"]).copy())
        R["F"].append(M["F"]); R["phi"].append([g["phi"] for g in geo]); R["n"].append([g["n"] for g in geo])
        R["p_tip"].append([g["p"] for g in geo])
        Rm = quat_rot(M["quat"])
        R["p_obj"].append([Rm.T @ (g["p"] - M["c"]) for g in geo])
        R["phase"].append(phase); R["active"].append([f in active for f in range(4)])
        if r >= 0:
            stats["dev"] = max(stats["dev"], float(np.linalg.norm(M["c"] - c_ref)))
            stats["ang"] = max(stats["ang"], float(np.linalg.norm(quat_err(quat_ref, M["quat"]))))
            if c_ref[2] - M["c"][2] > E.DROP_Z or stats["dev"] > 0.05:
                stats["dropped"] = True
                break
            fn, ph = np.linalg.norm(M["F"][finger]), geo[finger]["phi"]
            if r >= wt[0] and released_at is None:
                sep_run = sep_run + 1 if (fn < 0.05 and ph > 1e-3) else 0
                if sep_run >= 50:
                    released_at = r - 0.049
            if phase == "back" and back_at is None and fn > C.F_LOAD:
                back_at = r
        S["sim"].AdvanceTo(t + dt)
    R = {k: np.array(v) for k, v in R.items()}
    # end-state contact location of the relocated finger (object frame azimuth)
    p_end = R["p_obj"][-1][finger]
    p_start = R["p_obj"][int(round(T0 / dt))][finger]
    dang = float(np.degrees(np.arctan2(p_end[1], p_end[0]) - np.arctan2(p_start[1], p_start[0])))
    dang = (dang + 180) % 360 - 180
    fn_end = float(np.linalg.norm(R["F"][-1][finger]))
    pos_end = float(np.linalg.norm(R["x"][-1][NU + 4:] - R["x"][int(round(T0 / dt))][NU + 4:]))
    ang_end = float(np.linalg.norm(quat_err(R["x"][int(round(T0 / dt))][NU:NU + 4], R["x"][-1][NU:NU + 4])))
    held = (not stats["dropped"]) and pos_end <= POS_OK and ang_end <= ROT_OK
    success = held and released_at is not None and back_at is not None and fn_end > C.F_LOAD
    i0 = int(round(T0 / dt))
    grid = i0 + np.arange(int(round(T / H)) + 1) * int(round(H / dt))
    grid = grid[grid < len(R["t"])]
    q_cmd = R["q_d"] + R["tau_ff"] / kp       # Drake -> qsim virtual target (see common.py)
    meta = dict(finger=finger, daz=float(daz), gap_out=gap_out, squeeze=squeeze, t_rel=t_rel, n_trav=n_trav,
                T=T, plant=plant, waypoint_times=wt, held=held, success=success, released_at=released_at,
                recontact_at=back_at, dropped=stats["dropped"], dev_max=stats["dev"], ang_max=stats["ang"],
                pos_end=pos_end, ang_end=ang_end, contact_shift_deg=dang, fn_end=fn_end, kp=kp)
    return dict(R=R, q_cmd=q_cmd, grid=grid, meta=meta)


def save(d, name):
    R = d["R"]
    np.savez_compressed(f"{TRAJ}/{name}.npz", **{f"R_{k}": v for k, v in R.items()}, q_cmd=d["q_cmd"],
                        grid=d["grid"], meta=np.array(d["meta"], dtype=object))


def name_of(finger, daz_deg, t_rel, gap_mm):
    return f"demo_{FINGERS[finger]}_d{daz_deg:+.0f}_t{int(round(1e3 * t_rel))}_g{gap_mm:.0f}"


def job(args):
    finger, daz_deg, t_rel, gap_mm = args
    d = demo(finger, np.radians(daz_deg), gap_mm * 1e-3, t_rel=t_rel)
    nm = name_of(finger, daz_deg, t_rel, gap_mm)
    save(d, nm)
    m = dict(d["meta"], name=nm)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    jobs = [(f, 25, 0.2, 10) for f in range(4)]                       # nominal (Task A)
    if not a.quick:
        jobs += [(f, d, 0.2, 10) for f in range(4) for d in (-25, 15, 35)]   # destinations (Exp 3H)
        jobs += [(f, 25, tr, 10) for f in range(4) for tr in (0.1, 0.3, 0.4)]  # release timing (Exp 3G)
        jobs += [(f, 25, 0.2, g) for f in range(4) for g in (5, 20)]          # lift amplitude (Exp 5)
    rows = lab.pmap(job, jobs)
    for m in rows:
        print(f"{m['name']:32s} success {m['success']!s:5s} held {m['held']!s:5s} release@{m['released_at']} "
              f"back@{m['recontact_at']} dev {1e3 * m['dev_max']:.2f} mm ang {np.degrees(m['ang_max']):.2f} deg "
              f"shift {m['contact_shift_deg']:+.1f} deg Fend {m['fn_end']:.2f} N n_trav {m['n_trav']}")
    save_json("oracle_demos.json", rows)


if __name__ == "__main__":
    main()
