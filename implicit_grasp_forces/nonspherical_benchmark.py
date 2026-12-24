"""Phase 9: a genuinely free NON-spherical object -- a free cylinder (rod) held by the four fingers under gravity.

Geometry: rod radius 20 mm, length 120 mm, axis along world y, fingers on the rod side (index/middle/ring at
azimuth 180 deg at s = +30 / 0 / -30 mm, thumb opposite). Inertia: solid cylinder (scene._write_object_sdf).
The SAME collision geometry is used by qsim and Drake: a row of radius-20 mm spheres (qsim needs AutoDiff
sphere-sphere distances; core/sim.py's default true cylinder is used only in the 'cyl' robustness cells).
Masses 0.1 / 0.3 / 1.0 kg. Tasks: rotate about the rod axis (y), about world z, about x, both directions
(omega = repo Free 0.29 rad/s, horizon 1 s), and hold (omega 0). Success = the Free rotation test
(not dropped, progress >= 0.5, off-axis <= 10 deg, position error <= 10 mm); hold: not dropped and pos <= 10 mm,
rot <= 10 deg.
Plans: box-DDP from U = 0, 100 iterations, on M_L (kappa 100) and on qsim kappa 3000.
Drake PT cells: A (X_L, F_L), E (X_L, 0), W (X_L, F_w(F_L)), S (X_L, squeeze 10 N), G (X_L, LP alloc),
K (X_3k, F_3k), KL (X_3k, F_L), CR (Q_L), A_cyl (A with the true cylinder in Drake).
../.venv/bin/python nonspherical_benchmark.py [run|analyze]
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

import ig_core as IG
from ig_core import MB, NU, lab

OUT = os.path.join(IG.RES, "nonspherical")
os.makedirs(OUT, exist_ok=True)
ROD = dict(object="rod", rod_radius=0.02, rod_length=0.12, rod_axis="y", rod_grasp_s=[0.03, 0.0, -0.03, 0.0],
           finger_azimuth=np.radians([180.0, 180.0, 180.0, 0.0]).tolist())
TASKS = {"rot_y+": ((0, 1, 0), 1), "rot_y-": ((0, 1, 0), -1), "rot_z+": ((0, 0, 1), 1), "rot_z-": ((0, 0, 1), -1),
         "rot_x+": ((1, 0, 0), 1), "hold": ((0, 0, 1), 0)}
MASSES = (0.1, 0.3, 1.0)
KEEP = ("J_P", "success", "drop_t", "n_contact_mean", "F_meas_sum_mean", "F_int_meas_mean", "F_cmd_sum_mean",
        "F_cmd_sep_share", "peak_tau", "sat_frac", "error")
_P = {}


class RodInstance(MB.Instance):
    def __init__(self, P, name, axis, sign):
        x0 = P.x0
        om = sign * P.cfg["omega_ref"]
        ref = MB.free_ref(x0, axis, om if sign else 0.0, P.cfg["h"] * np.arange(IG.N + 1))
        super().__init__(name, "free", x0, "rotation" if sign else "hold", dict(P.cfg), x0[:NU], ref, axis=axis)
        self._P, self.sign = P, sign

    @property
    def P(self):
        return self._P

    def metrics(self, X):
        if self.sign:
            return super().metrics(X)
        X = np.asarray(X)
        dp = 1e3 * np.linalg.norm(X[:, NU + 4:NU + 7] - self.x0[NU + 4:NU + 7], axis=1)
        import common as Cm
        re = float(np.degrees(np.linalg.norm(Cm.quat_err(X[-1, NU:NU + 4], self.x0[NU:NU + 4]))))
        ok = bool(np.all(np.isfinite(X[-1]))) and dp.max() <= 10.0 and re <= 10.0
        return dict(dropped=bool(dp.max() > 30.0), pos_dev_max_mm=float(dp.max()), rot_err_deg=re, success=ok)


def problem(mass, kappa=100.0):
    key = (mass, kappa)
    if key not in _P:
        cfg = lab.make_cfg("free", "allegro", **ROD, obj_mass=mass, kappa=kappa)
        _P[key] = lab.setup(cfg)
    return _P[key]


def instances():
    out = []
    for m in MASSES:
        P = problem(m)
        for t, (a, s) in TASKS.items():
            out.append(RodInstance(P, f"rod_free_m{m:g}_{t}", np.asarray(a, float), s))
    return out


def _with_P(inst, P):
    return RodInstance(P, inst.name, inst.axis, inst.sign)


def job(name):
    import executor as E
    import force_policies as FP
    import internal_force_intervention as IV
    import crossed_execution as CX
    path = os.path.join(OUT, f"{name}.json")
    if os.path.exists(path):
        return name
    inst = [i for i in instances() if i.name == name][0]
    m = inst.cfg["obj_mass"]
    out = dict(name=name)
    plans = {}
    for tag, kap in (("L", 100.0), ("3k", 3000.0)):
        v = _with_P(inst, problem(m, kap))
        try:
            X, U, info = IG.mpc.box_ddp(v.P.m, v.x0, np.zeros((IG.N, NU)), v.cost(), v.cfg, v.P.q_lim, 100)
        except Exception as ex:      # noqa: BLE001
            out[f"plan_{tag}_error"] = repr(ex)[:200]
            continue
        r = IG.model_plan(v, IG.lname(kap), U=U)
        r["Q"] = IG.MH.commands(X, U)
        plans[tag] = r
        out[f"plan_{tag}"] = dict(CX.plan_metrics(v, r), model_success=bool(v.metrics(r["X"]).get("success")),
                                  J=float(info["costs"][-1]))
    true_s = dict(rod_shape="spheres")
    if "L" in plans:
        rL = plans["L"]
        cells = {"A": (rL["X"], FP.plan(rL["F"]), true_s), "E": (rL["X"], FP.zero(), true_s),
                 "W": (rL["X"], IV.pol_scale(rL["F"], 0.0), true_s), "S": (rL["X"], FP.squeeze(10.0), true_s),
                 "G": (rL["X"], FP.alloc(), true_s), "A_cyl": (rL["X"], FP.plan(rL["F"]), dict(rod_shape="cylinder"))}
        if "3k" in plans:
            r3 = plans["3k"]
            cells["K"] = (r3["X"], FP.plan(r3["F"]), true_s)
            cells["KL"] = (r3["X"], FP.plan(rL["F"]), true_s)
        for c, (X, pol, tr) in cells.items():
            e = E.execute(inst, X, rL["F"], policy=pol, U=rL["U"], true=tr)
            out[c] = {k: e.get(k) for k in KEEP if k in e}
        e = E.execute(inst, executor="CR", Q=rL["Q"], true=true_s)
        out["CR"] = {k: e.get(k) for k in KEEP if k in e}
    IG.dump(path, out)
    return name


def analyze():
    rows = []
    for i in instances():
        p = os.path.join(OUT, f"{i.name}.json")
        if os.path.exists(p):
            rows.append(json.load(open(p)))
    cells = ("A", "E", "W", "S", "G", "K", "KL", "CR", "A_cyl")
    lines, out = [], {}
    for m in MASSES:
        R = [r for r in rows if f"_m{m:g}_" in r["name"]]
        if not R:
            continue
        res = {c: (float(np.mean([bool(r[c].get("success")) for r in R if c in r])),
                   float(np.mean([r[c].get("drop_t") is not None for r in R if c in r])), sum(c in r for r in R))
               for c in cells}
        for t in ("L", "3k"):
            v = [r[f"plan_{t}"] for r in R if f"plan_{t}" in r]
            res[f"plan_{t}"] = {k: float(np.mean([x[k] for x in v])) for k in ("F_tot", "F_int", "F_w", "F_sep", "model_success")}
        out[str(m)] = res
        lines.append(f"== free rod {m} kg ({len(R)} tasks)")
        for t in ("L", "3k"):
            p = res[f"plan_{t}"]
            lines.append(f"   plan {t:2s}: model success {p['model_success']:.2f}, planned sum|F| {p['F_tot']:.1f}, internal "
                         f"{p['F_int']:.1f}, wrench {p['F_w']:.1f}, separated {p['F_sep']:.1f}")
        lines.append("   Drake success / dropped: " + "  ".join(f"{c} {res[c][0]:.2f}/{res[c][1]:.2f}" for c in cells))
        for r in R:
            lines.append(f"     {r['name']:24s} " + " ".join(f"{c}:{'S' if r[c].get('success') else ('d' if r[c].get('drop_t') else '-')}"
                                                        for c in cells if c in r))
    IG.dump(os.path.join(IG.RES, "nonspherical_summary.json"), out)
    open(os.path.join(IG.RES, "nonspherical_summary.txt"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    if (sys.argv[1] if len(sys.argv) > 1 else "run") == "run":
        with Pool(int(os.environ.get("NPROC", "6"))) as p:
            for n in p.imap_unordered(job, [i.name for i in instances()]):
                print("done", n, flush=True)
    analyze()
