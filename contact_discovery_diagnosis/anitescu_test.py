"""Experiment 7b: is force on a separated, tangentially moving fingertip a CQDC (Anitescu) relaxation effect?

Controlled: finger f's tip starts at gap g (IK, azimuth a0), others touching; one qsim step with the absolute
target = IK at the same gap g and azimuth a0 + da (pure tangential relocation of the tip by
dt = da * (r_obj + r_tip)). Measured: force on the object from finger f and object displacement, smoothed
(kappa 100, 3000) and unsmoothed (exact SOCP), mu in {0.5, 1.0}. Prediction of the relaxation:
interaction iff g < mu * dt (the relaxed cone requires separation >= mu x tangential displacement).

  ../.venv/bin/python anitescu_test.py
"""
import numpy as np

import common as C
import ccp
import engine as E
import lab
from common import NU

GAPS = [0.002, 0.005, 0.010, 0.015, 0.020]
DAZ = np.radians([2, 5, 10, 15, 20, 25])


def job(args):
    mu, f = args
    P = C.problem(mu=mu)
    az0 = P.cfg["finger_azimuth"][f]
    R = P.cfg["obj_radius"] + P.cfg["hand_spheres"]["tip"][0][-1]
    rows = []
    for g in GAPS:
        gap = np.where(np.arange(4) == f, g, 0.0)
        q0 = E.grasp(gap)
        x = P.x0.copy()
        x[:NU] = q0
        for da in DAZ:
            q1 = E.grasp(gap, {f: az0 + da})
            u = q1 - q0
            u = np.clip(u, *__import__("mpc").input_bounds(P.cfg, x, *P.q_lim))
            for mode, kw in (("k100", dict(kappa=100.0)), ("k3000", dict(kappa=3000.0)), ("exact", dict(exact=True))):
                try:
                    xn, cl = ccp.step(P.m, x, u, contacts=True, **kw)
                    _, F, _ = lab.finger_contacts(P.cfg, x, cl)
                    Fi = float(np.linalg.norm(F[f]))
                    dobj = 1e3 * float(np.linalg.norm(xn[NU + 4:] - x[NU + 4:]))
                    drot = float(np.degrees(np.linalg.norm(C.quat_err(x[NU:NU + 4], xn[NU:NU + 4]))))
                except RuntimeError:
                    Fi = dobj = drot = np.nan
                # the same step with the finger NOT moving (static at gap g): smoothing floor only
                rows.append(dict(mu=mu, finger=f, gap_mm=1e3 * g, daz_deg=float(np.degrees(da)),
                                 dt_mm=1e3 * float(da * R), mode=mode, F=Fi, dobj_mm=dobj, drot_deg=drot,
                                 clipped=bool(np.any(np.abs(u - (q1 - q0)) > 1e-9))))
    return rows


def main():
    rows = [r for rr in lab.pmap(job, [(mu, f) for mu in (0.5, 1.0) for f in (0, 3)]) for r in rr]
    C.save_json("anitescu_test.json", rows)
    for mu in (0.5, 1.0):
        for f in (0, 3):
            print(f"mu {mu}, finger {C.FINGERS[f]}: force [N] on the object from a tip at gap g moved tangentially by dt "
                  f"in one step (exact SOCP | kappa 3000 | kappa 100); * = g < mu*dt")
            for g in GAPS:
                line = []
                for da in DAZ:
                    rr = {r["mode"]: r for r in rows if r["mu"] == mu and r["finger"] == f and r["gap_mm"] == 1e3 * g
                          and abs(r["daz_deg"] - np.degrees(da)) < 1e-6}
                    star = "*" if 1e3 * g < mu * rr["exact"]["dt_mm"] else " "
                    line.append(f"dt{rr['exact']['dt_mm']:4.1f}{star}{rr['exact']['F']:5.1f}|{rr['k3000']['F']:5.1f}|{rr['k100']['F']:5.1f}")
                print(f"  g {1e3 * g:4.1f} mm: " + "  ".join(line))


if __name__ == "__main__":
    main()
