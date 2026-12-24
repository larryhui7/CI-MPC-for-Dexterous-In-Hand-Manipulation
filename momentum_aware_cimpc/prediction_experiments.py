"""Phase 2 (Gate 1) and Phase 3/4 (Gate 2): matched-state prediction experiments.

Matched pairs: identical object configuration, hand configuration, commanded joints and static contact geometry
(one settled Drake grasp per condition), different initial object velocities nu0. Drake then holds the command
for T = 1 s (joint PD + gravity compensation, no force feed-forward: model-independent execution).
A configuration-only model (CQDC) gives the SAME prediction for every nu0 of a pair (Proposition 1), so the
Drake divergence between twins is exactly the part of the motion CQDC cannot represent.

For every trial the planning models predict the same 1 s with the same command from the same state:
  cqdc         original (kappa 100, h 0.1; RotZ planner damper = repo hinge_damping 0.5)
  cqdc_b       RotZ: CQDC with its damper matched to the physical hinge damping (ums = Kp h / b_phys)
  cqdc_x       CQDC exact SOCP
  mcqdc        momentum-augmented, kappa 100, h 0.1, physical damping
  mcqdc_x      momentum-augmented, exact SOCP, h 0.1
  mcqdc_h05 / mcqdc_h025   kappa 100 at h = 0.05 / 0.025 (same physical horizon)
  exp          Gamma = exp(-M^-1 D h) (exact free decay), kappa 100, h 0.1

Commands:
  run pairs        (all systems / conditions; resumable: results/pairs/<hash>.json)
  run sweeps       (targeted one-factor sweeps on nominal conditions)
  analyze          tables -> results/pairs_summary.json, results/pairs_rows.csv
"""
import os
import sys
import time
import traceback

import numpy as np

import common as C
import momentum_dynamics as MD

NU = C.NU
OUT = os.path.join(C.RESULTS, "pairs")
os.makedirs(OUT, exist_ok=True)
T = 1.0
CHECK_T = (0.1, 0.2, 0.5, 1.0)

NU0_ROTZ = [0.0, 1.0, -1.0, 3.0, 10.0]
NU0_FREE = {"zero": [0, 0, 0, 0, 0, 0], "wz+1": [0, 0, 1, 0, 0, 0], "wz-1": [0, 0, -1, 0, 0, 0],
            "wz+3": [0, 0, 3, 0, 0, 0], "wz-3": [0, 0, -3, 0, 0, 0], "wx+1": [1, 0, 0, 0, 0, 0],
            "wy+1": [0, 1, 0, 0, 0, 0], "wc+2": list(np.r_[np.ones(3) / np.sqrt(3) * 2, 0, 0, 0]),
            "vx+.05": [0, 0, 0, 0.05, 0, 0], "vz+.05": [0, 0, 0, 0, 0, 0.05],
            "wz1+vx.05": [0, 0, 1, 0.05, 0, 0], "wz+10": [0, 0, 10, 0, 0, 0]}
CONTACTS_ROTZ = {"none": (), "single": (0,), "two": (1, 3), "four_loose": (0, 1, 2, 3), "four_firm": (0, 1, 2, 3)}
FINGERS_OF = {**CONTACTS_ROTZ, "sup_none": (), "sup_touch": (0, 1, 2, 3), "sup_loose": (0, 1, 2, 3),
              "sup_nom": (0, 1, 2, 3)}
GAPS = {"sup_none": 0.0, "sup_touch": 0.0, "sup_loose": -0.0005, "sup_nom": -0.0015, "none": -0.001, "single": -0.001, "two": -0.001, "four_loose": -0.0005, "four_firm": -0.002,
        "free_loose": -0.0005, "free_nom": -0.0015, "free_firm": -0.003}


# ----------------------------------------------------------------------------- model zoo
def models_for(P, system, phys):
    h0 = 0.1
    damp = phys.get("hinge_damping", P.cfg["hinge_damping"]) if not C.is_free(system) else ("beta", phys.get("beta", 0.0))
    ks = dict(inertia_scale=phys.get("inertia_scale", 1.0)) if not C.is_free(system) else {}
    out = dict(cqdc=MD.Model(P, system, "cqdc", h=h0),
               cqdc_x=MD.Model(P, system, "cqdc", h=h0, exact=True),
               mcqdc=MD.Model(P, system, "mcqdc", damping=damp, h=h0, **ks),
               mcqdc_x=MD.Model(P, system, "mcqdc", damping=damp, h=h0, exact=True, **ks),
               mcqdc_h05=MD.Model(P, system, "mcqdc", damping=damp, h=0.05, **ks),
               mcqdc_h025=MD.Model(P, system, "mcqdc", damping=damp, h=0.025, **ks),
               exp=MD.Model(P, system, "exp", damping=damp, h=h0, **ks))
    if not C.is_free(system):
        out["cqdc_b"] = MD.Model(P, system, "cqdc", h=h0, b_cfg=damp)
    return out


def finger_forces(model, x, q_cmd):
    """Per-finger |force| [N] on the object in the model's step from x."""
    _, _, _, cl = model.step(x, None, grad=True, contacts=True, q_cmd=q_cmd)
    import ccp
    F = np.zeros(4)
    for link, d in ccp.per_body([c for c in cl if c["phi"] < 0.025]).items():
        f = C.scene.LINK_INFO.get(link, (None,))[0]
        if f is not None:
            F[f] += np.linalg.norm(d["f"])
    return F


def disp_series(system, X, x_ref):
    rot, tr = [], []
    for x in X:
        r, t = C.obj_disp(system, x, x_ref)
        rot.append(r)
        tr.append(t)
    return np.array(rot), np.array(tr)


# ----------------------------------------------------------------------------- one condition (settle + all nu0)
def condition(spec):
    path = os.path.join(OUT, C.hashed(spec) + ".json")
    if os.path.exists(path):
        return path
    t0 = time.time()
    system, cfg_over, phys, contact = spec["system"], spec["cfg"], spec["phys"], spec["contact"]
    try:
        P = C.problem(system, **cfg_over)
        true = {k: v for k, v in phys.items() if k in ("hinge_damping", "inertia_scale", "mu", "contact_stiffness",
                                                     "kp_scale")}
        if "beta" in phys and phys["beta"] > 0:
            m, I = C.object_inertia(P)
            true["object_damping"] = (phys["beta"] * I[0], phys["beta"] * m)
        if C.is_free(system) and not np.allclose(C.object_inertia(P)[1], C.object_inertia(P)[1][0]) and "beta" in phys \
                and phys["beta"] > 0:
            raise ValueError("isotropic Drake damping vs anisotropic inertia: not proportional")
        gap = GAPS[contact]
        xg = C.grasp_state(P, gap)
        q_cmd = xg[:NU].copy()
        x_start = P.x0.copy()
        fingers = FINGERS_OF.get(contact, (0, 1, 2, 3))
        openf = [f for f in range(4) if f not in fingers]
        if openf:
            q_cmd = C.open_hand(q_cmd, openf, 0.6)
            x_start[:NU] = C.open_hand(x_start[:NU], openf, 0.6)
        rig = C.DrakeRig(P, true)
        xs, resid = C.settle(rig, x_start, q_cmd, T=0.8 if C.is_free(system) else 0.4)
        rig.set_state(xs, np.zeros(C.n_vo(system)))
        F0, _, _ = C.sim.contacts(rig.S, P.cfg, xs)
        preload = float(np.linalg.norm(F0, axis=1).sum())
        held0 = True
        if C.is_free(system):   # supported: still on the pad (<= 10 mm), free: still in hand
            held0 = bool(np.linalg.norm(xs[NU + 4:NU + 7] - P.x0[NU + 4:NU + 7]) < 0.01)
        zoo = models_for(P, system, phys)
        nus = spec["nus"]
        trials = {}
        for name, nu0 in nus.items():
            rig.set_state(xs, nu0)
            d = rig.run(lambda t: q_cmd, T, log_dt=0.002)
            t_log = d["t"]
            rot, tr = disp_series(system, d["x"], xs)
            nn = np.linalg.norm(d["nu"], axis=1)
            n0 = np.linalg.norm(nu0)
            # momentum persistence: first time |nu| < |nu0| / e (2 ms resolution)
            t_e = float(t_log[np.argmax(nn < n0 / np.e)]) if n0 > 0 and np.any(nn < n0 / np.e) else (np.nan if n0 == 0 else T)
            Fm = np.linalg.norm(d["F"], axis=2)                     # (n, 4)
            loaded0 = np.linalg.norm(F0, axis=1) > 0.5
            lost = [int(np.any(Fm[:, f] < 0.05)) if loaded0[f] else 0 for f in range(4)]
            dropped = bool(C.is_free(system) and np.max(np.linalg.norm(tr, axis=1)) > 0.03)
            idx = [int(np.argmin(np.abs(t_log - tc))) for tc in CHECK_T]
            tri = dict(nu0=list(map(float, nu0)), t_e=t_e, KE0=float(d["KE"][0]), KE=[float(d["KE"][i]) for i in idx],
                       nu_norm=[float(nn[i]) for i in idx], rot=[rot[i].tolist() for i in idx],
                       tr=[tr[i].tolist() for i in idx], lost=lost, dropped=dropped,
                       slip_mean=float(np.nanmean(d["slip"])), Fn_mean=Fm.mean(0).tolist(),
                       nu_traj=d["nu"][::5].tolist(), rot_traj=rot[::5].tolist(), tr_traj=tr[::5].tolist(),
                       pred={})
            xa = MD.augment(P, system, xs, nu0)
            for mn, md in zoo.items():
                K = int(round(T / md.h))
                try:
                    X = md.rollout_cmd(xa, [q_cmd] * K)
                    pr, pt = disp_series(system, X, xs)
                    ii = [int(round(tc / md.h)) for tc in CHECK_T]
                    Fp = finger_forces(md, xa, q_cmd)
                    tri["pred"][mn] = dict(rot=[pr[i].tolist() for i in ii], tr=[pt[i].tolist() for i in ii],
                                           nu1=X[1, md.nq:].tolist(), F1=Fp.tolist(), fail=False)
                except RuntimeError as ex:
                    tri["pred"][mn] = dict(fail=True, err=str(ex)[:120])
            trials[name] = tri
        res = dict(spec=spec, preload=preload, held0=held0, resid_speed=resid, F0=F0.tolist(), trials=trials,
                   wall=time.time() - t0)
    except Exception as ex:  # noqa: BLE001
        res = dict(spec=spec, error=repr(ex)[:300], tb=traceback.format_exc()[-1500:], wall=time.time() - t0)
    C.save_json(path, res)
    return path


# ----------------------------------------------------------------------------- experiment grids
def pair_specs():
    specs = []
    nus_r = {f"w{w:+g}": [w] for w in NU0_ROTZ}
    for system in ("rotz", "rotz_rod"):
        for b in (0.5, 0.05, 5e-3, 5e-4, 5e-5):
            for contact in CONTACTS_ROTZ:
                specs.append(dict(system=system, cfg={}, phys=dict(hinge_damping=b), contact=contact, nus=nus_r,
                                  set="pairs"))
    for mass in (1.0, 0.3):
        for beta in (0.0, 1.0, 10.0):
            for g in ("free_loose", "free_nom", "free_firm"):
                specs.append(dict(system="free", cfg={} if mass == 1.0 else dict(obj_mass=mass),
                                  phys=dict(beta=beta), contact=g, nus=NU0_FREE, set="pairs"))
    for g in ("free_loose", "free_nom", "free_firm"):
        specs.append(dict(system="free_rod", cfg={}, phys=dict(beta=0.0), contact=g, nus=NU0_FREE, set="pairs"))
    for g in ("sup_none", "sup_touch", "sup_loose", "sup_nom"):        # Jiang et al.'s supported "Free" sphere
        for beta in (0.0, 1.0):
            specs.append(dict(system="supported", cfg={}, phys=dict(beta=beta), contact=g, nus=NU0_FREE, set="pairs"))
    return specs


def sweep_specs():
    """One-factor sweeps around nominal conditions (Phase 2 list): friction, contact stiffness, joint stiffness
    (planner and plant together), preload (above), inertia (hinge), damping (above), initial speed."""
    specs = []
    nus_f = {k: NU0_FREE[k] for k in ("zero", "wz+1", "wz+3", "wx+1", "vx+.05")}
    for mu in (0.5, 1.5):
        specs.append(dict(system="free", cfg=dict(mu=mu), phys=dict(beta=0.0, mu=mu), contact="free_nom",
                          nus=nus_f, set="sweep_mu"))
    for k in (1e4, 1e5):
        specs.append(dict(system="free", cfg={}, phys=dict(beta=0.0, contact_stiffness=k), contact="free_nom",
                          nus=nus_f, set="sweep_kc"))
    for kp in (50.0, 200.0):
        specs.append(dict(system="free", cfg=dict(Kp=kp), phys=dict(beta=0.0), contact="free_nom", nus=nus_f,
                          set="sweep_kp"))
    nus_r = {f"w{w:+g}": [w] for w in (0.0, 1.0, 3.0, 10.0, 30.0)}
    for kj in (10.0, 100.0):
        for b in (0.5, 5e-3, 5e-4):
            for contact in ("none", "single", "four_loose"):
                specs.append(dict(system="rotz", cfg={}, phys=dict(hinge_damping=b, inertia_scale=kj),
                                  contact=contact, nus=nus_r, set="sweep_inertia"))
    for mu in (0.5, 1.5):
        for contact in ("single", "four_loose"):
            specs.append(dict(system="rotz", cfg=dict(mu=mu), phys=dict(hinge_damping=5e-4, mu=mu), contact=contact,
                              nus=nus_r, set="sweep_mu_rotz"))
    return specs


# ----------------------------------------------------------------------------- analysis
def load_all():
    import glob
    import json
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, "*.json")))]


def analyze():
    import csv
    rows = []
    for r in load_all():
        if "error" in r:
            print("ERROR", r["spec"]["system"], r["spec"]["contact"], r["spec"]["phys"], r["error"][:150])
            continue
        sp = r["spec"]
        system = sp["system"]
        P_I = None
        zero = next(iter(r["trials"].values()))
        for name, tr in r["trials"].items():
            base = dict(set=sp.get("set"), system=system, contact=sp["contact"], cfg=str(sp["cfg"]),
                        damping=sp["phys"].get("hinge_damping", sp["phys"].get("beta")),
                        inertia_scale=sp["phys"].get("inertia_scale", 1.0), nu0=name,
                        nu0_norm=float(np.linalg.norm(tr["nu0"])), preload=r["preload"], held0=r["held0"],
                        t_e=tr["t_e"], dropped=tr["dropped"], lost=int(sum(tr["lost"])), slip=tr["slip_mean"])
            for i, tc in enumerate(CHECK_T):
                rot_d = np.asarray(tr["rot"][i])
                tr_d = np.asarray(tr["tr"][i])
                rz = np.asarray(zero["rot"][i])
                tz = np.asarray(zero["tr"][i])
                row = dict(base, t=tc, div_rot_deg=float(np.degrees(np.linalg.norm(rot_d - rz))),
                           div_tr_mm=float(1e3 * np.linalg.norm(tr_d - tz)),
                           drake_rot_deg=float(np.degrees(np.linalg.norm(rot_d))),
                           drake_tr_mm=float(1e3 * np.linalg.norm(tr_d)), nu_ratio=tr["nu_norm"][i] /
                           max(np.linalg.norm(tr["nu0"]), 1e-12))
                for mn, pr in tr["pred"].items():
                    if pr.get("fail"):
                        row[f"err_rot_{mn}"] = np.nan
                        row[f"err_tr_{mn}"] = np.nan
                        continue
                    row[f"err_rot_{mn}"] = float(np.degrees(np.linalg.norm(np.asarray(pr["rot"][i]) - rot_d)))
                    row[f"err_tr_{mn}"] = float(1e3 * np.linalg.norm(np.asarray(pr["tr"][i]) - tr_d))
                rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(C.RESULTS, "pairs_rows.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("rows", len(rows), "->", os.path.join(C.RESULTS, "pairs_rows.csv"))
    return rows


if __name__ == "__main__":
    import lab
    what = sys.argv[1] if len(sys.argv) > 1 else "analyze"
    if what == "run":
        sets = sys.argv[2:] or ["pairs"]
        specs = []
        if "pairs" in sets:
            specs += pair_specs()
        if "sweeps" in sets:
            specs += sweep_specs()
        todo = [s for s in specs if not os.path.exists(os.path.join(OUT, C.hashed(s) + ".json"))]
        print(len(specs), "conditions,", len(todo), "to run")
        t0 = time.time()
        lab.pmap(condition, todo, procs=int(os.environ.get("PROCS", 14)))
        print("done in", round(time.time() - t0), "s")
    elif what == "one":
        s = pair_specs()[int(sys.argv[2])]
        print(s["system"], s["contact"], s["phys"])
        p = condition(s)
        import json
        r = json.load(open(p))
        print({k: r[k] for k in ("preload", "held0", "resid_speed", "wall") if k in r}, r.get("error"))
        for n, tr in r.get("trials", {}).items():
            print(n, "t_e", tr["t_e"], "rot@1s", np.degrees(np.linalg.norm(tr["rot"][-1])),
                  {m: (None if p_.get("fail") else round(float(np.degrees(np.linalg.norm(p_["rot"][-1]))), 2))
                   for m, p_ in tr["pred"].items()})
    else:
        analyze()
