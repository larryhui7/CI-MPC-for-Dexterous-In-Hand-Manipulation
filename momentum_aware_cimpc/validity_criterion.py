"""Phase 7: when is the configuration-only (quasi-dynamic) prediction adequate?  A contact-aware criterion,
computed from the planning model only (no Drake), tested against the Gate-1 matched-pair ground truth.

At a state x with hold command q_cmd, linearise the momentum-augmented step (exact stick/separation pattern of
that step, i.e. a FIXED-MODE assumption):  nu+ = Gamma nu + ...,  Gamma = d nu+/d nu.  For the BE/Anitescu step in
a fixed mode Gamma = (M + hD + h^2 K_eff)^-1 M (Schur complement of the hand and contact stiffness on the
object), so its spectrum is in [0, 1) and |Gamma|_M <= 1 (theoretical_analysis.md, Prop. 3).
Predicted momentum-induced displacement over horizon T (K = T/h steps), fixed mode, linearised dynamics:
      d(T) = object part of  sum_{k=1..K} (f_x)^k [0; nu0]                       ("lin")
and its one-mode closed form  h |(I - Gamma)^-1 Gamma nu0|  ("geo").
Baselines:  chi = b h / I (global damper ratio, contact-blind; Free: beta h);  n_loaded (loaded contacts);
|nu0| alone; and t_e-free "is any finger in contact".
Ground truth: Drake twin divergence at T (div_rot_deg > 1 deg or div_tr_mm > 1 mm) from results/pairs_rows.csv.
Held-out protocol: thresholds are fit on RotZ systems (sphere, rod) and tested on Free systems (sphere, rod,
supported) and on the RotZ sweeps; reported with balanced accuracy, AUC, and false-negative rate.
"""
import json
import os
import sys

import numpy as np

import common as C
import momentum_dynamics as MD
import prediction_experiments as PE

NU = C.NU


def settled(spec):
    """Recreate a Gate-1 condition's settled Drake state (deterministic) and its hold command."""
    system, cfg_over, phys, contact = spec["system"], spec["cfg"], spec["phys"], spec["contact"]
    P = C.problem(system, **cfg_over)
    true = {k: v for k, v in phys.items() if k in ("hinge_damping", "inertia_scale", "mu", "contact_stiffness",
                                                 "kp_scale")}
    if "beta" in phys and phys["beta"] > 0:
        m, I = C.object_inertia(P)
        true["object_damping"] = (phys["beta"] * I[0], phys["beta"] * m)
    xg = C.grasp_state(P, PE.GAPS[contact])
    q_cmd = xg[:NU].copy()
    x_start = P.x0.copy()
    openf = [f for f in range(4) if f not in PE.FINGERS_OF.get(contact, (0, 1, 2, 3))]
    if openf:
        q_cmd = C.open_hand(q_cmd, openf, 0.6)
        x_start[:NU] = C.open_hand(x_start[:NU], openf, 0.6)
    rig = C.DrakeRig(P, true)
    xs, _ = C.settle(rig, x_start, q_cmd, T=0.8 if C.is_free(system) else 0.4)
    return P, xs, q_cmd


def features(spec, kappas=(100.0, 1e4)):
    system, phys = spec["system"], spec["phys"]
    P, xs, q_cmd = settled(spec)
    damp = phys.get("hinge_damping", P.cfg["hinge_damping"]) if not C.is_free(system) else ("beta", phys.get("beta", 0.0))
    ks = dict(inertia_scale=phys.get("inertia_scale", 1.0)) if not C.is_free(system) else {}
    m, I = C.object_inertia(P)
    h = P.cfg["h"]
    if C.is_free(system):
        chi = phys.get("beta", 0.0) * h
    else:
        chi = damp * h / (I[2] * phys.get("inertia_scale", 1.0))
    out = dict(chi=float(chi))
    for kap in kappas:
        md = MD.Model(P, system, "mcqdc", damping=damp, kappa=kap, **ks)
        xa = MD.augment(P, system, xs)
        try:
            xn, fx, fu, cl = md.step(xa, None, grad=True, contacts=True, q_cmd=q_cmd)
        except RuntimeError as ex:
            out[f"k{int(kap)}"] = dict(fail=str(ex)[:100])
            continue
        fx = fx.copy()
        fx[:, :NU] -= fu            # absolute hold command: q_cmd does not move with q_r
        G = fx[md.nq:, md.nq:]
        lam = [c for c in cl if c["phi"] < P.cfg["contact_detection_tolerance"]]
        n_loaded = int(sum(np.linalg.norm(c["f"]) > 0.5 for c in lam))
        # fixed-mode linear propagation of a velocity perturbation through the full augmented linearisation
        nx = fx.shape[0]
        out[f"k{int(kap)}"] = dict(Gamma=G.tolist(), rho=float(np.max(np.abs(np.linalg.eigvals(G)))),
                                   n_loaded=n_loaded, fx=fx.tolist() if nx < 30 else None)
        out[f"k{int(kap)}"]["_fx"] = fx
        out[f"k{int(kap)}"]["_md"] = md
    return P, xs, out


def predicted_divergence(P, system, md, fx, xs, nu0, T=1.0):
    K = int(round(T / md.h))
    z = np.zeros(fx.shape[0])
    z[md.nq:] = nu0
    disp = np.zeros(md.nq)
    zk = z
    for _ in range(K):
        zk = fx @ zk
    disp = zk[:md.nq]
    if C.is_free(system):
        # tangent displacement: rotation from the quaternion part (small-angle, world frame), translation
        q = xs[NU:NU + 4]
        dq = disp[NU:NU + 4]
        Wt = 2 * MD.E_of(q).T @ dq          # E^T dq * 2 = rotation vector (unit quaternion, small perturbation)
        return float(np.degrees(np.linalg.norm(Wt))), float(1e3 * np.linalg.norm(disp[NU + 4:NU + 7]))
    return float(np.degrees(abs(disp[NU]))), 0.0


def geo_divergence(G, nu0, h):
    try:
        d = h * np.linalg.solve(np.eye(len(nu0)) - G, G @ nu0)
    except np.linalg.LinAlgError:
        return np.inf
    return d


def build(out_path=os.path.join(C.RESULTS, "validity_rows.json")):
    import pandas as pd
    rows_truth = pd.read_csv(os.path.join(C.RESULTS, "pairs_rows.csv"))
    specs = PE.pair_specs() + PE.sweep_specs()
    cache = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for i, sp in enumerate(specs):
        key = C.hashed(sp)
        if key in cache:
            continue
        try:
            P, xs, feat = features(sp)
        except Exception as ex:  # noqa: BLE001
            cache[key] = dict(error=repr(ex)[:200])
            continue
        res = dict(system=sp["system"], contact=sp["contact"], set=sp.get("set"), cfg=str(sp["cfg"]),
                   damping=sp["phys"].get("hinge_damping", sp["phys"].get("beta")),
                   inertia_scale=sp["phys"].get("inertia_scale", 1.0), chi=feat["chi"], trials={})
        for kk in ("k100", "k10000"):
            f = feat.get(kk, {})
            if "fail" in f or not f:
                res[kk] = dict(fail=True)
                continue
            res[kk] = dict(rho=f["rho"], n_loaded=f["n_loaded"], Gamma=f["Gamma"])
        for name, nu0 in sp["nus"].items():
            nu0 = np.asarray(nu0, float)
            if np.linalg.norm(nu0) == 0:
                continue
            tr = {}
            for kk in ("k100", "k10000"):
                f = feat.get(kk, {})
                if "_fx" not in f:
                    continue
                md = f["_md"]
                rot, trn = predicted_divergence(P, sp["system"], md, f["_fx"], xs, nu0)
                gd = geo_divergence(np.asarray(f["Gamma"]), nu0, md.h)
                if C.is_free(sp["system"]):
                    g_rot, g_tr = float(np.degrees(np.linalg.norm(gd[:3]))), float(1e3 * np.linalg.norm(gd[3:]))
                else:
                    g_rot, g_tr = float(np.degrees(np.abs(gd).max())), 0.0
                tr[kk] = dict(lin_rot=rot, lin_tr=trn, geo_rot=g_rot, geo_tr=g_tr)
            res["trials"][name] = dict(nu0_norm=float(np.linalg.norm(nu0)), pred=tr)
        cache[key] = res
        if i % 10 == 0:
            C.save_json(out_path, cache)
            print(i, len(specs), flush=True)
    C.save_json(out_path, cache)
    return cache


def evaluate():
    import pandas as pd
    cache = json.load(open(os.path.join(C.RESULTS, "validity_rows.json")))
    truth = pd.read_csv(os.path.join(C.RESULTS, "pairs_rows.csv"))
    truth = truth[truth.t == 1.0]
    rows = []
    for key, r in cache.items():
        if "error" in r:
            continue
        for name, tr in r["trials"].items():
            m = truth[(truth.system == r["system"]) & (truth.contact == r["contact"]) & (truth.cfg == r["cfg"]) &
                      (np.isclose(truth.damping.astype(float), float(r["damping"]))) &
                      (np.isclose(truth.inertia_scale, r["inertia_scale"])) & (truth.nu0 == name)]
            if len(m) != 1:
                continue
            m = m.iloc[0]
            row = dict(system=r["system"], contact=r["contact"], set=r["set"], damping=r["damping"], chi=r["chi"],
                       nu0=name, nu0_norm=tr["nu0_norm"], div_rot=m.div_rot_deg, div_tr=m.div_tr_mm,
                       dropped=m.dropped)
            for kk in ("k100", "k10000"):
                if kk in tr["pred"]:
                    row.update({f"{kk}_{a}": b for a, b in tr["pred"][kk].items()})
                    row[f"{kk}_rho"] = r[kk]["rho"]
                    row[f"{kk}_nload"] = r[kk]["n_loaded"]
            rows.append(row)
    d = pd.DataFrame(rows)
    d["truth"] = (d.div_rot > 1.0) | (d.div_tr > 1.0)
    d["rotz"] = d.system.str.startswith("rotz")
    d.to_csv(os.path.join(C.RESULTS, "validity_eval.csv"), index=False)

    def auc(score, y):
        s, y = np.asarray(score, float), np.asarray(y, bool)
        pos, neg = s[y], s[~y]
        if len(pos) == 0 or len(neg) == 0:
            return np.nan
        return float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))

    def bal(pred, y):
        pred, y = np.asarray(pred, bool), np.asarray(y, bool)
        tpr = np.mean(pred[y]) if y.any() else np.nan
        tnr = np.mean(~pred[~y]) if (~y).any() else np.nan
        return float(0.5 * (tpr + tnr)), float(1 - tpr) if y.any() else np.nan

    scores = {
        "lin_k100": d.k100_lin_rot + d.k100_lin_tr,
        "lin_k1e4": d.k10000_lin_rot + d.k10000_lin_tr,
        "geo_k1e4": d.k10000_geo_rot + d.k10000_geo_tr,
        "rho_k1e4 x |nu0|": d.k10000_rho * d.nu0_norm,
        "1/chi x |nu0| (contact-blind)": d.nu0_norm / np.maximum(d.chi, 1e-9),
        "-n_loaded (contact count)": -d.k100_nload + 1e-3 * d.nu0_norm,
        "|nu0| alone": d.nu0_norm,
    }
    train = d.rotz & (d.set == "pairs")
    test = ~d.rotz
    test2 = d.rotz & (d.set != "pairs")
    summ = {}
    for name, s in scores.items():
        s = s.replace([np.inf], 1e9).fillna(1e9)
        # threshold: best balanced accuracy on train
        cand = np.unique(np.quantile(s[train], np.linspace(0, 1, 201)))
        best = max(cand, key=lambda c: bal(s[train] > c, d.truth[train])[0])
        summ[name] = dict(threshold=float(best), auc_train=auc(s[train], d.truth[train]),
                          auc_test_free=auc(s[test], d.truth[test]), auc_test_rotz_sweeps=auc(s[test2], d.truth[test2]),
                          balacc_train=bal(s[train] > best, d.truth[train])[0],
                          balacc_test_free=bal(s[test] > best, d.truth[test])[0],
                          fnr_test_free=bal(s[test] > best, d.truth[test])[1],
                          balacc_test_sweeps=bal(s[test2] > best, d.truth[test2])[0],
                          fnr_test_sweeps=bal(s[test2] > best, d.truth[test2])[1])
        # physically fixed threshold for the model-based predictions: 1 deg / 1 mm (no fitting)
        if name.startswith("lin") or name.startswith("geo"):
            summ[name]["balacc_fixed1_all"] = bal(s > 1.0, d.truth)[0]
            summ[name]["fnr_fixed1_all"] = bal(s > 1.0, d.truth)[1]
    # magnitude agreement (log-log) for the linear predictor
    for kk in ("k100", "k10000"):
        pr = (d[f"{kk}_lin_rot"]).clip(1e-4)
        tr = d.div_rot.clip(1e-4)
        ok = np.isfinite(pr) & np.isfinite(tr) & ~d.dropped
        summ[f"loglog_corr_{kk}_rot"] = float(np.corrcoef(np.log10(pr[ok]), np.log10(tr[ok]))[0, 1])
    summ["n_rows"] = int(len(d))
    summ["n_positive"] = int(d.truth.sum())
    summ["positives_by_contact"] = d[d.truth].groupby(["system", "contact"]).size().to_dict()
    summ["positives_by_contact"] = {f"{a}/{b}": int(v) for (a, b), v in summ["positives_by_contact"].items()}
    C.save_json(os.path.join(C.RESULTS, "validity_summary.json"), summ)
    for k, v in summ.items():
        print(k, v)
    return d, summ


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "evaluate"
    if what == "build":
        build()
    evaluate()
