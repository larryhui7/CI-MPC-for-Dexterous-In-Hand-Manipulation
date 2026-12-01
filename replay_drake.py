"""Replay saved Free MPC increments in inertial Drake dynamics (no qsim needed).

No replanning. Default command is q_Drake + saved u at each MPC boundary.
Alternative --command-mode recorded uses q_saved + u (fixed absolute targets).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pydrake.all import AddMultibodyPlantSceneGraph, DiagramBuilder, Parser, Simulator
from pydrake.multibody.plant import ContactModel, DiscreteContactApproximation
from pydrake.multibody.tree import PdControllerGains

import scene


def yaw(x):
    return np.unwrap(2 * np.arctan2(x[:, 15], x[:, 12]))


def tilt(x):
    return np.arccos(np.clip(1 - 2 * (x[:, 13] ** 2 + x[:, 14] ** 2), -1, 1))


def build(cfg, dt, kp, kd, effort_limit):
    files = scene.write_model_files(cfg)
    builder = DiagramBuilder()
    plant, sg = AddMultibodyPlantSceneGraph(builder, dt)
    plant.set_contact_model(ContactModel.kPoint)
    plant.set_discrete_contact_approximation(DiscreteContactApproximation.kSap)
    parser = Parser(plant)
    obj = parser.AddModels(files["object"])[0]
    hand = parser.AddModels(files["hand_planning"])[0]
    plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("l_dg_mount", hand))
    joints = [plant.GetJointByName(name, hand) for name in scene.HAND_JOINTS]
    for joint in joints:
        # URDFs without transmissions have no actuators. Do not rely on parser order.
        existing = [plant.get_joint_actuator(i) for i in plant.GetJointActuatorIndices(hand)
                    if plant.get_joint_actuator(i).joint().index() == joint.index()]
        actuator = existing[0] if existing else plant.AddJointActuator(joint.name(), joint, effort_limit)
        if existing and not np.isclose(actuator.effort_limit(), effort_limit):
            raise ValueError("Existing URDF actuator effort limit differs from requested limit")
        actuator.set_controller_gains(PdControllerGains(p=kp, d=kd))
    plant.mutable_gravity_field().set_gravity_vector([0, 0, -9.81])
    plant.Finalize()
    diagram = builder.Build()
    context = diagram.CreateDefaultContext()
    pctx = plant.GetMyMutableContextFromRoot(context)
    start = plant.GetBodyByName("object", obj).floating_positions_start()
    mapping = np.array([j.position_start() for j in joints] + list(range(start, start + 7)))
    actuator_order = np.array([plant.get_joint_actuator(i).joint().position_start()
                               for i in plant.GetJointActuatorIndices(hand)])
    return dict(plant=plant, sg=sg, diagram=diagram, ctx=context, pctx=pctx,
                hand=hand, obj=obj, x_to_q=mapping), actuator_order


def diagnostics(s, x):
    gaps = np.full(3, np.nan)
    for body, distance in scene.signed_distances(s, x):
        if body in scene.TIP_FRAMES:
            i = scene.TIP_FRAMES.index(body)
            gaps[i] = distance if np.isnan(gaps[i]) else min(gaps[i], distance)
    forces = np.zeros((3, 3))
    results = s["plant"].get_contact_results_output_port().Eval(s["pctx"])
    for i in range(results.num_point_pair_contacts()):
        info = results.point_pair_contact_info(i)
        a = s["plant"].get_body(info.bodyA_index()).name()
        b = s["plant"].get_body(info.bodyB_index()).name()
        if "object" not in (a, b):
            continue
        other = b if a == "object" else a
        if other in scene.TIP_FRAMES:
            forces[scene.TIP_FRAMES.index(other)] += (
                -info.contact_force() if a == "object" else info.contact_force())
    return gaps, np.linalg.norm(forces, axis=1)


def plot(saved, result, cfg, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(len(result["x"])) * cfg["h"]
    x0 = saved["x0"]
    ref = saved["q_r_ref"]
    fig, axes = plt.subplots(3, 4, figsize=(16, 10), constrained_layout=True)
    ax = axes.ravel()
    colors = ("tab:blue", "tab:orange", "tab:green")
    for label, data, style in (("smoothed qsim", saved, "--"), ("Drake replay", result, "-")):
        x = data["x"]
        angle = yaw(x)
        ax[0].plot(t, np.degrees(angle), style, label=label)
        ax[1].plot(t, np.degrees(angle - cfg["omega_ref"] * t), style, label=label)
        ax[2].plot(t, 1000 * np.linalg.norm(x[:, 16:19] - x0[16:19], axis=1), style, label=label)
        ax[3].plot(t, np.degrees(tilt(x)), style, label=label)
        for j, color in enumerate(colors):
            ax[4].plot(t[:-1], 1000 * data["phi_tip"][:, j], style, color=color,
                       label=f"{label}, tip {j+1}")
            ax[5].plot(t[:-1], data["f_tip"][:, j], style, color=color)
            ax[10].plot(t, x[:, 4*j+1], style, color=color)
            ax[11].plot(t, x[:, 4*j+2], style, color=color)
        ax[6].plot(t, 1000 * (x[:, 18] - x0[18]), style, label=label)
        ax[7].plot(t, np.sqrt(np.mean((x[:, :12] - ref) ** 2, axis=1)), style, label=label)
    ax[0].plot(t, np.degrees(cfg["omega_ref"] * t), ":", color="black", label="target")
    ax[4].axhline(0, color="black", lw=0.7)
    ax[4].axhline(cfg["contact_phi"]*1000, color="gray", ls=":")
    ax[8].plot(t[:-1], np.max(np.abs(saved["u"]), axis=1))
    ax[9].plot(t[:-1], np.max(np.abs(result["command"] - saved["x"][:-1, :12]), axis=1))
    titles = ["Object yaw [deg]", "Yaw tracking error [deg]", "Position error norm [mm]",
              "Object tilt [deg]", "Tip signed distance [mm]", "Tip contact force magnitude [N]",
              "Height change [mm]", "Posture RMS error [rad]", "Max saved |u| [rad]",
              "Max |Drake command - saved posture| [rad]", "Joint 2 [rad]", "Joint 3 [rad]"]
    for a, title in zip(ax, titles):
        a.set_title(title, loc="left", fontsize=10)
        a.set_xlabel("Time [s]")
        a.grid(alpha=0.2)
    ax[0].legend(fontsize=8)
    ax[4].legend(fontsize=6)
    fig.suptitle(f"Saved controls: smoothed qsim vs inertial Drake ({result['command_mode']})\n"
                 f"SAP point contact, dt={result['dt']:g}s; Kp={result['kp']:g}, "
                 f"Kd={result['kd']:g}, effort limit={result['effort_limit']:g} N m")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument("--kp", type=float, default=None)
    parser.add_argument("--kd", type=float, default=1.0)
    parser.add_argument("--effort-limit", type=float, default=2.0,
                        help="Actuator torque limit [N m], default matches source URDF")
    parser.add_argument("--command-mode", choices=("increment", "recorded"), default="increment")
    parser.add_argument("--output", type=Path, help="Output stem; existing files refused")
    args = parser.parse_args()
    with np.load(args.trajectory) as archive:
        saved = {k: archive[k].copy() for k in archive.files}
    cfg = (json.loads(str(saved["config_json"])) if "config_json" in saved else
           json.loads((args.trajectory.parent / "config.json").read_text())["cfg"])
    if cfg["system"] != "free":
        parser.error("Only Free-system trajectories supported")
    kp = cfg["Kp"] if args.kp is None else args.kp
    if any(not np.isfinite(v) or v <= 0 for v in (args.dt, kp, args.effort_limit)) or not np.isfinite(args.kd) or args.kd < 0:
        parser.error("dt, kp, effort-limit must be positive finite; kd nonnegative finite")
    if not np.isclose(cfg["h"] / args.dt, round(cfg["h"] / args.dt)):
        parser.error("dt must divide saved MPC interval h")
    output = args.output or args.trajectory.with_name(args.trajectory.stem + "_drake_replay")
    paths = [Path(str(output) + suffix) for suffix in (".npz", ".png")]
    if any(p.exists() for p in paths):
        parser.error("Output exists; choose another --output stem")
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    cfg["build_dir"] = str(output.parent / (output.name + "_models"))
    s, order = build(cfg, args.dt, kp, args.kd, args.effort_limit)
    plant, pctx = s["plant"], s["pctx"]
    scene.set_x(s, saved["x0"])
    plant.SetVelocities(pctx, np.zeros(plant.num_velocities()))
    plant.get_actuation_input_port(s["hand"]).FixValue(pctx, np.zeros(12))
    desired = plant.get_desired_state_input_port(s["hand"])
    desired.FixValue(pctx, np.r_[plant.GetPositions(pctx)[order], np.zeros(12)])
    simulator = Simulator(s["diagram"], s["ctx"])
    simulator.Initialize()
    states = [saved["x0"].copy()]
    gaps, forces, commands = [], [], []
    hand_indices = s["x_to_q"][:12]
    command_order = [list(hand_indices).index(i) for i in order]
    for k, u in enumerate(saved["u"]):
        x = states[-1]
        gap, force = diagnostics(s, x)
        gaps.append(gap)
        forces.append(force)
        origin = x[:12] if args.command_mode == "increment" else saved["x"][k, :12]
        command = origin + u
        commands.append(command.copy())
        desired.FixValue(pctx, np.r_[command[command_order], np.zeros(12)])
        simulator.AdvanceTo((k + 1) * cfg["h"])
        states.append(plant.GetPositions(pctx)[s["x_to_q"]].copy())
        if k % 10 == 0 or k + 1 == len(saved["u"]):
            print(f"Step {k+1}/{len(saved['u'])}: ball z={states[-1][18]:.4f} m", flush=True)
    result = dict(x=np.array(states), u=saved["u"], x0=saved["x0"], q_r_ref=saved["q_r_ref"],
                  phi_tip=np.array(gaps), f_tip=np.array(forces), command=np.array(commands),
                  command_mode=args.command_mode, dt=args.dt, kp=kp, kd=args.kd,
                  effort_limit=args.effort_limit, source=str(args.trajectory),
                  config_json=json.dumps(cfg))
    np.savez_compressed(paths[0], **result)
    plot(saved, result, cfg, paths[1])
    print(f"Saved {paths[0]}\nSaved {paths[1]}", flush=True)


if __name__ == "__main__":
    main()
