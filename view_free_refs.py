"""View references and play saved sweep trajectories. Requires Drake, not qsim_cpp."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from pydrake.geometry import Meshcat, MeshcatParams

import scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path,
                        help="Sweep directory or nominal results/free_mpc.npz")
    parser.add_argument("--config", type=Path,
                        help="Sweep config.json for nominal playback (auto-detected if omitted)")
    parser.add_argument("--port", type=int, default=7123)
    parser.add_argument("--cases", type=int, default=0)
    args = parser.parse_args()
    nominal_file = args.directory.is_file()
    config_path = args.config
    if config_path is None:
        if nominal_file:
            candidates = sorted(args.directory.parent.glob("free_refs_*/config.json"))
            if not candidates:
                parser.error("Nominal file has no model config; provide --config path/to/config.json")
            config_path = candidates[-1]
            print(f"Using model config: {config_path} (must match nominal run)", flush=True)
        else:
            config_path = args.directory / "config.json"
    cfg = json.loads(config_path.read_text())["cfg"]
    cases = []
    if nominal_file:
        with np.load(args.directory) as data:
            if "mpc_x" not in data:
                parser.error("Expected nominal free_mpc.npz containing mpc_x")
            trajectory = data["mpc_x"].copy()
            x0 = trajectory[0].copy()
            cases.append(("nominal MPC", x0, x0[:scene.NU].copy(), trajectory))
            if "base_x" in data:
                baseline = data["base_x"].copy()
                cases.append(("zero-input baseline", baseline[0].copy(),
                              x0[:scene.NU].copy(), baseline))
    else:
        paths = sorted(args.directory.glob("*.npz"), key=lambda p: (p.stem != "nominal", p.name))
        if not paths:
            parser.error("No saved reference trajectories found in directory")
        for path in paths:
            with np.load(path) as data:
                cases.append((path.stem, data["x0"].copy(), data["q_r_ref"].copy(),
                              data["x"].copy()))

    # Regenerate local model paths: saved VM paths are not portable.
    cfg["build_dir"] = "build/view_free_refs"
    files = scene.write_model_files(cfg)
    meshcat = Meshcat(MeshcatParams(host="localhost", port=args.port))
    s = scene.build_plant(files, visual=True, meshcat=meshcat)
    # Explicit framing/visibility avoids inherited browser camera and hidden roots.
    center = cases[0][1][scene.NU + 4:scene.NU + 7]
    meshcat.SetCameraPose(center + np.array([0.55, -0.65, 0.35]), center)
    meshcat.SetProperty("/drake", "visible", True)
    meshcat.SetProperty("visual", "visible", True)
    meshcat.SetProperty("collision", "visible", False)
    meshcat.AddButton("Refresh scene")
    meshcat.AddSlider("Case", 0, max(1, len(cases) - 1), 1, 0)
    mode_control = "Mode (0 initial, 1 reference, 2 trajectory)"
    meshcat.AddSlider(mode_control, 0, 2, 1, 2)
    meshcat.AddSlider("Frame", 0, max(1, len(cases[0][3]) - 1), 1, 0)
    meshcat.AddSlider("Speed", 0.1, 3.0, 0.1, 1.0)
    meshcat.AddButton("Play / Pause")
    meshcat.AddButton("Restart")
    h = float(cfg["h"])
    print(f"Meshcat: {meshcat.web_url()}", flush=True)
    print("Case selects run; Mode selects initial grasp, reference, or trajectory.")
    print("Trajectory: scrub Frame or use Play / Pause, Restart, and Speed.")
    print("Playback stops at final frame. Play again to replay.")
    print("Reference poses are static cost targets, not simulated equilibria.")
    print("Ctrl-C to exit.", flush=True)
    previous = None
    old_label = None
    last_case = None
    playing = False
    play_clicks = restart_clicks = refresh_clicks = 0
    cursor = 0.0
    published_frame = 0
    last_time = time.monotonic()
    try:
        while True:
            now = time.monotonic()
            elapsed = now - last_time
            last_time = now
            index = min(len(cases) - 1, int(meshcat.GetSliderValue("Case")))
            mode = int(meshcat.GetSliderValue(mode_control))
            name, x0, ref, trajectory = cases[index]
            final_frame = len(trajectory) - 1
            if index != last_case:
                meshcat.DeleteSlider("Frame")
                meshcat.AddSlider("Frame", 0, max(1, final_frame), 1, 0)
                cursor = 0.0
                published_frame = 0
                playing = False
                last_case = index
            slider_frame = int(meshcat.GetSliderValue("Frame"))
            frame = min(final_frame, slider_frame)
            if frame != published_frame:
                cursor = float(frame)
                playing = False  # Manual scrubbing pauses playback.
            clicks = meshcat.GetButtonClicks("Play / Pause")
            if (clicks - play_clicks) % 2:
                playing = not playing
                if playing and cursor >= final_frame:
                    cursor = 0.0
            play_clicks = clicks
            clicks = meshcat.GetButtonClicks("Restart")
            if clicks != restart_clicks:
                cursor = 0.0
            restart_clicks = clicks
            if mode != 2:
                playing = False
            if playing:
                cursor = min(final_frame, cursor + elapsed * meshcat.GetSliderValue("Speed") / h)
                if cursor >= final_frame:
                    playing = False
            frame = min(final_frame, int(cursor))
            # Do not continuously echo the slider value back to the browser:
            # that can overwrite drag events before they reach this loop.
            if frame != slider_frame:
                meshcat.SetSliderValue("Frame", frame)
            published_frame = frame
            selected = (index, mode, frame if mode == 2 else None)
            clicks = meshcat.GetButtonClicks("Refresh scene")
            refresh = clicks != refresh_clicks
            refresh_clicks = clicks
            if refresh:
                center = x0[scene.NU + 4:scene.NU + 7]
                meshcat.SetCameraPose(center + np.array([0.55, -0.65, 0.35]), center)
                meshcat.SetProperty("/drake", "visible", True)
                meshcat.SetProperty("visual", "visible", True)
            if selected != previous or refresh:
                x = trajectory[frame].copy() if mode == 2 else x0.copy()
                if mode == 1:
                    x[:scene.NU] = ref
                s["ctx"].SetTime(frame * h if mode == 2 else 0.0)
                scene.show(s, x)
                if previous is None or selected[:2] != previous[:2]:
                    rms = np.sqrt(np.mean((ref - x0[:scene.NU]) ** 2))
                    label = (f"{index}: {name} | {['initial grasp', 'reference', 'trajectory'][mode]}"
                             f" | offset RMS {rms:.4f} rad")
                    if old_label is not None:
                        meshcat.DeleteButton(old_label)
                    meshcat.AddButton(label)
                    old_label = label
                    print(label, flush=True)
                previous = selected
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
