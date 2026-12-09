"""Offscreen 3-D rendering of logged trajectories to MP4 (Drake RenderEngineVtk).

The renderer replays a state trajectory kinematically (no simulation): every
frame sets x = [hand joints, object q] on a visual copy of the scene and renders
it with VTK, then composes the views with a timeline panel in matplotlib and
pipes the frames into ffmpeg.

Mesh note: Drake's VTK engine reads .obj/.gltf, not COLLADA. The DG-3F-M ships
only .dae visual meshes, so its render model swaps each <link>.dae for the
official <link>_c.STL (same frame and scale) converted to .obj and coloured
by link. The Allegro .obj meshes are used as they are.
"""
import os
import re
import subprocess

import numpy as np
from pydrake.all import (AddMultibodyPlantSceneGraph, CameraInfo, ClippingRange, ColorRenderCamera,
                         DiagramBuilder, MakeRenderEngineVtk, Parser, RenderCameraCore,
                         RenderEngineVtkParams, RigidTransform, RollPitchYaw, RotationMatrix)

import scene

ROOT = scene.ROOT
_MESH_CACHE = os.path.join(ROOT, "build", "render_meshes")
_DG_COLORS = {"base": "0.18 0.18 0.2 1", "mount": "0.18 0.18 0.2 1", "tip": "0.85 0.85 0.82 1",
              "default": "0.62 0.64 0.68 1"}


def _stl_to_obj(stl, obj):
    data = open(stl, "rb").read()
    n = int.from_bytes(data[80:84], "little")
    tri = np.frombuffer(data[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)),
                                                               ("a", "<u2")]))["v"].reshape(-1, 3)
    t3 = tri.reshape(n, 3, 3).astype(float)
    nrm = np.cross(t3[:, 1] - t3[:, 0], t3[:, 2] - t3[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    with open(obj, "w") as fh:
        fh.write("".join(f"v {a:.6g} {b:.6g} {c:.6g}\n" for a, b, c in tri))
        fh.write("".join(f"vn {a:.4f} {b:.4f} {c:.4f}\n" for a, b, c in nrm))
        fh.write("".join(f"f {3 * i + 1}//{i + 1} {3 * i + 2}//{i + 1} {3 * i + 3}//{i + 1}\n"
                         for i in range(n)))


def render_urdf(files):
    """hand_render.urdf next to hand_visual.urdf, with every .dae visual
    replaced by the converted collision STL and a per-link colour."""
    src = files["hand_visual"]
    dst = os.path.join(os.path.dirname(src), "hand_render.urdf")
    text = open(src).read()
    if ".dae" not in text:
        return src
    os.makedirs(_MESH_CACHE, exist_ok=True)

    def swap(m):
        dae = m.group(1)
        name = os.path.splitext(os.path.basename(dae))[0]
        obj = os.path.join(_MESH_CACHE, name + ".obj")
        if not os.path.exists(obj):
            stl = re.sub(r"\.dae$", "_c.STL", dae.replace("file://", ""))
            _stl_to_obj(stl, obj + ".tmp")
            os.replace(obj + ".tmp", obj)
        return f'filename="file://{obj}"'

    text = re.sub(r'filename="([^"]+\.dae)"', swap, text)

    def colour(m):  # add a material to each visual that has none
        block = m.group(0)
        if "<material" in block:
            return block
        key = next((k for k in ("tip", "base", "mount") if k in block), "default")
        return block.replace("</visual>", f'<material name="{key}"><color rgba="{_DG_COLORS[key]}"/>'
                                          f"</material></visual>")

    text = re.sub(r"<visual>.*?</visual>|<visual .*?</visual>", colour, text, flags=re.S)
    open(dst, "w").write(text)
    return dst


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """X_WC for a camera at eye looking at target (Drake: +z forward, +y down)."""
    z = np.asarray(target, float) - np.asarray(eye, float)
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, (0.0, 1.0, 0.0))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return RigidTransform(RotationMatrix(np.column_stack([x, y, z])), np.asarray(eye, float))


class Renderer:
    """Visual scene + cameras. views: list of (name, X_WC)."""

    def __init__(self, cfg, files, views, size=(640, 480), fov_deg=40.0):
        builder = DiagramBuilder()
        plant, sg = AddMultibodyPlantSceneGraph(builder, 0.0)
        sg.AddRenderer("vtk", MakeRenderEngineVtk(RenderEngineVtkParams(
            default_clear_color=[0.96, 0.96, 0.95])))
        parser = Parser(plant)
        obj = parser.AddModels(files["object"])[0]
        hand = parser.AddModels(render_urdf(files))[0]
        plant.RenameModelInstance(hand, "hand")
        if "support" in files:
            parser.AddModels(files["support"])
        plant.WeldFrames(plant.world_frame(), plant.GetFrameByName(scene.HAND["root"], hand),
                         RigidTransform(RollPitchYaw(np.radians(scene.HAND["weld_rpy_deg"])), np.zeros(3)))
        plant.Finalize()
        self.diagram = builder.Build()
        self.ctx = self.diagram.CreateDefaultContext()
        self.plant, self.sg = plant, sg
        self.pctx = plant.GetMyMutableContextFromRoot(self.ctx)
        self.sgctx = sg.GetMyContextFromRoot(self.ctx)
        self.idx = scene.x_to_q(plant, hand, obj)
        w, h = size
        self.info = CameraInfo(w, h, np.radians(fov_deg))
        self.camera = ColorRenderCamera(RenderCameraCore("vtk", self.info, ClippingRange(0.01, 5.0),
                                                         RigidTransform()), False)
        self.views = views
        self.world = sg.world_frame_id() if hasattr(sg, "world_frame_id") else \
            self.sg.model_inspector().world_frame_id()

    def set_x(self, x):
        q = np.zeros(self.plant.num_positions())
        q[self.idx] = x
        self.plant.SetPositions(self.pctx, q)

    def render(self, x):
        self.set_x(x)
        qo = self.sg.get_query_output_port().Eval(self.sgctx)
        return [qo.RenderColorImage(self.camera, self.world, X)  .data[:, :, :3].copy()
                for _, X in self.views]

    def project(self, view, p_W):
        """Pixel (u, v) of world point p_W in view i, or None if behind."""
        p = self.views[view][1].inverse().multiply(np.asarray(p_W, float))
        if p[2] <= 1e-6:
            return None
        return (self.info.focal_x() * p[0] / p[2] + self.info.center_x(),
                self.info.focal_y() * p[1] / p[2] + self.info.center_y())


def default_views(cfg, x0, dist=0.36):
    """Oblique and top-down views centred on the object."""
    c = np.asarray(scene.object_center(cfg, x0), float)
    tgt = c + 0.3 * (np.zeros(3) - c)          # between the object and the hand base (world origin)
    return [("oblique", look_at(tgt + dist * np.array([0.78, -0.58, 0.38]), tgt)),
            ("top", look_at(c + np.array([0.0, 0.0, dist * 1.05]), c, up=(0.0, 1.0, 0.0)))]


def interp_states(t, X, fps, quat_slice=None):
    """Resample states X(t) to a uniform frame clock (quaternions renormalised)."""
    tf = np.arange(t[0], t[-1] + 1e-9, 1.0 / fps)
    Xf = np.stack([np.interp(tf, t, X[:, i]) for i in range(X.shape[1])], axis=1)
    if quat_slice is not None:
        Xf[:, quat_slice] /= np.linalg.norm(Xf[:, quat_slice], axis=1, keepdims=True)
    return tf, Xf


def write_video(path, P, t, X, title, caption, panels, contact_phi, fps=25, size=(560, 420)):
    """Render the trajectory X (rows = states at times t) to an MP4.

    panels: list of dicts(title, t, series=[(label, y, color, style)],
            hlines=[(y, label)], ylim) drawn on the right with a moving time cursor."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = P.cfg
    qs = None
    if scene.is_free(cfg):
        qs = slice(scene.NU, scene.NU + 4)
    tf, Xf = interp_states(np.asarray(t, float), np.asarray(X, float), fps, qs)
    R = Renderer(cfg, P.files, default_views(cfg, X[0]), size=size)
    colors = ["#2a78d4", "#e8613c", "#1aa37a", "#f2a516"]
    W, H = 1600, 900
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    fig.patch.set_facecolor("#fbfbf9")
    ax_img = [fig.add_axes([0.01, 0.40, 0.33, 0.47]), fig.add_axes([0.345, 0.40, 0.33, 0.47])]
    n = len(panels)
    ax_p = [fig.add_axes([0.72, 0.08 + (n - 1 - i) * (0.80 / n) + 0.05, 0.26, 0.80 / n - 0.08])
            for i in range(n)]
    for a in ax_img:
        a.axis("off")
    fig.text(0.01, 0.955, title, fontsize=17, weight="bold", color="#202124")
    import textwrap  # wrap at the left column (matplotlib's wrap=True runs into the panels)
    caption = "\n".join(textwrap.fill(line, 135) if line else "" for line in caption.split("\n"))
    fig.text(0.01, 0.30, caption, fontsize=11.5, color="#3c4043", va="top", linespacing=1.45)
    ims = [a.imshow(np.zeros((size[1], size[0], 3), np.uint8)) for a in ax_img]
    for a, (name, _) in zip(ax_img, R.views):
        a.set_title(f"{name} view", fontsize=10, color="#5f6368", loc="left")
    dots = [[a.plot([], [], "o", ms=11, mfc=colors[f % 4], mec="white", mew=1.5)[0]
             for f in range(len(scene.FINGERS))] for a in ax_img]
    cursors = []
    for a, p in zip(ax_p, panels):
        for lab_, y, c, ls in p["series"]:
            a.plot(p["t"], y, ls, color=c, lw=1.6, label=lab_)
        for yv, lab_ in p.get("hlines", []):
            if p.get("ylim") and not p["ylim"][0] <= yv <= p["ylim"][1]:
                continue  # off-scale reference line (its label would float outside the panel)
            a.axhline(yv, color="#9aa0a6", ls=":", lw=1)
            a.text(p["t"][-1], yv, f" {lab_}", fontsize=7, color="#80868b", va="bottom", ha="right")
        a.set_title(p["title"], fontsize=10, loc="left")
        a.tick_params(labelsize=8)
        a.grid(alpha=0.3)
        if p.get("ylim"):
            a.set_ylim(*p["ylim"])
        if len(p["series"]) > 1:
            a.legend(fontsize=7, loc="upper left", ncol=2, frameon=False)
        cursors.append(a.axvline(tf[0], color="#202124", lw=1))
    ax_p[-1].set_xlabel("time [s]", fontsize=9)
    clock = fig.text(0.01, 0.905, "", fontsize=12, color="#5f6368")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                           "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-crf", "20", path], stdin=subprocess.PIPE)
    for k, (tk, xk) in enumerate(zip(tf, Xf)):
        for im, img in zip(ims, R.render(xk)):
            im.set_data(img)
        scene.set_x(P.s, xk)
        phi, pts = scene.tip_contacts(P.s, cfg, xk)
        for v, row in enumerate(dots):
            for j, d in enumerate(row):
                uv = R.project(v, pts[j]) if phi[j] < contact_phi else None
                d.set_data(([uv[0]], [uv[1]]) if uv else ([], []))
        for c in cursors:
            c.set_xdata([tk, tk])
        clock.set_text(f"t = {tk:4.1f} s     dots: fingertip within {1e3 * contact_phi:.0f} mm of the object")
        fig.canvas.draw()
        ff.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
    ff.stdin.close()
    ff.wait()
    plt.close(fig)
    return path
