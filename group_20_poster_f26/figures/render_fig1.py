"""Figure 1 renders: DG-3F-M turning the valve, Allegro rotating the sphere,
each in its initial grasp, on the poster's block gray (#E4E4E4).

Run from the repo root:  .venv/bin/python group_20_poster_f26/figures/render_fig1.py
Writes fig1_dg3fm_valve.png and fig1_allegro_sphere.png (oblique | top view).
"""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "core"))
os.chdir(ROOT)

import lab  # noqa: E402
import render  # noqa: E402
import run_valve as rv  # noqa: E402
from PIL import Image  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
GRAY = 0xE4 / 255.0

# render.Renderer hard-codes a light clear colour; swap in the poster gray.
_params = render.RenderEngineVtkParams
render.RenderEngineVtkParams = lambda **kw: _params(**{**kw, "default_clear_color": [GRAY] * 3})

valve = {k: v for k, v in {**rv.VALVE_CFG, **rv.VALVE_HAND_CFG["dg3fm"]}.items()
         if k not in ("build_dir", "result_prefix")}
for name, cfg in (("fig1_dg3fm_valve", lab.make_cfg("rotz", "dg3fm", **valve)),
                  ("fig1_allegro_sphere", lab.make_cfg("rotz", "allegro"))):
    P = lab.setup(cfg)
    views = render.default_views(cfg, P.x0, dist=0.30)
    R = render.Renderer(cfg, P.files, views, size=(960, 720), fov_deg=40.0)
    Image.fromarray(np.hstack(R.render(P.x0))).save(os.path.join(OUT, f"{name}.png"))
    print("wrote", f"{name}.png")
