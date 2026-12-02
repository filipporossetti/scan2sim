"""Render the collision geometry itself: what the engine holds, not what it shows.

The visual mesh and the collider are different objects, and only the second one stops a
robot. Rendering the first tells you nothing about the second - a scene can look perfect
and be hollow, or look sparse and be full of invisible blocks. This draws the collision
pieces alone, one colour each, so it is obvious which lumps of the room actually have
mass and where they sit.

Usage:
  python tools/checks/render_collision.py <sim_dir> <out_prefix>
"""
import glob
import os
import sys

import numpy as np
from PIL import Image
import trimesh

SIM, OUT = sys.argv[1], sys.argv[2]
paths = sorted(glob.glob(os.path.join(SIM, "meshes", "collision", "*.obj")))
if not paths:
    sys.exit(f"no collision pieces under {SIM}/meshes/collision")

# One colour per piece, spread around the hue circle: neighbouring pieces then contrast
# instead of blending into one mass.
rng = np.random.default_rng(0)
merged = []
for k, p in enumerate(paths):
    m = trimesh.load(p, force="mesh")
    h = (k * 0.618033988749895) % 1.0            # golden ratio: no two are close
    import colorsys
    r, g, b = colorsys.hsv_to_rgb(h, 0.65, 0.95)
    m.visual.vertex_colors = np.tile(
        (np.array([r, g, b, 1.0]) * 255).astype(np.uint8), (len(m.vertices), 1))
    merged.append(m)
scene = trimesh.util.concatenate(merged)
obj = f"{OUT}_collision.obj"
scene.export(obj)
print(f"[coll] {len(paths)} pieces, {len(scene.faces):,} faces -> {obj}")

import genesis as gs
gs.init(backend=gs.cpu)
sc = gs.Scene(show_viewer=False, renderer=gs.renderers.Rasterizer(),
              vis_options=gs.options.VisOptions(
                  ambient_light=(0.55, 0.55, 0.58), background_color=(0.97, 0.97, 0.98),
                  shadow=False,
                  lights=[{"type": "directional", "dir": (-0.4, -0.5, -1.0),
                           "color": (1.0, 1.0, 1.0), "intensity": 6.0}]))
# The room underneath, in its own colours, so the coloured hulls read as "this object
# has physics" rather than as abstract blobs floating on a plane.
VIS = os.path.join(SIM, "meshes", "visual.obj")
if os.path.exists(VIS):
    sc.add_entity(gs.morphs.Mesh(file=VIS, fixed=True, collision=False, visualization=True))
sc.add_entity(gs.morphs.Mesh(file=obj, fixed=True, collision=False, visualization=True))

lo, hi = scene.bounds
c = (lo + hi) / 2
size = float(np.linalg.norm(hi[:2] - lo[:2]))
views = {
    "top":  dict(pos=(c[0] + size * .07, c[1] - size * .07, lo[2] + size * .95),
                  lookat=(c[0], c[1], lo[2]), fov=55),
    "obliqua": dict(pos=(c[0] - size * .5, c[1] - size * .5, lo[2] + size * .4),
                    lookat=(c[0], c[1], lo[2] + 0.8), fov=55),
}
cams = {k: sc.add_camera(res=(1400, 1050), GUI=False, near=0.05, far=float(size * 4), **v)
        for k, v in views.items()}
sc.build()
for k, cam in cams.items():
    Image.fromarray(np.asarray(cam.render()[0], dtype=np.uint8)).save(f"{OUT}_{k}.png")
    print(f"[coll] {OUT}_{k}.png")
