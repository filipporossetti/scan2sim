"""Render a simulator package, to see what the engine holds rather than what is on disk.

Two things are worth separating here. The MJCF/URDF carries the physics: the convex
pieces the robot collides against. But MuJoCo colours geometry per material, not per
vertex, so a photogrammetric mesh loaded through it comes out uniformly grey - the
colours are still in the file, the format just has nowhere to put them. For a picture
of the environment we load the visual mesh directly instead, which keeps them.

Cameras are placed from the mesh's own bounding box: a reconstruction sits wherever
COLMAP left it, rarely around the origin. The top-down view is deliberately tilted a
few degrees - looking exactly along the vertical axis leaves the camera's up direction
undefined and the view collapses to nothing.

Usage:
  python tools/checks/render_sim.py <sim_dir> <out_prefix>
"""
import os
import sys

import numpy as np
from PIL import Image
import genesis as gs

SIM, OUT = sys.argv[1], sys.argv[2]
# OBJ, not GLB: the GLB comes back with Y and Z swapped - glTF assumes Y is up and
# the reconstruction is Z-up - and parse_glb_with_zup does not correct it.
VIS = os.path.join(SIM, "meshes", "visual.obj")

gs.init(backend=gs.cpu)
# A bare Mesh entity brings no lights with it - an MJCF carries its own <light> tags,
# a mesh does not - and the rasterizer renders an unlit scene as pure black.
scene = gs.Scene(
    show_viewer=False,
    sim_options=gs.options.SimOptions(dt=0.01),
    renderer=gs.renderers.Rasterizer(),
    vis_options=gs.options.VisOptions(
        ambient_light=(0.55, 0.55, 0.58),
        background_color=(0.93, 0.94, 0.95),
        shadow=False,
        lights=[{"type": "directional", "dir": (-0.4, -0.5, -1.0),
                 "color": (1.0, 1.0, 1.0), "intensity": 6.0},
                {"type": "directional", "dir": (0.6, 0.4, -0.8),
                 "color": (1.0, 1.0, 1.0), "intensity": 3.0}],
    ),
)
scene.add_entity(gs.morphs.Mesh(file=VIS, fixed=True, collision=False,
                                visualization=True))

import trimesh
tm = trimesh.load(VIS, force="mesh")
lo, hi = tm.bounds
c = (lo + hi) / 2
size = float(np.linalg.norm(hi[:2] - lo[:2]))
print(f"[render] scene {(hi-lo).round(2).tolist()} m, centre {c.round(2).tolist()}")

views = {
    "overview": dict(pos=(c[0] - size * .55, c[1] - size * .55, lo[2] + size * .45),
                     lookat=(c[0], c[1], lo[2] + 1.0), fov=55),
    # tilted a few degrees: straight down is a degenerate view direction
    "topdown":  dict(pos=(c[0] + size * .08, c[1] - size * .08, lo[2] + size * .95),
                     lookat=(c[0], c[1], lo[2]), fov=55),
    "eye":      dict(pos=(c[0] - size * .30, c[1] - size * .20, lo[2] + 1.30),
                     lookat=(c[0] + size * .3, c[1] + size * .2, lo[2] + 1.10), fov=75),
}
# far defaults to 20 m, which is less than the room is wide: without this the scene
# arrives clipped into pieces, or vanishes entirely from a viewpoint further out.
cams = {k: scene.add_camera(res=(1280, 960), GUI=False, near=0.05,
                            far=float(size * 4), **v) for k, v in views.items()}

scene.build()
for k, cam in cams.items():
    Image.fromarray(np.asarray(cam.render()[0], dtype=np.uint8)).save(f"{OUT}_{k}.png")
    print(f"[render] {OUT}_{k}.png")
