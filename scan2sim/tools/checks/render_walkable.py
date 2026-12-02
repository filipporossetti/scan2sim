"""Photograph the environment where it is drivable and where it is not.

A plan tells you the areas; a view from inside tells you what the robot would be looking
at. Cameras are placed on the classification itself rather than by eye: one standing in
the middle of the reachable floor, one in the largest blocked region, one over the
biggest patch of ground the capture never covered - which on a scan of workstations is
usually most of it, and is the thing a plan alone makes easy to overlook.

The mesh is the one with its floor painted by class, so each view shows the verdict and
the real geometry that produced it in the same frame.

Usage:
  python tools/checks/render_walkable.py <walkable.ply> <walkable.npz> <out_prefix>
"""
import sys

import numpy as np
from PIL import Image
from scipy import ndimage
import genesis as gs
import trimesh

MESH, GRID, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
d = np.load(GRID)
cls, cell, org = d["cls"], float(d["cell"]), d["origin"]


def centre_of_largest(mask):
    """Middle of the biggest connected patch - not the centroid, which can land outside."""
    lab, n = ndimage.label(mask)
    if not n:
        return None
    big = 1 + int(np.argmax(ndimage.sum(mask, lab, range(1, n + 1))))
    dist = ndimage.distance_transform_edt(lab == big)
    i, j = np.unravel_index(np.argmax(dist), dist.shape)
    return org[0] + i * cell, org[1] + j * cell, float(dist[i, j]) * cell


spots = {"navigabile": centre_of_largest(cls == 4),
         "bloccato":   centre_of_largest(cls == 1),
         "mai_ripreso": centre_of_largest(cls == 0)}

gs.init(backend=gs.cpu)
scene = gs.Scene(
    show_viewer=False, renderer=gs.renderers.Rasterizer(),
    vis_options=gs.options.VisOptions(
        ambient_light=(0.6, 0.6, 0.62), background_color=(0.93, 0.94, 0.95), shadow=False,
        lights=[{"type": "directional", "dir": (-0.4, -0.5, -1.0),
                 "color": (1.0, 1.0, 1.0), "intensity": 6.0}]),
)
# Genesis will not load a PLY as a Mesh morph, and a GLB comes back with Y and Z
# swapped, so the painted mesh has to arrive here as an OBJ.
if MESH.lower().endswith(".ply"):
    sys.exit("pass the .obj, not the .ply: convert it with open3d first "
             "(the Genesis environment has no open3d of its own)")
scene.add_entity(gs.morphs.Mesh(file=MESH, fixed=True, collision=False, visualization=True))

tm = trimesh.load(MESH, force="mesh")
lo, hi = tm.bounds
c = (lo + hi) / 2
size = float(np.linalg.norm(hi[:2] - lo[:2]))

views = {"top": dict(pos=(c[0] + size * .06, c[1] - size * .06, lo[2] + size * .95),
                        lookat=(c[0], c[1], lo[2]), fov=55)}
for name, sp in spots.items():
    if sp is None:
        continue
    x, y, r = sp
    views[name] = dict(pos=(x, y, lo[2] + 1.30),
                       lookat=(c[0], c[1], lo[2] + 1.00), fov=80)
    print(f"[view] {name}: ({x:.2f}, {y:.2f}), clear radius {r:.2f} m")

cams = {k: scene.add_camera(res=(1280, 960), GUI=False, near=0.05, far=float(size * 4), **v)
        for k, v in views.items()}
scene.build()
for k, cam in cams.items():
    Image.fromarray(np.asarray(cam.render()[0], dtype=np.uint8)).save(f"{OUT}_{k}.png")
    print(f"[view] {OUT}_{k}.png")
