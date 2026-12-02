"""Load a static scene into Genesis and check it is sound.

Nothing dynamic is simulated: the environment is a FIXED body. This checks that the
scene builds, that the dimensions are plausible in metres, and that the floor sits at
z=0 — geometry below zero means the gravity alignment went wrong.

Usage:
  python tools/checks/genesis_check.py <scene.xml>         # MJCF from build_mujoco_scene.py
  python tools/checks/genesis_check.py <environment.obj>   # a mesh directly, no MJCF
"""
import sys

import numpy as np
import genesis as gs

SRC = sys.argv[1]
# how many faces the collider may keep: the default of 500 is far too coarse
FACES = sys.argv[2] if len(sys.argv) > 2 else 50_000

gs.init(backend=gs.cpu)          # CPU: leaves the GPU to reconstruction
scene = gs.Scene(show_viewer=False, sim_options=gs.options.SimOptions(dt=0.01))
scene.add_entity(gs.morphs.Plane())

if SRC.endswith(".xml"):
    env = scene.add_entity(gs.morphs.MJCF(file=SRC))
else:
    # fixed=True -> static body: no gravity, no inertia to estimate.
    # convexify=False matters: convexifying the whole environment fills doorways,
    # recesses and the gaps between machines, walling the robot in.
    # Three settings decide whether the robot meets the real room or a caricature:
    #   convexify=False        a convex hull of a room fills its doorways and recesses
    #   decimate_face_num      Genesis decimates collision meshes to 500 faces BY DEFAULT,
    #                          which for a hall means every machine dissolves into a blob
    #   fixed=True             static body: no gravity, no inertia to estimate
    env = scene.add_entity(gs.morphs.Mesh(
        file=SRC, fixed=True, collision=True, convexify=False,
        decimate=True, decimate_face_num=int(FACES),
    ))

scene.build()
print(f"[genesis] scene built from {SRC}")
print(f"[genesis] {len(env.links)} links: {[l.name for l in env.links][:10]}")

pos = np.array([l.get_pos().cpu().numpy() for l in env.links])
if len(pos):
    lo, hi = pos.min(0), pos.max(0)
    print(f"[genesis] link extent  x:{lo[0]:.2f}..{hi[0]:.2f}  "
          f"y:{lo[1]:.2f}..{hi[1]:.2f}  z:{lo[2]:.2f}..{hi[2]:.2f}  (metres)")
    if lo[2] < -0.05:
        print("[WARNING] geometry below z=0: check the gravity alignment "
              "(the up axis comes from the ARKit camera orientations)")

# a few steps: a static body must not move by a millimetre
p0 = env.links[0].get_pos().cpu().numpy().copy()
for _ in range(50):
    scene.step()
drift = float(np.linalg.norm(env.links[0].get_pos().cpu().numpy() - p0))
print(f"[genesis] drift after 50 steps: {drift:.6f} m "
      f"({'OK, static' if drift < 1e-4 else 'NOT static: the body falls or is ejected'})")
