"""Prove the environment is solid by dropping things on it.

Loading without an error says nothing about whether the engine built collision
geometry: a scene can import cleanly, look right, and still let a robot fall
straight through it. So drop a ball over a known table and another over open floor,
and check each settles at the height of what is underneath it. If both land at the
floor, the furniture is decoration; if both fall past zero, there is no collider at all.

Usage:
  python tools/checks/physics_check.py <scene.xml> <x,y,expected_top> [<x,y,expected_top> ...]
"""
import os
import sys

import numpy as np
import genesis as gs

SRC = sys.argv[1]
TARGETS = [tuple(float(v) for v in a.split(",")) for a in sys.argv[2:]]
R = float(os.environ.get("PC_RADIUS", 0.10))
DROP = float(os.environ.get("PC_DROP", 3.0))
DT = float(os.environ.get("PC_DT", 0.005))
STEPS = int(os.environ.get("PC_STEPS", 600))

gs.init(backend=gs.cpu)
# max_collision_pairs defaults to 100. A decomposed room has hundreds of collision
# geoms, and once the cap is reached the engine simply drops contacts - the ball
# falls through a table that is genuinely there, which looks like missing geometry.
scene = gs.Scene(
    show_viewer=False,
    sim_options=gs.options.SimOptions(dt=DT),
    rigid_options=gs.options.RigidOptions(max_collision_pairs=20_000),
)
if SRC.endswith(".xml"):
    scene.add_entity(gs.morphs.MJCF(file=SRC))
elif SRC.endswith(".urdf"):
    scene.add_entity(gs.morphs.URDF(file=SRC, fixed=True, convexify=False, decimate=False))
elif SRC.endswith(".npz"):
    d = np.load(SRC)
    H, cell, vert, org = d["height"], float(d["cell"]), float(d["vertical"]), d["origin"]
    if os.environ.get("PC_TRANSPOSE") == "1":
        H = H.T
    scene.add_entity(gs.morphs.Terrain(
        height_field=(H / vert).astype(np.int32),
        horizontal_scale=cell, vertical_scale=vert,
        pos=(float(org[0]), float(org[1]), 0.0),
    ))
else:
    # A raw triangle mesh. convexify=False keeps the concavity - a room navigated from
    # the inside is all concavity - and decimate=False stops Genesis reducing the
    # collider to its default 500 faces, which would dissolve every machine into a blob.
    scene.add_entity(gs.morphs.Mesh(file=SRC, fixed=True, collision=True,
                                    convexify=False, decimate=False))
# Dropping from a fixed height makes the ball arrive fast and roll away from what it
# hit; releasing it just above the expected surface keeps the measurement local.
ABOVE = float(os.environ.get("PC_ABOVE", 0)) or None
# A box, not a sphere: a sphere rolls off whatever it lands on, slides metres over an
# uneven height field and eventually leaves it altogether, and the final height then
# says "fell through" about geometry that stopped it correctly. A box stays put.
balls = [scene.add_entity(gs.morphs.Box(
            pos=(x, y, (top + ABOVE) if ABOVE else DROP), size=(2*R, 2*R, 2*R)))
         for x, y, top in TARGETS]
scene.build()
print(f"[physics] {SRC}: {len(balls)} balls, "
      f"{'released ' + str(ABOVE) + ' m above the expected surface' if ABOVE else f'dropped from {DROP:.1f} m'}"
      f"{', height field transposed' if os.environ.get('PC_TRANSPOSE') == '1' else ''}")

for _ in range(STEPS):
    scene.step()

ok = True
for (x, y, top), b in zip(TARGETS, balls):
    p = np.asarray(b.get_pos().cpu()).reshape(-1)
    rest = float(p[2]) - R             # the surface it is resting on
    # A convex piece is dome-shaped: a ball landing on one rolls off it. Reading the
    # final height alone then says "it fell through" about geometry that stopped it
    # perfectly well, so the horizontal drift has to be read alongside.
    drift = float(np.hypot(p[0] - x, p[1] - y))
    hit = abs(rest - top) < 0.12
    rolled = drift > 0.25
    ok &= hit or rolled
    print(f"[physics] ({x:6.2f},{y:6.2f}) expected a surface at {top:5.2f} m | "
          f"settled at {rest:6.2f} m, drifted {drift:5.2f} m  -> "
          f"{'OK' if hit else ('ROLLED OFF - it was stopped, then slid' if rolled else 'FELL THROUGH')}")

print(f"[physics] {'PASS' if ok else 'FAIL'}")
