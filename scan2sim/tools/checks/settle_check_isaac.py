"""Prove that an object placed by place_asset.py rests where it was put.

task.usda says where the object starts; it does not say the surface under it holds it.
This lets PhysX run for a few seconds and compares the object's pose before and after:
it must drop the few millimetres it was given, and then stay - not fall through the
table, not slide off it, not topple. A still of the object at rest is written beside.

Usage:
  $ISAAC_PY tools/checks/settle_check_isaac.py --usd output/<scene>/5_isaac_usd/task.usda \\
      --prim /World/object --out output/<scene>/5_isaac_usd/settle [--gpu 0]
"""
import argparse
import os

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--usd", required=True)
ap.add_argument("--prim", required=True, help="the placed object, e.g. /World/vaschetta")
ap.add_argument("--out", required=True)
ap.add_argument("--seconds", type=float, default=3.0)
ap.add_argument("--hz", type=int, default=120)
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--max-slide", type=float, default=0.02, help="metres it may move sideways")
ap.add_argument("--max-drop", type=float, default=0.04, help="metres it may settle down")
ap.add_argument("--max-tilt", type=float, default=5.0, help="degrees it may tip")
ap.add_argument("--cam", default="1.1,-0.9,0.8", help="still camera offset from the object, 'x,y,z'")
ap.add_argument("--res", default="1280x720")
ap.add_argument("--warmup", type=int, default=40)
args = ap.parse_args()

W, H = (int(v) for v in args.res.split("x"))

from isaacsim import SimulationApp

app = SimulationApp(launch_config={
    "headless": True, "multi_gpu": False, "active_gpu": args.gpu, "physics_gpu": args.gpu,
    "width": W, "height": H, "renderer": "RaytracedLighting",
    "extra_args": ["--enable", "isaacsim.replicator.nurec_utils", "--enable", "omni.rtx.spg",
                   "--/renderer/multiGpu/enabled=false"]})

import numpy as np
import omni.replicator.core as rep
import omni.usd
from pxr import Usd, UsdGeom

from isaacsim.replicator.nurec_utils.rendering_setup import enable_omni_rtx_spg, setup_for_rendering

os.makedirs(args.out, exist_ok=True)
enable_omni_rtx_spg(app)
# absolute: with a relative path open_stage never composes the ./ references and the
# collision is silently missing
omni.usd.get_context().open_stage(os.path.abspath(args.usd))
stage = omni.usd.get_context().get_stage()
setup_for_rendering(stage)
for _ in range(10):
    app.update()
prim = stage.GetPrimAtPath(args.prim)
if not prim.IsValid():
    raise SystemExit(f"[settle] no prim {args.prim} in {args.usd}")


def pose():
    m = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim)
    t = m.ExtractTranslation()
    zaxis = np.array(m.TransformDir((0, 0, 1)))
    return np.array([t[0], t[1], t[2]]), zaxis / np.linalg.norm(zaxis)


p0, _ = pose()

from isaacsim.core.api import SimulationContext

sim = SimulationContext(stage_units_in_meters=1.0, physics_dt=1.0 / args.hz, rendering_dt=1.0 / args.hz)
sim.initialize_physics()
sim.play()
for _ in range(int(args.seconds * args.hz)):
    sim.step(render=False)
p1, z1 = pose()
sim.pause()

slide = float(np.linalg.norm(p1[:2] - p0[:2]))
drop = float(p0[2] - p1[2])
tilt = float(np.degrees(np.arccos(np.clip(z1[2], -1, 1))))
ok = slide <= args.max_slide and -0.005 <= drop <= args.max_drop and tilt <= args.max_tilt
print(f"[settle] start ({p0[0]:.3f}, {p0[1]:.3f}, {p0[2]:.3f})  end ({p1[0]:.3f}, {p1[1]:.3f}, {p1[2]:.3f})",
      flush=True)
print(f"[settle] slide {slide * 100:.1f} cm  drop {drop * 100:.1f} cm  tilt {tilt:.1f} deg  -> "
      f"{'RESTS' if ok else 'DOES NOT REST'}", flush=True)

off = np.array([float(v) for v in args.cam.split(",")])
cam = rep.create.camera(position=tuple(p1 + off), look_at=tuple(p1 + [0, 0, 0.07]), focal_length=18.0)
rp = rep.create.render_product(cam, (W, H))
ann = rep.AnnotatorRegistry.get_annotator("LdrColor")
ann.attach([rp])
rep.orchestrator.step()
for _ in range(args.warmup):
    app.update()
a = np.asarray(ann.get_data())
if a.size and a.ndim == 3:
    from PIL import Image
    Image.fromarray(a[..., :3].astype(np.uint8)).save(os.path.join(args.out, "at_rest.png"))
    print(f"[settle] -> {os.path.join(args.out, 'at_rest.png')}", flush=True)
app.close()
