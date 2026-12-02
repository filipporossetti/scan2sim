"""Prove that the environment is solid by throwing cubes at it.

A stage opening without errors says nothing about collision: PhysX can fail to
cook a mesh and the scene still loads, except the robot walks straight through it.
This project has already seen it happen - 13 million triangles in a single
collider and the BVH does not get built.

Two different tests, because they check two different things:

  DROPS       a dropped cube tests HORIZONTAL surfaces: floor, tables, shelves.
              If it stops at the height of whatever is beneath it, that geometry
              is there. If it sinks through, it is not.
  LAUNCHES    a cube fired horizontally tests VERTICAL surfaces: walls, machine
              sides, cabinets. Drops never touch them, and a scene can have a
              perfect floor and nonexistent walls.

The analytic plane at z=0 is disabled during the test: otherwise it would catch
the cubes itself and there would be no way to tell whether the mesh has collision.

Usage:
  $ISAAC_PY tools/checks/physics_check_isaac.py \
      --usd output/<scene>/5_isaac_usd/scene.usd --out /tmp/physics_check [--video]
"""
import argparse
import os

ap = argparse.ArgumentParser()
ap.add_argument("--usd", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--drops", default="0,0 4,0 0,4 -4,-4 8,6",
                help="'x,y' points onto which a cube is dropped from --drop-height")
ap.add_argument("--launches", default="0,0,1.0,6,0 4,6,1.0,-4,-4 -2,2,1.0,5,3",
                help="horizontal launches 'x,y,z,vx,vy': start position and velocity in m/s")
ap.add_argument("--drop-height", type=float, default=3.0)
ap.add_argument("--size", type=float, default=0.2, help="cube edge length, in meters")
ap.add_argument("--steps", type=int, default=500)
ap.add_argument("--keep-ground", action="store_true",
                help="do NOT disable the plane at z=0 (it is disabled by default: it is the only way "
                     "to know whether it is the mesh that stops the cubes)")
ap.add_argument("--video", action="store_true", help="record the test and assemble an mp4")
ap.add_argument("--fps", type=int, default=24)
ap.add_argument("--every", type=int, default=4, help="one frame every N physics steps")
ap.add_argument("--warmup", type=int, default=14,
                help="RTPT accumulation ticks per frame. With too few ticks the gaussians do not "
                     "manage to cover, leaving the unlit mesh showing underneath: the video comes out dark "
                     "and grainy even though the scene is fine")
ap.add_argument("--pos", default="6,8,2.2", help="video camera position, 'x,y,z'")
ap.add_argument("--look", default="0,0,0.8")
ap.add_argument("--res", default="1280x720")
ap.add_argument("--focal", type=float, default=18.0, help="focal length: higher = tighter on the action")
ap.add_argument("--bg", default="0.35,0.35,0.37")
args = ap.parse_args()

W, H = (int(v) for v in args.res.split("x"))
p3 = lambda s: [float(v) for v in s.split(",")]

from isaacsim import SimulationApp

app = SimulationApp(launch_config={
    "headless": True, "multi_gpu": False, "width": W, "height": H, "renderer": "RaytracedLighting",
    "extra_args": ["--enable", "isaacsim.replicator.nurec_utils", "--enable", "omni.rtx.spg",
                   "--/renderer/multiGpu/enabled=false"]})

import carb.settings
import numpy as np
import omni.replicator.core as rep
import omni.usd
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from isaacsim.replicator.nurec_utils.rendering_setup import enable_omni_rtx_spg, setup_for_rendering

os.makedirs(args.out, exist_ok=True)
cs = carb.settings.get_settings()
if args.video and args.bg.lower() != "off":
    cs.set("/rtx/post/backgroundZeroAlpha/enabled", True)
    cs.set("/rtx/post/backgroundZeroAlpha/backgroundComposite", True)
    cs.set("/rtx/post/backgroundZeroAlpha/blackBackgroundInComposite", False)
    cs.set("/rtx/post/backgroundZeroAlpha/backgroundDefaultColor", p3(args.bg))

enable_omni_rtx_spg(app)
omni.usd.get_context().open_stage(args.usd)
stage = omni.usd.get_context().get_stage()
setup_for_rendering(stage)
for _ in range(10):
    app.update()

gp = stage.GetPrimAtPath("/World/GroundPlane")
if gp.IsValid() and not args.keep_ground:
    gp.SetActive(False)
n_col = sum(1 for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI))
print(f"[check] {n_col} prims with CollisionAPI | plane at z=0 "
      f"{'on' if args.keep_ground or not gp.IsValid() else 'OFF'}", flush=True)

half = args.size / 2
probes = []                                   # (name, prim, start)
for i, d in enumerate(args.drops.split()):
    x, y = p3(d)
    probes.append((f"drop_{i}", (x, y, args.drop_height), (0.0, 0.0, 0.0)))
for i, l in enumerate(args.launches.split()):
    x, y, z, vx, vy = p3(l)
    probes.append((f"launch_{i}", (x, y, z), (vx, vy, 0.0)))

for name, pos, vel in probes:
    c = UsdGeom.Cube.Define(stage, f"/World/probe_{name}")
    c.CreateSizeAttr(args.size)
    UsdGeom.Xformable(c).AddTranslateOp().Set(Gf.Vec3d(*pos))
    UsdGeom.PrimvarsAPI(c).CreatePrimvar("displayColor", __import__("pxr").Sdf.ValueTypeNames.Color3fArray,
                                         UsdGeom.Tokens.constant).Set([Gf.Vec3f(0.9, 0.15, 0.1)])
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    rb = UsdPhysics.RigidBodyAPI.Apply(c.GetPrim())
    rb.CreateVelocityAttr(Gf.Vec3f(*vel))
    UsdPhysics.MassAPI.Apply(c.GetPrim()).CreateMassAttr(1.0)
for _ in range(5):
    app.update()

ann = None
if args.video:
    cam = rep.create.camera(position=tuple(p3(args.pos)), look_at=tuple(p3(args.look)), focal_length=args.focal)
    rp = rep.create.render_product(cam, (W, H))
    ann = rep.AnnotatorRegistry.get_annotator("LdrColor")
    ann.attach([rp])

from isaacsim.core.api import SimulationContext

sim = SimulationContext(stage_units_in_meters=1.0)
sim.initialize_physics()
sim.play()

cache = UsdGeom.XformCache(Usd.TimeCode.Default())
frames = []
for step in range(args.steps):
    sim.step(render=bool(ann))
    if ann is not None and step % args.every == 0:
        rep.orchestrator.step()
        for _ in range(max(args.warmup, 1)):
            app.update()
        a = np.asarray(ann.get_data())
        if a.size and a.ndim == 3:
            frames.append(a[..., :3].astype(np.uint8).copy())

print(f"\n{'probe':12s} {'start':>22s} {'end':>22s} {'displacement':>12s}  result", flush=True)
bad = 0
for name, pos, vel in probes:
    cache.Clear()
    q = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(f"/World/probe_{name}")).ExtractTranslation()
    end = np.array([q[0], q[1], q[2]])
    moved = float(np.linalg.norm(end - np.array(pos)))
    ok = end[2] > -1.0
    bad += not ok
    print(f"{name:12s} {str(tuple(round(v, 2) for v in pos)):>22s} "
          f"{str(tuple(round(float(v), 2) for v in end)):>22s} {moved:11.2f} m  "
          f"{'stopped at z=%.2f' % end[2] if ok else 'FELL INTO THE VOID'}", flush=True)
print(f"\n[check] {len(probes) - bad}/{len(probes)} probes held by the geometry", flush=True)

if frames:
    import glob as _glob
    import subprocess

    from PIL import Image

    for i, f in enumerate(frames):
        Image.fromarray(f).save(os.path.join(args.out, f"_f_{i:04d}.png"))
    exe = next(iter(sorted(_glob.glob(os.path.expanduser(
        "~/miniconda3/envs/*/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-*")))), None)
    mp4 = os.path.join(args.out, "physics.mp4")
    if exe:
        r = subprocess.run([exe, "-y", "-loglevel", "error", "-framerate", str(args.fps),
                            "-i", os.path.join(args.out, "_f_%04d.png"), "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", "-crf", "20", mp4], capture_output=True, text=True)
        if r.returncode == 0:
            for f in _glob.glob(os.path.join(args.out, "_f_*.png")):
                os.remove(f)
            print(f"[check] {mp4}  ({len(frames)} frames)", flush=True)
        else:
            print(f"[check] ffmpeg failed: {r.stderr.strip()[:200]}", flush=True)
    else:
        print("[check] ffmpeg not found: the PNGs are kept", flush=True)
app.close()
