"""Prove in PhysX what tools/checks/grasp_check.py proves in MuJoCo: the object can be picked up.

The USD carrying a RigidBodyAPI, a mass and convex colliders says the object CAN move; it
does not say a gripper holds it. This is the GRASP test of grasp_check.py rebuilt in
Isaac, same numbers, so the two simulators answer the same question:

  a two-finger gripper squeezes the object across its short side (Y) at mid height with
  a limited force per finger, then lifts 10 cm. The object's centre of mass must go up
  with the hand and it must not swing round the fingers.

The gripper is a KINEMATIC hand moved by hand, and two dynamic pads hanging from it on
prismatic joints. Each joint has a position drive aiming at the centre with maxForce = the
squeeze: the pad stops on the wall and pushes with exactly that force, as in MuJoCo.

Friction: PhysX AVERAGES the two materials (MuJoCo takes the larger), so the pads get the
object's own friction - the pair is then the object's value, as in the MuJoCo test.

The video renders the stage as it is: gaussians and mesh move with the rigid body, the
pads are red boxes.

Usage:
  $ISAAC_PY tools/checks/grasp_check_isaac.py --usd output/<scene>/5_isaac_usd/scene.usd \\
      --out output/<scene>/5_isaac_usd/grasp [--force 15] [--gpu 0]
"""
import argparse
import glob
import json
import math
import os
import shutil
import subprocess

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--usd", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--body", default="/World/Environment")
ap.add_argument("--force", type=float, default=15.0, help="squeeze per finger, N")
ap.add_argument("--lift", type=float, default=0.10, help="metres")
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--hz", type=int, default=240, help="physics steps per second")
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--warmup", type=int, default=14, help="RTX ticks per frame, see physics_check_isaac.py")
ap.add_argument("--pos", default="-0.42,-0.29,0.28",
                help="camera 'x,y,z' from the object's base (the MuJoCo video's view)")
ap.add_argument("--look", default="0,0,0.07")
ap.add_argument("--focal", type=float, default=18.0)
ap.add_argument("--res", default="960x720")
ap.add_argument("--bg", default="0.35,0.35,0.37")
ap.add_argument("--no-video", action="store_true")
args = ap.parse_args()

W, H = (int(v) for v in args.res.split("x"))
p3 = lambda s: [float(v) for v in s.split(",")]

from isaacsim import SimulationApp

app = SimulationApp(launch_config={
    "headless": True, "multi_gpu": False, "active_gpu": args.gpu, "physics_gpu": args.gpu,
    "width": W, "height": H, "renderer": "RaytracedLighting",
    "extra_args": ["--enable", "isaacsim.replicator.nurec_utils", "--enable", "omni.rtx.spg",
                   "--/renderer/multiGpu/enabled=false"]})

import carb.settings
import numpy as np
import omni.replicator.core as rep
import omni.usd
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from isaacsim.replicator.nurec_utils.rendering_setup import enable_omni_rtx_spg, setup_for_rendering

os.makedirs(args.out, exist_ok=True)
video = not args.no_video
cs = carb.settings.get_settings()
if video:
    cs.set("/rtx/post/backgroundZeroAlpha/enabled", True)
    cs.set("/rtx/post/backgroundZeroAlpha/backgroundComposite", True)
    cs.set("/rtx/post/backgroundZeroAlpha/blackBackgroundInComposite", False)
    cs.set("/rtx/post/backgroundZeroAlpha/backgroundDefaultColor", p3(args.bg))

enable_omni_rtx_spg(app)
omni.usd.get_context().open_stage(os.path.abspath(args.usd))   # relative: the references do not compose
stage = omni.usd.get_context().get_stage()
setup_for_rendering(stage)
for _ in range(10):
    app.update()

body = stage.GetPrimAtPath(args.body)
if not body.IsValid() or not body.HasAPI(UsdPhysics.RigidBodyAPI):
    raise SystemExit(f"[grasp] {args.body} is not a rigid body: export it with --rigid-body")
mass = UsdPhysics.MassAPI(body).GetMassAttr().Get()
com = np.array(UsdPhysics.MassAPI(body).GetCenterOfMassAttr().Get())
pieces = [p for p in Usd.PrimRange(body) if p.HasAPI(UsdPhysics.CollisionAPI)]
friction = None
for p in Usd.PrimRange(body):
    if p.HasAPI(UsdPhysics.MaterialAPI):
        friction = UsdPhysics.MaterialAPI(p).GetStaticFrictionAttr().Get()
print(f"[grasp] {args.body}: {mass:g} kg, centre of mass {[round(float(v), 3) for v in com]} m, "
      f"{len(pieces)} collision pieces, friction {friction:.2f}", flush=True)

# Everything below is laid out in the OBJECT's frame and carried into the world by its
# pose: on its own stage it sits at the origin, placed in a scene (place_asset.py) it is on
# a table somewhere, turned. The squeeze is across its own short side (local Y) either way.
body_tf = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(body)
body_rot = body_tf.ExtractRotationQuat()
base = body_tf.ExtractTranslation()
if base.GetLength() > 1e-6:
    print(f"[grasp] object placed at ({base[0]:.3f}, {base[1]:.3f}, {base[2]:.3f}): "
          f"test and camera follow it", flush=True)

# Extent of the COLLISION, not of the visual mesh or the splats: that is what the pads meet.
bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_], useExtentsHint=False)
box = Gf.Range3d()
for p in pieces:
    box.UnionWith(bbox.ComputeRelativeBound(p, body).ComputeAlignedRange())
lo, hi = np.array(box.GetMin()), np.array(box.GetMax())
print(f"[grasp] collision extent (object frame) x {lo[0]:.3f}..{hi[0]:.3f}  y {lo[1]:.3f}..{hi[1]:.3f}  "
      f"z {lo[2]:.3f}..{hi[2]:.3f} m", flush=True)

open_y = hi[1] + 0.04
gz = 0.5 * (lo[2] + hi[2])
hand_start = body_tf.Transform(Gf.Vec3d(float(com[0]), float(com[1]), float(gz)))

mat = UsdShade.Material.Define(stage, "/World/Gripper/PadMaterial")
pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
pm.CreateStaticFrictionAttr(friction or 0.6)
pm.CreateDynamicFrictionAttr(friction or 0.6)
pm.CreateRestitutionAttr(0.0)



def unlit(path, rgb):
    """NuRec stages carry no light (it flattens the gaussians): anything added is black
    unless it lights itself."""
    m = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
    sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return m


if video and base.GetLength() < 1e-6:
    # a floor to see the lift against; visual only, the collision is still /World/GroundPlane.
    # Not in a scene: there the object stands on the scene's own table.
    floor = UsdGeom.Cube.Define(stage, "/World/Gripper/floor")
    floor.CreateSizeAttr(1.0)
    UsdGeom.Xformable(floor).AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.0015))
    UsdGeom.Xformable(floor).AddScaleOp().Set(Gf.Vec3f(1.2, 1.2, 0.002))
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(unlit("/World/Gripper/FloorLook", (0.45, 0.45, 0.47)))
pad_look = unlit("/World/Gripper/PadLook", (0.9, 0.1, 0.1))

hand = UsdGeom.Xform.Define(stage, "/World/Gripper/hand")
hand_op = hand.AddTranslateOp()
hand_op.Set(hand_start)
hand.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(body_rot)
rb = UsdPhysics.RigidBodyAPI.Apply(hand.GetPrim())
rb.CreateKinematicEnabledAttr(True)

for name, side in (("left", 1.0), ("right", -1.0)):
    pad = UsdGeom.Cube.Define(stage, f"/World/Gripper/{name}")
    pad.CreateSizeAttr(1.0)
    x = UsdGeom.Xformable(pad)
    x.AddTranslateOp().Set(hand_start + body_tf.TransformDir(Gf.Vec3d(0, side * open_y, 0)))
    x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(body_rot)     # joint Y = object's Y
    x.AddScaleOp().Set(Gf.Vec3f(0.06, 0.01, 0.05))          # the MuJoCo pad: 6 x 1 x 5 cm
    pad.CreateDisplayColorAttr([Gf.Vec3f(0.85, 0.15, 0.15)])
    UsdPhysics.CollisionAPI.Apply(pad.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(pad.GetPrim())
    UsdPhysics.MassAPI.Apply(pad.GetPrim()).CreateMassAttr(0.05)
    PhysxSchema.PhysxRigidBodyAPI.Apply(pad.GetPrim()).CreateDisableGravityAttr(True)   # gravcomp
    UsdShade.MaterialBindingAPI.Apply(pad.GetPrim()).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    UsdShade.MaterialBindingAPI(pad.GetPrim()).Bind(pad_look)

    j = UsdPhysics.PrismaticJoint.Define(stage, f"/World/Gripper/{name}_joint")
    j.CreateBody0Rel().SetTargets([hand.GetPath()])
    j.CreateBody1Rel().SetTargets([pad.GetPath()])
    j.CreateAxisAttr("Y")
    j.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0))
    j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    j.CreateLowerLimitAttr(min(0.0, side * open_y))
    j.CreateUpperLimitAttr(max(0.0, side * open_y))
    drv = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "linear")
    drv.CreateTypeAttr("force")
    drv.CreateTargetPositionAttr(side * open_y)        # open until the object has settled
    drv.CreateStiffnessAttr(2000.0)
    drv.CreateDampingAttr(20.0)
    drv.CreateMaxForceAttr(args.force)                 # the squeeze: a pad on the wall pushes this much
for _ in range(5):
    app.update()

ann = None
if video:
    cam = rep.create.camera(position=tuple(np.add(p3(args.pos), base)), look_at=tuple(np.add(p3(args.look), base)),
                            focal_length=args.focal,
                            clipping_range=(0.01, 100.0))   # default near plane is 1 m: all black here
    rp = rep.create.render_product(cam, (W, H))
    ann = rep.AnnotatorRegistry.get_annotator("LdrColor")
    ann.attach([rp])

from isaacsim.core.api import SimulationContext

sim = SimulationContext(stage_units_in_meters=1.0, physics_dt=1.0 / args.hz, rendering_dt=1.0 / args.hz)
sim.initialize_physics()
sim.play()

cache = UsdGeom.XformCache(Usd.TimeCode.Default())


def com_world():
    cache.Clear()
    return np.array(cache.GetLocalToWorldTransform(body).Transform(Gf.Vec3d(*com.tolist())))


def tilt():
    cache.Clear()
    z = cache.GetLocalToWorldTransform(body).TransformDir(Gf.Vec3d(0, 0, 1)).GetNormalized()
    return math.degrees(math.acos(max(-1.0, min(1.0, z[2]))))


drives = [UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(f"/World/Gripper/{n}_joint"), "linear")
          for n in ("left", "right")]
frames, every = [], max(1, round(args.hz / args.fps))
com0, closed, T = None, False, 3.5
for step in range(int(T * args.hz)):
    t = step / args.hz
    if t > 0.3 and not closed:                         # settle on the floor first, then squeeze
        for d in drives:
            d.GetTargetPositionAttr().Set(0.0)         # aim past the wall: force-limited
        closed = True
    if com0 is None and t >= 1.0:
        com0 = com_world()
    lift = 0.0 if t < 1.0 else min(args.lift, args.lift * (t - 1.0))
    hand_op.Set(hand_start + Gf.Vec3d(0, 0, lift))
    sim.step(render=bool(ann))
    if ann is not None and step % every == 0:
        rep.orchestrator.step()
        for _ in range(max(args.warmup, 1)):
            app.update()
        a = np.asarray(ann.get_data())
        if a.size and a.ndim == 3:
            frames.append(a[..., :3].astype(np.uint8).copy())

rise = com_world()[2] - com0[2]
tl = tilt()
good = abs(rise - args.lift) < 0.01 and tl < 10
print(f"[grasp] GRASP   {'ok  ' if good else 'FAIL'} fingers {args.force:g} N each, friction "
      f"{friction:.2f}: hand up {args.lift*1000:.0f} mm, centre of mass up {rise*1000:.0f} mm, "
      f"tilted {tl:.1f} deg", flush=True)
json.dump({"ok": bool(good), "force": args.force, "lift": args.lift, "com_rise": float(rise),
           "tilt_deg": tl}, open(os.path.join(args.out, "grasp.json"), "w"), indent=2)

if frames:
    import cv2

    for i in range(len(frames)):
        cv2.putText(frames[i], f"PhysX GRASP: {args.force:g} N per finger, lift {args.lift*100:g} cm  "
                    f"t={i * every / args.hz:.2f}s", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2, cv2.LINE_AA)
    last = frames[-1].copy()
    cv2.putText(last, f"{'ok' if good else 'FAIL'}: centre of mass up {rise*1000:.0f} mm, tilted {tl:.1f} deg",
                (20, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
    frames += [last] * int(1.5 * args.fps)
    # ffmpeg is not on PATH: the one bundled with imageio_ffmpeg, as in the other scripts here
    exe = shutil.which("ffmpeg") or next(iter(sorted(glob.glob(os.path.expanduser(
        "~/miniconda3/envs/*/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-*")))), None)
    mp4 = os.path.join(args.out, "grasp.mp4")
    if not exe:
        print("[grasp] ffmpeg not found: no video", flush=True)
    else:
        r = subprocess.run([exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{W}x{H}", "-r", str(args.fps), "-i", "-", "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", "-crf", "20", mp4],
                           input=np.stack(frames).tobytes(), capture_output=True)
        print(f"[grasp] video: {mp4}" if r.returncode == 0 else
              f"[grasp] ffmpeg failed: {r.stderr.decode()[:200]}", flush=True)
app.close()
