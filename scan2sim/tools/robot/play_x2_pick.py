"""Play the IK pick of tools/robot/plan_x2_pick.py in PhysX and say whether the box came up.

The stage (the scene with the box on its table) is opened as it is, and the robot is
added to it in memory, where the plan put it:
  /World/x2            reference to the robot USD (tools/robot/import_robot.py), placed
                       at the plan's base pose;
  /World/x2/root_joint fixed joint world -> pelvis, carrying the ArticulationRootAPI: the
                       base is bolted, there is no balance controller here.
The robot's links have gravity off (the gravity compensation a real arm controller does),
so the position drives track the plan instead of sagging; the box has gravity on.

Every physics step the drive targets are the plan linearly interpolated at that time.
Finger joints stay at 0 (open, flat palm): the grasp is the two palms squeezing the box's
end walls, the squeeze coming from the plan aiming the palms inside the walls. The PhysX
variant of the importer's USD does not couple the OmniHand mimic joints, so the followers
are commanded by hand (multiplier x leader) - at 0 that is 0.

Measured: how far the box's centre of mass rose between the end of the squeeze and the end
of the hold, compared with the lift of the plan; its tilt; how far it slipped in the hands
(box vs palm midpoint). ok = rise >= 80 % of the lift and tilt < 10 deg.

--video renders a camera every 1/fps s with SimulationContext.render(), which updates the
app with simulation switched off, so rendering does not advance the physics (what made scena/check/grasp.mp4 unreliable).

Usage:
  $ISAAC_PY tools/robot/play_x2_pick.py --usd output/VHIT/scena/scene.usda \\
      --plan output/VHIT/scena/x2_pick/plan.json \\
      --robot output/robots/x2/usd/x2_omnihand/x2_omnihand.usda --out output/VHIT/scena/x2_pick \\
      [--video] [--save output/VHIT/scena/scene_x2.usda] [--gpu 0]
"""
import argparse, glob, json, math, os, shutil, subprocess

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--usd", required=True)
ap.add_argument("--plan", required=True)
ap.add_argument("--robot", required=True, help="robot USD from import_robot.py")
ap.add_argument("--out", required=True)
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--hz", type=int, default=240)
ap.add_argument("--finger-armature", type=float, default=1e-3, help="kg m2 on the finger joints")
ap.add_argument("--friction", type=float, default=1.0, help="palm/finger friction (rubber pads; PhysX default would be 0.5)")
ap.add_argument("--start", default=None,
                help="segment to start from, e.g. pre: the joints are SET to where the previous one ends")
ap.add_argument("--video", action="store_true")
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--warmup", type=int, default=8, help="RTX ticks per frame, physics off")
ap.add_argument("--pov", action="store_true", help="camera on the robot's head, turning with it")
ap.add_argument("--pov-pitch", type=float, default=35.0, help="deg down from the head's forward")
ap.add_argument("--cam-pos", default=None, help="world 'x,y,z' of the camera (overrides --cam)")
ap.add_argument("--cam-look", default=None, help="world 'x,y,z' it looks at (default: the box)")
ap.add_argument("--focal", type=float, default=18.0, help="mm (horizontal aperture 20.955 mm)")
ap.add_argument("--video-name", default="pick.mp4")
ap.add_argument("--res", default="960x720")
ap.add_argument("--cam", default="0.9,-1.0,0.55", help="camera offset from the box, in the ROBOT frame (fwd,left,up)")
ap.add_argument("--save", default=None, help="also write the stage with the robot to this .usda")
args = ap.parse_args()
W, H = (int(v) for v in args.res.split("x"))

from isaacsim import SimulationApp

app = SimulationApp(launch_config={
    "headless": True, "multi_gpu": False, "active_gpu": args.gpu, "physics_gpu": args.gpu,
    "width": W, "height": H, "renderer": "RaytracedLighting",
    "extra_args": ["--enable", "isaacsim.replicator.nurec_utils", "--enable", "omni.rtx.spg",
                   "--/renderer/multiGpu/enabled=false"]})

import numpy as np
import omni.usd
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

plan = json.load(open(args.plan))
os.makedirs(args.out, exist_ok=True)
omni.usd.get_context().open_stage(os.path.abspath(args.usd))   # absolute: relative refs do not compose otherwise
stage = omni.usd.get_context().get_stage()
for _ in range(10):
    app.update()

# ---------------------------------------------------------------- robot in the stage
bp = plan["base"]["pos"]
yaw = math.radians(plan["base"]["yaw_deg"])
qyaw = Gf.Quatd(math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
robot = stage.DefinePrim("/World/x2", "Xform")
robot.GetReferences().AddReference(os.path.abspath(args.robot))
xf = UsdGeom.Xformable(robot)
xf.ClearXformOpOrder()
xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*bp))
xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(qyaw)
for _ in range(5):
    app.update()

pelvis = next((p for p in Usd.PrimRange(robot) if p.GetName() == "pelvis"), None)
if pelvis is None:
    raise SystemExit("[pick] no pelvis link in the robot USD")
for p in Usd.PrimRange(robot):
    if p.HasAPI(UsdPhysics.ArticulationRootAPI):
        p.RemoveAPI(UsdPhysics.ArticulationRootAPI)       # moved onto the fixed root joint below
    if p.HasAPI(UsdPhysics.RigidBodyAPI):
        PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateDisableGravityAttr(True)
root = UsdPhysics.FixedJoint.Define(stage, "/World/x2/root_joint")
root.CreateBody1Rel().SetTargets([pelvis.GetPath()])
root.CreateLocalPos0Attr(Gf.Vec3f(*bp))
root.CreateLocalRot0Attr(Gf.Quatf(qyaw))
root.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
root.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
# A fresh articulation root has PhysX self-collision ON by default (the importer's "off" was
# on the root it had, and only for Newton): the OmniHand hulls overlap the wrist's at the
# mount, and the hands blow up to NaN on the first step.
pa = PhysxSchema.PhysxArticulationAPI.Apply(root.GetPrim())
pa.CreateEnabledSelfCollisionsAttr(False)
pa.CreateSolverPositionIterationCountAttr(32)       # the squeeze is a contact problem
pa.CreateSolverVelocityIterationCountAttr(4)
# The OmniHand phalanges weigh 5-18 g (inertia ~1e-7 kg m2) at the end of a 3 kg arm: with
# no armature the finger joints go non-finite as soon as the arm accelerates. 1e-3 kg m2 is
# the order of a geared finger motor's reflected inertia.
for p in Usd.PrimRange(robot):
    if p.IsA(UsdPhysics.RevoluteJoint) and p.GetName()[:2] in ("L_", "R_"):
        PhysxSchema.PhysxJointAPI.Apply(p).CreateArmatureAttr(args.finger_armature)

if args.friction:
    mat = UsdShade.Material.Define(stage, "/World/x2_palm_material")
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr(args.friction)
    pm.CreateDynamicFrictionAttr(args.friction)
    # the colliders sit inside instanceable prims, which cannot be edited: bind on the hand
    # LINKS, stronger than descendants, and the binding reaches the instanced colliders
    for p in Usd.PrimRange(robot):
        if p.HasAPI(UsdPhysics.RigidBodyAPI) and p.GetName()[:2] in ("L_", "R_"):
            UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")

if args.save:
    stage.GetRootLayer().Export(os.path.abspath(args.save))
    print(f"[pick] stage with the robot: {args.save}", flush=True)

box = stage.GetPrimAtPath(plan["object"]["prim"])
if not box.HasAPI(UsdPhysics.RigidBodyAPI):
    box = next(p for p in Usd.PrimRange(box) if p.HasAPI(UsdPhysics.RigidBodyAPI))
com_local = Gf.Vec3d(*UsdPhysics.MassAPI(box).GetCenterOfMassAttr().Get())

ann = None
if args.video:
    import omni.replicator.core as rep
    from isaacsim.replicator.nurec_utils.rendering_setup import enable_omni_rtx_spg, setup_for_rendering

    enable_omni_rtx_spg(app)
    setup_for_rendering(stage)
    light = UsdLux.DistantLight.Define(stage, "/World/preview_light")   # the stage has none
    light.CreateIntensityAttr(2500)
    UsdGeom.Xformable(light).AddRotateXYZOp().Set(Gf.Vec3f(-40, 20, 0))
    f = np.array([math.cos(yaw), math.sin(yaw), 0])
    l = np.array([-math.sin(yaw), math.cos(yaw), 0])
    c = np.array(plan["object"]["pos"]) + [0, 0, 0.1]
    o = [float(v) for v in args.cam.split(",")]
    pos = c + o[0] * f + o[1] * l + [0, 0, o[2]]
    if args.cam_pos:
        pos = np.array([float(v) for v in args.cam_pos.split(",")])
    look = np.array([float(v) for v in args.cam_look.split(",")]) if args.cam_look else c
    if args.pov:
        # The robot's own view, a camera prim CHILD of the head link so it turns with the
        # torso: where the front RGB-D sensor is (its URDF joint origin on head_pitch_link),
        # 5 cm further out of the shell, looking forward and --pov-pitch degrees down. USD
        # cameras look down their -Z with +Y up; the link has x forward, z up.
        head = next(p for p in Usd.PrimRange(robot) if p.GetName() == "head_pitch_link")
        a_ = math.radians(args.pov_pitch)
        d = np.array([math.cos(a_), 0, -math.sin(a_)])        # view direction, link frame
        u = np.array([math.sin(a_), 0, math.cos(a_)])         # image up
        R = np.column_stack([np.cross(u, -d), u, -d])          # camera X, Y, Z in link axes
        M = Gf.Matrix4d(1.0)
        M.SetRotateOnly(Gf.Matrix3d(*R.T.flatten().tolist()))  # Gf rows are the images of the axes
        M.SetTranslateOnly(Gf.Vec3d(0.0576 + 0.05, -0.0112, -0.0484))
        camp = UsdGeom.Camera.Define(stage, head.GetPath().AppendChild("pov_camera"))
        camp.AddTransformOp().Set(M)
        camp.CreateFocalLengthAttr(args.focal)
        camp.CreateHorizontalApertureAttr(20.955)
        camp.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
        cam = camp.GetPath().pathString
        print(f"[pick] POV camera {cam}", flush=True)
    else:
        cam = rep.create.camera(position=tuple(pos), look_at=tuple(look),
                                focal_length=args.focal, clipping_range=(0.01, 100.0))
    ann = rep.AnnotatorRegistry.get_annotator("LdrColor")
    ann.attach([rep.create.render_product(cam, (W, H))])

# ---------------------------------------------------------------- simulate
from isaacsim.core.api import SimulationContext
from isaacsim.core.experimental.prims import Articulation

sim = SimulationContext(stage_units_in_meters=1.0, physics_dt=1.0 / args.hz, rendering_dt=1.0 / args.hz)
sim.initialize_physics()
sim.play()
art = Articulation("/World/x2")
sim.step(render=False)
names = list(art.dof_names)
idx = {n: i for i, n in enumerate(names)}
missing = [n for n in plan["joints"] if n not in idx]
if missing:
    raise SystemExit(f"[pick] plan joints not in the articulation: {missing}")
print(f"[pick] articulation: {len(names)} dofs", flush=True)

S = plan["samples"]
if args.start:
    k0 = next(k for k, s in enumerate(S) if s["seg"] == args.start) - 1
    t_off = S[k0]["t"]
    S = [dict(s, t=s["t"] - t_off) for s in S[k0:]]
    plan["segments"] = [dict(g, t_end=g["t_end"] - t_off) for g in plan["segments"]]
    print(f"[pick] starting at '{args.start}': joints set to the plan at t={t_off:.2f} s", flush=True)
ts = np.array([s["t"] for s in S])
Q = np.zeros((len(S), len(names)))
for k, s in enumerate(S):
    for n, v in s["q"].items():
        Q[k, idx[n]] = v


arm_idx = [idx[n] for n in plan["joints"]]


def target(t):
    k = int(np.clip(np.searchsorted(ts, t) - 1, 0, len(S) - 2))
    u = float(np.clip((t - ts[k]) / max(ts[k + 1] - ts[k], 1e-9), 0, 1))
    return (1 - u) * Q[k] + u * Q[k + 1]


art.set_dof_positions(Q[0][None])
art.set_dof_position_targets(Q[0][None])
cache = UsdGeom.XformCache(Usd.TimeCode.Default())


def world(prim, p=Gf.Vec3d(0, 0, 0)):
    return np.array(cache.GetLocalToWorldTransform(prim).Transform(p))


def box_state():
    cache.Clear()
    M = cache.GetLocalToWorldTransform(box)
    z = M.TransformDir(Gf.Vec3d(0, 0, 1)).GetNormalized()
    return np.array(M.Transform(com_local)), math.degrees(math.acos(max(-1.0, min(1.0, z[2]))))


palms = [next(p for p in Usd.PrimRange(robot) if p.GetName() == n) for n in ("L_palm", "R_palm")]
pelvis0 = world(pelvis)
seg_end = {}
for s in plan["segments"]:
    seg_end[s["seg"]] = s["t_end"]
t_settle, t_end = seg_end["settle"], seg_end["hold"]
steps = int((t_end + 0.5) * args.hz)
frames, every = [], max(1, round(args.hz / args.fps))
log, before = [], None
for i in range(steps):
    t = i / args.hz
    art.set_dof_position_targets(target(t)[None])
    sim.step(render=False)
    if before is None and t >= t_settle:
        cache.Clear()
        before = (*box_state(), (world(palms[0]) + world(palms[1])) / 2)
    if i % (args.hz // 10) == 0:
        c, tl = box_state()
        pl, pr = world(palms[0]), world(palms[1])
        qa = np.asarray(art.get_dof_positions())[0]
        err = np.abs(qa - target(t))[arm_idx]
        log.append({"t": round(t, 2), "box_com": [round(float(v), 4) for v in c], "tilt_deg": round(tl, 2),
                    "palm_gap": round(float(np.linalg.norm(pl - pr)), 4), "palm_z": round(float((pl[2] + pr[2]) / 2), 4),
                    "worst_joint": names[arm_idx[int(err.argmax())]], "worst_err_rad": round(float(err.max()), 3),
                    # the box's own axes in the world: which way it tips (up = its z, long side = its x)
                    "box_x": [round(v, 3) for v in cache.GetLocalToWorldTransform(box).TransformDir(Gf.Vec3d(1, 0, 0)).GetNormalized()],
                    "box_z": [round(v, 3) for v in cache.GetLocalToWorldTransform(box).TransformDir(Gf.Vec3d(0, 0, 1)).GetNormalized()],
                    "palm_l": [round(float(v), 3) for v in pl], "palm_r": [round(float(v), 3) for v in pr],
                    # the left palm's own axes in the world (the palm turning, or the box turning in it)
                    "palm_l_x": [round(v, 3) for v in cache.GetLocalToWorldTransform(palms[0]).TransformDir(Gf.Vec3d(1, 0, 0)).GetNormalized()],
                    "palm_l_z": [round(v, 3) for v in cache.GetLocalToWorldTransform(palms[0]).TransformDir(Gf.Vec3d(0, 0, 1)).GetNormalized()]})
    if ann is not None and i % every == 0:
        for _ in range(args.warmup):
            sim.render()                       # /app/player/playSimulations off: no physics step
        a = np.asarray(ann.get_data())
        if a.size and a.ndim == 3:
            frames.append(a[..., :3].astype(np.uint8).copy())

cache.Clear()
com1, tilt1 = box_state()
mid1 = (world(palms[0]) + world(palms[1])) / 2
com0, tilt0, mid0 = before
rise = com1[2] - com0[2]
hand_rise = mid1[2] - mid0[2]
slip = (com1 - com0) - (mid1 - mid0)
pelvis_drift = np.linalg.norm(world(pelvis) - pelvis0)
lift = plan["grasp"]["lift_m"]
ok = rise >= 0.8 * lift and tilt1 < 10
res = {"ok": bool(ok), "lift_planned_m": lift, "hands_rose_m": float(hand_rise), "box_com_rose_m": float(rise),
       "slip_m": float(np.linalg.norm(slip)), "tilt_deg": float(tilt1), "pelvis_drift_m": float(pelvis_drift),
       "trace": log}
if "goal" in plan:
    # a pick-and-place (tools/robot/plan_x2_transfer.py): judged on where the box ends up -
    # its base on the target table, near the target spot, upright
    g = plan["goal"]
    cache.Clear()
    base_now = np.array(cache.GetLocalToWorldTransform(box).ExtractTranslation())
    off = float(np.linalg.norm(base_now[:2] - np.array(g["base_xy"])))
    dz = float(base_now[2] - g["table_z"])
    peak = max(e["box_com"][2] for e in log) - log[0]["box_com"][2]
    ok = off < g["tol_m"] and abs(dz) < 0.02 and tilt1 < 10
    caption = f"placed {off*1000:.0f} mm from the target, tilt {tilt1:.1f} deg"
    res.update({"ok": bool(ok), "goal_offset_m": off, "base_over_table_m": dz, "peak_rise_m": float(peak)})
    msg = (f"box carried {peak*1000:.0f} mm up at most, ends {off*1000:.0f} mm from the target spot, base "
           f"{dz*1000:+.0f} mm from the table top, tilted {tilt1:.1f} deg; pelvis moved {pelvis_drift*1000:.1f} mm")
else:
    caption = f"box up {rise*1000:.0f} mm of {lift*1000:.0f}, tilt {tilt1:.1f} deg"
    msg = (f"lift {lift*1000:.0f} mm planned: hands up {hand_rise*1000:.0f} mm, "
           f"box centre of mass up {rise*1000:.0f} mm, slipped {np.linalg.norm(slip)*1000:.0f} mm, "
           f"tilted {tilt1:.1f} deg; pelvis moved {pelvis_drift*1000:.1f} mm")
json.dump(res, open(os.path.join(args.out, "pick.json"), "w"), indent=1)
print(f"[pick] {'OK  ' if ok else 'FAIL'} {msg}", flush=True)

if frames:
    import cv2

    for k in range(len(frames)):
        cv2.putText(frames[k], f"X2 IK pick  t={k * every / args.hz:.2f}s", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    last = frames[-1].copy()
    cv2.putText(last, f"{'ok' if ok else 'FAIL'}: {caption}",
                (20, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
    frames += [last] * args.fps
    exe = shutil.which("ffmpeg") or next(iter(sorted(glob.glob(
        os.path.join(os.environ.get("CONDA_ENVS", "/data/conda_envs"),
        "*/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-*")))), None)
    mp4 = os.path.join(args.out, args.video_name)
    if exe:
        r = subprocess.run([exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{W}x{H}", "-r", str(args.fps), "-i", "-", "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", "-crf", "20", mp4],
                           input=np.stack(frames).tobytes(), capture_output=True)
        print(f"[pick] video: {mp4}" if r.returncode == 0 else f"[pick] ffmpeg failed: {r.stderr.decode()[:200]}")
    else:
        print("[pick] ffmpeg not found: no video")
app.close()
