"""Stand a robot in an environment, in a given posture: the scene to drive it from.

import_robot.py makes the robot USD (every joint at 0: for the G2 that is a T-pose 2.2 m
wide) and environment.sh the scene (5_isaac_usd/scene.usd, floor at z=0). This joins the
two in a new folder, self-contained like 5_isaac_usd:

  <out>/scene.usd          the environment's stage with /World/<name> added
  <out>/mesh.usd, ...      the environment's other files, hard-linked
  <out>/<name>/            the robot USD folder, hard-linked

The robot is placed with its lowest point on the floor, at --at and --yaw. The posture
(--pose, joint -> radians, mimic joints following the URDF's leader) is written twice: as
the links' transforms, through the USD joint frames, so the stage shows it before Play;
and as every drive's target, so the drives hold it once the physics runs. The base stays
bolted (the importer's fixed root joint), the joints start at the posture (JointStateAPI)
and carry some armature; the links have gravity off, as an arm
controller's gravity compensation would do; self-collision is off on the articulation
root (PhysX defaults it on, and the gripper hulls overlap the wrists' at the mount).

--check plays the stage for a few seconds and reports how far the joints and the base
moved from the posture: a robot authored wrong drifts, falls through or goes NaN there.

Usage:
  $ISAAC_PY tools/scene/place_robot.py output/<scene>/5_isaac_usd \\
      output/robots/g2/usd/g2_crs_omnipicker/g2_crs_omnipicker.usda --urdf <robot.urdf> \\
      --out output/<scene>/5_isaac_usd_g2 --name G2 --at X,Y --yaw DEG \\
      [--pose '{"idx21_arm_l_joint1": 1.5, ...}'] [--check] [--gpu 0]
"""
import argparse, json, math, os, shutil, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "robot"))
import numpy as np
from urdf_kin import URDF

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("scene_dir", help="the environment's 5_isaac_usd")
ap.add_argument("robot", help="robot USD from import_robot.py")
ap.add_argument("--urdf", required=True, help="the URDF the robot USD was imported from")
ap.add_argument("--out", required=True, help="new folder: the scene with the robot")
ap.add_argument("--name", default="robot", help="prim name: /World/<name>")
ap.add_argument("--at", required=True, help="'x,y' of the base on the floor")
ap.add_argument("--yaw", type=float, default=0.0, help="degrees, the base's +x from world +x")
ap.add_argument("--pose", default="{}", help="JSON {joint: rad}; joints not in it stay at 0")
ap.add_argument("--armature", type=float, default=0.01, help="kg m2 (or kg) on every moving joint")
ap.add_argument("--check", action="store_true", help="play the stage and measure the drift")
ap.add_argument("--seconds", type=float, default=3.0)
ap.add_argument("--gpu", type=int, default=0)
a = ap.parse_args()

scene_dir, out = os.path.abspath(a.scene_dir), os.path.abspath(a.out)
robot_dir = os.path.dirname(os.path.abspath(a.robot))
for p in (os.path.join(scene_dir, "scene.usd"), a.robot, a.urdf):
    if not os.path.exists(p):
        sys.exit(f"[ERROR] missing {p}")
if os.path.exists(out):
    sys.exit(f"[ERROR] {out} exists: remove it first")
urdf = URDF(a.urdf)
q = json.loads(a.pose)
unknown = [j for j in q if j not in urdf.joints]
if unknown:
    sys.exit(f"[ERROR] --pose joints not in the URDF: {unknown}")
x, y = (float(v) for v in a.at.split(","))

# ---- the folder: environment and robot hard-linked, scene.usd copied to be edited ----
os.makedirs(out)
for f in os.listdir(scene_dir):
    src = os.path.join(scene_dir, f)
    if os.path.isfile(src) and f not in ("scene.usd", "README.txt"):
        os.link(src, os.path.join(out, f))
shutil.copy2(os.path.join(scene_dir, "scene.usd"), os.path.join(out, "scene.usd"))
shutil.copytree(robot_dir, os.path.join(out, a.name), copy_function=os.link)
robot_ref = "./" + os.path.join(a.name, os.path.basename(a.robot))

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "active_gpu": a.gpu, "physics_gpu": a.gpu, "multi_gpu": False})

from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

stage = Usd.Stage.Open(os.path.join(out, "scene.usd"))
rp = f"/World/{a.name}"
robot = stage.DefinePrim(rp, "Xform")
robot.GetReferences().AddReference(robot_ref)
links = {p.GetName(): p for p in Usd.PrimRange(robot) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
missing = [l for l in urdf.links if l not in links]
if missing:
    print(f"[robot] URDF links with no rigid body in the USD (merged by the importer?): {missing}")

# ---- posture: each child link where its joint puts it, relative to the parent link ----
# From the USD joint frames, not from the URDF's FK: the importer re-bases the joint
# frames, and links posed by the URDF break the joints - PhysX snaps them back on the
# first step and the robot goes NaN. Row-vector matrices (USD): child-in-parent =
# frame1^-1 * rotation about the axis * frame0.
def frame(pos, rot):
    return Gf.Matrix4d().SetTransform(Gf.Rotation(Gf.Quatd(rot)), Gf.Vec3d(pos))


AXES = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}
n_pose = 0
for p in Usd.PrimRange(robot):
    if not p.IsA(UsdPhysics.Joint) or p.GetName() not in urdf.joints:
        continue
    j = UsdPhysics.Joint(p)
    b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
    if len(b0) != 1 or len(b1) != 1 or b1[0].GetParentPath() != b0[0]:
        continue                       # the root joint, or a child not nested in its parent
    move = Gf.Matrix4d(1)
    v = urdf.value(q, p.GetName())
    if p.IsA(UsdPhysics.RevoluteJoint):
        move.SetRotate(Gf.Rotation(AXES[UsdPhysics.RevoluteJoint(p).GetAxisAttr().Get()], math.degrees(v)))
    elif p.IsA(UsdPhysics.PrismaticJoint):
        move.SetTranslate(AXES[UsdPhysics.PrismaticJoint(p).GetAxisAttr().Get()] * v)
    L = frame(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get()).GetInverse() * move * \
        frame(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get())
    xf = UsdGeom.Xformable(stage.GetPrimAtPath(b1[0]))
    xf.ClearXformOpOrder()             # own op names: the importer's may be float, these double
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "pose").Set(L.ExtractTranslation())
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble, "pose").Set(L.ExtractRotationQuat())
    n_pose += 1

# ---- drives hold it; gravity off on the links; no self-collision ----
n_drive = 0
for p in Usd.PrimRange(robot):
    name = p.GetName()
    kind = "angular" if p.IsA(UsdPhysics.RevoluteJoint) else "linear" if p.IsA(UsdPhysics.PrismaticJoint) else None
    if kind and name in urdf.joints:
        v = math.degrees(urdf.value(q, name)) if kind == "angular" else urdf.value(q, name)
        UsdPhysics.DriveAPI.Apply(p, kind).CreateTargetPositionAttr(v)
        # PhysX starts an articulation at the joint state, not at the links' transforms:
        # without it the drives swing every joint from 0 to the posture on the first steps,
        # and the 50-200 g gripper links go NaN within a second.
        js = PhysxSchema.JointStateAPI.Apply(p, kind)
        js.CreatePositionAttr(v)
        js.CreateVelocityAttr(0.0)
        # and armature, so they hold when the robot is driven later on
        PhysxSchema.PhysxJointAPI.Apply(p).CreateArmatureAttr(a.armature)
        n_drive += 1
    if p.HasAPI(UsdPhysics.RigidBodyAPI):
        PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateDisableGravityAttr(True)
    if p.HasAPI(UsdPhysics.ArticulationRootAPI):
        PhysxSchema.PhysxArticulationAPI.Apply(p).CreateEnabledSelfCollisionsAttr(False)

# ---- on the floor: lowest point of the posed robot at z=0 ----
bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(robot).ComputeAlignedRange()
yaw = math.radians(a.yaw)
xf = UsdGeom.Xformable(robot)
xf.ClearXformOpOrder()
xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(x, y, -bb.GetMin()[2]))
xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)))
bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(robot).ComputeAlignedRange()
stage.GetRootLayer().Save()
print(f"[robot] {rp} -> {robot_ref} at ({x:.2f}, {y:.2f}, {xf.GetOrderedXformOps()[0].Get()[2]:.3f}) "
      f"yaw {a.yaw:.0f} deg; {n_pose} links posed, {n_drive} drive targets")
print(f"[robot] bounds {np.round(bb.GetMin(), 2).tolist()} .. {np.round(bb.GetMax(), 2).tolist()}")

if a.check:
    import omni.usd
    from isaacsim.core.api import SimulationContext
    from isaacsim.core.experimental.prims import Articulation

    omni.usd.get_context().open_stage(os.path.join(out, "scene.usd"))   # absolute, or refs do not compose
    for _ in range(10):
        app.update()
    sim = SimulationContext(stage_units_in_meters=1.0)
    sim.initialize_physics()
    sim.play()
    art = Articulation(rp)
    sim.step(render=False)
    names = list(art.dof_names)
    want = np.array([urdf.value(q, n) if n in urdf.joints else 0.0 for n in names])
    from omni.physx import get_physx_interface
    root_link = next(p for p in Usd.PrimRange(omni.usd.get_context().get_stage().GetPrimAtPath(rp))
                     if p.HasAPI(UsdPhysics.RigidBodyAPI))
    p0 = np.array(get_physx_interface().get_rigidbody_transformation(str(root_link.GetPath()))["position"])
    for _ in range(int(a.seconds * 60)):
        sim.step(render=False)
    got = np.asarray(art.get_dof_positions().numpy()).ravel()
    p1 = np.array(get_physx_interface().get_rigidbody_transformation(str(root_link.GetPath()))["position"])
    err = np.abs(got - want)
    k = int(np.argmax(err))
    ok = np.isfinite(got).all() and err.max() < math.radians(3) and np.linalg.norm(p1 - p0) < 0.01
    print(f"[check] {len(names)} dofs after {a.seconds:.0f} s: worst {names[k]} off by "
          f"{math.degrees(err[k]):.2f} deg; base {root_link.GetName()} at {np.round(p1, 3).tolist()}, "
          f"moved {1000 * np.linalg.norm(p1 - p0):.1f} mm -> {'OK' if ok else 'FAILED'}")
    sim.stop()
app.close()
