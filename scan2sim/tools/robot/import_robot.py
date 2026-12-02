"""URDF -> USD articulation with Isaac's URDF importer, set up for scripted manipulation.

Written for the X2 + OmniHands of tools/robot/build_x2_urdf.py, generic enough for any
URDF: the base is fixed to the world (no balance controller here: the robot stands, the
arms move), every joint gets a position drive, with the stiffness picked by joint-name
pattern (--gains). The effort limit stays the URDF's, so a drive never pushes harder than
the real motor: a finger closed onto a wall squeezes with at most its own torque.

Output: <out>/<robot>.usd plus the importer's payload/ folder, self-contained.

Usage:
  $ISAAC_PY tools/robot/import_robot.py --urdf output/robots/x2/urdf/x2_omnihand.urdf \\
      --out output/robots/x2/usd [--gpu 0]
"""
import argparse, glob, json, os, sys

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--urdf", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--floating", action="store_true", help="leave the base free (default: fixed)")
# stiffness Nm/rad, damping Nm*s/rad, by regex on the joint name; first match wins
ap.add_argument("--gains", default=json.dumps([
    ["^[LR]_", 3.0, 0.1],                    # OmniHand fingers: 1.8 Nm motors
    ["(hip|knee|ankle|waist)", 2000.0, 100.0],  # held still: the robot does not walk here
    ["(shoulder|elbow|wrist|head)", 400.0, 40.0],
    [".*", 400.0, 40.0]]))
args = ap.parse_args()

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "active_gpu": args.gpu, "physics_gpu": args.gpu, "multi_gpu": False})

from isaacsim.core.utils.extensions import enable_extension

enable_extension("isaacsim.asset.importer.urdf")
app.update()

from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

gains = json.loads(args.gains)
out = os.path.abspath(args.out)
os.makedirs(out, exist_ok=True)
cfg = URDFImporterConfig(
    urdf_path=os.path.abspath(args.urdf),
    usd_path=out,
    fix_base=not args.floating,
    allow_self_collision=False,
    collision_type="Convex Hull",
    joint_drive_type="force",
    joint_target_type="position",
    override_joint_stiffness={p: k for p, k, _ in gains},
    override_joint_damping={p: d for p, _, d in gains},
)
path = URDFImporter(cfg).import_urdf()
print(f"[robot] USD: {path}")

# ---- report what came out: joints, drives, mimics ----
from pxr import Usd, UsdPhysics

stage = Usd.Stage.Open(path)
n_rev = n_drive = n_mimic = 0
for prim in stage.Traverse():
    if prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.PrismaticJoint):
        n_rev += 1
        if prim.HasAPI(UsdPhysics.DriveAPI, "angular") or prim.HasAPI(UsdPhysics.DriveAPI, "linear"):
            n_drive += 1
        if any("Mimic" in s for s in prim.GetAppliedSchemas()):
            n_mimic += 1
roots = [p.GetPath() for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
print(f"[robot] {n_rev} moving joints, {n_drive} with a drive, {n_mimic} mimic; articulation root {roots}")
print(f"[robot] default prim {stage.GetDefaultPrim().GetPath()}; files: "
      + ", ".join(sorted(os.path.relpath(p, out) for p in glob.glob(os.path.join(out, "**", "*.usd*"), recursive=True))[:8]))
app.close()
