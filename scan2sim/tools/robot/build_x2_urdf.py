"""One URDF for the AgiBot X2 Ultra with its two OmniHands, from the teleop repo.

The teleop repo (robot descriptions for the X2 and the OmniHand) keeps the body and the hands apart:
  assets/x2/x2_ultra.urdf                    body, 31 DoF, stock hand molded on the wrist
  assets/agibot_hand/omnihand_{left,right}.urdf   16 joints per hand, 6 of them mimic
and bolts them together only in its MuJoCo builder (assets/x2/build_x2_scene.py). This
does the same bolt in URDF, with the numbers of assets/x2/arm_spec.toml ([arm.*.hand]
mount_xyz / mount_rpy), so the Isaac URDF importer and tools/robot/urdf_kin.py read the
same robot the teleop sim drives:

  - each hand's L_/R_palm hangs off <side>_wrist_roll_link through a fixed joint at the
    mount (the hand URDF's own base_link and its identity L_palm_joint are dropped);
  - the wrist meshes are the *_nohand.STL crops the MuJoCo builder writes, so the stock
    hand does not sit inside the OmniHand;
  - meshes are copied next to the URDF (meshes/x2, meshes/hand): the output folder
    stands on its own.

Usage:
  python tools/robot/build_x2_urdf.py [--teleop $REPOS/teleop] --out DIR
"""
import argparse, copy, os, shutil, sys
import xml.etree.ElementTree as ET

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--teleop", default=os.path.join(os.environ.get("REPOS", "/data/repos"), "teleop"), help="clone of the teleop repository (X2 + OmniHand descriptions)")
ap.add_argument("--out", required=True)
a = ap.parse_args()

X2 = os.path.join(a.teleop, "assets", "x2")
HAND = os.path.join(a.teleop, "assets", "agibot_hand")
# assets/x2/arm_spec.toml, [arm.left.hand] / [arm.right.hand]
MOUNTS = {"left": ("omnihand_left.urdf", "L_palm", "0 0 -0.0415", "3.14159265 0 -1.57079633"),
          "right": ("omnihand_right.urdf", "R_palm", "0 0 -0.0415", "3.14159265 0 1.57079633")}

for p in (os.path.join(X2, "x2_ultra.urdf"), *(os.path.join(HAND, m[0]) for m in MOUNTS.values())):
    if not os.path.exists(p):
        sys.exit(f"[ERROR] missing {p}")

out = os.path.abspath(a.out)
os.makedirs(os.path.join(out, "meshes", "x2"), exist_ok=True)
os.makedirs(os.path.join(out, "meshes", "hand"), exist_ok=True)


def remesh(root, src_dir, sub, rename=None):
    for m in root.iter("mesh"):
        base = os.path.basename(m.get("filename"))
        base = (rename or {}).get(base, base)
        src = os.path.join(src_dir, "meshes", base)
        if not os.path.exists(src):
            sys.exit(f"[ERROR] missing mesh {src}")
        shutil.copy2(src, os.path.join(out, "meshes", sub, base))
        m.set("filename", f"meshes/{sub}/{base}")


robot = ET.parse(os.path.join(X2, "x2_ultra.urdf")).getroot()
robot.set("name", "x2_ultra_omnihand")
remesh(robot, X2, "x2", {f"{s}_wrist_roll_link.STL": f"{s}_wrist_roll_link_nohand.STL"
                         for s in ("left", "right")})

for side, (urdf, palm, xyz, rpy) in MOUNTS.items():
    hand = ET.parse(os.path.join(HAND, urdf)).getroot()
    remesh(hand, HAND, "hand")
    for el in hand:
        if el.tag == "link" and el.get("name") == "base_link":
            continue
        if el.tag == "joint" and el.find("child").get("link") == palm:
            continue
        if el.tag == "material" and robot.find(f"material[@name='{el.get('name')}']") is not None:
            continue
        robot.append(copy.deepcopy(el))
    j = ET.SubElement(robot, "joint", name=f"{side}_hand_mount_joint", type="fixed")
    ET.SubElement(j, "origin", xyz=xyz, rpy=rpy)
    ET.SubElement(j, "parent", link=f"{side}_wrist_roll_link")
    ET.SubElement(j, "child", link=palm)

ET.indent(robot)
dst = os.path.join(out, "x2_omnihand.urdf")
ET.ElementTree(robot).write(dst, xml_declaration=True, encoding="utf-8")
n_j = sum(1 for j in robot.iter("joint") if j.get("type") != "fixed")
print(f"[x2] {dst}: {len(robot.findall('link'))} links, {n_j} moving joints")
