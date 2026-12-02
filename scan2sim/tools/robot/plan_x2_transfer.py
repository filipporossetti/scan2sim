"""Hard-coded two-handed pick-and-place for the X2 + OmniHands: box from one table to another.

The robot stands still between the two tables (base fixed, legs straight) and does the
transfer by turning at the waist. The pick and the place are the same bimanual grasp as
tools/robot/plan_x2_pick.py (palms flat on the box's two short end walls, fingers
forward, squeezing --squeeze metres inside the walls), with two differences:

  - the grip height is set from the rim (--grip-below), the whole palm on the wall: any
    higher and the thin contact strip lets the box tip on the lift (20 deg at 3.5 cm);
  - waist_pitch is in the IK, so the torso leans in when the arms alone fall short.

Given the pelvis position and the pick and place spots (x,y on the two table tops), the
box's long axis is set across the robot at both (perpendicular to the pelvis -> spot
line); the base yaw is halfway between the two directions, so the waist turns by the same
angle either way. Sequence:

  pre -> approach -> grasp -> settle -> lift          (waist turned to the pick side)
  -> turn        waist yaw only, the arms locked: the box swings round at the same radius
  -> carry       palms in a line to above the place spot
  -> lower       down until the box's base is --gap above the table
  -> release     palms out; the box drops the last --gap
  -> retreat     palms up -> hold

Every sample is checked against the environment (arm/hand links, and the box itself while
it is held); where the IK falls short of a target the error is printed, and at `lower`
that shortfall is how far the box drops when released.

Output: the scene with the box moved to the pick spot (--scene-out, a .usda next to the
input stage) and the plan (--out) for tools/robot/play_x2_pick.py, which also checks
where the box ends up (plan["goal"]).

Usage:
  python tools/robot/plan_x2_transfer.py --scene output/VHIT/scena/scene.usda \\
      --pelvis=-0.14,0.34 --pick=-0.68,0.18 --place=0.36,0.46 \\
      --box-mesh output/VHIT/scatola/1_mesh/mesh_light.ply \\
      --env-mesh output/VHIT/ambiente/1_mesh/mesh.ply \\
      --urdf output/robots/x2/urdf/x2_omnihand.urdf \\
      --scene-out output/VHIT/scena/scene_transfer.usda --out output/VHIT/scena/x2_transfer/plan.json
"""
import argparse, json, os, re, sys, time
import numpy as np
import trimesh
import xml.etree.ElementTree as ET
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from urdf_kin import URDF, rot_axis, rot_rpy, tf

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--scene", required=True, help="stage .usda with the object in it (it gets moved)")
ap.add_argument("--object", default="vaschetta")
ap.add_argument("--pelvis", required=True, help="x,y of the robot")
ap.add_argument("--pick", required=True, help="x,y of the box centre on the first table")
ap.add_argument("--place", required=True, help="x,y of the box centre on the second table")
ap.add_argument("--box-mesh", required=True)
ap.add_argument("--env-mesh", required=True)
ap.add_argument("--urdf", required=True)
ap.add_argument("--scene-out", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--squeeze", type=float, default=0.035)
ap.add_argument("--open", type=float, default=0.07)
ap.add_argument("--above", type=float, default=0.10)
ap.add_argument("--lift", type=float, default=0.12)
ap.add_argument("--grip-below", type=float, default=0.07,
                help="palm centre below the rim, m (at 3.5 cm half the palm is over the rim and the box tips 20 deg)")
ap.add_argument("--gap", type=float, default=0.01, help="box base over the table when released, m")
ap.add_argument("--finger-pitch", type=float, default=0.0,
                help="deg the fingers point down from forward (90 = straight down), palm still on the "
                     "side wall. With fingers forward the wrist yaw link, 1.2 cm proud of the palm face "
                     "and 8-19 cm behind it, lies along a deep box's wall and becomes the contact: the "
                     "box pivots on the wrists (45 x 34 cm KLT: 20 deg on the lift, then dropped). "
                     "Pitched down, the wrist rides over the rim")
ap.add_argument("--depth", type=float, default=0.0,
                help="m: palms moved this far AWAY from the robot from the box centre. The palms bear "
                     "mostly near their heel, so the line the box pivots on sits nearer the robot than "
                     "the palm centres: the far side drops (1.1 kg KLT: 20 deg on the lift at 0)")
ap.add_argument("--step", type=float, default=0.01)
a = ap.parse_args()
p2 = lambda s: np.array([float(v) for v in s.split(",")])
pelvis_xy, pick_xy, place_xy = p2(a.pelvis), p2(a.pick), p2(a.place)

# ------------------------------------------------------------------ geometry
box = trimesh.load(a.box_mesh, force="mesh")
bb = box.bounds
Lx, Ly, Hz = bb[1] - bb[0]
ctr = (bb[0] + bb[1]) / 2                      # box frame: origin at the base centre (asset)
box_pts = box.vertices[np.random.default_rng(0).choice(len(box.vertices), 600, replace=False)]

env = trimesh.load(a.env_mesh, force="mesh", process=False)
keep = np.linalg.norm(env.vertices[env.faces[:, 0], :2] - pelvis_xy, axis=1) < 1.5
env = trimesh.Trimesh(env.vertices, env.faces[keep], process=False)
up = env.face_normals[:, 2] > 0.95
cz = env.triangles_center


def top_z(xy, yaw):
    """Table height under a box footprint: the highest up-facing face inside it."""
    R = rot_axis([0, 0, 1], yaw)[:2, :2]
    loc = (cz[:, :2] - xy) @ R
    inside = up & (np.abs(loc[:, 0]) < Lx / 2) & (np.abs(loc[:, 1]) < Ly / 2) & (cz[:, 2] > 0.3)
    return float(np.percentile(cz[inside, 2], 95))


rad1, rad2 = pick_xy - pelvis_xy, place_xy - pelvis_xy
dir1, dir2 = np.arctan2(rad1[1], rad1[0]), np.arctan2(rad2[1], rad2[0])
turn = (dir2 - dir1 + np.pi) % (2 * np.pi) - np.pi
yaw_base = dir1 + turn / 2
wy1, wy2 = dir1 - yaw_base, dir2 - yaw_base            # waist yaw at pick / at place
yaw_box1, yaw_box2 = dir1 + np.pi / 2, dir2 + np.pi / 2   # long axis across the robot
z1, z2 = top_z(pick_xy, yaw_box1), top_z(place_xy, yaw_box2)
print(f"[plan] box {Lx:.3f} x {Ly:.3f} x {Hz:.3f}; pick table {z1:.3f} m at {np.linalg.norm(rad1):.3f} m, "
      f"place table {z2:.3f} m at {np.linalg.norm(rad2):.3f} m; waist turns {np.degrees(turn):+.0f} deg "
      f"({np.degrees(wy1):+.0f} -> {np.degrees(wy2):+.0f})")

robot = URDF(a.urdf)
root = ET.parse(a.urdf).getroot()
T0 = robot.fk({})
U = os.path.dirname(os.path.abspath(a.urdf))
link_pts = {}
for ln in root.findall("link"):
    pts = []
    for v in ln.findall("visual"):
        m = v.find("geometry/mesh")
        if m is None:
            continue
        o = v.find("origin")
        O = tf(rot_rpy(*map(float, (o.get("rpy") or "0 0 0").split())),
               list(map(float, (o.get("xyz") or "0 0 0").split()))) if o is not None else np.eye(4)
        P = trimesh.load(os.path.join(U, m.get("filename")), force="mesh").vertices
        P = P[np.random.default_rng(0).choice(len(P), min(len(P), 400), replace=False)]
        pts.append(P @ O[:3, :3].T + O[:3, 3])
    if pts:
        link_pts[ln.get("name")] = np.vstack(pts)
sole = min((T0[k][:3, :3] @ p.T).T.min(0)[2] + T0[k][2, 3] for k, p in link_pts.items() if "ankle_roll" in k)
base_p = np.array([pelvis_xy[0], pelvis_xy[1], -sole + 0.002])
base = tf(rot_axis([0, 0, 1], yaw_base), base_p)
print(f"[plan] robot base {np.round(base_p, 3)}, yaw {np.degrees(yaw_base):.1f} deg")

near = (np.linalg.norm(env.vertices[:, :2] - pelvis_xy, axis=1) < 1.2) & (env.vertices[:, 2] > 0.05)
envp = np.unique(np.round(env.vertices[near] / 0.01), axis=0) * 0.01
env_kd = cKDTree(envp)

ARM = [f"{s}_{j}_joint" for s in ("left", "right") for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw",
                                                            "elbow", "wrist_yaw", "wrist_pitch", "wrist_roll")]
active = ARM + ["waist_pitch_joint"]
rest = {n: 0.0 for n in active}
rest["left_elbow_joint"] = rest["right_elbow_joint"] = -0.4
moving = [k for k in link_pts if set(robot.chain(k)) & (set(active) | {"waist_yaw_joint"})]
static = [k for k in link_pts if k not in moving]

PALM = {}
for s, pre in (("left", "L_"), ("right", "R_")):
    W = np.linalg.inv(T0[f"{s}_wrist_roll_link"])
    P = np.vstack([p @ (W @ T0[k])[:3, :3].T + (W @ T0[k])[:3, 3] for k, p in link_pts.items() if k.startswith(pre)])
    band = P[np.abs(P[:, 2] + 0.10) < 0.03]
    PALM[s] = np.array([0.0, band[:, 1].min() if s == "left" else band[:, 1].max(), -0.10])
    lo_x = P[:, 0].min()
    HANDPTS = P - [0.0, 0.0, -0.10]       # hand points from the palm centre, wrist-roll axes


def clearance(q, held=None):
    """Arm/hand links (and the held box, `held` = its points in the left wrist frame)
    against the environment. Returns (distance, what)."""
    T = robot.fk(q, base)
    best = (np.inf, None)
    for k in moving:
        w = link_pts[k] @ T[k][:3, :3].T + T[k][:3, 3]
        d = env_kd.query(w, distance_upper_bound=0.5, workers=-1)[0].min()
        if d < best[0]:
            best = (d, k)
    if held is not None:
        M = T["left_wrist_roll_link"]
        d = env_kd.query(held @ M[:3, :3].T + M[:3, 3], distance_upper_bound=0.5, workers=-1)[0].min()
        if d < best[0]:
            best = (d, "box")
    return best


Tb = robot.fk({}, base)
cs = min((env_kd.query(link_pts[k] @ Tb[k][:3, :3].T + Tb[k][:3, 3])[0].min(), k) for k in static)
print(f"[plan] body (legs, pelvis) clearance {cs[0]:.3f} m ({cs[1]})")


def frame(dir_):
    f = np.array([np.cos(dir_), np.sin(dir_), 0.0])
    l = np.array([-np.sin(dir_), np.cos(dir_), 0.0])
    return f, l


def palms(xy, dir_, zc, out, dz=0.0):
    """Palm-face targets on the two short end walls of a box centred at xy, radial dir_,
    `out` outside the walls, palm centres at height zc + dz."""
    f, l = frame(dir_)
    cxy = np.array([xy[0], xy[1], zc + dz]) + a.depth * f
    return {"left": cxy + l * (Lx / 2 + out), "right": cxy - l * (Lx / 2 + out)}


def solve(tg, q0, dir_, iters=80):
    f, l = frame(dir_)
    pch = np.radians(a.finger_pitch)
    axes = [((0, 0, -1), np.cos(pch) * f - np.sin(pch) * np.array([0.0, 0.0, 1.0])), ((0, 1, 0), l)]
    targets = [{"link": f"{s}_wrist_roll_link", "offset": PALM[s], "pos": tg[s], "axes": axes, "wr": 0.3}
               for s in ("left", "right")]
    q, e = robot.ik(targets, q0, active, base=base, iters=iters, rest=rest, w_rest=0.01)
    return q, max(np.linalg.norm(e[0:3]), np.linalg.norm(e[9:12]))


grip1 = z1 + Hz - a.grip_below          # palm centre height at pick
grip2 = z2 + a.gap + Hz - a.grip_below  # ... at the place, box base --gap over the table
# how far the hand reaches under the palm centre, held as the IK holds it: fingers (-z)
# pitched --finger-pitch down from forward, palm normal (y) across, thumb (x) = y x z
_p = np.radians(a.finger_pitch)
_zw = -np.array([np.cos(_p), 0.0, -np.sin(_p)])      # link z in a frame (forward, left, up)
_yw = np.array([0.0, 1.0, 0.0]); _xw = np.cross(_yw, _zw)
below = -(HANDPTS @ np.column_stack([_xw, _yw, _zw]).T)[:, 2].min()
print(f"[plan] grip {a.grip_below * 100:.1f} cm below the rim, fingers {a.finger_pitch:.0f} deg down: "
      f"palms at {grip1:.3f} (pick), {grip2:.3f} (place); hand bottom {below:.3f} below the palm, "
      f"{(grip1 - below - z1) * 100:+.1f} cm over the pick table")
if grip1 - below < z1 + 0.005:
    print("[plan] WARNING: the hand reaches the pick table: raise the grip (smaller --grip-below)")

# ------------------------------------------------------------------ sequence
samples, report = [], []
t = 0.0
q = dict(rest)
q["waist_yaw_joint"] = wy1
worst = 0.0
held = None


def add(name, pts, dur):
    """pts: list of (u, q, err); appends timed samples, checks clearance, reports."""
    global t, q, worst
    seg_clear = (np.inf, None)
    for u, qn, ep in pts:
        cl = clearance(qn, held)
        samples.append({"t": round(t + u * dur, 4), "seg": name, "q": {k: float(v) for k, v in qn.items()},
                        "palm_err_mm": round(1000 * ep, 1), "clearance_m": round(float(cl[0]), 3), "closest": cl[1]})
        worst = max(worst, ep)
        if cl[0] < seg_clear[0]:
            seg_clear = cl
    t += dur
    q = dict(pts[-1][1])
    report.append({"seg": name, "t_end": round(t, 3), "pos_err_mm": round(1000 * pts[-1][2], 1),
                   "min_clearance_m": round(float(seg_clear[0]), 3), "closest_link": seg_clear[1]})
    print(f"[plan] {name:9s} t={t:5.1f}s  {len(pts):3d} samples  palm error {1000 * pts[-1][2]:5.1f} mm  "
          f"clearance {seg_clear[0]:.3f} m ({seg_clear[1]})", flush=True)


def line(name, a_tg, b_tg, dur, dir_):
    n = max(2, int(np.ceil(max(np.linalg.norm(b_tg[s] - a_tg[s]) for s in b_tg) / a.step)))
    pts, qq = [], q
    for i in range(1, n + 1):
        u = i / n
        qq, ep = solve({s: (1 - u) * a_tg[s] + u * b_tg[s] for s in b_tg}, qq, dir_)
        pts.append((u, qq, ep))
    add(name, pts, dur)


def hold(name, dur):
    add(name, [(1.0, dict(q), 0.0)], dur)


t0 = time.time()
pre1 = palms(pick_xy, dir1, grip1, a.open, a.above)
# The first pose has no previous one to start from. From the arms hanging at rest, with
# the torso turned, the solver can settle in a wrong minimum with the palms 40 cm off
# (VHIT_OFFICIAL, waist at +69 deg); so it also starts from arms held forward, and from
# arms forward and bent, and keeps the best.
seeds = [dict(q)]
for sp, el in ((-0.8, -1.0), (-1.2, -0.6), (-0.5, -1.5)):
    s = dict(q)
    for side in ("left", "right"):
        s[f"{side}_shoulder_pitch_joint"], s[f"{side}_elbow_joint"] = sp, el
    seeds.append(s)
q, ep = min((solve(pre1, s, dir1, iters=400) for s in seeds), key=lambda r: r[1])
samples.append({"t": 0.0, "seg": "start", "q": {k: float(v) for k, v in q.items()}, "palm_err_mm": round(1000 * ep, 1)})
print(f"[plan] start (pre-grasp over the pick table) palm error {1000 * ep:.1f} mm")
line("approach", pre1, palms(pick_xy, dir1, grip1, a.open), 1.2, dir1)
line("grasp", palms(pick_xy, dir1, grip1, a.open), palms(pick_xy, dir1, grip1, -a.squeeze), 1.5, dir1)
hold("settle", 0.8)
T = robot.fk(q, base)
held = (box_pts - [ctr[0], ctr[1], 0]) @ rot_axis([0, 0, 1], yaw_box1).T + [pick_xy[0], pick_xy[1], z1]
held = (held - T["left_wrist_roll_link"][:3, 3]) @ T["left_wrist_roll_link"][:3, :3]   # into the wrist frame
line("lift", palms(pick_xy, dir1, grip1, -a.squeeze), palms(pick_xy, dir1, grip1, -a.squeeze, a.lift), 2.0, dir1)

# turn: waist yaw only, everything else as it is
n = max(2, int(np.ceil(abs(wy2 - wy1) / np.radians(3))))
pts = []
for i in range(1, n + 1):
    u = i / n
    qq = dict(q)
    qq["waist_yaw_joint"] = (1 - u) * wy1 + u * wy2
    pts.append((u, qq, 0.0))
add("turn", pts, 3.0 * abs(turn) / np.pi + 1.0)

# where the turn left the palms, and on to the place spot
T = robot.fk(q, base)
now = {s: T[f"{s}_wrist_roll_link"][:3, :3] @ PALM[s] + T[f"{s}_wrist_roll_link"][:3, 3] for s in ("left", "right")}
above2 = palms(place_xy, dir2, grip2, -a.squeeze, a.lift + max(0.0, grip1 - grip2))
line("carry", now, above2, 1.5, dir2)
line("lower", above2, palms(place_xy, dir2, grip2, -a.squeeze), 2.0, dir2)
hold("rest", 0.5)
held = None
line("release", palms(place_xy, dir2, grip2, -a.squeeze), palms(place_xy, dir2, grip2, a.open), 1.2, dir2)
line("retreat", palms(place_xy, dir2, grip2, a.open), palms(place_xy, dir2, grip2, a.open, a.above), 1.2, dir2)
hold("hold", 1.5)
print(f"[plan] worst palm error {1000 * worst:.1f} mm; {time.time() - t0:.0f} s")

# ------------------------------------------------------------------ outputs
txt = open(a.scene).read()
blk = re.search(r'(def Xform "%s".*?\n    \})' % re.escape(a.object), txt, re.S)
if not blk:
    sys.exit(f"[ERROR] no /World/{a.object} in {a.scene}")
start = np.array([pick_xy[0], pick_xy[1], z1]) - rot_axis([0, 0, 1], yaw_box1) @ [ctr[0], ctr[1], 0]
new = re.sub(r"xformOp:translate = \([^)]*\)", "xformOp:translate = (%.4f, %.4f, %.4f)" % (start[0], start[1], z1 + 0.005), blk.group(1))
new = re.sub(r"xformOp:rotateXYZ = \([^)]*\)", "xformOp:rotateXYZ = (0, 0, %.2f)" % np.degrees(yaw_box1), new)
out_txt = txt.replace(blk.group(1), new)
out_txt = re.sub(r'doc = "[^"]*"', 'doc = "VHIT, transfer task: box on the metal table, to be moved to the white one '
                 '(written by tools/robot/plan_x2_transfer.py)"', out_txt, count=1)
open(a.scene_out, "w").write(out_txt)
print(f"[plan] stage with the box at the pick spot: {a.scene_out}")

os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
goal_c = np.array([place_xy[0], place_xy[1], z2])
json.dump({
    "robot_urdf": os.path.abspath(a.urdf),
    "base": {"pos": base_p.tolist(), "yaw_deg": float(np.degrees(yaw_base))},
    "object": {"prim": f"/World/{a.object}", "pos": [float(pick_xy[0]), float(pick_xy[1]), z1],
               "yaw_deg": float(np.degrees(yaw_box1)), "size": [float(Lx), float(Ly), float(Hz)]},
    "goal": {"base_xy": place_xy.tolist(), "table_z": z2, "yaw_deg": float(np.degrees(yaw_box2)), "tol_m": 0.04},
    "grasp": {"height": grip1, "squeeze_m": a.squeeze, "lift_m": a.lift,
              "palm_offset": {k: v.tolist() for k, v in PALM.items()}},
    "joints": active + ["waist_yaw_joint"],
    "segments": report,
    "samples": samples,
}, open(a.out, "w"), indent=1)
print(f"[plan] {a.out}: {len(samples)} samples, {t:.1f} s")
