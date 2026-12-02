"""Hard-coded two-handed pick of a box for the X2 + OmniHands, solved with IK.

The scene gives the box (its pose in the stage, its size from its mesh) and the table it
sits on (the environment mesh). This places the robot and writes the joint trajectory:

  placement  the robot faces the box with the box's long axis across its chest (yaw = box
             yaw - 90 deg; --robot-yaw to set it, the palms then close across whatever
             width of the box that leaves across the chest), --standoff metres behind the table edge; base fixed there,
             pelvis at standing height (soles on the floor).
  grasp      both palms flat on the two walls across the robot (by default the SHORT ends), fingers forward, thumbs up,
             at mid height of the box (or higher if the hand would touch the table);
             the palms are aimed --squeeze metres INSIDE the walls: the arm drives
             cannot get there, and the gap is what squeezes (arm stiffness x gap).
  sequence   home -> up (palms straight up in front of the chest, behind the
             table edge, fingers turning forward once over the table) -> raise (forward over the table) -> pre (outside the ends, above) -> approach (down to grasp height)
             -> grasp (in, squeeze) -> lift (--lift up) -> hold.
             After `raise` every segment is a straight line of the palms, solved every
             --step metres, so the hands do not sweep through the table between poses.

Every sample is checked against the environment mesh (robot link meshes vs table/walls,
floor excluded): the minimum clearance per segment is printed and saved.

Output (--out, JSON): base pose, joint names, the timed samples {t, q}; the Isaac player
(tools/robot/play_x2_pick.py) interpolates linearly between them.

Usage:
  python tools/robot/plan_x2_pick.py --scene output/VHIT/scena/scene.usda --object vaschetta \\
      --box-mesh output/VHIT/scatola/1_mesh/mesh_light.ply \\
      --env-mesh output/VHIT/ambiente/1_mesh/mesh.ply \\
      --urdf output/robots/x2/urdf/x2_omnihand.urdf --out output/VHIT/scena/x2_pick/plan.json
"""
import argparse, json, os, re, sys, time
import numpy as np
import trimesh
import xml.etree.ElementTree as ET
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from urdf_kin import URDF, rot_axis, rot_rpy, tf

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--scene", required=True, help="stage .usda with the object placed in it")
ap.add_argument("--object", default="vaschetta", help="prim name under /World")
ap.add_argument("--box-mesh", required=True)
ap.add_argument("--env-mesh", required=True)
ap.add_argument("--urdf", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--robot-yaw", type=float, default=None,
                help="deg; default box yaw - 90 (box long axis across the chest)")
ap.add_argument("--depth", type=float, default=0.0,
                help="m: move the grip forward along the robot's axis from the box centre (put it over the\n                centre of mass, or the box pivots about the line between the palms)")
ap.add_argument("--standoff", type=float, default=0.20, help="pelvis behind the table edge, m")
ap.add_argument("--squeeze", type=float, default=0.035, help="palm target inside each wall, m")
ap.add_argument("--open", type=float, default=0.07, help="palm outside each wall before closing, m")
ap.add_argument("--above", type=float, default=0.12, help="pre-grasp height over the grasp, m")
ap.add_argument("--lift", type=float, default=0.12)
ap.add_argument("--step", type=float, default=0.01, help="IK sample spacing along a segment, m")
a = ap.parse_args()

# ------------------------------------------------------------------ scene
txt = open(a.scene).read()
blk = re.search(r'def Xform "%s".*?\n    \}' % re.escape(a.object), txt, re.S)
if not blk:
    sys.exit(f"[ERROR] no /World/{a.object} in {a.scene}")
tr = np.array([float(v) for v in re.search(r"xformOp:translate = \(([^)]*)\)", blk.group(0)).group(1).split(",")])
rx = np.array([float(v) for v in re.search(r"xformOp:rotateXYZ = \(([^)]*)\)", blk.group(0)).group(1).split(",")])
assert abs(rx[0]) < 1e-6 and abs(rx[1]) < 1e-6, "object tilted: only yaw handled"
yaw_box = np.radians(rx[2])
bb = trimesh.load(a.box_mesh, force="mesh").bounds
Lx, Ly, Hz = bb[1] - bb[0]
ex, ey = np.array([np.cos(yaw_box), np.sin(yaw_box), 0]), np.array([-np.sin(yaw_box), np.cos(yaw_box), 0])
box_c = tr + ex * (bb[0, 0] + bb[1, 0]) / 2 + ey * (bb[0, 1] + bb[1, 1]) / 2   # base centre
print(f"[plan] box {Lx:.3f} x {Ly:.3f} x {Hz:.3f} m at {np.round(tr, 3)}, yaw {rx[2]:.1f} deg")

# robot frame: forward f, left l (the palms close along it), up z
if a.robot_yaw is None:
    yaw_r = yaw_box - np.pi / 2
    f = np.array([np.cos(yaw_r), np.sin(yaw_r), 0])
    l = np.array([-np.sin(yaw_r), np.cos(yaw_r), 0])
    if l @ ex < 0:
        l, f = -l, -f
        yaw_r += np.pi
else:
    yaw_r = np.radians(a.robot_yaw)
    f = np.array([np.cos(yaw_r), np.sin(yaw_r), 0])
    l = np.array([-np.sin(yaw_r), np.cos(yaw_r), 0])
# the palms close across the robot (along l): half the box's footprint in that direction
half = abs(ex @ l) * Lx / 2 + abs(ey @ l) * Ly / 2
print(f"[plan] robot yaw {np.degrees(yaw_r):.1f} deg: palms close across {2 * half:.3f} m of box")

env = trimesh.load(a.env_mesh, force="mesh", process=False)
keep = np.linalg.norm(env.vertices[env.faces[:, 0], :2] - box_c[:2], axis=1) < 2.0
env = trimesh.Trimesh(env.vertices, env.faces[keep], process=False)   # scenes are 10M+ faces
up = env.face_normals[:, 2] > 0.95
cz = env.triangles_center
top = up & (np.abs(cz[:, 2] - tr[2]) < 0.03) & (np.linalg.norm(cz[:, :2] - box_c[:2], axis=1) < 0.8)
proj = (cz[top] - box_c) @ f
lat = (cz[top] - box_c) @ l
edge = -proj[(np.abs(lat) < 0.15)].min()      # table edge, behind the box centre, on the robot's side
table_z = np.median(cz[top][:, 2])
print(f"[plan] table top z {table_z:.3f}, edge {edge:.3f} m from the box centre")

robot = URDF(a.urdf)
root = ET.parse(a.urdf).getroot()
T0 = robot.fk({})
U = os.path.dirname(os.path.abspath(a.urdf))

# link point clouds (visual meshes, subsampled) for the clearance check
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

base_p = box_c - f * (edge + a.standoff)
base_p[2] = -sole + 0.002
base = tf(rot_axis([0, 0, 1], yaw_r), base_p)
print(f"[plan] robot base {np.round(base_p, 3)}, yaw {np.degrees(yaw_r):.1f} deg")

# The environment near the robot, floor excluded, thinned to one point per 1 cm voxel: the
# full mesh is millions of vertices and a KD query per sample over it is what made this slow.
near = (np.linalg.norm(env.vertices[:, :2] - base_p[:2], axis=1) < 1.2) & (env.vertices[:, 2] > 0.05)
envp = np.unique(np.round(env.vertices[near] / 0.01), axis=0) * 0.01
env_kd = cKDTree(envp)
print(f"[plan] clearance against {len(envp)} environment points (1 cm voxels, floor excluded)")


def clearance(q, links):
    T = robot.fk(q, base)
    best = (np.inf, None)
    for k in links:
        w = link_pts[k] @ T[k][:3, :3].T + T[k][:3, 3]
        d = env_kd.query(w, distance_upper_bound=0.5, workers=-1)[0].min()
        if d < best[0]:
            best = (d, k)
    return best


# ------------------------------------------------------------------ IK set-up
ARM = {s: [f"{s}_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                                     "wrist_yaw", "wrist_pitch", "wrist_roll")] for s in ("left", "right")}
active = ARM["left"] + ARM["right"]
rest = {n: 0.0 for n in active}
rest["left_elbow_joint"] = rest["right_elbow_joint"] = -0.4    # arm_spec.toml [pose] rest
# only the arms move: the rest of the body is checked once, the arm links at every sample
moving = [k for k in link_pts if set(robot.chain(k)) & set(active)]
static = [k for k in link_pts if k not in moving]
c = clearance({}, static)
print(f"[plan] body (legs, torso, head) clearance {c[0]:.3f} m ({c[1]}); {len(moving)} arm/hand links checked per sample")

# palm contact point in the wrist-roll frame: palm centre (arm_spec ee_offset z -0.10), on
# the palm face. The left palm faces the link's -y, the right one its +y (ee_axes back).
PALM = {}
for s, pre in (("left", "L_"), ("right", "R_")):
    W = np.linalg.inv(T0[f"{s}_wrist_roll_link"])
    P = np.vstack([p @ (W @ T0[k])[:3, :3].T + (W @ T0[k])[:3, 3] for k, p in link_pts.items() if k.startswith(pre)])
    band = P[np.abs(P[:, 2] + 0.10) < 0.03]
    y = band[:, 1].min() if s == "left" else band[:, 1].max()
    PALM[s] = np.array([0.0, y, -0.10])
    lo_x = P[:, 0].min()          # thumb is +x: this is how far the hand reaches DOWN once thumb-up
print(f"[plan] palm faces at y {PALM['left'][1]:+.3f} (left) / {PALM['right'][1]:+.3f} (right) of the wrist axis; "
      f"hand reaches {-lo_x:.3f} m below the palm centre")

# fingers (-z) forward, palm normal across (both hands: link +y = robot left), thumb (+x) up
AXES = [((0, 0, -1), f), ((0, 1, 0), l)]
grasp_z = max(tr[2] + Hz / 2, table_z - lo_x + 0.015)
depth = box_c + a.depth * f                 # palms centred on the box's depth, + --depth
print(f"[plan] grasp height {grasp_z:.3f} (box {tr[2]:.3f}..{tr[2] + Hz:.3f})")


def palms(out, dz):
    """World targets of the two palm faces: `out` metres outside the end walls, dz over grasp_z."""
    c = depth.copy()
    c[2] = grasp_z + dz
    return {"left": c + l * (half + out), "right": c - l * (half + out)}


def solve(tg, q0, iters=200, axes=None):
    targets = [{"link": f"{s}_wrist_roll_link", "offset": PALM[s], "pos": tg[s],
                "axes": (axes or {}).get(s, AXES), "wr": 0.3} for s in ("left", "right")]
    q, e = robot.ik(targets, q0, active, base=base, iters=iters, rest=rest, w_rest=0.01)
    ep = max(np.linalg.norm(e[0:3]), np.linalg.norm(e[9:12]))
    ea = max(np.linalg.norm(e[3:9]), np.linalg.norm(e[12:18])) / 0.3
    return q, ep, ea


# ------------------------------------------------------------------ waypoints
# From the hips the hands first go UP in front of the chest, the palms still behind the
# table's near edge and well above its top; only then forward over the table. Straight to
# the pre-grasp in joint space they swing forward low and end up under the table top.
up = base_p + f * (a.standoff - 0.06)
up[2] = grasp_z + a.above + 0.05
up_tg = {"left": up + l * (half + a.open), "right": up - l * (half + a.open)}
chest = base_p + f * (a.standoff + 0.10)
chest[2] = grasp_z + a.above
raise_tg = {"left": chest + l * (half + a.open), "right": chest - l * (half + a.open)}
SEG = [  # name, palm targets, duration s, kind
    ("up", up_tg, 2.5, "arc"),
    ("raise", raise_tg, 1.0, "line"),
    ("pre", palms(a.open, a.above), 1.5, "line"),
    ("approach", palms(a.open, 0.0), 1.2, "line"),
    ("grasp", palms(-a.squeeze, 0.0), 1.5, "line"),
    ("settle", palms(-a.squeeze, 0.0), 0.8, "hold"),
    ("lift", palms(-a.squeeze, a.lift), 2.5, "line"),
    ("hold", palms(-a.squeeze, a.lift), 2.0, "hold"),
]

t0 = time.time()
q = dict(rest)
samples = [{"t": 0.0, "seg": "home", "q": dict(q)}]
t = 0.0
prev = up_tg
report = []
worst_ep = worst_ea = 0.0
for name, tg, dur, kind in SEG:
    if kind == "arc":
        # From the hanging arms: the palms go up in a straight line from where they are, and
        # the fingers turn from their hanging direction to forward in the SECOND half only,
        # once the palm is over the table top - turned earlier, the fingertips reach forward
        # under the table's edge. The palm normal goes from its rest direction to across.
        T = robot.fk(q, base)
        start = {s: T[f"{s}_wrist_roll_link"][:3, :3] @ PALM[s] + T[f"{s}_wrist_roll_link"][:3, 3] for s in tg}
        d0 = {s: -T[f"{s}_wrist_roll_link"][:3, 2] for s in tg}
        y0 = {s: T[f"{s}_wrist_roll_link"][:3, 1] for s in tg}
        n = max(2, int(np.ceil(max(np.linalg.norm(tg[s] - start[s]) for s in tg) / a.step)))
        pts, qq = [], q
        for i in range(1, n + 1):
            u = i / n
            r = float(np.clip(2 * u - 1, 0, 1))
            nz = lambda v: v / np.linalg.norm(v)
            axes = {s: [((0, 0, -1), nz((1 - r) * d0[s] + r * f)), ((0, 1, 0), nz((1 - r) * y0[s] + r * l))] for s in tg}
            qq, ep, ea = solve({s: (1 - u) * start[s] + u * tg[s] for s in tg}, qq, iters=80, axes=axes)
            pts.append((u, qq, ep, ea))
    elif kind == "hold":
        pts = [(1.0, dict(q), 0.0, 0.0)]
    else:
        n = max(2, int(np.ceil(max(np.linalg.norm(tg[s] - prev[s]) for s in tg) / a.step)))
        pts, qq = [], q
        for i in range(1, n + 1):
            u = i / n
            qq, ep, ea = solve({s: (1 - u) * prev[s] + u * tg[s] for s in tg}, qq, iters=60)
            pts.append((u, qq, ep, ea))
    seg_clear = (np.inf, None)
    for u, qn, ep, ea in pts:
        c = clearance(qn, moving)
        samples.append({"t": round(t + u * dur, 4), "seg": name, "q": {k: float(v) for k, v in qn.items()},
                        "palm_err_mm": round(1000 * ep, 1), "clearance_m": round(float(c[0]), 3), "closest": c[1]})
        worst_ep, worst_ea = max(worst_ep, ep), max(worst_ea, ea)
        if c[0] < seg_clear[0]:
            seg_clear = c
    q = pts[-1][1]
    t += dur
    prev = tg
    ep_last = pts[-1][2]
    report.append({"seg": name, "t_end": round(t, 3), "pos_err_mm": round(1000 * ep_last, 1),
                   "min_clearance_m": round(float(seg_clear[0]), 3), "closest_link": seg_clear[1]})
    print(f"[plan] {name:9s} t={t:5.1f}s  {len(pts):3d} samples  palm error {1000 * ep_last:5.1f} mm  "
          f"clearance {seg_clear[0]:.3f} m ({seg_clear[1]})", flush=True)
print(f"[plan] worst over all samples: position {1000 * worst_ep:.1f} mm, axes {worst_ea:.3f} "
      f"(|delta| of unit vectors); {time.time() - t0:.0f} s")
print("[plan] final arm q (rad): " + ", ".join(f"{k.replace('_joint', '')}={v:+.2f}" for k, v in q.items()))

os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump({
    "robot_urdf": os.path.abspath(a.urdf),
    "base": {"pos": base_p.tolist(), "yaw_deg": float(np.degrees(yaw_r))},
    "object": {"prim": f"/World/{a.object}", "pos": tr.tolist(), "yaw_deg": float(rx[2]),
               "size": [float(Lx), float(Ly), float(Hz)]},
    "grasp": {"height": float(grasp_z), "squeeze_m": a.squeeze, "lift_m": a.lift,
              "palm_offset": {k: v.tolist() for k, v in PALM.items()}},
    "joints": active,
    "segments": report,
    "samples": samples,
}, open(a.out, "w"), indent=1)
print(f"[plan] {a.out}: {len(samples)} samples, {t:.1f} s")
