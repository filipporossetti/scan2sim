"""Put an object asset on a surface of an environment: the stage for a manipulation task.

object.sh makes an asset (5_isaac_usd/asset.usd, origin at the centre of its base) and
environment.sh a scene (5_isaac_usd/scene.usd, floor at z=0). This joins the two:

  1. finds the horizontal surfaces of the environment mesh at table height - faces
     pointing up, grouped by height and then into connected patches on a 2 cm grid;
  2. picks one (--surface, default the largest) and the spot on it where the object's
     footprint fits whole with nothing over it, as far from the edges as possible, the
     long side of the object along the long side of the surface;
  3. writes <scene_dir>/task.usda: scene.usd as a sublayer, and the asset referenced at
     that spot, a few millimetres up so it settles instead of starting interpenetrated.

The asset files are hard-linked into <scene_dir>/<name>/, so the folder stays
self-contained like the rest of 5_isaac_usd. surfaces.png is the top view to check the
choice on: every surface found, its number, and the footprint where the object went.

The stage is written as text (.usda): it only composes existing layers, so it needs no
pxr and runs in the geometry env.

Usage:
  python tools/scene/place_asset.py output/<scene>/5_isaac_usd output/<obj>/5_isaac_usd/asset.usd
         [--name object] [--surface N | --at X,Y,Z] [--yaw DEG] [--list]
"""
import argparse, os, shutil, sys
import numpy as np
import trimesh
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("scene_dir", help="the environment's 5_isaac_usd")
ap.add_argument("asset", help="the object's asset.usd")
ap.add_argument("--mesh", default=None, help="environment mesh (default <scene_dir>/../1_mesh/mesh.ply)")
ap.add_argument("--object-mesh", default=None,
                help="object mesh, for its footprint (default <asset dir>/../1_mesh/mesh_light.ply)")
ap.add_argument("--name", default="object", help="prim name: /World/<name>")
ap.add_argument("--surface", type=int, default=None, help="which surface, by the number --list prints")
ap.add_argument("--at", default=None, help="'x,y,z' of the base centre: skips the search")
ap.add_argument("--yaw", type=float, default=None, help="degrees; default: along the surface")
ap.add_argument("--min-height", type=float, default=0.40)
ap.add_argument("--max-height", type=float, default=1.30)
ap.add_argument("--min-area", type=float, default=0.15, help="m2 for a patch to count as a surface")
ap.add_argument("--clearance", type=float, default=0.03, help="metres kept free around the footprint")
ap.add_argument("--drop", type=float, default=0.005, help="metres above the surface it starts at")
ap.add_argument("--list", action="store_true", help="print the surfaces and stop")
a = ap.parse_args()

CELL = 0.02
scene_dir = os.path.abspath(a.scene_dir)
asset = os.path.abspath(a.asset)
mesh_path = a.mesh or os.path.join(scene_dir, "..", "1_mesh", "mesh.ply")
obj_path = a.object_mesh or os.path.join(os.path.dirname(asset), "..", "1_mesh", "mesh_light.ply")
for p in (os.path.join(scene_dir, "scene.usd"), asset, mesh_path, obj_path):
    if not os.path.exists(p):
        sys.exit(f"[ERROR] missing {p}")

# ---- the object's footprint, in its own frame ----
ob = trimesh.load(obj_path, force="mesh").bounds
size = ob[1] - ob[0]
fx, fy = size[0], size[1]
turn = 0.0 if fx >= fy else 90.0     # added to the surface axis: long side along long side
print(f"[place] object {size[0]:.3f} x {size[1]:.3f} x {size[2]:.3f} m")

# ---- surfaces facing up, at table height ----
env = trimesh.load(mesh_path, force="mesh")
up = env.face_normals[:, 2] > 0.95
zc = env.triangles_center[:, 2]
sel = up & (zc > a.min_height) & (zc < a.max_height)
V = env.vertices
lo = V.min(0)[:2] - 0.1
shape = tuple(np.ceil((V.max(0)[:2] + 0.1 - lo) / CELL).astype(int) + 1)
cell = lambda xy: np.floor((xy - lo) / CELL).astype(int)

# One height per cell (the highest face pointing up), then cells joined when their heights
# differ by less than STEP. Not bands of height: the flat faces of an SDF mesh sit on its
# grid planes, ~3 cm apart, and a band cut splits one table top into strips that way.
STEP = 0.035
zg = np.full(shape, -np.inf)
ij = cell(env.triangles_center[sel][:, :2])
np.maximum.at(zg, (ij[:, 0], ij[:, 1]), zc[sel])
has = np.isfinite(zg)
idx = -np.ones(shape, int); idx[has] = np.arange(has.sum())
rows, cols = [], []
for di, dj in ((1, 0), (0, 1)):
    A, B = has[:shape[0] - di, :shape[1] - dj], has[di:, dj:]
    za, zb = zg[:shape[0] - di, :shape[1] - dj], zg[di:, dj:]
    ok = A & B & (np.abs(np.where(A & B, za - zb, 1)) < STEP)
    rows.append(idx[:shape[0] - di, :shape[1] - dj][ok]); cols.append(idx[di:, dj:][ok])
n = int(has.sum())
graph = coo_matrix((np.ones(sum(map(len, rows))), (np.concatenate(rows), np.concatenate(cols))), (n, n))
_, comp = connected_components(graph, directed=False)
lab = np.zeros(shape, int); lab[has] = comp + 1

surfaces = []
for k in np.unique(comp) + 1:
    m = lab == k
    if m.sum() * CELL * CELL < a.min_area:
        continue
    h = float(np.median(zg[m]))
    # close the seams between faces; what stands on the top is dealt with by blocked()
    surfaces.append(dict(z=h, mask=ndimage.binary_fill_holes(ndimage.binary_closing(m, iterations=2))))

if not surfaces:
    sys.exit("[ERROR] no horizontal surface at table height: pass --at x,y,z")

# what stands on or over a surface: any vertex from 2 cm above it up to the object's
# height plus a hand's clearance. The object cannot go there even if the top shows through.
def blocked(h):
    b = (V[:, 2] > h + 0.02) & (V[:, 2] < h + size[2] + 0.10)
    g = np.zeros(shape, bool)
    ij = cell(V[b, :2]); ok = (ij >= 0).all(1) & (ij < shape).all(1)
    g[ij[ok, 0], ij[ok, 1]] = True
    return g

for s in surfaces:
    ij = np.argwhere(s["mask"]); xy = lo + (ij + 0.5) * CELL
    c = xy.mean(0); ev, evec = np.linalg.eigh(np.cov((xy - c).T))
    ax = evec[:, np.argmax(ev)]
    s["yaw"] = float(np.degrees(np.arctan2(ax[1], ax[0])))
    s["area"] = len(ij) * CELL * CELL
    s["centre"] = c
    s["free"] = s["mask"] & ~blocked(s["z"])
surfaces.sort(key=lambda s: -s["area"])
for i, s in enumerate(surfaces):
    print(f"[place] surface {i}: z={s['z']:.3f} m  area {s['area']:.2f} m2  "
          f"centre ({s['centre'][0]:.2f}, {s['centre'][1]:.2f})  axis {s['yaw']:.0f} deg  "
          f"free {s['free'].sum() * CELL * CELL:.2f} m2")


def footprint_fit(s, yaw):
    """Cells where the base centre can go with the whole footprint on free surface."""
    free = s["free"]
    t = np.radians(yaw)
    hx, hy = fx / 2 + a.clearance, fy / 2 + a.clearance
    corners = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]]) @ \
        np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    r = int(np.ceil(np.abs(corners).max() / CELL)) + 1
    di, dj = np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1), indexing="ij")
    p = np.stack([di, dj], -1) * CELL                     # offsets in metres
    local = p @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])  # to object frame
    st = (np.abs(local[..., 0]) <= hx) & (np.abs(local[..., 1]) <= hy)
    return ndimage.binary_erosion(free, structure=st, border_value=0)


# ---- where ----
if a.at:
    x, y, z = (float(v) for v in a.at.split(","))
    yaw = a.yaw or 0.0
    chosen = None
else:
    if a.list:
        sys.exit(0)
    idx = a.surface if a.surface is not None else 0
    if not 0 <= idx < len(surfaces):
        sys.exit(f"[ERROR] --surface {idx}: there are {len(surfaces)}")
    chosen = surfaces[idx]
    yaw = chosen["yaw"] + turn if a.yaw is None else a.yaw
    fit = footprint_fit(chosen, yaw)
    if not fit.any():
        sys.exit(f"[ERROR] a {fx:.2f} x {fy:.2f} m footprint does not fit on surface {idx} "
                 f"at {yaw:.0f} deg: try another --surface, --yaw or --at")
    # as far from the edges and from what stands on it as the surface allows
    dist = ndimage.distance_transform_edt(fit)
    i, j = np.unravel_index(np.argmax(dist), dist.shape)
    x, y = lo + (np.array([i, j]) + 0.5) * CELL
    # rest it on the highest point of the top under the footprint, not on the average: the
    # faces of an SDF mesh sit on its grid planes, and the average can be a centimetre low
    t = np.radians(yaw)
    loc = (V[:, :2] - [x, y]) @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    under = (np.abs(loc[:, 0]) <= fx / 2) & (np.abs(loc[:, 1]) <= fy / 2) & \
        (np.abs(V[:, 2] - chosen["z"]) < 0.03)
    z = float(V[under, 2].max()) if under.any() else chosen["z"]
print(f"[place] {a.name} at ({x:.3f}, {y:.3f}, {z:.3f}) yaw {yaw:.1f} deg")

# ---- top view ----
try:
    import cv2
    img = np.full(shape + (3,), 245, np.uint8)
    occ = np.zeros(shape, bool)
    ij = cell(V[:, :2]); occ[ij[:, 0], ij[:, 1]] = True
    img[occ] = (200, 200, 200)
    pal = [(66, 133, 244), (52, 168, 83), (251, 188, 5), (234, 67, 53), (155, 89, 182), (0, 172, 193)]
    for k, s in enumerate(surfaces):
        img[s["mask"]] = pal[k % len(pal)]
        img[s["mask"] & ~s["free"]] = (120, 120, 120)
    img = np.ascontiguousarray(np.flipud(np.transpose(img, (1, 0, 2)))[:, :, ::-1])  # +y up
    S = 4; img = cv2.resize(img, None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST)
    px = lambda p: (int((p[0] - lo[0]) / CELL * S), int((shape[1] - (p[1] - lo[1]) / CELL) * S))
    for k, s in enumerate(surfaces):
        cv2.putText(img, str(k), px(s["centre"]), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
    t = np.radians(yaw)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    box = (np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * [fx / 2, fy / 2]) @ R.T + [x, y]
    cv2.polylines(img, [np.array([px(p) for p in box], np.int32)], True, (0, 0, 255), 3)
    cv2.imwrite(os.path.join(scene_dir, "surfaces.png"), img)
except ImportError:
    pass

# ---- the asset, hard-linked beside the scene ----
dst = os.path.join(scene_dir, a.name)
os.makedirs(dst, exist_ok=True)
# every layer beside asset.usd but the object's own stage: the references inside a .usd
# (crate) file are compressed and cannot be read off it without pxr
src_dir = os.path.dirname(asset)
for f in sorted(os.listdir(src_dir)):
    if not f.endswith((".usd", ".usda", ".usdc")) or f == "scene.usd":
        continue
    src, out = os.path.join(src_dir, f), os.path.join(dst, f)
    if os.path.exists(out):
        os.remove(out)
    try:
        os.link(src, out)
    except OSError:
        shutil.copy2(src, out)

# ---- the task stage ----
stage = f"""#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Z"
    subLayers = [@./scene.usd@]
    doc = "scene.usd + {a.name} on {'surface ' + str(a.surface or 0) if chosen else 'a given spot'}; written by tools/scene/place_asset.py"
)

over "World"
{{
    def Xform "{a.name}" (
        prepend references = @./{a.name}/asset.usd@
    )
    {{
        double3 xformOp:translate = ({x:.4f}, {y:.4f}, {z + a.drop:.4f})
        float3 xformOp:rotateXYZ = (0, 0, {yaw:.2f})
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]
    }}
}}
"""
open(os.path.join(scene_dir, "task.usda"), "w").write(stage)
print(f"[place] -> {scene_dir}/task.usda  (+ {a.name}/, surfaces.png)")
