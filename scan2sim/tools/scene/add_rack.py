"""Put a synthetic cantilever rack, loaded with bars, into an Isaac scene.

A scanned rack is a poor thing to manipulate on: thin pins and stacked bars come out of the
reconstruction as membranes, fused bars and pins half as long as the real ones, and the
collider is a single static triangle mesh - nothing on it can be picked up. So the rack is
cut out of the environment mesh (remove_regions.json) and rebuilt here from primitives,
with the dimensions measured on the scan:

  base plate, two "ladders" on the back side and blue pins cantilevered from each ladder
  towards the front at every level; all static colliders (--posts adds corner posts and
  top rails, the cage of the real rack, which the user asked to leave out).

The bars, rigid bodies with mass and friction that a robot can lift off the pins:
  - procedural (default): a straight middle across the pins of the two ladders and at each
    end a short arm that bends down and partly back out (--bar-end). One level in two is
    shifted by half a pitch, so its arms hang between those of the level below.
  - from CAD (--bar-asset, a folder written by tools/scene/bar_from_cad.py): the real
    bar, its mesh for the eye and a chain of boxes along its centreline for PhysX. The
    middle is centred between the ladders, which move inwards when it is shorter than
    their spacing. Real arms hang 20-25 cm, more than the 16-21 cm between pin levels, so
    only the levels that leave room for the arms of the level above are loaded, from the
    top down. --settle lets PhysX lay the bars on the pins and writes their resting pose.

Frame of the rack: origin at --center (x, y on the floor), u along --yaw, v across it with
the loading side towards -v (where the pins end), z up. Every size below is in that frame.

Every call writes <scene_dir>/rack_<name>.usda (and bar_<model>.usd for a CAD bar) and
makes it the variant <name> of the variant set "barre" on /World/Rack in scene.usd: one
scene, the bar chosen in Isaac from the Property panel (Variants). Run it on 5_isaac_usd
before place_robot.py, which hard-links every file of the folder and copies scene.usd.

--check plays the stage for a few seconds and reports how far each bar moved: a bar that
falls through a pin or rolls off the front shows up there.

Usage: $ISAAC_PY tools/scene/add_rack.py output/<scene>/5_isaac_usd --center X,Y --yaw DEG
         [--name generic] [--select NAME]
         [--bar-asset output/<scene>/bars/<model> --bar-mass KG [--per-level 5] [--settle 3]]
         [--levels 0.397,0.609,...] [--bars 0.773:5,0.954:5,...] [--bar-length 1.24]
         [--bar-end arc:0.05:-70,line:0.06,arc:0.04:35,line:0.03] [--bar-radius 0.011] [--bar-mass 2.0]
         [--posts u:v,...] [--check] [--gpu 0]
"""
import argparse, json, math, os, re, sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("scene_dir")
ap.add_argument("--center", required=True, help="x,y of the rack origin, metres")
ap.add_argument("--yaw", type=float, required=True, help="direction of u, degrees from +x")
ap.add_argument("--name", default="generic", help="variant name; the rack is written to rack_<name>.usda")
ap.add_argument("--select", default=None, help="variant left selected in scene.usd (default: this one)")
# geometry of the SOGEFI rack, measured on the scan (rack frame, metres)
ap.add_argument("--base", default="-0.66,1.06,-0.62,0.35,0.145", help="u0,u1,v0,v1,top")
ap.add_argument("--height", type=float, default=1.40)
ap.add_argument("--posts", default="", help="corner posts u:v (+ top rails); the SOGEFI ones were "
                "-0.60:0.29,-0.60:-0.56,1.00:-0.56,1.00:0.29")
ap.add_argument("--ladders", default="-0.32,0.70", help="u of the two ladders on the back side")
ap.add_argument("--ladder-v", type=float, default=0.30)
ap.add_argument("--pin-front", type=float, default=-0.62, help="v where the pins end")
ap.add_argument("--pin-radius", type=float, default=0.0175)
ap.add_argument("--levels", default="0.397,0.609,0.773,0.954,1.117,1.287", help="pin heights")
ap.add_argument("--bars", default=None, help="level:count, bars from the front (procedural default: every "
                "level x 5; CAD default: the levels the arms leave room for)")
# procedural bars
ap.add_argument("--bar-length", type=float, default=1.24, help="straight middle of a bar")
ap.add_argument("--bar-end", default="arc:0.05:-70,line:0.06,arc:0.04:35,line:0.03",
                help="arm at each end, from the end of the middle outwards: arc:RADIUS:DEG turns "
                     "(negative = down), line:LENGTH goes straight")
ap.add_argument("--bar-radius", type=float, default=0.011)
ap.add_argument("--bar-pitch", type=float, default=0.10, help="spacing along the pins")
# CAD bars
ap.add_argument("--bar-asset", default=None, help="folder with bar.json + visual.ply (bar_from_cad.py)")
ap.add_argument("--per-level", type=int, default=5, help="CAD bars per loaded level, at most")
ap.add_argument("--settle", type=float, default=0.0, help="seconds of physics to lay the bars, then bake")
ap.add_argument("--info", default="", help="free text stored on the rack prim (codes, diameter)")
ap.add_argument("--bar-mass", type=float, default=2.0, help="kg each")
ap.add_argument("--bar-damping", type=float, default=5.0, help="angular damping of the bars: no spinning once let go")
ap.add_argument("--friction", type=float, default=0.6)
ap.add_argument("--check", action="store_true")
ap.add_argument("--seconds", type=float, default=3.0)
ap.add_argument("--gpu", type=int, default=0)
a = ap.parse_args()

scene = os.path.abspath(os.path.join(a.scene_dir, "scene.usd"))
if not os.path.exists(scene):
    sys.exit(f"[ERROR] no scene.usd in {a.scene_dir}")
if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", a.name):
    sys.exit(f"[ERROR] --name {a.name!r}: letters, digits and _ only (it is a USD variant name)")
cx, cy = (float(t) for t in a.center.split(","))
u0, u1, v0, v1, base_top = (float(t) for t in a.base.split(","))
posts = [tuple(float(t) for t in p.split(":")) for p in a.posts.split(",") if p]
ladders = [float(t) for t in a.ladders.split(",")]
levels = [float(t) for t in a.levels.split(",")]
uc = (ladders[0] + ladders[1]) / 2               # the middle of the rack, between the ladders
pin_len = (a.ladder_v - 0.04) - a.pin_front

# ---- a CAD bar: where it goes, before anything is written --------------------------------
cad = None
if a.bar_asset:
    cad = json.load(open(os.path.join(a.bar_asset, "bar.json")))
    model = os.path.basename(os.path.normpath(a.bar_asset))
    od = cad["outer_diameter_m"]
    Cl = np.array(cad["centreline"])
    top = Cl[Cl[:, 2] > Cl[:, 2].max() - 0.02 - (Cl[:, 2].max() - Cl[:, 2].min()) * 0.1]
    xlo, xhi = top[:, 0].min(), top[:, 0].max()
    bar_u = uc - (xlo + xhi) / 2                  # the top run centred between the ladders
    half = (ladders[1] - ladders[0]) / 2
    room = (xhi - xlo) / 2 - 0.06                 # pins this far inside the ends of the top run
    if room < half:
        if room < 0.15:
            sys.exit(f"[ERROR] {model}: top run {xhi - xlo:.2f} m, too short to lie across two ladders")
        ladders = [uc - room, uc + room]
        print(f"[rack] {model}: top run {xhi - xlo:.2f} m < ladder spacing {2 * half:.2f} m: "
              f"ladders moved to u = {ladders[0]:.3f}, {ladders[1]:.3f}")

    def top_z_at(x_rel):
        near = Cl[np.abs(Cl[:, 0] - x_rel) < 0.03]
        if not len(near):                         # between two far centreline points
            i = int(np.argmin(np.abs(Cl[:, 0] - x_rel)))
            near = Cl[i:i + 1]
        return near[:, 2].max()
    contact = min(top_z_at(l - bar_u) for l in ladders)          # bar frame z resting on the pins
    below = contact - (np.array(cad["bbox_min_m"])[2] - od / 2)   # from the pin top to the lowest point
    ylo, yhi = cad["bbox_min_m"][1], cad["bbox_max_m"][1]
    pitch = (yhi - ylo) + 0.03
    if a.bars:
        bars = [(float(l), int(n)) for l, n in (b.split(":") for b in a.bars.split(",") if b)]
    else:
        bars, last = [], None
        for lv in sorted(levels, reverse=True):
            low = lv + a.pin_radius - below
            if low < base_top + 0.02:
                break
            if last is None or lv < last - below - 0.02:
                n = min(a.per_level, int((pin_len - 0.04 - (yhi - ylo)) / pitch) + 1)
                bars.append((lv, n)); last = lv
        bars.sort()
else:
    bars = [(float(l), int(n)) for l, n in (b.split(":") for b in a.bars.split(",") if b)] if a.bars else \
        [(lv, 5) for lv in levels]
for lv, _ in bars:
    if min(abs(lv - l) for l in levels) > 1e-3:
        sys.exit(f"[ERROR] bars on {lv}: not one of the pin levels {levels}")

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "active_gpu": a.gpu, "physics_gpu": a.gpu, "multi_gpu": False})

from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

out_dir = os.path.dirname(scene)
rack_file = f"rack_{a.name}.usda"
path = os.path.join(out_dir, rack_file)
if os.path.exists(path):
    os.remove(path)
layer = Usd.Stage.CreateNew(path)
UsdGeom.SetStageUpAxis(layer, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(layer, 1.0)
root = UsdGeom.Xform.Define(layer, "/Rack")
layer.SetDefaultPrim(root.GetPrim())
if a.info:
    root.GetPrim().SetCustomDataByKey("bars", a.info)

mat = UsdShade.Material.Define(layer, "/Rack/PhysicsMaterial")
pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
pm.CreateStaticFrictionAttr(a.friction); pm.CreateDynamicFrictionAttr(a.friction)
pm.CreateRestitutionAttr(0.0)


def finish(geom, rgb, collide=True, material=None):
    geom.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
    if collide:
        UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(
            material or mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def box(name, lo, hi, rgb):
    """axis-aligned box in the rack frame, from corner lo to corner hi"""
    lo, hi = np.array(lo, float), np.array(hi, float)
    g = UsdGeom.Cube.Define(layer, f"/Rack/Frame/{name}")
    g.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(g)
    xf.AddTranslateOp().Set(Gf.Vec3d(*((lo + hi) / 2)))
    xf.AddScaleOp().Set(Gf.Vec3f(*(hi - lo)))
    finish(g, rgb)


def cylinder(where, axis, length, radius, center, rgb, collide=True):
    g = UsdGeom.Cylinder.Define(layer, where)
    g.CreateAxisAttr(axis); g.CreateHeightAttr(length); g.CreateRadiusAttr(radius)
    UsdGeom.Xformable(g).AddTranslateOp().Set(Gf.Vec3d(*center))
    finish(g, rgb, collide)
    return g


STEEL, PAINT, BLUE, BLACK = (0.36, 0.37, 0.38), (0.30, 0.33, 0.36), (0.12, 0.28, 0.75), (0.03, 0.03, 0.03)
UsdGeom.Scope.Define(layer, "/Rack/Frame")
box("Base", (u0, v0, 0.0), (u1, v1, base_top), STEEL)
if posts:
    for i, (pu, pv) in enumerate(posts):
        box(f"Post{i}", (pu - 0.03, pv - 0.03, base_top), (pu + 0.03, pv + 0.03, a.height), PAINT)
    pu = [p[0] for p in posts]; pv = [p[1] for p in posts]
    top_ = a.height - 0.06
    box("RailBack", (min(pu) - 0.03, max(pv) - 0.03, top_), (max(pu) + 0.03, max(pv) + 0.03, a.height), PAINT)
    box("RailFront", (min(pu) - 0.03, min(pv) - 0.03, top_), (max(pu) + 0.03, min(pv) + 0.03, a.height), PAINT)
    box("RailLeft", (min(pu) - 0.03, min(pv), top_), (min(pu) + 0.03, max(pv), a.height), PAINT)
    box("RailRight", (max(pu) - 0.03, min(pv), top_), (max(pu) + 0.03, max(pv), a.height), PAINT)
for i, lu in enumerate(ladders):
    box(f"Ladder{i}", (lu - 0.04, a.ladder_v - 0.04, base_top), (lu + 0.04, a.ladder_v + 0.04, a.height), PAINT)
UsdGeom.Scope.Define(layer, "/Rack/Pins")
for i, lu in enumerate(ladders):
    for j, lv in enumerate(levels):
        cylinder(f"/Rack/Pins/Pin_{i}_{j}", "Y", pin_len, a.pin_radius,
                 (lu, a.pin_front + pin_len / 2, lv), BLUE)


def bar_centerline(m, spec, arc_step=8.0):
    """the bar in its own frame (x along it, z up): the middle from x=-m to x=m at z=0, then
    the arm of --bar-end at each end, mirrored on the left. Returns points from tip to tip."""
    pts, x, z, hd = [(m, 0.0)], m, 0.0, 0.0
    for part in spec.split(","):
        kind, *val = part.split(":")
        if kind == "line":
            L = float(val[0]); x += L * math.cos(hd); z += L * math.sin(hd); pts.append((x, z))
        elif kind == "arc":
            R, turn = float(val[0]), math.radians(float(val[1]))
            sg = 1 if turn > 0 else -1
            cxa, cza = x - sg * R * math.sin(hd), z + sg * R * math.cos(hd)     # centre of the arc
            n = max(2, int(abs(math.degrees(turn)) / arc_step))
            for i in range(1, n + 1):
                h = hd + turn * i / n
                pts.append((cxa + sg * R * math.sin(h), cza - sg * R * math.cos(h)))
            x, z = pts[-1]; hd += turn
        else:
            sys.exit(f"[ERROR] --bar-end: unknown part {part!r}")
    right = np.array(pts)
    left = right[::-1] * np.array([-1, 1])
    return np.vstack([left, right])


def tube_mesh(stage, where, path_xz, r, rgb, sides=12):
    """a round tube along a polyline in the x-z plane (y is the bend axis, so the frame is fixed)"""
    P = np.c_[path_xz[:, 0], np.zeros(len(path_xz)), path_xz[:, 1]]
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
    B = np.array([0.0, 1.0, 0.0]); N = np.cross(T, B)
    ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    V = (P[:, None, :] + r * (np.cos(ang)[None, :, None] * N[:, None, :]
                              + np.sin(ang)[None, :, None] * B[None, None, :])).reshape(-1, 3)
    F = []
    for i in range(len(P) - 1):
        for k in range(sides):
            a0, a1 = i * sides + k, i * sides + (k + 1) % sides
            F.append([a0, a1, a1 + sides, a0 + sides])
    g = UsdGeom.Mesh.Define(stage, where)
    g.CreatePointsAttr([Gf.Vec3f(*p) for p in V])
    g.CreateFaceVertexCountsAttr([4] * len(F))
    g.CreateFaceVertexIndicesAttr([i for f in F for i in f])
    g.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    finish(g, rgb, collide=False)
    return g


def collider_box(stage, where, center, size, orient=None, rot_y=0.0, material=None):
    g = UsdGeom.Cube.Define(stage, where)
    g.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(g)
    xf.AddTranslateOp().Set(Gf.Vec3d(*center))
    if orient is not None:
        xf.AddOrientOp().Set(Gf.Quatf(*orient))
    else:
        xf.AddRotateYOp().Set(rot_y)
    xf.AddScaleOp().Set(Gf.Vec3f(*size))
    g.CreatePurposeAttr(UsdGeom.Tokens.guide)          # collides, never rendered
    finish(g, BLACK, material=material)


def read_ply(p):
    """binary little-endian PLY with float x y z (and maybe more float vertex properties) and
    triangle faces as 'list uchar int' - what trimesh writes"""
    with open(p, "rb") as f:
        head, nv, nf, vprops = [], 0, 0, 0
        while True:
            line = f.readline().decode().strip(); head.append(line)
            if line.startswith("element vertex"): nv = int(line.split()[-1]); cur = "v"
            elif line.startswith("element face"): nf = int(line.split()[-1]); cur = "f"
            elif line.startswith("property") and cur == "v": vprops += 1
            elif line == "end_header": break
        V = np.frombuffer(f.read(nv * 4 * vprops), "<f4").reshape(nv, vprops)[:, :3]
        F = np.frombuffer(f.read(nf * 13), dtype=[("n", "u1"), ("i", "<i4", (3,))])["i"]
    return V.astype(np.float64), F


def write_bar_asset():
    """bar_<model>.usd: /Bar with the CAD mesh and a box per centreline segment, in the bar's
    canonical frame (bar_from_cad.py). Mass and rigid body go on each instance in the rack."""
    fn = f"bar_{model}.usd"
    p = os.path.join(out_dir, fn)
    if os.path.exists(p):
        os.remove(p)
    st = Usd.Stage.CreateNew(p)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st, 1.0)
    b = UsdGeom.Xform.Define(st, "/Bar"); st.SetDefaultPrim(b.GetPrim())
    bm = UsdShade.Material.Define(st, "/Bar/PhysicsMaterial")
    mp = UsdPhysics.MaterialAPI.Apply(bm.GetPrim())
    mp.CreateStaticFrictionAttr(a.friction); mp.CreateDynamicFrictionAttr(a.friction); mp.CreateRestitutionAttr(0.0)
    V, F = read_ply(os.path.join(a.bar_asset, "visual.ply"))
    g = UsdGeom.Mesh.Define(st, "/Bar/Visual")
    g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(V.astype(np.float32))))
    g.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(F)))
    g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(F.reshape(-1).astype(np.int32))))
    g.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    g.CreateDisplayColorAttr([Gf.Vec3f(*BLACK)])
    UsdGeom.Scope.Define(st, "/Bar/Colliders")
    for i, c in enumerate(cad["colliders"]):
        collider_box(st, f"/Bar/Colliders/Box{i:02d}", c["center"], c["size"], orient=c["quat_wxyz"], material=bm)
    st.GetRootLayer().Save()
    return fn


UsdGeom.Scope.Define(layer, "/Rack/Bars")
placed = []
if cad:
    asset = write_bar_asset()
    yc = (ylo + yhi) / 2
    for lv, n in bars:
        zc = lv + a.pin_radius + od / 2 - contact + 0.002
        for k in range(n):
            vc = a.pin_front + 0.04 + (yhi - ylo) / 2 + k * pitch - yc
            name = f"Bar_{int(round(lv * 1000))}_{k}"
            body = UsdGeom.Xform.Define(layer, f"/Rack/Bars/{name}")
            body.GetPrim().GetReferences().AddReference(f"./{asset}")
            UsdGeom.Xformable(body).AddTranslateOp().Set(Gf.Vec3d(bar_u, vc, zc))
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(a.bar_mass)
            PhysxSchema.PhysxRigidBodyAPI.Apply(body.GetPrim()).CreateAngularDampingAttr(a.bar_damping)
            placed.append((f"/World/Rack/Bars/{name}", name))
else:
    m, rb = a.bar_length / 2, a.bar_radius
    bar_path = bar_centerline(m, a.bar_end)
    coarse = bar_centerline(m, a.bar_end, arc_step=30.0)     # the collider: a box per segment
    if uc - m > min(ladders) - a.pin_radius - rb - 0.02 or uc + m < max(ladders) + a.pin_radius + rb + 0.02:
        sys.exit(f"[ERROR] a {a.bar_length} m bar does not reach past the pins of both ladders")
    drop = -bar_path[:, 1].min()
    for j, (lv, n) in enumerate(bars):
        zc = lv + a.pin_radius + rb + 0.0005
        for k in range(n):
            vc = a.pin_front + 0.08 + (k + 0.5 * (j % 2)) * a.bar_pitch
            if vc > a.ladder_v - 0.04 - a.bar_radius:
                sys.exit(f"[ERROR] {n} bars at pitch {a.bar_pitch} do not fit on the pins of level {lv}")
            name = f"Bar_{int(round(lv * 1000))}_{k}"
            body = UsdGeom.Xform.Define(layer, f"/Rack/Bars/{name}")
            UsdGeom.Xformable(body).AddTranslateOp().Set(Gf.Vec3d(uc, vc, zc))
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(a.bar_mass)
            PhysxSchema.PhysxRigidBodyAPI.Apply(body.GetPrim()).CreateAngularDampingAttr(a.bar_damping)
            # Round to the eye, square to PhysX. A straight round bar across round pins rolls:
            # measured 13 cm along the pins in 3 s, angular damping or not. Square colliders of
            # the same size cannot roll, and a gripper closing on 22 mm does not tell the
            # difference. The bends are followed by a box per 30-degree chord.
            tube_mesh(layer, f"/Rack/Bars/{name}/Visual", bar_path, rb, BLACK)
            for i in range(len(coarse) - 1):
                (xa, za), (xb, zb) = coarse[i], coarse[i + 1]
                L = math.hypot(xb - xa, zb - za)
                if L < 1e-4:
                    continue
                collider_box(layer, f"/Rack/Bars/{name}/Col{i:02d}", ((xa + xb) / 2, 0, (za + zb) / 2),
                             (L + rb, 2 * rb, 2 * rb), rot_y=-math.degrees(math.atan2(zb - za, xb - xa)))
            placed.append((f"/World/Rack/Bars/{name}", name))

# the rack frame on the floor
xf = UsdGeom.Xformable(root)
xf.AddTranslateOp().Set(Gf.Vec3d(cx, cy, 0.0))
xf.AddRotateZOp().Set(a.yaw)
layer.GetRootLayer().Save()


def register(selection):
    """rack_<name>.usda as the variant <name> of /World/Rack's variant set 'barre'"""
    stage = Usd.Stage.Open(scene)
    prim = stage.GetPrimAtPath("/World/Rack") or stage.DefinePrim("/World/Rack", "Xform")
    prim.GetReferences().ClearReferences()              # the single rack.usda of earlier runs
    vs = prim.GetVariantSets().AddVariantSet("barre")
    vs.AddVariant(a.name)
    vs.SetVariantSelection(a.name)
    with vs.GetVariantEditContext():
        prim.GetReferences().ClearReferences()
        prim.GetReferences().AddReference(f"./{rack_file}")
    vs.SetVariantSelection(selection)
    stage.GetRootLayer().Save()
    return vs.GetVariantNames()


names = register(a.name)
print(f"[rack] {path}: base {u1 - u0:.2f} x {v1 - v0:.2f} m, height {a.height:.2f} m, ladders at u = "
      f"{ladders[0]:.3f}, {ladders[1]:.3f}, {len(ladders) * len(levels)} pins, at ({cx:.2f}, {cy:.2f}) yaw {a.yaw:.0f} deg")
print(f"[rack] {'no corner posts' if not posts else f'{len(posts)} corner posts + top rails'}")
if cad:
    print(f"[rack] bars: {model} from CAD, {', '.join(f'{n} on {lv:.3f} m' for lv, n in bars)}; OD {1000 * od:.1f} mm, "
          f"{cad['extent_m'][0]:.2f} m wide, hanging {below:.2f} m below the pins, pitch {pitch:.3f} m, "
          f"{a.bar_mass:.2f} kg, friction {a.friction}")
else:
    print(f"[rack] bars: {', '.join(f'{n} on {lv:.3f} m' for lv, n in bars)}; {a.bar_length:.2f} m straight, "
          f"arms {a.bar_end} ({100 * drop:.0f} cm down, {100 * (bar_path[:, 0].max() - m):.0f} cm out), "
          f"{2000 * a.bar_radius:.0f} mm, {a.bar_mass:.1f} kg, friction {a.friction}")

if a.settle > 0 or a.check:
    import omni.usd
    from isaacsim.core.api import SimulationContext
    from omni.physx import get_physx_interface

    def run(seconds):
        omni.usd.get_context().open_stage(scene)    # absolute, or the references do not compose
        for _ in range(10):
            app.update()
        sim = SimulationContext(stage_units_in_meters=1.0)
        sim.initialize_physics()
        sim.play()
        sim.step(render=False)
        px = get_physx_interface()
        tf = lambda p: px.get_rigidbody_transformation(p)
        p0 = {p: np.array(tf(p)["position"]) for p, _ in placed}
        for _ in range(int(seconds * 60)):
            sim.step(render=False)
        end = {p: tf(p) for p, _ in placed}
        sim.stop()
        omni.usd.get_context().new_stage()          # let go of the layers before editing them
        for _ in range(5):
            app.update()
        return p0, end

    if a.settle > 0:
        p0, end = run(a.settle)
        th = math.radians(a.yaw)
        Rr = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
        qr_inv = Gf.Quatd(math.cos(th / 2), 0, 0, -math.sin(th / 2))
        st = Usd.Stage.Open(path)
        drops = {}
        for p, name in placed:
            pos = np.array(end[p]["position"]); x, y, z, w = end[p]["rotation"]
            loc = Rr.T @ (pos - np.array([cx, cy, 0.0]))
            ql = qr_inv * Gf.Quatd(w, x, y, z)
            xf_ = UsdGeom.Xformable(st.GetPrimAtPath(f"/Rack/Bars/{name}"))
            xf_.ClearXformOpOrder()
            xf_.AddTranslateOp().Set(Gf.Vec3d(*loc))
            xf_.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(ql)
            drops[name] = p0[p][2] - pos[2]
        st.GetRootLayer().Save()
        worst = max(drops, key=drops.get)
        fell = [k for k, d in drops.items() if d > 0.1]
        print(f"[settle] {a.settle:.0f} s: bars sank by {1000 * min(drops.values()):.1f} .. "
              f"{1000 * drops[worst]:.1f} mm ({worst}); resting poses written"
              + (f"; FELL OFF: {', '.join(fell)}" if fell else ""))
    if a.check:
        p0, end = run(a.seconds)
        shift = {p: np.array(end[p]["position"]) - p0[p] for p, _ in placed}
        moved = {p: float(np.linalg.norm(d)) for p, d in shift.items()}
        worst = max(moved, key=moved.get)
        print(f"[check] worst displacement (x, y, z): {np.round(shift[worst] * 1000, 1).tolist()} mm")
        ok = all(np.isfinite(list(moved.values()))) and moved[worst] < 0.01
        print(f"[check] {len(placed)} bars after {a.seconds:.0f} s: worst {worst.rsplit('/', 1)[1]} moved "
              f"{1000 * moved[worst]:.1f} mm -> {'OK' if ok else 'FAILED'}")

if a.select and a.select != a.name:
    names = register(a.select)
print(f"[rack] variant set 'barre' on /World/Rack: {', '.join(names)}; selected {a.select or a.name}")
app.close()
