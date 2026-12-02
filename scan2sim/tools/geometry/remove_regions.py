"""Remove hand-picked regions from an environment mesh, keeping the floor plane under them.

The crop keeps what lies inside the walked loop plus a margin, and whatever the margin
takes in was seen from far and badly: shreds, blobs, half a bench. When some of it is in
the way, the regions to drop are written down once, in the mesh's final frame (metres,
floor at z=0), and applied after the floor is laid - so every later run drops them too.

regions.json:
  {"min_z": 0.02,                                    only faces above this go
   "keep":     [{"name": "...", "xy": [[x, y], ...]}, ...],
   "polygons": [{"name": "...", "xy": [[x, y], ...], "z": [zmin, zmax]}, ...],
   "circles":  [{"name": "...", "xy": [x, y], "r": 0.2}, ...],
   "boxes":    [{"name": "...", "min": [x, y, z], "max": [x, y, z]}, ...],
   "moves":    [{"name": "...", "xy": [[x, y], ...], "z": [zmin, zmax],
                 "translate": [dx, dy, dz], "scale_z": s,
                 "exclude_rgb": [[r, g, b], ...], "exclude_tol": 35,
                 "wall": [nx, ny, d], "wall_within": 0.06}, ...],
   "patches":  [{"name": "...", "corners": [[x, y, z] x 4], "rgb": [r, g, b]}, ...]}

A face goes when its centroid falls in any region and above min_z. Polygons and circles
take the whole column above the floor; a box only its own slab of height, for junk that
floats over something to keep (a flap hanging off a robot arm, over the robot). A polygon
with "z" takes only that slab too, for junk that is not axis-aligned.

"moves" pick up a piece of furniture and put it somewhere else: the faces whose centroid is
inside the polygon and the z range, minus the VERTICAL faces within exclude_tol (0-255) of an
exclude_rgb colour - the wall the piece stands against, whose faces fall inside its footprint.
With "wall" (the plane nx*x + ny*y = d) only faces within wall_within of it can be excluded:
the shaded edges of a table are as dark as the panel and must go with the table.
The piece is cut out as a mesh of its own, so the wall it touched does not stretch with it,
scaled in height about the floor (scale_z: the legs get longer or shorter, the feet stay at
z = 0), then translated.

"patches" ADD a flat quad (both sides, 0-255 colour) after the cut: for a wall the capture
never saw whole, e.g. a panel hidden behind junk, which would otherwise be a hole once the
junk is gone. Put it a centimetre behind the wall's visible face, so the real surface
wins wherever it exists and the quad shows only through the hole.

"structures" clean the inside of an open piece of furniture, a rack for instance, where
the reconstruction stretches membranes between shelves:
   "structures": [{"name": "...", "center": [x, y], "angle": deg, "u": [a, b], "v": [a, b],
                   "z": [zmin, zmax],
                   "keep": [{"uv": [u, v], "r": 0.06},              a post (vertical column)
                            {"u": [a, b], "v": [a, b], "z": [a, b]}], a box; omit an axis = all
                   "keep_blue": true,                                painted parts (pins)
                   "keep_dark": {"max_lum": 75, "z": [a, b]},       dark goods in their band
                   "around": {"u": [a, b], "v": [a, b]}}]            clear all around it too
In a frame of its own (u along "angle", v across, origin at "center") every face of the box
goes unless it is one of the parts listed; with "around", every face above min_z in the outer
box and outside the structure goes as well.

"keep" works the other way round, for a scene where what to keep is the small part: every
face above min_z OUTSIDE all the keep polygons goes. The floor stays whole either way. Pieces left smaller
than --min-piece faces by the cut are dropped with it.

Usage: python tools/geometry/remove_regions.py <in.ply> <out.ply> <regions.json>
"""
import argparse, json, sys
import numpy as np
import open3d as o3d
from matplotlib.path import Path

ap = argparse.ArgumentParser()
ap.add_argument("mesh"); ap.add_argument("out"); ap.add_argument("regions")
ap.add_argument("--min-piece", type=int, default=200,
                help="drop connected pieces smaller than this many faces the cut leaves behind")
a = ap.parse_args()

R = json.load(open(a.regions))
min_z = float(R.get("min_z", 0.02))
m = o3d.io.read_triangle_mesh(a.mesh)
if m.is_empty():
    sys.exit(f"[ERROR] mesh unreadable: {a.mesh}")
V = np.asarray(m.vertices); F = np.asarray(m.triangles)
c = V[F].mean(1)
above = c[:, 2] > min_z
drop = np.zeros(len(F), bool)
if R.get("keep"):
    inside = np.zeros(len(F), bool)
    for k in R["keep"]:
        inside |= Path(k["xy"]).contains_points(c[:, :2])
    d = ~inside & above
    print(f"[regions] outside {', '.join(k.get('name', 'keep') for k in R['keep'])}: {d.sum():,} faces")
    drop |= d
for p in R.get("polygons", []):
    d = Path(p["xy"]).contains_points(c[:, :2]) & above
    if "z" in p:
        d &= (c[:, 2] > p["z"][0]) & (c[:, 2] < p["z"][1])
    print(f"[regions] {p.get('name', 'polygon')}: {d.sum():,} faces")
    drop |= d
for q in R.get("circles", []):
    d = (np.hypot(c[:, 0] - q["xy"][0], c[:, 1] - q["xy"][1]) < q["r"]) & above
    print(f"[regions] {q.get('name', 'circle')}: {d.sum():,} faces")
    drop |= d
for b in R.get("boxes", []):
    lo, hi = np.array(b["min"]), np.array(b["max"])
    d = np.all((c > lo) & (c < hi), axis=1) & above
    print(f"[regions] {b.get('name', 'box')}: {d.sum():,} faces")
    drop |= d
for s in R.get("structures", []):
    # local frame of the structure: u along "angle" (degrees from +x), v across, z up
    th = np.radians(s["angle"]); cx, cy = s["center"]
    u = (c[:, 0] - cx) * np.cos(th) + (c[:, 1] - cy) * np.sin(th)
    v = -(c[:, 0] - cx) * np.sin(th) + (c[:, 1] - cy) * np.cos(th)
    z = c[:, 2]
    inb = lambda r, x: (x > r[0]) & (x < r[1])
    body = inb(s["u"], u) & inb(s["v"], v) & inb(s["z"], z)
    keep = np.zeros(len(F), bool)
    for k in s.get("keep", []):
        if "r" in k:                     # vertical column: a post
            keep |= np.hypot(u - k["uv"][0], v - k["uv"][1]) < k["r"]
        else:                            # box in the local frame; a missing axis is unbounded
            keep |= inb(k.get("u", [-1e9, 1e9]), u) & inb(k.get("v", [-1e9, 1e9]), v) \
                    & inb(k.get("z", [-1e9, 1e9]), z)
    if s.get("keep_blue") or s.get("keep_dark"):
        col = np.asarray(m.vertex_colors)[F].mean(1) * 255
        r_, g_, b_ = col.T
        if s.get("keep_blue"):           # painted parts, e.g. the pins of a rack
            keep |= (b_ > r_ + 35) & (b_ > g_ + 10)
        if s.get("keep_dark"):           # dark goods, only within their height band
            kd = s["keep_dark"]
            keep |= (0.3 * r_ + 0.59 * g_ + 0.11 * b_ < kd["max_lum"]) & inb(kd["z"], z)
    d = body & ~keep & above
    print(f"[regions] {s.get('name', 'structure')}: {d.sum():,} faces between its parts")
    drop |= d
    if s.get("around"):                  # everything in the outer box that is not the structure
        o = s["around"]
        d = inb(o["u"], u) & inb(o["v"], v) & ~(inb(s["u"], u) & inb(s["v"], v)) & above
        print(f"[regions] {s.get('name', 'structure')}: {d.sum():,} faces around it")
        drop |= d
n0 = len(F)
m.remove_triangles_by_mask(drop); m.remove_unreferenced_vertices()
lab, cnt, _ = m.cluster_connected_triangles()
lab, cnt = np.asarray(lab), np.asarray(cnt)
m.remove_triangles_by_mask(cnt[lab] < a.min_piece); m.remove_unreferenced_vertices()
moved = []
if R.get("moves"):
    m.compute_triangle_normals()
for mv in R.get("moves", []):
    V = np.asarray(m.vertices); F = np.asarray(m.triangles); c = V[F].mean(1)
    sel = Path(mv["xy"]).contains_points(c[:, :2]) & (c[:, 2] > mv["z"][0]) & (c[:, 2] < mv["z"][1])
    if mv.get("exclude_rgb"):
        col = np.asarray(m.vertex_colors)[F].mean(1) * 255
        dist = np.min([np.linalg.norm(col - np.array(e), axis=1) for e in mv["exclude_rgb"]], axis=0)
        wall = (np.abs(np.asarray(m.triangle_normals)[:, 2]) < 0.5) & (dist < mv.get("exclude_tol", 35))
        if mv.get("wall"):
            nx, ny, d = mv["wall"]; k = np.hypot(nx, ny)
            wall &= np.abs((c[:, 0] * nx + c[:, 1] * ny - d) / k) < mv.get("wall_within", 0.06)
        sel &= ~wall
    piece = o3d.geometry.TriangleMesh(m)
    piece.remove_triangles_by_mask(~sel); piece.remove_unreferenced_vertices()
    P = np.asarray(piece.vertices).copy()
    P[:, 2] *= mv.get("scale_z", 1.0)
    P += np.array(mv.get("translate", [0, 0, 0]), float)
    piece.vertices = o3d.utility.Vector3dVector(P)
    m.remove_triangles_by_mask(sel); m.remove_unreferenced_vertices()
    moved.append(piece)
    print(f"[regions] {mv.get('name', 'move')}: {sel.sum():,} faces moved by "
          f"{np.round(mv.get('translate', [0, 0, 0]), 3).tolist()}, height x{mv.get('scale_z', 1.0):.3f}")
for piece in moved:
    m += piece
for q in R.get("patches", []):
    # a 5 cm grid rather than two triangles: no sliver for the collider or the decimation
    P = np.array(q["corners"], float)
    nu = max(1, int(np.ceil(np.linalg.norm(P[1] - P[0]) / 0.05)))
    nv = max(1, int(np.ceil(np.linalg.norm(P[3] - P[0]) / 0.05)))
    s_, t_ = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing="ij")
    s_, t_ = s_.ravel()[:, None], t_.ravel()[:, None]
    G = (1 - s_) * (1 - t_) * P[0] + s_ * (1 - t_) * P[1] + s_ * t_ * P[2] + (1 - s_) * t_ * P[3]
    k = lambda i, j: i * (nv + 1) + j
    T = []
    for i in range(nu):
        for j in range(nv):
            a_, b_, c_, d_ = k(i, j), k(i + 1, j), k(i + 1, j + 1), k(i, j + 1)
            T += [[a_, b_, c_], [a_, c_, d_], [a_, c_, b_], [a_, d_, c_]]   # both sides
    base = len(m.vertices)
    m.vertices.extend(o3d.utility.Vector3dVector(G))
    m.vertex_colors.extend(o3d.utility.Vector3dVector(np.tile(np.array(q["rgb"]) / 255.0, (len(G), 1))))
    m.triangles.extend(o3d.utility.Vector3iVector(np.array(T) + base))
    print(f"[regions] {q.get('name', 'patch')}: {len(T):,} faces added")
m.compute_vertex_normals()
o3d.io.write_triangle_mesh(a.out, m)
print(f"[regions] {n0:,} -> {len(m.triangles):,} faces ({drop.sum():,} in the regions) -> {a.out}")
