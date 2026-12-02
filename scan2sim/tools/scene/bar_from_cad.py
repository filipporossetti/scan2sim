"""A bent tube from CAD (a stabilizer bar) -> a simulation asset: visual mesh, centreline,
convex colliders, in a canonical frame.

Input: the tube's triangle meshes in metres (PLY, one or more parts of the same body, e.g.
the tube and its flattened eye ends), converted from a STEP or CATPart beforehand, e.g.
with Isaac Sim's HOOPS converter (omni.converter.hoops, it reads both formats offline).
The accessories (bushings, clamps, nuts) are left out by the caller.

Centreline. The surface is sampled and every sample is pulled, a few times over, to the
centroid of its neighbours within about one tube diameter. On a tube, outer and inner wall
alike, that centroid sits on the axis, so the cloud collapses onto the centreline; on a
flattened eye it collapses into the middle of the plate. The collapsed cloud is ordered by
the longest shortest path through a neighbour graph (end to end) and simplified.

Canonical frame. x from one end of the bar to the other (on a U that is parallel to the
middle, the part that lies across the rack pins), origin at half the length along the
centreline, z pointing away from the arms (the arms hang towards -z when z is up), y = z x x.

Colliders. One box per centreline segment, square section of the measured outer diameter,
long as the segment plus one diameter so consecutive boxes overlap at the bends. Boxes,
not capsules: a round bar on round pins rolls.

Writes <out>/visual.ply (canonical frame) and <out>/bar.json (centreline, colliders,
measured outer diameter, straight length, arm reach, the transform from the CAD frame).

Usage: python tools/scene/bar_from_cad.py <out_dir> <part.ply> [<part.ply> ...]
         [--od MM] [--samples 40000] [--simplify 0.004]
"""
import argparse, json, os

import numpy as np
import trimesh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("parts", nargs="+")
ap.add_argument("--samples", type=int, default=40000)
ap.add_argument("--simplify", type=float, default=0.004, help="max deviation of the polyline, m")
ap.add_argument("--od", type=float, default=None, help="outer diameter from the drawing, mm: sizes the "
                "colliders (default: the one measured on the mesh)")
a = ap.parse_args()

meshes = [trimesh.load(p, process=False) for p in a.parts]
mesh = trimesh.util.concatenate(meshes)
P, _ = trimesh.sample.sample_surface(mesh, a.samples, seed=0)
P = np.asarray(P)
tree = cKDTree(P)

# a first guess of the diameter: the median distance to the 30th neighbour is a few mm on a
# 20 mm tube; the pull radius only has to span a cross-section, not to be exact
R = 0.015
C = P.copy()
for it in range(4):
    # Pull each point to its neighbours' centroid ACROSS the tube only: the local axis is the
    # main direction of the neighbourhood, and the move along it is removed. A plain pull to
    # the centroid also slides the points along the tube, and the cloud ends up as separate
    # beads instead of a line (measured: 54 pieces on the V543).
    nb = cKDTree(C).query_ball_point(C, R, workers=-1)
    Cn = C.copy()
    for k_, (i, c) in enumerate(zip(nb, C)):
        if len(i) < 5:
            continue
        N = C[i]; m = N.mean(0)
        _, _, vt = np.linalg.svd(N - m, full_matrices=False)
        t_ = vt[0]
        mv = m - c
        Cn[k_] = c + mv - (mv @ t_) * t_
    C = Cn

# order: voxel-thin the collapsed cloud, link neighbours, take the longest geodesic
key = np.unique(np.floor(C / 0.004).astype(np.int64), axis=0, return_index=True)[1]
Q = C[np.sort(key)]
qt = cKDTree(Q)
pairs = qt.query_pairs(0.012, output_type="ndarray")
w = np.linalg.norm(Q[pairs[:, 0]] - Q[pairs[:, 1]], axis=1)
G = csr_matrix((np.r_[w, w], (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])), shape=(len(Q),) * 2)
d0 = dijkstra(G, indices=0); d0[~np.isfinite(d0)] = -1
e1 = int(np.argmax(d0))
d1, pred = dijkstra(G, indices=e1, return_predecessors=True); d1[~np.isfinite(d1)] = -1
e2 = int(np.argmax(d1))
path = [e2]
while path[-1] != e1:
    path.append(pred[path[-1]])
L = Q[path]
# smooth along the path, then Ramer-Douglas-Peucker
k = 5
Ls = np.array([L[max(0, i - k):i + k + 1].mean(0) for i in range(len(L))])
Ls[0], Ls[-1] = L[0], L[-1]


def rdp(pts, eps):
    if len(pts) < 3:
        return pts
    s, e = pts[0], pts[-1]
    d = e - s
    n = np.linalg.norm(d)
    dist = (np.linalg.norm(np.cross(pts - s, d), axis=1) / n) if n > 0 else np.linalg.norm(pts - s, axis=1)
    i = int(np.argmax(dist))
    if dist[i] > eps:
        return np.vstack([rdp(pts[:i + 1], eps)[:-1], rdp(pts[i:], eps)])
    return np.vstack([s, e])


poly = rdp(Ls, a.simplify)
seg = np.diff(poly, axis=0)
seg_len = np.linalg.norm(seg, axis=1)

j = int(np.argmax(seg_len))
# arclength along the centreline, densely resampled to 0.5 mm
arc = np.r_[0, np.cumsum(seg_len)]
s = np.arange(0, arc[-1], 0.0005)
dense = np.c_[[np.interp(s, arc, poly[:, k]) for k in range(3)]].T

# Outer diameter, as a check against the drawing: the distance of the surface samples to
# the centreline over the middle 40% of its length (the flattened eyes are wider), binned
# at 0.5 mm. A hollow tube gives two peaks, inner and outer wall; the outer one is the
# larger of the two strongest. A high percentile does not work: where the simplified
# centreline cuts a bend a few mm inside the axis, the distances run long (measured +40%).
dist, nn = cKDTree(dense).query(P)
mid = (s[nn] > 0.3 * arc[-1]) & (s[nn] < 0.7 * arc[-1])
h, e = np.histogram(dist[mid], bins=np.arange(0, 0.05, 0.0005))
peaks = e[np.argsort(h)[::-1][:2]] + 0.00025
od_measured = 2 * float(peaks.max())
id_measured = 2 * float(peaks.min()) if abs(peaks[0] - peaks[1]) > 0.0015 else 0.0
od = a.od / 1000 if a.od else od_measured

# Canonical frame. x from one end of the bar to the other: on a U the line through the two
# eyes is parallel to the middle, which the longest straight run need not be (a bar with
# gentle bends along its middle has only short straight runs). Origin at half the length
# along the centreline; z from the ends towards that middle, so the arms hang to -z.
x = poly[-1] - poly[0]
x /= np.linalg.norm(x)
origin = dense[len(dense) // 2]
dproj = origin - (poly[0] + poly[-1]) / 2
dproj -= (dproj @ x) * x
if np.linalg.norm(dproj) < 1e-6:
    dproj = np.cross(x, [0, 0, 1.0])
z = dproj / np.linalg.norm(dproj)
y = np.cross(z, x)
Rm = np.vstack([x, y, z])                 # rows: canonical axes in CAD coordinates
to_c = lambda p: (np.asarray(p) - origin) @ Rm.T
polyc = to_c(poly)
Vc = to_c(mesh.vertices)

colliders = []
for p0, p1 in zip(polyc[:-1], polyc[1:]):
    dd = p1 - p0
    ln = float(np.linalg.norm(dd))
    if ln < 1e-4:
        continue
    ax = dd / ln
    # a box frame with its x along the segment and its y kept close to canonical y
    yb = np.array([0, 1.0, 0]) - (ax @ [0, 1.0, 0]) * ax
    if np.linalg.norm(yb) < 1e-6:
        yb = np.cross([0, 0, 1.0], ax)
    yb /= np.linalg.norm(yb)
    zb = np.cross(ax, yb)
    M = np.vstack([ax, yb, zb]).T         # columns: box axes in canonical frame
    qw = np.sqrt(max(0.0, 1 + M[0, 0] + M[1, 1] + M[2, 2])) / 2
    if qw > 1e-6:
        qx, qy, qz = (M[2, 1] - M[1, 2]) / (4 * qw), (M[0, 2] - M[2, 0]) / (4 * qw), (M[1, 0] - M[0, 1]) / (4 * qw)
    else:                                  # 180 degree rotation: fall back to trimesh
        q = trimesh.transformations.quaternion_from_matrix(np.vstack([np.c_[M, [0, 0, 0]], [0, 0, 0, 1]]))
        qw, qx, qy, qz = q
    colliders.append({"center": ((p0 + p1) / 2).round(5).tolist(), "quat_wxyz": [round(float(v), 6) for v in (qw, qx, qy, qz)],
                      "size": [round(ln + od, 5), round(od, 5), round(od, 5)]})

os.makedirs(a.out, exist_ok=True)
vis = trimesh.Trimesh(Vc, mesh.faces, process=False)
vis.export(os.path.join(a.out, "visual.ply"))
lo, hi = Vc.min(0), Vc.max(0)
info = {
    "source_parts": [os.path.abspath(p) for p in a.parts],
    "outer_diameter_m": round(od, 4),
    "outer_diameter_measured_m": round(od_measured, 4),
    "inner_diameter_measured_m": round(id_measured, 4),
    "straight_length_m": round(float(seg_len[j]), 4),
    "centreline_length_m": round(float(arc[-1]), 4),
    "extent_m": np.round(hi - lo, 4).tolist(),
    "bbox_min_m": np.round(lo, 4).tolist(), "bbox_max_m": np.round(hi, 4).tolist(),
    "arm_drop_m": round(float(-lo[2]), 4),
    "centreline": polyc.round(5).tolist(),
    "colliders": colliders,
    "cad_to_canonical": {"origin": origin.round(6).tolist(), "rows_xyz": Rm.round(6).tolist()},
}
json.dump(info, open(os.path.join(a.out, "bar.json"), "w"), indent=1)
print(f"[bar] {os.path.basename(os.path.normpath(a.out))}: OD {1000 * od:.1f} mm (measured {1000 * od_measured:.1f}, inner {1000 * id_measured:.1f}), length {arc[-1]:.3f} m, "
      f"extent {np.round(hi - lo, 3).tolist()} m, arms drop {-lo[2]:.3f} m, {len(poly)} centreline points, "
      f"{len(colliders)} collider boxes")
