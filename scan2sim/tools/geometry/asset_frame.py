"""Put an isolated object into the frame an asset is expected to have.

crop_object.py leaves the subject standing on z=0 with the origin at the point the
optical axes converge on, and its heading wherever ARKit's happened to be. That is fine
for looking at it and useless for placing it: to put a machine against a wall of another
scene you want to say "at (x, y), turned 90 degrees", and that only means something if
the origin is the middle of its footprint and its sides run along X and Y.

So: the footprint's minimum-area rectangle (rotating calipers on the convex hull of the
vertices seen from above) gives the heading, the long side goes on X, and the centre of
the rectangle goes on the origin. Z is left alone - the floor is already at z=0.

The rectangle is measured on the SUBJECT, not on everything in the file. isolate_subject.py
plates a floor cap under the subject and runs a skirt around it, and both are built on an
axis-aligned grid: their outline is square with the world whatever the subject is doing.
Feed them to the calipers and they win the convex hull, the heading comes out 0 degrees and
the asset stays crooked in its own frame. On a plastic bin 0.29 x 0.20 m the cap turned a
32 degree heading into 0.3 and inflated the footprint to 0.32 x 0.28. --above skips them.

The mesh is rewritten in place. The same rigid motion is folded into the frame file
written by crop_object.py --frame-out, so the 3DGS trained on the same COLMAP model
lands in this frame too.

Usage:
  python tools/geometry/asset_frame.py <object.ply> --frame object_frame.json
"""
import argparse
import json

import numpy as np
import open3d as o3d
from scipy.spatial import ConvexHull


def min_area_rect(xy):
    """(angle, centre, (long, short)) of the smallest rectangle around the points."""
    h = xy[ConvexHull(xy).vertices]
    best = None
    for e in np.diff(np.vstack([h, h[:1]]), axis=0):
        a = np.arctan2(e[1], e[0])
        c, s = np.cos(-a), np.sin(-a)
        p = h @ np.array([[c, -s], [s, c]]).T
        lo, hi = p.min(0), p.max(0)
        area = np.prod(hi - lo)
        if best is None or area < best[0]:
            best = (area, a, lo, hi)
    _, a, lo, hi = best
    if hi[1] - lo[1] > hi[0] - lo[0]:           # long side on X
        a += np.pi / 2
        lo, hi = np.array([lo[1], -hi[0]]), np.array([hi[1], -lo[0]])
    c, s = np.cos(a), np.sin(a)
    centre = np.array([[c, -s], [s, c]]) @ ((lo + hi) / 2)
    return a, centre, hi - lo


ap = argparse.ArgumentParser()
ap.add_argument("mesh")
ap.add_argument("--frame", required=True, help="JSON from crop_object.py --frame-out, updated in place")
ap.add_argument("--above", type=float, default=0.0,
                help="ignore everything below this height when measuring the footprint, in "
                     "metres. Set it just above the floor skirt isolate_subject.py added, so "
                     "the heading comes from the subject instead of from a grid-aligned plate")
a = ap.parse_args()

m = o3d.io.read_triangle_mesh(a.mesh)
V = np.asarray(m.vertices)
body = V[V[:, 2] > a.above]
if len(body) < 3:
    print(f"[asset] nothing above {a.above:.3f} m: measuring the footprint on the whole mesh")
    body = V
yaw, centre, size = min_area_rect(body[:, :2])
c, s = np.cos(-yaw), np.sin(-yaw)
Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
d = -Rz @ np.array([centre[0], centre[1], 0.])
m.vertices = o3d.utility.Vector3dVector(V @ Rz.T + d)
m.compute_vertex_normals()
o3d.io.write_triangle_mesh(a.mesh, m)

f = json.load(open(a.frame))
f["rotation"] = (Rz @ np.array(f["rotation"])).tolist()
f["translation"] = (Rz @ np.array(f["translation"]) + d).tolist()
json.dump(f, open(a.frame, "w"), indent=2)

V = np.asarray(m.vertices)
print(f"[asset] turned {np.degrees(yaw):+.1f} deg, footprint centre {centre.round(2).tolist()} -> origin"
      f"  (measured on {len(body):,} of {len(V):,} vertices, above {a.above:.3f} m)")
print(f"[asset] footprint {size[0]:.2f} x {size[1]:.2f} m, height {V[:, 2].max():.2f} m | "
      f"bbox {V.min(0).round(2).tolist()} .. {V.max(0).round(2).tolist()}")
