"""Keep only what stands inside a footprint drawn on the top view, in metres.

The other crops answer a question the geometry can settle on its own: crop_object.py
cuts a cylinder around where the optical axes converge, crop_environment.py keeps what
lies within N metres of the walked path. Neither helps when the call is a judgement -
this room, not the fragments of the hall around it that the reconstruction also picked
up. There the boundary comes from a person looking at the top view, and this only has
to apply it.

The test is on the triangle's centre, in XY only: height is left alone, so a table is
kept or dropped whole rather than sliced at some z. The polygon is closed implicitly
and may be any simple shape - the corner cut off a rectangle is still one polygon, not
a second pass.

Used together with split_floor.py the floor stays exact: crop the objects and the floor
plane with the SAME polygon, then merge_floor.py welds them back, and the floor still
reaches precisely as far as the objects standing on it.

Usage:
  python tools/geometry/crop_region.py <mesh> <out> --poly "x,y x,y x,y ..." [--min-cluster 0]
"""
import argparse

import numpy as np
import open3d as o3d


def parse_poly(s):
    pts = [tuple(map(float, p.split(","))) for p in s.replace(";", " ").split()]
    if len(pts) < 3:
        raise SystemExit(f"[crop] a polygon needs at least 3 corners, got {len(pts)}")
    return np.array(pts, float)


def inside(P, poly):
    """Crossing test, vectorised over all points at once."""
    x, y = P[:, 0], P[:, 1]
    ax, ay = poly[:, 0], poly[:, 1]
    bx, by = np.roll(ax, -1), np.roll(ay, -1)
    hit = np.zeros(len(P), bool)
    for x0, y0, x1, y1 in zip(ax, ay, bx, by):
        if y0 == y1:
            continue
        straddles = (y0 > y) != (y1 > y)
        cross = np.zeros(len(P), bool)
        cross[straddles] = x[straddles] < x0 + (y[straddles] - y0) * (x1 - x0) / (y1 - y0)
        hit ^= cross
    return hit


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh")
    ap.add_argument("out")
    ap.add_argument("--poly", required=True,
                    help='footprint to keep, "x,y x,y ..." in metres')
    ap.add_argument("--min-cluster", type=float, default=0.0,
                    help="drop connected pieces smaller than this fraction of the "
                         "largest one - the cut can leave scraps hanging off whatever "
                         "it passed through (default: 0, keep everything)")
    a = ap.parse_args()

    poly = parse_poly(a.poly)
    m = o3d.io.read_triangle_mesh(a.mesh)
    if m.is_empty():
        raise SystemExit(f"[crop] mesh empty or unreadable: {a.mesh}")
    V, F = np.asarray(m.vertices), np.asarray(m.triangles)
    n0 = len(F)

    keep = inside(V[F].mean(1)[:, :2], poly)
    print(f"[crop] {n0:,} faces in, {keep.sum():,} sit inside the footprint")
    if not keep.any():
        raise SystemExit("[crop] the footprint kept nothing - wrong units, or wrong axes?")
    m.remove_triangles_by_mask(~keep)
    m.remove_unreferenced_vertices()

    if a.min_cluster > 0:
        lab, cnt, _ = m.cluster_connected_triangles()
        lab, cnt = np.asarray(lab), np.asarray(cnt)
        small = cnt[lab] < cnt.max() * a.min_cluster
        print(f"[crop] {len(cnt):,} connected pieces, dropping {small.sum():,} faces "
              f"in the ones under {a.min_cluster:.3%} of the largest")
        m.remove_triangles_by_mask(small)
        m.remove_unreferenced_vertices()

    m.compute_vertex_normals()
    o3d.io.write_triangle_mesh(a.out, m)
    V = np.asarray(m.vertices)
    e = V.max(0) - V.min(0)
    print(f"[crop] {n0:,} -> {len(m.triangles):,} faces ({100*len(m.triangles)/n0:.0f}%) "
          f"| extent {e[0]:.1f} x {e[1]:.1f} x {e[2]:.1f} m -> {a.out}")


if __name__ == "__main__":
    main()
