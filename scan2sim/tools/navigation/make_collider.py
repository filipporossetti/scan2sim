"""Build the collision mesh a simulator can actually run, from the photorealistic one.

A physics engine does not need the photorealistic mesh, it needs its SHAPE. Millions
of triangles are the wrong currency here: the engine builds an acceleration structure
over every one of them and queries it at every step. What matters for navigation is
that walls, machines and doorways sit where they really are, to a centimetre or two -
which survives decimation, while the vertex colours that carry the realism do not
matter to a collider at all.

Keep the full mesh for rendering, load this one for collision. Do NOT let the
simulator convexify it: a convex hull of a room fills its doorways and recesses and
walls the robot in.

Usage:
  python tools/navigation/make_collider.py <environment.ply> <collider.obj> [--faces 200000]
"""
import argparse
import numpy as np
import open3d as o3d


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh")
    ap.add_argument("out")
    ap.add_argument("--faces", type=int, default=200_000,
                    help="target face count for the collider (default: 200000)")
    ap.add_argument("--min-component", type=int, default=200,
                    help="drop connected components below this many faces")
    a = ap.parse_args()

    m = o3d.io.read_triangle_mesh(a.mesh)
    n0 = len(m.triangles)
    print(f"[collider] in : {n0:,} faces")

    # Debris the collider would turn into invisible obstacles the robot bumps into.
    m.remove_degenerate_triangles(); m.remove_duplicated_triangles()
    m.remove_duplicated_vertices(); m.remove_unreferenced_vertices()
    lab, cnt, _ = m.cluster_connected_triangles()
    lab = np.asarray(lab); cnt = np.asarray(cnt)
    small = np.isin(lab, np.where(cnt < a.min_component)[0])
    if small.any():
        print(f"[collider] dropping {small.sum():,} faces in components under "
              f"{a.min_component} faces")
        m.remove_triangles_by_mask(small)
        m.remove_unreferenced_vertices()

    if len(m.triangles) > a.faces:
        m = m.simplify_quadric_decimation(target_number_of_triangles=a.faces)
        m.remove_degenerate_triangles(); m.remove_unreferenced_vertices()

    m.compute_vertex_normals()
    o3d.io.write_triangle_mesh(a.out, m)
    e = m.get_max_bound() - m.get_min_bound()
    print(f"[collider] out: {len(m.triangles):,} faces, {len(m.vertices):,} vertices "
          f"({len(m.triangles)/n0*100:.1f}% of the original)")
    print(f"[collider] extent {e[0]:.2f} x {e[1]:.2f} x {e[2]:.2f} m -> {a.out}")


if __name__ == "__main__":
    main()
