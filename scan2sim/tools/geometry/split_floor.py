"""Pull the synthetic floor plane out of an environment mesh, so the objects standing
on it can be cleaned up on their own.

fill_floor.py appends one flat, welded plane at z=--plane-z, last in the face list and
sharing no vertices with the rest of the mesh - which is exactly what export_sim.py
already relies on to hold the floor out of the visual decimation. This does the same
split, but keeps both halves: the objects at full resolution, untouched, ready to edit
in whatever tool; and the floor set aside so merge_floor.py can put it back afterwards
exactly as it was, no regeneration needed.

Usage:
  python tools/geometry/split_floor.py <environment_floor.ply> <objects_out.obj> <floor_out.ply>
                                  [--plane-z -0.005] [--tol 0.001]
"""
import argparse

import numpy as np
import open3d as o3d


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh")
    ap.add_argument("objects_out")
    ap.add_argument("floor_out")
    ap.add_argument("--plane-z", type=float, default=-0.005,
                    help="height of the floor plane written by fill_floor.py "
                         "(default: -0.005)")
    ap.add_argument("--tol", type=float, default=1e-3,
                    help="how close a triangle's centre must sit to --plane-z to count "
                         "as the floor (default: 0.001 m)")
    a = ap.parse_args()

    m = o3d.io.read_triangle_mesh(a.mesh)
    if m.is_empty():
        raise SystemExit(f"[split] mesh empty or unreadable: {a.mesh}")
    V = np.asarray(m.vertices); F = np.asarray(m.triangles)
    C = np.asarray(m.vertex_colors) if m.has_vertex_colors() else None
    cz = V[F].mean(1)[:, 2]
    is_floor = np.abs(cz - a.plane_z) < a.tol
    print(f"[split] {len(F):,} faces in, {is_floor.sum():,} sit at z={a.plane_z:.3f} m "
          f"and read as the floor plane")
    if not is_floor.any():
        raise SystemExit(f"[split] nothing sits at z={a.plane_z:.3f}m (+-{a.tol}m) - "
                          f"wrong file, or the wrong --plane-z?")

    def sub(mask):
        s = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V),
                                      o3d.utility.Vector3iVector(F))
        if C is not None:
            s.vertex_colors = o3d.utility.Vector3dVector(C)
        s.remove_triangles_by_mask(~mask)
        s.remove_unreferenced_vertices()
        s.compute_vertex_normals()
        return s

    objects, floor = sub(~is_floor), sub(is_floor)
    o3d.io.write_triangle_mesh(a.objects_out, objects)
    o3d.io.write_triangle_mesh(a.floor_out, floor)
    print(f"[split] objects: {len(objects.triangles):,} faces -> {a.objects_out}")
    print(f"[split] floor  : {len(floor.triangles):,} faces -> {a.floor_out}")


if __name__ == "__main__":
    main()
