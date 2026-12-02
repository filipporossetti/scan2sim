"""Turn the environment into a height field: the collider a driven robot actually needs.

Convex decomposition and triangle meshes both fail on a room navigated from the inside,
for opposite reasons. Convex pieces cannot follow a corridor - a corridor is concave by
definition - so they bulge into the very space the robot has to drive through. A raw
triangle mesh keeps the shape but a physics engine builds a volumetric field around it,
and around a whole room that runs out of memory whatever the face count.

A height field sidesteps both: one elevation per floor cell, exact on the ground, cheap
to query, and it cannot inflate into free space because there is no volume to inflate.
What it cannot represent is an overhang - the space under a table becomes solid - which
is a real loss for a manipulator and a safe, conservative approximation for a robot that
drives on the floor and cannot go under the table anyway.

Usage:
  python tools/navigation/export_heightfield.py <environment.ply> <out.npz> [--cell 0.05]
"""
import argparse
import numpy as np
import open3d as o3d
from scipy import ndimage


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh"); ap.add_argument("out")
    ap.add_argument("--cell", type=float, default=0.05, help="cell size in metres")
    ap.add_argument("--vertical", type=float, default=0.005, help="height quantum, metres")
    ap.add_argument("--obj", default=None,
                    help="also write the surface as a mesh, for engines that want a "
                         "collider as geometry rather than as a grid")
    ap.add_argument("--ceiling", type=float, default=2.2,
                    help="ignore geometry above this: the ceiling and the lamps hanging "
                         "from it are not obstacles, and would otherwise become a lid")
    a = ap.parse_args()

    m = o3d.io.read_triangle_mesh(a.mesh)
    V = np.asarray(m.vertices); F = np.asarray(m.triangles)
    cen = V[F].mean(1)
    keep = cen[:, 2] < a.ceiling
    cen = cen[keep]

    lo = V[:, :2].min(0); hi = V[:, :2].max(0)
    nx, ny = (np.ceil((hi - lo) / a.cell).astype(int) + 1)
    gx = np.clip(((cen[:, 0] - lo[0]) / a.cell).astype(int), 0, nx - 1)
    gy = np.clip(((cen[:, 1] - lo[1]) / a.cell).astype(int), 0, ny - 1)

    H = np.zeros((nx, ny), np.float32)
    np.maximum.at(H, (gx, gy), cen[:, 2].astype(np.float32))
    H = np.maximum(H, 0.0)
    # a lone cell one step higher than its neighbours is reconstruction speckle, not a step
    H = ndimage.median_filter(H, size=3)

    np.savez_compressed(a.out, height=H, cell=a.cell, vertical=a.vertical, origin=lo)

    # The same surface as a mesh, for engines that take a collider as geometry rather
    # than as a grid - Isaac through URDF, MuJoCo, anything reading an OBJ. It carries
    # the height field's one virtue that convex pieces cannot: it never rises where the
    # ground is clear, because it has no volume to bulge with.
    if a.obj:
        gi, gj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        V = np.column_stack([(lo[0] + gi * a.cell).ravel(),
                             (lo[1] + gj * a.cell).ravel(),
                             H.ravel()])
        idx = np.arange(nx * ny).reshape(nx, ny)
        a00 = idx[:-1, :-1].ravel(); a10 = idx[1:, :-1].ravel()
        a11 = idx[1:, 1:].ravel();   a01 = idx[:-1, 1:].ravel()
        Fq = np.vstack([np.column_stack([a00, a10, a11]),
                        np.column_stack([a00, a11, a01])])
        tm = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V),
                                       o3d.utility.Vector3iVector(Fq))
        tm.compute_vertex_normals()
        o3d.io.write_triangle_mesh(a.obj, tm)
        print(f"[hfield] mesh: {len(tm.triangles):,} faces -> {a.obj}")
    print(f"[hfield] grid {nx}x{ny} at {a.cell*100:.0f} cm "
          f"({nx*a.cell:.1f} x {ny*a.cell:.1f} m)")
    print(f"[hfield] heights 0.00 .. {H.max():.2f} m, "
          f"{(H > 0.05).mean()*100:.1f}% of cells hold something")
    print(f"[hfield] -> {a.out}")


if __name__ == "__main__":
    main()
