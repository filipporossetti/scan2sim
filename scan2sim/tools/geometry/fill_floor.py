"""Close holes in the floor by adding a plane at z=0.

Concrete is uniform: photogrammetry has nothing to lock onto and the floor comes out
full of holes. For navigation that is the worst defect — the robot "falls" through
them and the map marks them as unobserved.

A plane is added ONLY where the floor is missing: patches that were genuinely
reconstructed are left alone, so the real colour is not thrown away where it exists.
The plane's colour is sampled from the nearby floor, not an invented grey.

Usage:
  python tools/geometry/fill_floor.py <environment.ply> <out.ply> [--cell 0.10] [--band 0.12]
"""
import argparse, sys
import numpy as np
import open3d as o3d
from scipy import ndimage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh"); ap.add_argument("out")
    ap.add_argument("--cell", type=float, default=0.10, help="plane resolution, metres")
    ap.add_argument("--band", type=float, default=0.12,
                    help="within this height a face counts as existing floor")
    ap.add_argument("--max-height", type=float, default=2.2,
                    help="a cell is 'inside' if it has geometry below this height")
    ap.add_argument("--solid", action="store_true",
                    help="lay one continuous plane under the whole floor instead of "
                         "patching only the gaps: no seams, nothing to fall through")
    ap.add_argument("--extent", choices=("inside", "all"), default="inside",
                    help="'inside' covers only where the scene has geometry; 'all' covers "
                         "the whole footprint, including beyond the walls")
    ap.add_argument("--replace-floor", action="store_true",
                    help="delete the reconstructed floor and keep only the plane: "
                         "photogrammetry domes a featureless floor upwards, and a plane "
                         "laid underneath does not hide a bulge that sits on top")
    ap.add_argument("--ceiling-cut", type=float, default=0.0,
                    help="drop everything above this height, metres. The ceiling is of no "
                         "use to a robot that drives under it, it hides the room from any "
                         "view from above, and it is a large slab of faces to carry "
                         "around. Look for the dip below the peak of downward-facing "
                         "surfaces; 0 disables")
    ap.add_argument("--floor-clear", type=float, default=0.0,
                    help="drop what is left below this height, metres. Once the floor is "
                         "an added plane, whatever the reconstruction still has near the "
                         "ground is shreds - they are not the floor, they cannot be "
                         "stood on, and they read as obstacles; 0 disables")
    ap.add_argument("--debris-height", type=float, default=0.25,
                    help="with --replace-floor, also drop any connected piece that never "
                         "reaches this high. A machine, a table, a wall grows upwards; a "
                         "shred of floor left behind by the reconstruction does not, and "
                         "a navigation map counts it as an obstacle all the same")
    ap.add_argument("--floor-max", type=float, default=0.30,
                    help="with --replace-floor, how high the floor sheet may have drifted "
                         "and still count as floor rather than as an object standing on it")
    ap.add_argument("--margin", type=float, default=0.0,
                    help="metres of plane laid beyond the mesh's own footprint. The "
                         "geometry stops where the crop left it, but a robot driving to "
                         "the edge of the scene should not run out of ground there - and "
                         "with --extent all the result is a plain rectangle")
    ap.add_argument("--z", type=float, default=-0.005,
                    help="height of the plane, metres: slightly below 0 so it does not "
                         "fight with the reconstructed floor for the same pixels")
    a = ap.parse_args()

    m = o3d.io.read_triangle_mesh(a.mesh)
    if m.is_empty():
        sys.exit(f"[ERROR] mesh unreadable: {a.mesh}")
    V = np.asarray(m.vertices); F = np.asarray(m.triangles)
    C = np.asarray(m.vertex_colors) if m.has_vertex_colors() else None
    cen = V[F].mean(1)

    lo = V[:, :2].min(0) - a.margin; hi = V[:, :2].max(0) + a.margin
    nx, ny = (np.ceil((hi - lo) / a.cell).astype(int) + 1)
    gx = np.clip(((cen[:, 0] - lo[0]) / a.cell).astype(int), 0, nx - 1)
    gy = np.clip(((cen[:, 1] - lo[1]) / a.cell).astype(int), 0, ny - 1)

    has_floor = np.zeros((nx, ny), bool)     # floor already reconstructed
    inside = np.zeros((nx, ny), bool)        # cell inside the environment
    fl = np.abs(cen[:, 2]) < a.band
    np.logical_or.at(has_floor, (gx[fl], gy[fl]), True)
    up = cen[:, 2] < a.max_height
    np.logical_or.at(inside, (gx[up], gy[up]), True)
    # the inside is one continuous region: close and fill, so cells under the
    # machines are included too — the floor is there even if never seen
    inside = ndimage.binary_fill_holes(ndimage.binary_closing(inside, np.ones((5, 5), bool)))

    # Patching only the gaps leaves a ring of empty cells around every reconstructed
    # patch, because the dilation below excludes whatever touches real floor - and on a
    # fragmented floor that is most of the boundary. --solid covers the whole inside
    # instead, as one grid with shared vertices, so there is no seam anywhere.
    if a.extent == "all":
        inside[:] = True
    need = inside if a.solid else (inside & ~ndimage.binary_dilation(has_floor, np.ones((3, 3), bool)))
    print(f"[floor] grid {nx}x{ny} at {a.cell*100:.0f} cm")
    print(f"[floor] inside {inside.sum()*a.cell**2:.1f} m2 | "
          f"already reconstructed {has_floor.sum()*a.cell**2:.1f} m2 | "
          f"to fill {need.sum()*a.cell**2:.1f} m2")
    if need.sum() == 0:
        print("[floor] no holes to close")
        o3d.io.write_triangle_mesh(a.out, m); return

    # colour: median of the real floor, so the patch does not clash
    if C is not None:
        fv = np.unique(F[fl].ravel())
        col = np.median(C[fv], axis=0) if len(fv) > 100 else np.array([0.55, 0.55, 0.56])
    else:
        col = np.array([0.55, 0.55, 0.56])
    print(f"[floor] colour sampled from the real floor: {(col*255).astype(int).tolist()}")

    # One shared vertex per cell CORNER, not four per cell: neighbouring cells then
    # reference the same vertices and the plane is watertight, with no cracks to fall
    # through and nothing for a collider to catch on.
    corner = np.zeros((nx + 1, ny + 1), np.int64) - 1
    ci, cj = np.argwhere(need).T
    for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
        corner[ci + di, cj + dj] = 0
    ky, kx = np.argwhere(corner == 0).T[1], np.argwhere(corner == 0).T[0]
    nv = len(V)
    corner[kx, ky] = np.arange(len(kx)) + nv
    plane_v = np.column_stack([lo[0] + kx * a.cell, lo[1] + ky * a.cell,
                               np.full(len(kx), a.z)])
    b00 = corner[ci, cj]; b10 = corner[ci + 1, cj]
    b11 = corner[ci + 1, cj + 1]; b01 = corner[ci, cj + 1]
    plane_f = np.vstack([np.column_stack([b00, b10, b11]),
                         np.column_stack([b00, b11, b01])])
    quads_v, quads_f = plane_v, plane_f
    print(f"[floor] plane: {len(plane_v):,} shared vertices, {len(plane_f):,} faces "
          f"at z={a.z:.3f} m")

    # The reconstructed floor is what bulges, so drop it and let the plane be the floor.
    # A flat height band cannot do this: a floor that has drifted to 40 cm sits at the same
    # height as a pallet or a machine base, and cutting that high would delete real objects.
    # What separates them is that the floor is the LOWEST surface in its cell and whatever
    # stands on it is above. So take the lowest horizontal surface per cell and remove that
    # sheet, wherever it has wandered to, keeping everything resting on it.
    if a.replace_floor:
        nrm = np.asarray(m.triangle_normals) if m.has_triangle_normals() else None
        if nrm is None:
            m.compute_triangle_normals(); nrm = np.asarray(m.triangle_normals)
        horiz = np.abs(nrm[:, 2]) > 0.8
        low = np.full((nx, ny), np.inf)
        np.minimum.at(low, (gx[horiz], gy[horiz]), cen[horiz, 2])
        cell_floor = low[gx, gy]
        is_floor = (horiz & np.isfinite(cell_floor)
                    & (cell_floor < a.floor_max)
                    & (cen[:, 2] < cell_floor + a.band))
        print(f"[floor] dropping the reconstructed floor sheet: {is_floor.sum():,} of "
              f"{len(F):,} faces (lowest horizontal surface per cell, up to "
              f"{a.floor_max*100:.0f} cm)")
        F = F[~is_floor]

        # What survives near the ground is shreds: torn pieces of the old floor that both
        # a navigation map and a collider read as obstacles, because they sit inside the
        # robot's height band. A real object standing on the floor - a machine, a table,
        # a wall - reaches upwards; a shred does not.
        #
        # This has to be judged per cell rather than per connected piece: in a
        # photogrammetric mesh almost everything hangs together in one component, so a
        # shred touching a wall inherits the wall's height and survives every test.
        if a.debris_height > 0:
            c2 = V[F].mean(1)
            g2x = np.clip(((c2[:, 0] - lo[0]) / a.cell).astype(int), 0, nx - 1)
            g2y = np.clip(((c2[:, 1] - lo[1]) / a.cell).astype(int), 0, ny - 1)
            top = np.full((nx, ny), -np.inf)
            np.maximum.at(top, (g2x, g2y), c2[:, 2])
            low_cell = top[g2x, g2y] < a.debris_height
            debris = low_cell & (c2[:, 2] < a.debris_height)
            print(f"[floor] dropping debris: {debris.sum():,} faces in cells whose "
                  f"geometry never reaches {a.debris_height*100:.0f} cm")
            F = F[~debris]

    if a.ceiling_cut > 0:
        cz = V[F].mean(1)[:, 2]
        print(f"[floor] dropping the ceiling: {(cz > a.ceiling_cut).sum():,} faces above "
              f"{a.ceiling_cut:.2f} m")
        F = F[cz <= a.ceiling_cut]
    if a.floor_clear > 0:
        cz = V[F].mean(1)[:, 2]
        print(f"[floor] dropping what remains near the ground: "
              f"{(cz < a.floor_clear).sum():,} faces below {a.floor_clear*100:.0f} cm")
        F = F[cz >= a.floor_clear]

    V2 = np.vstack([V, plane_v])
    F2 = np.vstack([F, plane_f])
    out = o3d.geometry.TriangleMesh()
    out.vertices = o3d.utility.Vector3dVector(V2)
    out.triangles = o3d.utility.Vector3iVector(F2)
    if C is not None:
        out.vertex_colors = o3d.utility.Vector3dVector(
            np.vstack([C, np.tile(col, (len(quads_v), 1))]))
    out.remove_unreferenced_vertices()
    out.compute_vertex_normals()
    o3d.io.write_triangle_mesh(a.out, out)
    print(f"[floor] {len(F):,} -> {len(F2):,} faces (+{len(quads_f):,} of floor) -> {a.out}")


if __name__ == "__main__":
    main()
