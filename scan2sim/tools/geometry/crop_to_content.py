"""Keep the part of the scene that is actually furnished, and drop what surrounds it.

A reconstruction of a room carries a halo: fragments of the walls seen edge-on, pieces
of neighbouring rooms glimpsed through a doorway, shreds torn off whatever passed in
front of the camera. None of it is wrong exactly - it was photographed - but it is not
the scene, it inflates every file, and in a simulator it is geometry a robot can hit.

What defines the scene is where the furniture is. Cells holding a real amount of
geometry above knee height are found, grown by a margin, and everything outside that is
discarded - floor plane included, so the ground stops where the room does.

The second pass removes what is left lying on the floor. It is judged on a finer grid
than the debris test in fill_floor, because at 10 cm a table leg and the shred beside it
share a cell and the shred is spared.

Usage:
  python tools/geometry/crop_to_content.py <in.ply> <out.ply> [--margin 1.5] [--min-height 0.30]
"""
import argparse

import numpy as np
import open3d as o3d
from scipy import ndimage


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh"); ap.add_argument("out")
    ap.add_argument("--cell", type=float, default=0.05)
    ap.add_argument("--solid-radius", type=float, default=0.25,
                    help="an object must be at least this thick to survive, metres")
    ap.add_argument("--min-blob", type=float, default=1.0,
                    help="smallest solid patch kept, m2")
    ap.add_argument("--min-height", type=float, default=0.30,
                    help="geometry above this counts as furniture rather than floor litter")
    ap.add_argument("--min-faces", type=int, default=40,
                    help="faces a cell needs before it counts as furnished")
    ap.add_argument("--margin", type=float, default=1.5,
                    help="metres of room kept around the furnished area")
    ap.add_argument("--scrap-height", type=float, default=0.30,
                    help="a cell whose geometry never reaches this is holding scraps")
    ap.add_argument("--scrap-cell", type=float, default=0.05,
                    help="grid for the scrap test: fine, so a table leg does not shelter "
                         "the shred lying next to it")
    ap.add_argument("--min-component", type=int, default=10_000,
                    help="drop connected pieces smaller than this. A reconstruction of a "
                         "room carries thousands of them - torn corners, fragments of "
                         "whatever passed the camera - and on made_v3 20,546 pieces come "
                         "to 1.1% of the faces and most of the visible mess")
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("XMIN", "YMIN", "XMAX", "YMAX"),
                    help="keep only what falls inside this rectangle, metres. Every "
                         "automatic rule tried here - density, solidity, compactness - "
                         "keeps some of the halo and cuts some of the furniture, because "
                         "a wall fragment and a machine are both solid. Someone who knows "
                         "the room can draw the line in seconds")
    ap.add_argument("--polygon", nargs="+", type=float, default=None,
                    metavar="X Y",
                    help="keep only what falls inside this convex polygon, as X Y pairs "
                         "in metres. A room is rarely square with the axes, so an "
                         "axis-aligned box either clips the furniture or keeps a wedge of "
                         "halo in every corner")
    ap.add_argument("--level", action="store_true",
                    help="rotate the scene so its horizontal surfaces are horizontal. The "
                         "up axis comes from the ARKit poses and lands within a degree or "
                         "two, which is invisible in a render and is 39 cm of fall across "
                         "a 13 m room to anything that rolls")
    ap.add_argument("--floor-margin", type=float, default=0.0,
                    help="metres of bare floor kept beyond the crop, on top of it. The "
                         "geometry stops where you drew the line, but a robot driving to "
                         "the edge of the scene should not run out of ground there")
    ap.add_argument("--scrub", nargs=5, type=float, action="append", default=[],
                    metavar=("XMIN", "YMIN", "XMAX", "YMAX", "HEIGHT"),
                    help="inside this rectangle, drop the cells whose geometry never "
                         "reaches HEIGHT. For clearing floor litter out of a patch that "
                         "also holds machinery: a rectangle would take the machines with "
                         "it, and the global scrap threshold cannot be raised that far "
                         "without stripping low objects everywhere. Repeatable")
    ap.add_argument("--plane-z", type=float, default=-0.005)
    a = ap.parse_args()

    m = o3d.io.read_triangle_mesh(a.mesh)
    V = np.asarray(m.vertices); F = np.asarray(m.triangles)
    cen = V[F].mean(1)

    # Identify the plane BEFORE any rotation: afterwards it is tilted with everything
    # else and no longer sits at a single height, so a height test stops finding it.
    plane = np.abs(cen[:, 2] - a.plane_z) < 1e-3

    if a.level:
        # One pass halves the tilt rather than removing it: the estimate comes from the
        # horizontal surfaces of the furniture, which carry their own reconstruction
        # error, and each correction sharpens the selection of what counts as horizontal.
        for _ in range(6):
            m.compute_triangle_normals()
            nrm = np.asarray(m.triangle_normals)
            flat = (~plane) & (cen[:, 2] > 0.05) & (cen[:, 2] < 1.2) & (np.abs(nrm[:, 2]) > 0.9)
            if flat.sum() < 1000:
                break
            up = (nrm[flat] * np.sign(nrm[flat, 2])[:, None]).mean(0)
            up /= np.linalg.norm(up)
            tilt = np.degrees(np.arccos(np.clip(up[2], -1, 1)))
            if tilt < 0.05:
                break
            axis = np.cross(up, [0, 0, 1.0])
            if np.linalg.norm(axis) < 1e-9:
                break
            axis /= np.linalg.norm(axis)
            R = o3d.geometry.get_rotation_matrix_from_axis_angle(axis * np.radians(tilt))
            V = (R @ V.T).T
            m.vertices = o3d.utility.Vector3dVector(V)
            cen = V[F].mean(1)
        if True:
            # The synthetic plane is flat by construction, so after rotating it with
            # the rest it is simply set flat again rather than left as a ramp.
            if plane.any():
                V[:, 2] -= np.median(cen[plane, 2]) - a.plane_z
                pv = np.unique(F[plane].ravel())
                V[pv, 2] = a.plane_z
                m.vertices = o3d.utility.Vector3dVector(V)
                cen = V[F].mean(1)
        print(f"[crop] levelled: {tilt:.2f} deg of tilt left after correction")
    print(f"[crop] in: {len(F):,} faces ({plane.sum():,} of floor plane)")

    lo = V[:, :2].min(0); hi = V[:, :2].max(0)

    def grid(cell):
        nx, ny = (np.ceil((hi - lo) / cell).astype(int) + 1)
        gx = np.clip(((cen[:, 0] - lo[0]) / cell).astype(int), 0, nx - 1)
        gy = np.clip(((cen[:, 1] - lo[1]) / cell).astype(int), 0, ny - 1)
        return nx, ny, gx, gy

    # ---- 1. what is solid, as opposed to the halo
    # Density does not separate them: the halo is everywhere the furniture is. Shape
    # does. A table or a machine occupies a compact patch of floor; the halo - walls
    # caught edge-on, fragments torn off passing objects - is stringy and speckled. An
    # opening survives only what is solid enough to contain the structuring element, so
    # it erases the fringe and leaves the furniture, and dilating afterwards gives back
    # the edges the erosion shaved off.
    nx, ny, gx, gy = grid(a.cell)
    body = ~plane
    occ = np.zeros((nx, ny), bool)
    np.logical_or.at(occ, (gx[body], gy[body]), True)

    def disk(radius):
        p = max(1, int(round(radius / a.cell)))
        yy, xx = np.ogrid[-p:p+1, -p:p+1]
        return xx**2 + yy**2 <= p * p

    solid = ndimage.binary_opening(occ, disk(a.solid_radius))
    lab, n = ndimage.label(solid)
    if n:
        sizes = ndimage.sum(solid, lab, range(1, n + 1)) * a.cell**2
        solid = np.isin(lab, 1 + np.where(sizes >= a.min_blob)[0])
    keep_cell = ndimage.binary_dilation(solid, disk(a.margin))
    inside = keep_cell[gx, gy]
    print(f"[crop] occupied {occ.sum()*a.cell**2:.1f} m2, of which solid "
          f"{solid.sum()*a.cell**2:.1f} m2, kept with margin "
          f"{keep_cell.sum()*a.cell**2:.1f} m2")
    print(f"[crop] dropping {(~inside).sum():,} faces outside it")

    # ---- 2. scraps on the floor, on a fine grid
    nx2, ny2, g2x, g2y = grid(a.scrap_cell)
    top = np.full((nx2, ny2), -np.inf)
    np.maximum.at(top, (g2x[~plane], g2y[~plane]), cen[~plane, 2])
    scrap = (~plane) & (top[g2x, g2y] < a.scrap_height)
    print(f"[crop] dropping {scrap.sum():,} faces in {a.scrap_cell*100:.0f} cm cells whose "
          f"geometry never reaches {a.scrap_height*100:.0f} cm")

    # ---- 3. loose fragments
    if a.min_component > 0:
        r = o3d.geometry.TriangleMesh(m.vertices, m.triangles)
        r.remove_triangles_by_mask(plane)
        lab, cnt, _ = r.cluster_connected_triangles()
        lab = np.asarray(lab); cnt = np.asarray(cnt)
        small_lab = np.where(cnt < a.min_component)[0]
        loose = np.zeros(len(F), bool)
        loose[~plane] = np.isin(lab, small_lab)
        print(f"[crop] dropping {loose.sum():,} faces in {len(small_lab):,} pieces "
              f"smaller than {a.min_component:,} faces")
    else:
        loose = np.zeros(len(F), bool)

    scrubbed = np.zeros(len(F), bool)
    for x0, y0, x1, y1, h in a.scrub:
        nx3, ny3, g3x, g3y = grid(a.scrap_cell)
        tp = np.full((nx3, ny3), -np.inf)
        np.maximum.at(tp, (g3x[~plane], g3y[~plane]), cen[~plane, 2])
        inr = ((cen[:, 0] >= x0) & (cen[:, 0] <= x1) &
               (cen[:, 1] >= y0) & (cen[:, 1] <= y1) & ~plane)
        hit = inr & (tp[g3x, g3y] < h)
        print(f"[crop] scrub {x0:.0f},{y0:.0f}..{x1:.0f},{y1:.0f} below {h*100:.0f} cm: "
              f"dropping {hit.sum():,} faces")
        scrubbed |= hit

    box = np.ones(len(F), bool)
    if a.polygon:
        P = np.array(a.polygon, float).reshape(-1, 2)
        # Convex, so a point is inside when it stays on the same side of every edge.
        # Orientation is taken from the polygon itself rather than assumed.
        e = np.roll(P, -1, axis=0) - P
        area2 = np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
        sign = 1.0 if area2 > 0 else -1.0
        box = np.ones(len(F), bool)
        floor_box = np.ones(len(F), bool)
        for (px_, py_), (ex, ey) in zip(P, e):
            cross = ex * (cen[:, 1] - py_) - ey * (cen[:, 0] - px_)
            box &= (sign * cross) >= 0
            # Offsetting a convex polygon outwards is the same test with a slack of
            # d * |edge|, since the cross product scales with the edge length.
            floor_box &= (sign * cross) >= -a.floor_margin * float(np.hypot(ex, ey))
        print(f"[crop] polygon of {len(P)} corners: dropping {(~box).sum():,} faces outside")
        if a.floor_margin > 0:
            print(f"[crop] floor extended {a.floor_margin:.1f} m beyond it: "
                  f"{(floor_box & plane).sum():,} plane faces kept against "
                  f"{(box & plane).sum():,} inside")
        inside = inside & box
        box = floor_box
    if a.bbox:
        x0, y0, x1, y1 = a.bbox
        box = ((cen[:, 0] >= x0) & (cen[:, 0] <= x1) &
               (cen[:, 1] >= y0) & (cen[:, 1] <= y1))
        print(f"[crop] bbox {x0:.1f},{y0:.1f} .. {x1:.1f},{y1:.1f}: "
              f"dropping {(~box).sum():,} faces outside")
        inside = inside & box

    # The floor plane is synthetic: it is not evidence, not furniture and not debris, so
    # none of the tests above apply to it. Filtering it by solidity leaves the ground
    # surviving only near the objects, in stripes. It is kept wherever the crop keeps
    # anything at all.
    keep = (inside & ~scrap & ~loose & ~scrubbed) | (plane & box)
    m.remove_triangles_by_mask(~keep)
    m.remove_unreferenced_vertices()
    m.compute_vertex_normals()
    o3d.io.write_triangle_mesh(a.out, m)
    e = m.get_max_bound() - m.get_min_bound()
    print(f"[crop] out: {len(m.triangles):,} faces, "
          f"{e[0]:.1f} x {e[1]:.1f} x {e[2]:.1f} m -> {a.out}")


if __name__ == "__main__":
    main()
