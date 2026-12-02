"""Keep the subject and drop the hall it stands in.

A close orbit around a machine reconstructs the machine, and with it the floor around
it, the machines beside it, the roof trusses and the pallets overhead. `crop_object.py`
cuts that back to a cylinder around the point the optical axes converge on, which is as
much as the camera poses can say: the radius is a guess. On the Brembo scan a 2.5 m
cylinder left 100 m2 of surface of which the machine was a third.

Distance from the centre is the wrong test, because the hall surrounds the subject at
every distance. What separates them is that the subject is one thing standing on the
floor, so it is found by its FOOTPRINT: on a horizontal grid, a cell is the subject's
if the column of space above it holds real surface, and the subject is the connected
patch of such cells. Everything outside that column of space goes, the floor included.

Two details decide whether this keeps a machine or half of one:

  - the test is on the whole COLUMN, not on a slice. A cell of floor contributes one
    surface crossing and fails it; a cell under a hose, a pedestal or a chip conveyor
    is crossed several times over and passes. That is what lets the band start just
    above the floor.
  - and it must start there. Read from knee height up, the footprint is the outline of
    the machine's enclosure, and everything of the machine that reaches outside that
    outline - the hoses, the conveyor, the base it sits on - falls outside the crop and
    is cut off. That mistake removes the lower half of a machine tool and leaves a
    clean-looking box behind, which is why it is worth stating.

The roof is cut by --top and nothing else. A rule that climbed each column from the
ground and stopped at the first gap was tried and removed: where a scrap of floor lay
under the machine, the climb ended on the scrap and took the column with it.

Expects a metric, gravity-aligned mesh with the floor at z=0 - what crop_object.py
writes.

Usage:
  python tools/geometry/isolate_subject.py <in.ply> <out.ply> [--top 2.30] [--margin 0.10]
"""
import argparse

import numpy as np
import open3d as o3d
from scipy import ndimage


def floor_cap(footprint, lo, cell, z, color):
    """A flat, floor-coloured plate under the subject's whole footprint.

    Reconstructing the underside of a machine that sits flush on the floor asks the
    impossible of a handheld orbit: no camera position looks straight down into the
    seam between the machine and the concrete, so the mesh has no surface there - not
    cropped away, never captured. On the Brembo scan that is not a sliver at the edge,
    it is a ragged ~0.4 m opening under the middle of the machine, and
    `fill_holes()` could not close it at any radius up to 1.5 m: the boundary is not a
    simple loop. Chasing the hole's shape is the wrong problem, so this does not try -
    it plates the whole footprint at the floor instead. Wherever real geometry already
    covers it, the plate sits invisibly underneath; wherever the scan has nothing, the
    plate is what you see, rather than the void below.

    Built as ONE welded grid, corner vertices shared between neighbouring cells, not
    one quad per cell with its own four. The first version did the latter, and looked
    right at this stage - but downstream, `export_sim.py` quadric-decimates whatever
    does not fit the visual budget, and a carpet of thousands of disconnected quads is
    not a surface to that algorithm, it is thousands of independent scraps each free to
    be thinned to nothing. It took the scrap sitting exactly over the hole this plate
    exists to cover. A welded sheet decimates the way a floor should: as one piece.
    """
    footprint = np.asarray(footprint)
    ix, iy = np.where(footprint)  # ix indexes X (dense's axis 0), iy indexes Y (axis 1)
    nx, ny = footprint.shape
    gi, gj = np.mgrid[0:nx + 1, 0:ny + 1]
    V = np.stack([lo[0] + gi * cell, lo[1] + gj * cell,
                 np.full_like(gi, z, dtype=float)], -1).reshape(-1, 3)
    vid = lambda i, j: i * (ny + 1) + j
    v00, v10 = vid(ix, iy), vid(ix + 1, iy)
    v11, v01 = vid(ix + 1, iy + 1), vid(ix, iy + 1)
    F = np.concatenate([np.stack([v00, v10, v11], -1),
                        np.stack([v00, v11, v01], -1)], axis=0)
    cap = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V),
                                    o3d.utility.Vector3iVector(F))
    cap.vertex_colors = o3d.utility.Vector3dVector(np.tile(color, (len(V), 1)))
    cap.remove_unreferenced_vertices()
    return cap


def floor_skirt(footprint, lo, cell, z_lo, z_hi, color):
    """A vertical wall standing on the cap's own outline.

    Straight down, the cap is enough: it is the first thing any downward ray meets.
    It is not enough from the side. Real geometry does not end flush with the cap - it
    ends wherever the scan happened to stop, ragged, usually well above z_lo - so a
    view from anywhere but directly overhead looks past that ragged real edge and into
    the drop to the cap below it: a visible crevice, not a see-through void, which is
    why it survived a straight-down ray-cast check and still reads as a hole in a
    viewer someone is orbiting around the base to inspect. The skirt stands in that
    gap. It does not need to match the real edge's shape, only to stand behind it -
    the same principle as the cap, turned ninety degrees.
    """
    footprint = np.asarray(footprint)

    def corner(i, j):
        return np.stack([lo[0] + i * cell, lo[1] + j * cell], -1)

    p0s, p1s = [], []
    w = footprint & ~np.pad(footprint, ((1, 0), (0, 0)))[:-1, :]        # exposed -X
    i, j = np.where(w); p0s.append(corner(i, j + 1)); p1s.append(corner(i, j))
    e = footprint & ~np.pad(footprint, ((0, 1), (0, 0)))[1:, :]         # exposed +X
    i, j = np.where(e); p0s.append(corner(i + 1, j)); p1s.append(corner(i + 1, j + 1))
    s = footprint & ~np.pad(footprint, ((0, 0), (1, 0)))[:, :-1]        # exposed -Y
    i, j = np.where(s); p0s.append(corner(i, j)); p1s.append(corner(i + 1, j))
    nrt = footprint & ~np.pad(footprint, ((0, 0), (0, 1)))[:, 1:]       # exposed +Y
    i, j = np.where(nrt); p0s.append(corner(i + 1, j + 1)); p1s.append(corner(i, j + 1))

    p0, p1 = np.concatenate(p0s), np.concatenate(p1s)
    if len(p0) == 0:
        return o3d.geometry.TriangleMesh()
    n = len(p0)
    uniq, inv = np.unique(np.concatenate([p0, p1]).round(6), axis=0, return_inverse=True)
    b0, b1 = inv[:n], inv[n:]
    top = len(uniq)
    V = np.concatenate([np.column_stack([uniq, np.full(len(uniq), z_lo)]),
                        np.column_stack([uniq, np.full(len(uniq), z_hi)])])
    t0, t1 = b0 + top, b1 + top
    F = np.concatenate([np.stack([b0, b1, t1], -1), np.stack([b0, t1, t0], -1)])
    skirt = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V),
                                      o3d.utility.Vector3iVector(F))
    skirt.vertex_colors = o3d.utility.Vector3dVector(np.tile(color, (len(V), 1)))
    return skirt


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh")
    ap.add_argument("out")
    ap.add_argument("--cell", type=float, default=0.05, help="grid, metres")
    ap.add_argument("--band", nargs=2, type=float, default=(0.05, 2.05), metavar=("LO", "HI"),
                    help="heights the footprint is read over. LO sits just above the floor "
                         "sheet, so that what the subject rests on and reaches out with is "
                         "counted; HI below the roof, which belongs to the building")
    ap.add_argument("--min-area", type=float, default=0.010,
                    help="surface a column must hold, m2, to be the subject's. One "
                         "crossing of a 5 cm cell is about 0.0025 m2, so this asks for "
                         "four - a floor gives one, a panel standing on it gives dozens. "
                         "Lowering it lets in what merely hangs over the floor nearby: "
                         "at 0.006 a rack shelf 1.4 m up in front of the machine joined "
                         "the footprint and added 0.7 m to its depth")
    ap.add_argument("--margin", type=float, default=0.10,
                    help="metres kept around the footprint, so a handle or a hose that "
                         "leans out of it is not shaved off")
    ap.add_argument("--close", type=int, default=3,
                    help="closing iterations applied to the CHOSEN patch alone, after "
                         "labelling and picking (default: 3, bridges notches up to 6 "
                         "cells deep). The same occlusion that leaves a hole in the mesh "
                         "starves the density test of surface at that spot too, so the "
                         "footprint itself notches inward right where the floor cap is "
                         "needed most - on the Brembo scan, deep enough that the margin "
                         "alone did not recover it. Applied after picking, not before: "
                         "closing the whole mask pre-label instead reached the unrelated "
                         "clutter 0.18 m away and pulled it into the subject")
    ap.add_argument("--top", type=float, default=None,
                    help="cut everything above this height, metres. Needed when the roof "
                         "hangs into the subject rather than over it: a machine scanned "
                         "from a phone has no roof of its own, and the building's ceiling "
                         "closes the open box as one surface")
    ap.add_argument("--seed", nargs=2, type=float, default=None, metavar=("X", "Y"),
                    help="a point on the subject, when it is not the patch holding the "
                         "most surface. Defaults to the origin, where crop_object.py "
                         "leaves the subject it centred")
    ap.add_argument("--min-component", type=int, default=1000,
                    help="drop connected pieces below this many faces: what the crop "
                         "leaves behind is cut edges and floaters, not geometry")
    ap.add_argument("--no-footprint", action="store_true",
                    help="keep everything the crop kept: no footprint, and so no floor cap "
                         "or skirt either. For a small object on a bench, which the crop "
                         "already isolates. The footprint test counts surface per column, "
                         "and an open bin has none over its inside but a thin bottom: only "
                         "the ring of its walls passes, one gap in the ring and the patch "
                         "picked is an arc of it - the scatola scan lost a quarter of the "
                         "bin that way, walls included")
    ap.add_argument("--no-floor-cap", action="store_true",
                    help="skip plating the footprint at the floor. Without the cap, "
                         "whatever the scan never saw under the subject - the seam "
                         "against the floor is the usual case - is a hole straight "
                         "through to nothing")
    ap.add_argument("--cap-z", type=float, default=-0.005,
                    help="height of the floor cap (default: -0.005). Matches "
                         "export_sim.py's --plane-z default, which holds a component "
                         "at exactly that height out of the visual decimation "
                         "entirely - belt and braces on top of the cap being a welded "
                         "sheet already. Change both together or not at all")
    ap.add_argument("--skirt-height", type=float, default=0.20,
                    help="height of the vertical wall standing on the cap's outline "
                         "(default: 0.20 m), covering the side view into the gap "
                         "between the cap and the real mesh's ragged edge above it - "
                         "invisible from directly overhead, which is why a straight-"
                         "down check can miss it. 0 disables the skirt")
    ap.add_argument("--fill-holes", type=float, default=0.4,
                    help="close reconstruction gaps up to this radius, metres, "
                         "everywhere on the body - not just at the floor. A CNC's "
                         "control window, cable glands and mount brackets are exactly "
                         "the low-texture or steeply-angled surfaces photogrammetry "
                         "loses, and unlike the floor seam these are simple loops "
                         "fill_holes() closes outright. Comfortably below the crop's "
                         "own radius and top cuts, which are metres across and so are "
                         "never mistaken for a hole. 0 disables this")
    ap.add_argument("--box", nargs=5, type=float, default=None, metavar=("CX", "CY", "L", "W", "YAW"),
                    help="keep only faces whose centre lies in this rectangle: centre, length "
                         "along YAW (degrees from +X), width, metres, crop frame. For a subject the footprint cannot outline and the crop "
                         "cylinder is too round for: an open crate on a bench, with "
                         "reconstruction flaps joined to one of its corners")
    ap.add_argument("--open-top", nargs=2, type=float, default=None, metavar=("INSET", "ZMIN"),
                    help="with --box: drop what lies more than INSET inside the rectangle and "
                         "above ZMIN - the inside of an open container holds air and its own "
                         "floor, so anything up there is a membrane the reconstruction "
                         "stretched over the opening")
    a = ap.parse_args()
    if a.open_top is not None and a.box is None:
        raise SystemExit("[isolate] --open-top needs --box")

    m = o3d.io.read_triangle_mesh(a.mesh)
    if m.is_empty():
        raise SystemExit(f"[isolate] mesh empty or unreadable: {a.mesh}")
    V = np.asarray(m.vertices)
    F = np.asarray(m.triangles)
    VC = np.asarray(m.vertex_colors) if m.has_vertex_colors() else None
    cen = V[F].mean(1)
    e0, e1 = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
    area = 0.5 * np.linalg.norm(np.cross(e0, e1), axis=1)
    print(f"[isolate] in: {len(F):,} faces, {area.sum():.1f} m2 of surface")

    if a.no_footprint:
        keep = np.ones(len(F), bool)
        a.no_floor_cap = True
        print("[isolate] --no-footprint: keeping the whole crop, no floor cap or skirt")
    else:
        lo = V[:, :2].min(0)
        nx, ny = np.ceil((V[:, :2].max(0) - lo) / a.cell).astype(int) + 1
        gx = np.clip(((cen[:, 0] - lo[0]) / a.cell).astype(int), 0, nx - 1)
        gy = np.clip(((cen[:, 1] - lo[1]) / a.cell).astype(int), 0, ny - 1)

        band = (cen[:, 2] > a.band[0]) & (cen[:, 2] < a.band[1])
        dense = np.zeros((nx, ny))
        np.add.at(dense, (gx[band], gy[band]), area[band])
        # Closing first: a scanned panel is a shell with holes in it, and without this its
        # own gaps split the footprint into a ring of fragments.
        mask = ndimage.binary_fill_holes(
            ndimage.binary_closing(dense > a.min_area, np.ones((3, 3))))
        lab, n = ndimage.label(mask, np.ones((3, 3)))
        if n == 0:
            raise SystemExit("[isolate] nothing reaches --min-area: the band may be empty")
        weight = ndimage.sum(dense, lab, range(1, n + 1))
        sx, sy = a.seed if a.seed else (0.0, 0.0)
        si = int(round((sx - lo[0]) / a.cell)), int(round((sy - lo[1]) / a.cell))
        pick = 0
        if 0 <= si[0] < nx and 0 <= si[1] < ny:
            pick = lab[si]
        if pick == 0:                       # the seed fell on bare ground: take the heaviest
            pick = int(np.argmax(weight)) + 1
            print(f"[isolate] no patch at the seed {sx:.2f},{sy:.2f}: "
                  f"taking the one holding the most surface")
        foot = lab == pick
        if a.close > 0:
            closed = ndimage.binary_fill_holes(
                ndimage.binary_closing(foot, np.ones((3, 3)), iterations=a.close))
            if closed.sum() > foot.sum():
                print(f"[isolate] closing the chosen patch recovered "
                      f"{(closed.sum() - foot.sum()) * a.cell**2:.2f} m2 the density test "
                      f"missed - notches the same occlusion that leaves a scan hole starves "
                      f"of surface")
            foot = closed
        grown = ndimage.binary_dilation(foot, ndimage.generate_binary_structure(2, 2),
                                        iterations=max(1, int(round(a.margin / a.cell))))
        keep = grown[gx, gy]
        print(f"[isolate] footprint {foot.sum() * a.cell**2:.2f} m2 of {n} patches, "
              f"{grown.sum() * a.cell**2:.2f} m2 with the margin; "
              f"{(~keep).sum():,} faces fall outside it")

    if a.top is not None:
        above = keep & (cen[:, 2] > a.top)
        print(f"[isolate] {above.sum():,} faces above {a.top:.2f} m go with the roof")
        keep &= ~above

    if a.box is not None:
        bcx, bcy, bl, bw, byaw = a.box
        ca, sa = np.cos(np.radians(byaw)), np.sin(np.radians(byaw))
        u = (cen[:, 0] - bcx) * ca + (cen[:, 1] - bcy) * sa          # along the length
        w = -(cen[:, 0] - bcx) * sa + (cen[:, 1] - bcy) * ca         # across
        inbox = (np.abs(u) < bl / 2) & (np.abs(w) < bw / 2)
        print(f"[isolate] --box: {(keep & ~inbox).sum():,} faces outside "
              f"{bl:.3f} x {bw:.3f} m at ({bcx:.3f}, {bcy:.3f}), {byaw:.1f} deg")
        keep &= inbox
        if a.open_top is not None:
            ins, zmin = a.open_top
            inner = ((np.abs(u) < bl / 2 - ins) & (np.abs(w) < bw / 2 - ins) & (cen[:, 2] > zmin))
            print(f"[isolate] --open-top: {(keep & inner).sum():,} faces spanning the opening "
                  f"(more than {ins:.3f} m inside, above {zmin:.3f} m)")
            keep &= ~inner

    m.remove_triangles_by_mask(~keep)
    m.remove_unreferenced_vertices()
    if a.min_component > 0 and len(m.triangles):
        lab3, cnt, _ = m.cluster_connected_triangles()
        cnt = np.asarray(cnt)
        small = cnt[np.asarray(lab3)] < a.min_component
        print(f"[isolate] dropping {small.sum():,} faces in "
              f"{(cnt < a.min_component).sum():,} loose pieces")
        m.remove_triangles_by_mask(small)
        m.remove_unreferenced_vertices()
    if not len(m.triangles):
        raise SystemExit("[isolate] the crop removed everything: check --min-area and --band")

    if not a.no_floor_cap:
        # coloured from the subject's own lowest surviving band, so the plate matches
        # what the base actually looked like instead of standing out as flat grey
        low = keep & (cen[:, 2] >= 0.02) & (cen[:, 2] < 0.20)
        color = VC[F[low]].mean((0, 1)) if VC is not None and low.any() else np.array([.5, .5, .5])
        cap = floor_cap(grown, lo, a.cell, a.cap_z, color)
        m += cap
        print(f"[isolate] floor cap: {grown.sum() * a.cell**2:.2f} m2 plated at "
              f"z={a.cap_z:.3f}, colour {color.round(2).tolist()} - plugs whatever the "
              f"scan never saw under the subject rather than leaving it open to the void")
        if a.skirt_height > 0:
            skirt = floor_skirt(grown, lo, a.cell, a.cap_z, a.cap_z + a.skirt_height, color)
            m += skirt
            print(f"[isolate] floor skirt: {len(skirt.triangles):,} faces, "
                  f"{a.skirt_height:.2f} m tall around the cap's outline - closes the "
                  f"side view into the gap above the cap that a straight-down check "
                  f"cannot see")

    if a.fill_holes > 0:
        n_before = len(m.triangles)
        V0, C0 = np.asarray(m.vertices).copy(), np.asarray(m.vertex_colors).copy()
        m = o3d.t.geometry.TriangleMesh.from_legacy(m).fill_holes(
            hole_size=a.fill_holes).to_legacy()
        # fill_holes keeps every vertex where it was but, on a mesh this size, not its
        # colour: on the MC70 scan (7M vertices) it came back as noise, std 0.49 against
        # 0.22, the uniform floor cap included - no error, the geometry untouched, only a
        # rainbow in the viewer. On a small test sphere it survives, which is how it got
        # this far. Each vertex takes back the colour of the original vertex it sits on.
        if len(C0):
            from scipy.spatial import cKDTree
            _, nn = cKDTree(V0).query(np.asarray(m.vertices), workers=-1)
            m.vertex_colors = o3d.utility.Vector3dVector(C0[nn])
        # open3d's ear-clipping occasionally produces one garbage vertex on a
        # difficult loop - out of ~2.6M triangles on the Brembo scan, 13 came out with
        # a coordinate around 1e13 m. Not a fringe case to leave in: it is exactly the
        # kind of thing that silently breaks a physics import downstream. Anything
        # standing further from the origin than the crop's own radius is not the
        # subject, whatever put it there.
        Vf = np.asarray(m.vertices)
        far = np.abs(Vf).max(1) > 50.0   # the whole scene is metres across; this is not it
        if far.any():
            Ff = np.asarray(m.triangles)
            bad = far[Ff].any(1)
            print(f"[isolate] fill_holes produced {bad.sum()} degenerate faces "
                  f"(coordinate > 50 m) - dropping them")
            m.remove_triangles_by_mask(bad)
            m.remove_unreferenced_vertices()
        print(f"[isolate] fill_holes(<={a.fill_holes:.2f} m): "
              f"+{len(m.triangles) - n_before:,} faces closing reconstruction gaps on "
              f"the body - windows, brackets, cable glands - the crop and margin cuts, "
              f"metres across, are untouched")

    m.compute_vertex_normals()

    o3d.io.write_triangle_mesh(a.out, m)
    W = np.asarray(m.vertices)
    ext = W.max(0) - W.min(0)
    print(f"[isolate] out: {len(m.triangles):,} faces "
          f"({100 * len(m.triangles) / len(F):.0f}% of the input), "
          f"{ext[0]:.2f} x {ext[1]:.2f} x {ext[2]:.2f} m -> {a.out}")


if __name__ == "__main__":
    main()
