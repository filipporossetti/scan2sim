"""Paint the floor by what the robot can do on it: walk, collide, or not know.

Two outputs from one classification, so the plan and the 3D scene cannot disagree:

  - a PLY: the environment with its floor plane painted. Open it next to the real
    machines and you see, in place, where the robot fits and where it does not.
  - a PNG: the same thing as a metric plan, with the areas printed on it.

A cell is BLOCKED if the mesh has geometry between --clearance and --robot-height:
that is what the robot's body would hit. Below the clearance is floor, above the
robot's head is not its problem. UNKNOWN is kept separate from free on purpose -
never scanned is not the same as empty, and driving into it is how robots die.

Usage:
  python tools/navigation/walkable_map.py <environment_floor.ply> <out_prefix>
                                   [--robot-height 1.30] [--robot-radius 0.30]
"""
import argparse
import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw
from scipy import ndimage

WALK    = np.array([0.35, 0.78, 0.42])   # green
BLOCKED = np.array([0.86, 0.25, 0.25])   # red
MARGIN  = np.array([0.97, 0.72, 0.32])   # amber: free, but within the robot's radius
UNKNOWN = np.array([0.62, 0.62, 0.62])   # grey
CUTOFF  = np.array([0.55, 0.45, 0.75])   # violet: free and clear, but not reachable


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh"); ap.add_argument("out_prefix")
    ap.add_argument("--cell", type=float, default=0.05)
    ap.add_argument("--robot-height", type=float, default=1.30)
    ap.add_argument("--robot-radius", type=float, default=0.30)
    ap.add_argument("--clearance", type=float, default=0.05)
    ap.add_argument("--floor-band", type=float, default=0.03,
                    help="a face this close to z=0 is the floor plane to paint")
    ap.add_argument("--observed-band", type=float, default=0.0,
                    help="count a cell as observed only where the capture reconstructed "
                         "FLOOR within this many metres of zero, rather than wherever it "
                         "produced any geometry at all. Seeing a wall across the room does "
                         "not mean the ground in front of it was covered, and on a scan of "
                         "workstations the difference is most of the room; 0 disables")
    ap.add_argument("--close-observed", type=float, default=0.0,
                    help="close gaps up to this many metres in the observed mask, and "
                         "fill what it encloses. Anything above zero claims coverage the "
                         "capture does not have: a ring of scanned workstations encloses "
                         "the middle of the room, and filling it reports floor nobody "
                         "ever pointed a camera at as observed")
    ap.add_argument("--observed-from", default=None,
                    help="read the observed area from this mesh instead of the one being "
                         "classified. Cleaning removes shreds and the ceiling, which are "
                         "bad geometry but good evidence: they came from the photographs, "
                         "so the cells they sat in were captured. Point this at the raw "
                         "reconstruction and coverage stays honest while obstacles come "
                         "from the cleaned mesh")
    ap.add_argument("--npz", default=None,
                    help="also save the classification, so a planner or a renderer can "
                         "work from the same grid rather than recomputing it differently")
    ap.add_argument("--min-obstacle", type=float, default=0.05,
                    help="smallest footprint, in m2, that counts as an obstacle rather "
                         "than reconstruction speckle. What matters for a robot that "
                         "drives is where an obstacle IS, not how tall: a wisp of noise "
                         "with a thin footprint can sever a corridor it does not block")
    ap.add_argument("--plane-z", type=float, default=-0.005,
                    help="height of the synthetic floor plane. Its faces are excluded "
                         "from the observed mask: the plane covers the whole interior, "
                         "so counting it as evidence would report ground nobody ever "
                         "scanned as free floor - the one lie a navigation map must not "
                         "tell. Pass a value no mesh sits at to disable")
    ap.add_argument("--fill-gaps", type=float, default=0.10,
                    help="close gaps up to this many metres inside an obstacle. Keep it "
                         "small: a large value welds neighbouring machines together and "
                         "erases the aisle between them before the robot margin is even "
                         "applied")
    a = ap.parse_args()

    m = o3d.io.read_triangle_mesh(a.mesh)
    V = np.asarray(m.vertices); F = np.asarray(m.triangles)
    C = np.asarray(m.vertex_colors).copy() if m.has_vertex_colors() else np.tile(
        [0.7, 0.7, 0.7], (len(V), 1))
    cen = V[F].mean(1)

    lo = V[:, :2].min(0); hi = V[:, :2].max(0)
    nx, ny = (np.ceil((hi - lo) / a.cell).astype(int) + 1)
    gx = np.clip(((cen[:, 0] - lo[0]) / a.cell).astype(int), 0, nx - 1)
    gy = np.clip(((cen[:, 1] - lo[1]) / a.cell).astype(int), 0, ny - 1)

    seen = np.zeros((nx, ny), bool); block = np.zeros((nx, ny), bool)
    if a.observed_from:
        om = o3d.io.read_triangle_mesh(a.observed_from)
        oc = np.asarray(om.vertices)[np.asarray(om.triangles)].mean(1)
        if a.observed_band > 0:
            oc = oc[np.abs(oc[:, 2]) < a.observed_band]
        ogx = np.clip(((oc[:, 0] - lo[0]) / a.cell).astype(int), 0, nx - 1)
        ogy = np.clip(((oc[:, 1] - lo[1]) / a.cell).astype(int), 0, ny - 1)
        np.logical_or.at(seen, (ogx, ogy), True)
    else:
        # The synthetic plane is not evidence of anything: it was added everywhere inside,
        # including where the capture never looked.
        real = np.abs(cen[:, 2] - a.plane_z) > 1e-4
        np.logical_or.at(seen, (gx[real], gy[real]), True)
    band = (cen[:, 2] > a.clearance) & (cen[:, 2] < a.robot_height)
    np.logical_or.at(block, (gx[band], gy[band]), True)

    k = max(1, int(round(np.sqrt(a.min_obstacle) / a.cell)))
    kc = max(1, int(round(a.fill_gaps / a.cell)))
    block = ndimage.binary_closing(ndimage.binary_opening(block, np.ones((k, k), bool)),
                                   np.ones((kc, kc), bool))
    lab, n = ndimage.label(block)
    if n:
        sizes = ndimage.sum(block, lab, range(1, n + 1))
        block[np.isin(lab, 1 + np.where(sizes * a.cell**2 < a.min_obstacle)[0])] = False
    if a.close_observed > 0:
        ko = max(1, int(round(a.close_observed / a.cell)))
        seen = ndimage.binary_fill_holes(ndimage.binary_closing(seen, np.ones((ko, ko), bool)))

    pad = max(1, int(round(a.robot_radius / a.cell)))
    yy, xx = np.ogrid[-pad:pad+1, -pad:pad+1]
    inflated = ndimage.binary_dilation(block, xx**2 + yy**2 <= pad**2)

    clear = seen & ~inflated
    lab2, n2 = ndimage.label(clear)
    reach = (lab2 == 1 + int(np.argmax(ndimage.sum(clear, lab2, range(1, n2 + 1))))) if n2 \
        else np.zeros_like(clear)

    # class per cell: 0 unknown, 1 blocked, 2 margin, 3 clear-but-cut-off, 4 walkable
    cls = np.zeros((nx, ny), np.uint8)
    cls[seen] = 1
    cls[seen & ~block] = 2
    cls[clear] = 3
    cls[reach] = 4
    c2 = a.cell ** 2
    areas = {n_: (cls == v).sum() * c2 for n_, v in
             (("unobserved", 0), ("collision", 1), ("safety margin", 2),
              ("free but unreachable", 3), ("WALKABLE", 4))}
    for kk, vv in areas.items():
        print(f"  {kk:28s} {vv:8.1f} m2")

    if a.npz:
        np.savez_compressed(a.npz, cls=cls, cell=a.cell, origin=lo,
                            legend="0 unknown, 1 blocked, 2 margin, 3 cut off, 4 walkable")
        print(f"  -> {a.npz}")

    # ---- paint the floor plane in place
    floor_face = np.abs(cen[:, 2]) < a.floor_band
    pal = np.array([UNKNOWN, BLOCKED, MARGIN, CUTOFF, WALK])
    fc = pal[cls[gx, gy]]
    for corner in range(3):
        idx = F[floor_face, corner]
        C[idx] = fc[floor_face]
    m.vertex_colors = o3d.utility.Vector3dVector(C)
    m.compute_vertex_normals()
    o3d.io.write_triangle_mesh(f"{a.out_prefix}.ply", m)
    print(f"  -> {a.out_prefix}.ply  ({floor_face.sum():,} floor faces painted)")

    # ---- the same classification as a plan
    inside_hull = ndimage.binary_fill_holes(
        ndimage.binary_closing(seen, np.ones((9, 9), bool)))
    PX, PAD, LEG = 2, 40, 210
    img = Image.new("RGB", (nx * PX + 2 * PAD, ny * PX + 2 * PAD + LEG), (250, 250, 249))
    d = ImageDraw.Draw(img)
    rgb = (pal * 255).astype(np.uint8)
    for j in range(ny):
        for i in range(nx):
            v = cls[i, j]
            # Unknown must be drawn, not left as background: a hole in the data and the
            # world outside the building must not look the same on a navigation map.
            if v == 0 and not inside_hull[i, j]: continue
            x0 = PAD + i * PX; y0 = PAD + (ny - 1 - j) * PX
            d.rectangle([x0, y0, x0 + PX - 1, y0 + PX - 1], fill=tuple(rgb[v]))
    y = ny * PX + 2 * PAD - 10
    for name, v in (("WALKABLE", 4), ("free but unreachable", 3),
                    ("safety margin", 2), ("collision", 1), ("unobserved", 0)):
        d.rectangle([PAD, y, PAD + 26, y + 18], fill=tuple(rgb[v]), outline=(80, 80, 80))
        area = (cls == v).sum() * c2
        d.text((PAD + 36, y + 4), f"{name}: {area:.1f} m2", fill=(30, 30, 30))
        y += 26
    d.text((PAD, y + 6), f"cell {a.cell*100:.0f} cm | robot height {a.robot_height:.2f} m, "
                         f"radius {a.robot_radius:.2f} m", fill=(90, 90, 90))
    img.save(f"{a.out_prefix}.png")
    print(f"  -> {a.out_prefix}.png  ({img.size[0]}x{img.size[1]})")


if __name__ == "__main__":
    main()
