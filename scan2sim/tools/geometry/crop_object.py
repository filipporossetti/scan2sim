"""Crop a reconstructed mesh down to the subject, in metres and gravity-aligned.

The centre is NOT the centroid of the camera positions: on an orbital capture that
falls beside the subject (on a real capture the two were 1.03 m apart). It is the point
where the optical axes converge — what you were actually pointing at.

Outputs a mesh with +Z up, the floor at z=0 and the subject centred on the origin —
the shape Genesis and build_urdf.py expect.

With --frame-out it also records the similarity it applied, p' = scale * R p + t from
COLMAP units to this frame. The mesh is not the only thing trained on that COLMAP model:
the 3DGS is too, and without the record there is no way to bring it onto the mesh - the
floor here is read off the subject, not from a rule that could be run again elsewhere.

Usage:
  python tools/geometry/crop_object.py <mesh.ply> <out.ply> [--radius 2.5] [--top 3.2]
      [--frame-out object_frame.json]
"""
import argparse
import glob
import json
import os
import struct
import sys

import numpy as np
import open3d as o3d
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))


def qR(a, b, c, d):
    n = (a * a + b * b + c * c + d * d) ** .5
    a, b, c, d = a / n, b / n, c / n, d / n
    return np.array([[1 - 2 * (c * c + d * d), 2 * (b * c - a * d), 2 * (b * d + a * c)],
                     [2 * (b * c + a * d), 1 - 2 * (b * b + d * d), 2 * (c * d - a * b)],
                     [2 * (b * d - a * c), 2 * (c * d + a * b), 1 - 2 * (b * b + c * c)]])


def read_poses(sparse_txt):
    """Camera centres and optical axes from the COLMAP model, plus image names."""
    lines = [l for l in open(f"{sparse_txt}/images.txt") if not l.startswith("#")]
    C, D, names = [], [], []
    for p in (l.split() for l in lines[::2]):
        if len(p) < 10:
            continue
        R = qR(*map(float, p[1:5]))
        t = np.array(list(map(float, p[5:8])))
        C.append(-R.T @ t)
        D.append(R.T @ np.array([0, 0, 1.]))
        names.append(p[9])
    return np.array(C), np.array(D), names


def metric_scale(C, names, kf):
    """COLMAP-unit -> metres factor, from the ARKit positions (already metric)."""
    ark = {}
    for f in glob.glob(f"{kf}/cameras/*.json"):
        d = json.load(open(f))
        ark[os.path.basename(f)[:-5]] = np.array([d["t_03"], d["t_13"], d["t_23"]])
    A, B = [], []
    for c, n in zip(C, names):
        k = os.path.splitext(os.path.basename(n))[0]
        if k in ark:
            A.append(c); B.append(ark[k])
    if len(A) < 10:
        sys.exit("[ERROR] fewer than 10 cameras shared with the ARKit poses: scale not estimable")
    A, B = np.array(A), np.array(B)
    # ratio of the spreads: robust, needs no alignment
    return float(np.linalg.norm(B - B.mean(0), axis=1).mean()
                 / np.linalg.norm(A - A.mean(0), axis=1).mean())


def gravity_R(sparse_txt, kf):
    """Rotation taking the ARKit up (gravity-aligned by construction) onto +Z.

    The two systems do not agree on what a camera's axes are: COLMAP looks down +z with
    +y pointing down the image, ARKit looks down -z with +y up. Matching the two
    rotations as they are - which this did until 2026-09-23 - fits a world rotation
    that is wrong for every camera (22 deg median, 88 max on the MC70 scan) and leaves
    the sign of "up" to chance; a rule on the camera heights then "straightened" it, and
    the MC70 came out upside down, its floor clutter on the roof. Flipping the COLMAP
    camera frame into ARKit's first brings the fit down to 0.5 deg, and with it the
    sign is no longer a guess.
    """
    D = np.diag([1., -1., -1.])      # COLMAP camera axes -> ARKit camera axes
    lines = [l for l in open(f"{sparse_txt}/images.txt") if not l.startswith("#")]
    Ac, Aa = [], []
    for p in (l.split() for l in lines[::2]):
        if len(p) < 10:
            continue
        cj = f"{kf}/cameras/{os.path.splitext(os.path.basename(p[9]))[0]}.json"
        if not os.path.exists(cj):
            continue
        Ac.append(qR(*map(float, p[1:5])).T)
        c = json.load(open(cj))
        Aa.append(np.array([[c["t_00"], c["t_01"], c["t_02"]],
                            [c["t_10"], c["t_11"], c["t_12"]],
                            [c["t_20"], c["t_21"], c["t_22"]]]))
    M = sum(Ra @ D @ Rc.T for Rc, Ra in zip(Ac, Aa))
    U, _, Vt = np.linalg.svd(M)
    Rf = U @ Vt
    if np.linalg.det(Rf) < 0:
        U[:, -1] *= -1; Rf = U @ Vt
    res = [np.degrees(np.arccos(np.clip((np.trace(Rf.T @ Ra @ D @ Rc.T) - 1) / 2, -1, 1)))
           for Rc, Ra in zip(Ac, Aa)]
    print(f"[crop] COLMAP -> ARKit rotation over {len(Aa)} cameras: residual median "
          f"{np.median(res):.2f} deg, max {np.max(res):.2f} deg")
    up = Rf.T @ np.array([0, 1, 0.]); up /= np.linalg.norm(up)
    z = np.array([0, 0, 1.]); v = np.cross(up, z); s = np.linalg.norm(v); c = up @ z
    if s < 1e-6:
        return np.eye(3), up
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2), up


def refine_floor(cen, area, z0, radius, cell=0.05, slab=0.05, keep_frac=0.10):
    """Lower the camera-height guess onto the bottom of the subject.

    `z0` is where the floor would be if the phone had been held at exactly the assumed
    height. It never is: on the Brembo scan the guess landed 45 cm too high, and cutting
    there took the base the machine stands on with it - the enclosure survived, the plinth,
    the feet and the chip tray did not, and the machine came out floating and a fifth
    shorter than it is.

    The mesh knows better than the camera does, but only about the subject. The floor
    itself cannot be asked: featureless concrete reconstructs as a dish a metre deep, and
    a rule that looked for the lowest surface would follow that dish down. So the floor is
    read off the SUBJECT instead - descend its own column in slabs from a height that is
    certainly machine, and stop where the machine stops. Below that comes a gap, then the
    dish; the first empty slab separates them.
    """
    r = np.linalg.norm(cen[:, :2], axis=1)
    inside = r < radius
    ref = inside & (cen[:, 2] > z0 + 0.60) & (cen[:, 2] < z0 + 2.00)
    if ref.sum() < 1000:
        print("[crop] too little surface at subject height to refine the floor: keeping the guess")
        return z0

    lo = cen[inside][:, :2].min(0)
    nx, ny = np.ceil((cen[inside][:, :2].max(0) - lo) / cell).astype(int) + 1
    gx = np.clip(((cen[:, 0] - lo[0]) / cell).astype(int), 0, nx - 1)
    gy = np.clip(((cen[:, 1] - lo[1]) / cell).astype(int), 0, ny - 1)
    dense = np.zeros((nx, ny))
    np.add.at(dense, (gx[ref], gy[ref]), area[ref])
    mask = ndimage.binary_fill_holes(
        ndimage.binary_closing(dense > 0.010, np.ones((3, 3))))
    lab, n = ndimage.label(mask, np.ones((3, 3)))
    if n == 0:
        return z0
    si = int(round(-lo[0] / cell)), int(round(-lo[1] / cell))
    pick = lab[si] if 0 <= si[0] < nx and 0 <= si[1] < ny else 0
    if pick == 0:
        pick = int(np.argmax(ndimage.sum(dense, lab, range(1, n + 1)))) + 1
    col = (lab == pick)[gx, gy] & inside

    # what a slab of the subject holds, so "empty" is measured against the machine
    # itself and not against a number that happens to suit one scan
    ref_slabs = [area[col & (cen[:, 2] >= z) & (cen[:, 2] < z + slab)].sum()
                 for z in np.arange(z0 + 0.60, z0 + 2.00, slab)]
    floor_area = np.median(ref_slabs) * keep_frac
    z = z0 + 0.60
    while z > z0 - 1.50:
        got = area[col & (cen[:, 2] >= z - slab) & (cen[:, 2] < z)].sum()
        if got < floor_area:
            break
        z -= slab
    if z >= z0:
        print(f"[crop] subject stops at z={z:.2f}, at or above the camera-height guess "
              f"{z0:.2f}: keeping the guess")
        return z0
    print(f"[crop] floor lowered {z0 - z:.2f} m onto the base of the subject: the guess "
          f"from the camera height would have cut it off")
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh"); ap.add_argument("out")
    ap.add_argument("--sparse", required=True, help="sparse_txt directory of the COLMAP model")
    ap.add_argument("--kf", required=True, help="Polycam keyframes export (for scale and gravity)")
    ap.add_argument("--radius", type=float, default=2.5, help="horizontal radius in metres")
    ap.add_argument("--floor-offset", type=float, default=-1.35,
                    help="floor height relative to the camera centre, in metres. Only the "
                         "starting guess: how high the phone was held is not known to "
                         "10 cm, and the cut is refined against the mesh")
    ap.add_argument("--no-refine-floor", action="store_true",
                    help="trust --floor-offset as given, instead of lowering it onto the "
                         "bottom of the subject")
    ap.add_argument("--top", type=float, default=3.2, help="maximum height above the floor")
    ap.add_argument("--bottom", type=float, default=0.02,
                    help="minimum height above the floor (default 0.02: drops the floor "
                         "sheet a machine stands on). On a bench the floor is the subject's "
                         "own underside, and 2 cm above that is the inside of a bin's bottom")
    ap.add_argument("--min-component", type=float, default=0.004,
                    help="drop components below this fraction of the largest")
    ap.add_argument("--frame-out", default=None,
                    help="write the COLMAP -> object similarity here (JSON: scale, rotation, "
                         "translation), for bringing the 3DGS into the same frame")
    a = ap.parse_args()

    C, D, names = read_poses(a.sparse)
    S = metric_scale(C, names, a.kf)
    R, up = gravity_R(a.sparse, a.kf)
    Cg = C * S @ R.T
    # A cross-check that owes nothing to camera axis conventions: fit the COLMAP camera
    # centres onto the ARKit ones (positions only) and read "up" off that. The rotation
    # fit is the precise one; this one only has to agree with it, and if it does not,
    # the frame is wrong and every product downstream stands on its head.
    ark = {}
    for f in glob.glob(f"{a.kf}/cameras/*.json"):
        d = json.load(open(f))
        ark[os.path.basename(f)[:-5]] = np.array([d["t_03"], d["t_13"], d["t_23"]])
    pairs = [(c, ark[k]) for c, n in zip(C, names)
             if (k := os.path.splitext(os.path.basename(n))[0]) in ark]
    X = np.array([p[0] for p in pairs]); Y = np.array([p[1] for p in pairs])
    X, Y = X - X.mean(0), Y - Y.mean(0)
    U, _, Vt = np.linalg.svd(Y.T @ X)
    Rp = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    agree = float((Rp.T @ np.array([0, 1, 0.])) @ up)
    print(f"[crop] up from the rotations vs up from the camera positions: cos {agree:.3f}")
    if agree < 0.9:
        sys.exit("[ERROR] the two estimates of 'up' disagree: the object would come out "
                 "tilted or upside down. Check that the keyframes belong to this capture")
    Dg = D @ R.T
    Dg /= np.linalg.norm(Dg, axis=1, keepdims=True)

    # looked-at point: minimises distance to every view ray
    A = np.zeros((3, 3)); b = np.zeros(3)
    for c, d in zip(Cg, Dg):
        P = np.eye(3) - np.outer(d, d); A += P; b += P @ c
    look = np.linalg.solve(A, b)
    floor = np.median(Cg[:, 2]) + a.floor_offset
    print(f"[crop] scala {S:.4f} m/unit | up {up.round(3).tolist()} -> +Z")
    print(f"[crop] looked-at centre {look.round(2).tolist()} | floor z={floor:.2f} m")

    m = o3d.io.read_triangle_mesh(a.mesh)
    if m.is_empty():
        sys.exit(f"[ERROR] mesh empty or unreadable: {a.mesh}")
    n0 = len(m.triangles)
    V = np.asarray(m.vertices) * S @ R.T
    V[:, 0] -= look[0]; V[:, 1] -= look[1]; V[:, 2] -= floor
    m.vertices = o3d.utility.Vector3dVector(V)
    F = np.asarray(m.triangles)

    if not a.no_refine_floor:
        cen = V[F].mean(1)
        e0, e1 = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
        shift = refine_floor(cen, 0.5 * np.linalg.norm(np.cross(e0, e1), axis=1),
                             0.0, a.radius)
        if shift:
            V[:, 2] -= shift
            m.vertices = o3d.utility.Vector3dVector(V)
            floor += shift
            print(f"[crop] floor z={floor:.2f} m")

    keep = (np.linalg.norm(V[:, :2], axis=1) < a.radius) & (V[:, 2] > a.bottom) & (V[:, 2] < a.top)
    m.remove_triangles_by_mask(~keep[F].all(axis=1))
    m.remove_unreferenced_vertices()
    if len(m.triangles) == 0:
        sys.exit("[ERROR] the crop removed everything: check --radius and --floor-offset")

    lab, cnt, _ = m.cluster_connected_triangles()
    lab, cnt = np.asarray(lab), np.asarray(cnt)
    m.remove_triangles_by_mask(cnt[lab] < cnt.max() * a.min_component)
    m.remove_unreferenced_vertices()
    m.compute_vertex_normals()

    V = np.asarray(m.vertices); e = V.max(0) - V.min(0)
    o3d.io.write_triangle_mesh(a.out, m)
    if a.frame_out:
        json.dump({"scale": S, "rotation": R.tolist(),
                   "translation": [-look[0], -look[1], -floor],
                   "note": "p_object = scale * rotation @ p_colmap + translation"},
                  open(a.frame_out, "w"), indent=2)
        print(f"[crop] frame -> {a.frame_out}")
    print(f"[crop] {n0:,} -> {len(m.triangles):,} faces ({100*len(m.triangles)/n0:.0f}%)")
    print(f"[crop] extent {e[0]:.2f} x {e[1]:.2f} x {e[2]:.2f} m -> {a.out}")


if __name__ == "__main__":
    main()
