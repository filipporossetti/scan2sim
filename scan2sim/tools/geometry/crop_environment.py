"""Crop an environment mesh down to the walkable area, in metres with the floor at z=0.

Different from the object crop: here the centre is not a subject but the TRAJECTORY.
What lies within N metres of the walked path is kept, because that is where the robot
can go and where the reconstruction has enough density. The far end of the hall seen
from a distance, or the outside beyond the windows, is real geometry but unusable: it
inflates the collider and skews floor detection.

--orbit is the other shape of capture: walking AROUND a workspace rather than through a
space. The subject is then inside the loop, up to a couple of metres from the path, and a
band wide enough to reach it would take in as much of the room outside. So everything
inside the path is kept, and only --margin metres beyond it.

The floor is NOT taken from the lowest percentile (stray geometry drags it down) but
from the camera height minus how high the phone is held - and then, when the mesh shows
one, from the floor itself: the largest plane that nearly everything stands above. The
ARKit vertical is not always to be trusted (VHIT came out 33 degrees off, the room
standing on a slope), and the floor is the one thing that is level by definition. The
scene is turned so that plane is z=0; --no-level keeps the ARKit vertical as it is.

--frame-out writes the whole COLMAP -> mesh similarity, for the 3DGS to follow the mesh
into the same frame exactly (export_isaac_nurec.py --frame) rather than rebuild it.

Usage:
  python tools/geometry/crop_environment.py <mesh.ply> <out.ply> --sparse <dir> --kf <dir>
                                       [--margin 4.0] [--ceiling 3.5] [--orbit]
                                       [--no-level] [--frame-out environment_frame.json]
"""
import argparse, glob, json, os, sys
import numpy as np
import open3d as o3d
from scipy.spatial import ConvexHull, Delaunay, cKDTree


def qR(a, b, c, d):
    n = (a*a + b*b + c*c + d*d) ** .5
    a, b, c, d = a/n, b/n, c/n, d/n
    return np.array([[1-2*(c*c+d*d), 2*(b*c-a*d), 2*(b*d+a*c)],
                     [2*(b*c+a*d), 1-2*(b*b+d*d), 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), 1-2*(b*b+c*c)]])


def level_on_floor(V, Cg, tol=0.03, max_tilt=50.0):
    """The rotation that makes the floor horizontal, and the floor's height after it.

    The floor is the largest plane within max_tilt of the current vertical that at most
    a tenth of the geometry lies under - a table top has the legs and the floor below it.
    Returns (None, None) when no plane qualifies: the vertical is then left as it is.
    """
    rng = np.random.default_rng(0)
    o3d.utility.random.seed(0)          # segment_plane draws from its own generator
    P = V[rng.choice(len(V), min(len(V), 1_000_000), replace=False)]
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    best = None
    for _ in range(6):
        if len(pc.points) < 1000:
            break
        (nx, ny, nz, d), inl = pc.segment_plane(tol, 3, 2000)
        n = np.array([nx, ny, nz]); s = np.sign(nz) or 1.0; n, d = n * s, d * s
        tilt = np.degrees(np.arccos(min(abs(nz), 1.0)))
        below = float(((P @ n + d) < -2 * tol).mean())
        if tilt < max_tilt and below < 0.10 and (best is None or len(inl) > best[2]):
            # RANSAC stops at a plane through three points: refit on all its inliers, or
            # the vertical wobbles by most of a degree from one run to the next
            Q = np.asarray(pc.points)[inl]; c0 = Q.mean(0)
            n = np.linalg.svd(Q - c0, full_matrices=False)[2][-1]; n = n * (np.sign(n[2]) or 1.0)
            d = -float(n @ c0)
            tilt = np.degrees(np.arccos(min(abs(n[2]), 1.0)))
            below = float(((P @ n + d) < -2 * tol).mean())
            best = (n, d, len(inl), tilt, below)
        pc = pc.select_by_index(inl, invert=True)
    if best is None:
        print("[crop] level: no floor plane found, keeping the ARKit vertical")
        return None, None
    n, d, cnt, tilt, below = best
    # the cameras must be above it, or it is a ceiling seen from below
    if np.median(Cg @ n + d) < 0:
        print("[crop] level: best plane has the cameras under it, keeping the ARKit vertical")
        return None, None
    z = np.array([0, 0, 1.]); v = np.cross(n, z); s = np.linalg.norm(v); c = n @ z
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    Rl = np.eye(3) + vx + vx @ vx * ((1 - c) / s**2) if s > 1e-9 else np.eye(3)
    # a point p on the plane has n.p = -d, and after Rl its height is (Rl p)_z = n.p
    print(f"[crop] level: floor plane {tilt:.1f} deg off the ARKit vertical "
          f"({cnt:,} points, {100 * below:.1f}% under it): scene levelled on it")
    return Rl, -d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh"); ap.add_argument("out")
    ap.add_argument("--sparse", required=True); ap.add_argument("--kf", required=True)
    ap.add_argument("--margin", type=float, default=4.0,
                    help="metres around the path to keep")
    ap.add_argument("--ceiling", type=float, default=3.5,
                    help="maximum height above the floor")
    ap.add_argument("--orbit", action="store_true",
                    help="keep the inside of the path, plus --margin beyond it")
    ap.add_argument("--phone-height", type=float, default=1.40,
                    help="how high the phone is held: the floor is derived from this")
    ap.add_argument("--no-level", action="store_true",
                    help="trust the ARKit vertical, do not level the scene on its floor")
    ap.add_argument("--frame-out", default=None,
                    help="write the COLMAP -> mesh similarity here (JSON: scale, rotation, "
                         "translation, camera_path)")
    a = ap.parse_args()

    # ---- pose e scala ----
    lines = [l for l in open(f"{a.sparse}/images.txt") if not l.startswith("#")]
    C, names, Ac, Aa, Rw = [], [], [], [], []
    for p in (l.split() for l in lines[::2]):
        if len(p) < 10:
            continue
        R = qR(*map(float, p[1:5]))
        C.append(-R.T @ np.array(list(map(float, p[5:8])))); names.append(p[9]); Rw.append(R.T)
        # hybrid captures put images in per-camera subfolders (anchor/, detail/),
        # so match on the basename rather than the name COLMAP records.
        cj = f"{a.kf}/cameras/{os.path.splitext(os.path.basename(p[9]))[0]}.json"
        if os.path.exists(cj):
            c = json.load(open(cj)); Ac.append(R.T)
            Aa.append(np.array([[c["t_00"], c["t_01"], c["t_02"]],
                                [c["t_10"], c["t_11"], c["t_12"]],
                                [c["t_20"], c["t_21"], c["t_22"]]]))
    C = np.array(C)
    ark = {os.path.basename(f)[:-5]: np.array([(d := json.load(open(f)))["t_03"], d["t_13"], d["t_23"]])
           for f in glob.glob(f"{a.kf}/cameras/*.json")}
    key = lambda n: os.path.splitext(os.path.basename(n))[0]
    A = np.array([ark[key(n)] for n in names if key(n) in ark])
    Cm = np.array([c for c, n in zip(C, names) if key(n) in ark])
    # robust scale: ratio of the spreads, insensitive to a few bad poses
    S = float(np.linalg.norm(A - A.mean(0), axis=1).mean() / np.linalg.norm(Cm - Cm.mean(0), axis=1).mean())

    M = sum(Ra @ Rc.T for Rc, Ra in zip(Ac, Aa))
    U, _, Vt = np.linalg.svd(M); Rf = U @ Vt
    if np.linalg.det(Rf) < 0:
        U[:, -1] *= -1; Rf = U @ Vt
    up = Rf.T @ np.array([0, 1, 0.]); up /= np.linalg.norm(up)
    z = np.array([0, 0, 1.]); v = np.cross(up, z); s = np.linalg.norm(v); cc = up @ z
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + vx + vx @ vx * ((1 - cc)/s**2) if s > 1e-6 else np.eye(3)

    Cg = C * S @ R.T
    m = o3d.io.read_triangle_mesh(a.mesh)
    if m.is_empty():
        sys.exit(f"[ERROR] mesh unreadable: {a.mesh}")
    V = np.asarray(m.vertices) * S @ R.T

    # orientation: the cameras must sit ABOVE the bulk of the low geometry.
    # if not, the axis is upside down.
    R0, flipped = R, False
    if np.median(Cg[:, 2]) < np.percentile(V[:, 2], 50):
        flipped = True
        R = np.diag([1., -1., -1.]) @ R
        Cg = C * S @ R.T
        V = np.asarray(m.vertices) * S @ R.T
        print("[crop] vertical axis was flipped: straightened")

    floor = np.median(Cg[:, 2]) - a.phone_height
    print(f"[crop] scale {S:.4f} m/unit | floor z={floor:.2f} (camera median {np.median(Cg[:,2]):.2f})")

    if not a.no_level:
        Rl, fz = level_on_floor(V, Cg)
        if Rl is None and flipped:
            # The flip test compares heights, and a vertical tilted far enough fools it:
            # VHIT_SCENA's ARKit vertical was 37 degrees off, the test turned the scene
            # over, and the floor ended up above the cameras where no plane qualifies.
            # The floor found without the flip is the better witness.
            Cg0 = C * S @ R0.T
            V0 = np.asarray(m.vertices) * S @ R0.T
            Rl, fz = level_on_floor(V0, Cg0)
            if Rl is not None:
                print("[crop] level: the floor is found only without the flip: flip undone")
                R, V, Cg = R0, V0, Cg0
        if Rl is not None:
            R = Rl @ R
            V = V @ Rl.T; Cg = Cg @ Rl.T
            floor = fz

    V[:, 2] -= floor; Cg[:, 2] -= floor
    if a.frame_out:
        fwd = np.array([R @ Rc @ [0, 0, 1.] for Rc in Rw])
        json.dump({"scale": S, "rotation": R.tolist(), "translation": [0.0, 0.0, -float(floor)],
                   "camera_path": np.column_stack([Cg, fwd])[np.argsort(names)].tolist(),
                   "note": "p_mesh = scale * rotation @ p_colmap + translation; "
                           "camera_path rows: x y z dx dy dz"},
                  open(a.frame_out, "w"), indent=1)
        print(f"[crop] frame -> {a.frame_out}")
    m.vertices = o3d.utility.Vector3dVector(V)
    F = np.asarray(m.triangles)
    n0 = len(F)

    # distance from the PATH, not from a centre: handles elongated spaces well
    d = cKDTree(Cg[:, :2]).query(V[:, :2])[0]
    near = d < a.margin
    if a.orbit:
        # inside the convex hull of the path: an open orbit (a wall on one side stops the
        # loop) still encloses the workspace, where a polygon along the path would not
        hull = Delaunay(Cg[ConvexHull(Cg[:, :2]).vertices, :2])
        near |= hull.find_simplex(V[:, :2]) >= 0
        print(f"[crop] orbit: inside the path + {a.margin:.2f} m")
    keep = near & (V[:, 2] > -0.15) & (V[:, 2] < a.ceiling)
    m.remove_triangles_by_mask(~keep[F].all(axis=1)); m.remove_unreferenced_vertices()
    if len(m.triangles) == 0:
        sys.exit("[ERROR] the crop removed everything")
    lab, cnt, _ = m.cluster_connected_triangles()
    lab, cnt = np.asarray(lab), np.asarray(cnt)
    m.remove_triangles_by_mask(cnt[lab] < cnt.max() * 0.002)
    m.remove_unreferenced_vertices(); m.compute_vertex_normals()

    V = np.asarray(m.vertices); e = V.max(0) - V.min(0)
    o3d.io.write_triangle_mesh(a.out, m)
    print(f"[crop] {n0:,} -> {len(m.triangles):,} faces ({100*len(m.triangles)/n0:.0f}%)")
    print(f"[crop] extent {e[0]:.1f} x {e[1]:.1f} x {e[2]:.1f} m | floor at z=0 -> {a.out}")


if __name__ == "__main__":
    main()
