"""Package the scene as an Isaac Sim simulation folder: gaussians for the camera, mesh for lidar and physics.

The two sensors want two different things from the same room. The CAMERA wants the
photographic appearance, and only the 3DGS has that: gaussians carry view-dependent
radiance that no textured mesh can reproduce. The LIDAR wants a surface to intersect,
and only the mesh has that: a gaussian is a density, it has no front face on which a
ray can stop. So both go into the stage, in the same metric frame, and each one serves
the sensor that knows how to query it. PhysX collides against the mesh.

The 3DGS comes out of training in COLMAP coordinates: arbitrary units, wrong up axis,
arbitrary origin. Bringing it into the mesh frame is NOT the same as transforming a point cloud:

  positions     R @ (s*p) + t
  scales        exp(scale) * s          log in the PLY, linear in USD
  orientations  q_R * q                 the ellipsoid's quaternion, not just its center
  harmonics     c'_l = A_l c_l          radiance is defined in the world frame

The last one is the one everybody forgets. If you rotate the scene and leave the SH alone,
every gaussian keeps sending its reflection in the direction it pointed before: the
glossy floor of this scan lights up from the wrong side. The band matrices A_l here are
not written by hand but derived numerically from the SH basis itself, and the script
prints the fit residual - if it is not ~1e-15, nothing else is worth anything.

CROPPING. The mesh has already been hand-trimmed of all the surrounding space, which in
the reconstruction was only noise. The 3DGS still has that noise, so it must be cut
WITH THE SAME SHAPE, not with a box: the mesh surface is voxelized, dilated by
--keep-dist meters, and the gaussians that fall inside are kept. Cropping with the
bounding box (--keep-dist 0) brings all the noise in the corners back in.

MESH ONLY. Without --gs the stage holds the mesh alone, lit by a dome light: no
splats.usd, no reference to it. This is what the pipeline builds by default since
2026-10-16 - the gaussians sat on top of the mesh as a second, semi-transparent skin
that the robot work did not need; isaac_scene.sh --gaussians brings them back.

WHAT IT PRODUCES. A self-contained folder that can be copied anywhere and keeps
working: references are relative to the file that contains them.

  <out>/scene.usd     stage to open: physics, light, floor, and the two references
  <out>/splats.usd    the gaussians (ParticleField3DGaussianSplat)
  <out>/mesh.usd      visual mesh + collision mesh
  <out>/README.txt    how to open it and what is inside
  <out>/asset.usd     with --asset: the two references under one prim and nothing else -
                      no ground, no physics scene - to reference into another stage

A SINGLE OBJECT (object.sh) differs in three ways: its frame is the one crop_object.py and
asset_frame.py recorded (--frame), not one rebuilt from the phone height; it wants a
tight crop, since whatever stays around it gets carried into every scene it is placed
in; and the floor it stood on must go (--min-z), or it comes along as a grey ring.

Usage:
  $ISAAC_PY tools/isaac/export_isaac_nurec.py \
      --gs           output/<scene>/gs_inria/point_cloud/iteration_30000/point_cloud.ply \
      --mesh         output/<scene>/environment_floor.ply \
      --from-capture output/<scene>/colmap/sparse_txt \
      --kf           input/<keyframes> \
      --out          output/<scene>/5_isaac_usd
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--gs", default=None, help="3DGS in INRIA PLY format (x y z, f_dc, f_rest, opacity, scale, rot); "
                                          "omit it for a stage with the mesh only")
ap.add_argument("--mesh", required=True, help="mesh already in Z-up meters (.ply/.obj): visual + lidar")
ap.add_argument("--transform", default=None, help="4x4 metric-world -> Z-up, from transform_world_to_zup.txt")
ap.add_argument("--scale", type=float, default=None, help="metric_scale_colmap_to_m from mesh_info.json")
ap.add_argument("--from-capture", default=None,
                help="alternative to --transform/--scale: the sparse_txt folder of the COLMAP model "
                     "the 3DGS was trained on. The metric frame is recomputed from the poses "
                     "exactly as crop_environment.py does, since it does not save it to a file")
ap.add_argument("--kf", default=None, help="keyframes folder with ARKit cameras/*.json, for --from-capture")
ap.add_argument("--frame", default=None,
                help="third alternative: the JSON written by crop_object.py --frame-out "
                     "(scale, rotation, translation from COLMAP units to the mesh frame)")
ap.add_argument("--phone-height", type=float, default=1.40,
                help="height at which the phone is held: the floor is derived from it (--from-capture)")
ap.add_argument("--out", required=True, help="simulation folder to write (self-contained)")
ap.add_argument("--collision", default=None, help="collision mesh, if different from the visual one (lighter)")
ap.add_argument("--max-collision-faces", type=int, default=250_000,
                help="maximum number of triangles per single collider: above this, the mesh is split")
ap.add_argument("--crop", choices=["shape", "footprint", "box"], default="shape",
                help="how to crop the 3DGS. 'shape': within --keep-dist of the mesh SURFACE, "
                     "the tightest. 'footprint': within --keep-dist of the XY FOOTPRINT, keeps the whole "
                     "vertical column - useful when the ceiling has been removed from the mesh but is "
                     "still wanted for the camera. 'box': bounding box + --margin only")
ap.add_argument("--max-height", type=float, default=None,
                help="maximum height kept with --crop footprint, in meters (default: no limit)")
ap.add_argument("--keep-dist", type=float, default=0.5,
                help="keep gaussians within this distance of the mesh surface, in meters. "
                     "This is the crop that gives the 3DGS the same shape as the already-trimmed mesh. "
                     "0 = disable and crop with the bounding box + --margin")
ap.add_argument("--cell", type=float, default=0.15, help="side of the occupancy voxel, in meters")
ap.add_argument("--margin", type=float, default=1.0,
                help="bounding box enlargement, used only with --keep-dist 0")
ap.add_argument("--min-z", type=float, default=None,
                help="discard gaussians whose centre is below this height, in meters: the floor "
                     "around an isolated object, which the crop by distance keeps as a ring")
ap.add_argument("--asset", default=None, metavar="NAME",
                help="also write asset.usd: /NAME holding the splats and mesh references, "
                     "to drop the object into another stage with a single reference")
ap.add_argument("--min-opacity", type=float, default=0.0,
                help="discard gaussians below this opacity (after sigmoid). 0 = keep them all")
ap.add_argument("--mesh-color", choices=["vertex", "gaussians"], default="vertex",
                help="color of the visual mesh: its vertex colors (coarse, desaturated) or the "
                     "nearest gaussian. Only matters when the mesh is visible: it is what shows "
                     "through the semi-transparent gaussians, and if it has the same color it is not noticed")
ap.add_argument("--mesh-inset", type=float, default=0.0,
                help="push the mesh surface back by this many meters along the normal, away "
                     "from the cameras: more shell of gaussians in front, less mesh showing through. "
                     "Also moves the collision by the same amount")
ap.add_argument("--opacity-boost", type=float, default=1.0,
                help="makes the gaussians more opaque: o' = 1-(1-o)^k. With a visible mesh it is the only "
                     "lever that acts on the CAUSE - the shell of gaussians does not reach alpha 1 and "
                     "lets the mesh show through. k=2 is like crossing twice as many, k=4 four times as many")
ap.add_argument("--mesh-emissive", type=float, default=0.0,
                help="make the mesh SELF-ILLUMINATED with its own colors, multiplied by this factor "
                     "(0 = normal material). A NuRec stage has no lights: the mesh comes out dark and "
                     "the path tracer samples it with noise - that is the grain. An emissive surface "
                     "does not depend on lights and has no integration noise")
ap.add_argument("--hide-mesh", action="store_true",
                help="make the mesh invisible: the camera sees only the gaussians. "
                     "WARNING: this way the RTX lidar no longer sees it either, since it traces the rendered scene. "
                     "Physics keeps working, though: collision does not depend on visibility")
ap.add_argument("--no-ground", action="store_true", help="do not add the collision plane at z=0")
ap.add_argument("--rigid-body", default=None, metavar="INERTIA_JSON",
                help="make the object a DYNAMIC rigid body, with the mass, centre of mass and "
                     "inertia export_sim.py --mass wrote (4_urdf/inertia.json). Needs --convex-dir: "
                     "PhysX moves convex shapes only, and a triangle-mesh collider on a dynamic "
                     "body is not simulated as one")
ap.add_argument("--convex-dir", default=None,
                help="folder of convex collision pieces (4_urdf/meshes/collision), used as the "
                     "collision instead of the mesh itself")
ap.add_argument("--dome-intensity", type=float, default=None,
                help="DomeLight intensity. The gaussians light themselves, and a lit dome "
                     "makes auto-exposure clamp down on them: default 0 with --gs. Without "
                     "--gs the mesh is all there is to see: default 1000")
ap.add_argument("--write-ply", action="store_true",
                help="also write <out>/splats_zup_m.ply, to double-check the aligned 3DGS in SuperSplat")
args = ap.parse_args()
if args.rigid_body and not args.convex_dir:
    ap.error("--rigid-body needs --convex-dir")
if not args.gs and (args.write_ply or args.mesh_color == "gaussians"):
    ap.error("--write-ply and --mesh-color gaussians need --gs")
if args.dome_intensity is None:
    args.dome_intensity = 0.0 if args.gs else 1000.0


# --------------------------------------------------------------------------- PLY 3DGS
def read_gaussians(path):
    """Read a binary little-endian 3DGS PLY. Returns the columns by name."""
    with open(path, "rb") as f:
        hdr = b""
        while b"end_header" not in hdr:
            chunk = f.read(1)
            if not chunk:
                raise ValueError(f"{path}: PLY header without end_header")
            hdr += chunk
        hdr += f.readline()
        offset = f.tell()
    lines = hdr.decode("ascii", "replace").splitlines()
    if not any(l.startswith("format binary_little_endian") for l in lines):
        raise ValueError(f"{path}: expected a binary_little_endian PLY")
    props = [l.split()[2] for l in lines if l.startswith("property float")]
    n = [int(l.split()[2]) for l in lines if l.startswith("element vertex")][0]
    if len(props) != sum(1 for l in lines if l.startswith("property ")):
        raise ValueError(f"{path}: there are non-float properties, this is not an INRIA 3DGS")
    missing = [k for k in ("x", "y", "z", "opacity", "scale_0", "rot_0", "f_dc_0") if k not in props]
    if missing:
        raise ValueError(f"{path}: missing properties {missing} - this is a point cloud, not a 3DGS")
    data = np.memmap(path, dtype="<f4", mode="r", offset=offset, shape=(n, len(props)))
    idx = {k: i for i, k in enumerate(props)}
    col = lambda *keys: np.array(data[:, [idx[k] for k in keys]], dtype=np.float32)
    n_rest = sum(1 for k in props if k.startswith("f_rest_"))
    return {
        "xyz": col("x", "y", "z"),
        "scale": col("scale_0", "scale_1", "scale_2"),
        "rot": col("rot_0", "rot_1", "rot_2", "rot_3"),
        "opacity": col("opacity")[:, 0],
        "f_dc": col("f_dc_0", "f_dc_1", "f_dc_2"),
        "f_rest": col(*[f"f_rest_{i}" for i in range(n_rest)]) if n_rest else np.zeros((n, 0), np.float32),
    }


def write_gaussians(path, g):
    """Write back an INRIA 3DGS PLY (log-scale, pre-sigmoid opacity, channel-major f_rest)."""
    n, n_rest = len(g["xyz"]), g["f_rest"].shape[1]
    names = (["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)]
             + [f"f_rest_{i}" for i in range(n_rest)] + ["opacity"]
             + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {n}\n" + "".join(f"property float {k}\n" for k in names) + "end_header\n")
    rows = np.concatenate([g["xyz"], np.zeros((n, 3), np.float32), g["f_dc"], g["f_rest"],
                           g["opacity"][:, None], g["scale"], g["rot"]], axis=1).astype("<f4")
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        rows.tofile(f)
    print(f"[ply]  {path}  ({n:,} gaussians, {rows.nbytes / 1e6:.0f} MB)")


# --------------------------------------------------------------------------- spherical harmonics
def sh_basis(d):
    """Real SH basis as 3DGS evaluates it (degrees 0..3), on unit directions (N,3) -> (N,16)."""
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
    C1 = 0.4886025119029199
    C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
    C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
          -0.4570457994644658, 1.445305721320277, -0.5900435899266435]
    return np.stack([
        np.full_like(x, 0.28209479177387814),
        -C1 * y, C1 * z, -C1 * x,
        C2[0] * xy, C2[1] * yz, C2[2] * (2 * zz - xx - yy), C2[3] * xz, C2[4] * (xx - yy),
        C3[0] * y * (3 * xx - yy), C3[1] * xy * z, C3[2] * y * (4 * zz - xx - yy),
        C3[3] * z * (2 * zz - 3 * xx - 3 * yy), C3[4] * x * (4 * zz - xx - yy),
        C3[5] * z * (xx - yy), C3[6] * x * (xx - 3 * yy),
    ], axis=1)


def sh_band_rotations(R, samples=4096, seed=0):
    """Per-band SH rotation matrices, derived from the basis instead of written by hand.

    The rotated radiance must have, in every direction d, the value it had in R^T d.
    Each band l is closed under rotation, so b_l(R^T d) = A_l^T b_l(d) and the coefficients
    become c' = A_l c. A_l is solved by least squares over sampled directions: with
    2l+1 unknowns and thousands of samples the system is hugely overdetermined, and the
    residual we print is the proof that the band really did close.
    """
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(samples, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    B, B_rot = sh_basis(d), sh_basis(d @ R)          # d @ R == (R^T d) row by row
    out, worst = [], 0.0
    for lo, hi in [(1, 4), (4, 9), (9, 16)]:
        A, *_ = np.linalg.lstsq(B[:, lo:hi], B_rot[:, lo:hi], rcond=None)
        worst = max(worst, float(np.abs(B[:, lo:hi] @ A - B_rot[:, lo:hi]).max()))
        out.append(A.astype(np.float32))
    print(f"[sh]   band matrices l=1,2,3 | max fit residual {worst:.2e}"
          f" {'OK' if worst < 1e-5 else '<<< SUSPICIOUS, the radiance will be wrong'}")
    return out


def rotation_quat(R):
    """Quaternion (w,x,y,z) of a rotation matrix, using the branch that is stable for any trace."""
    tr = np.trace(R)
    if tr > 0:
        w = np.sqrt(1 + tr) / 2
        q = np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        r = np.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
        q = np.zeros(4)
        q[0] = (R[k, j] - R[j, k]) / (2 * r)
        q[1 + i], q[1 + j], q[1 + k] = r / 2, (R[j, i] + R[i, j]) / (2 * r), (R[k, i] + R[i, k]) / (2 * r)
    return q / np.linalg.norm(q)


# --------------------------------------------------------------------------- alignment
def metric_frame_from_capture(sparse, kf, phone_height):
    """Recompute (scale, rotation, floor height) the same way crop_environment.py does.

    That pipeline computes the metric frame and then throws it away: no file records
    it, so the only way to align the 3DGS to the already-cropped mesh is to redo the
    same computation on the same poses. The scale is the ratio between the spreads of
    the ARKit and COLMAP camera centers (robust to a few wrong poses), the rotation
    brings ARKit's "up" onto +Z, and the floor is the median camera height minus the
    height at which the phone is held.

    We resolve the ambiguity on the sign of the vertical the same way it does - the
    cameras must be ABOVE the bulk of the geometry - but the "bulk of the geometry" is the
    SfM cloud from points3D.txt, not the gaussians. The sign is a property of the COLMAP
    model and must come out the same for any 3DGS trained on top of it: using the gaussians,
    two models from the same COLMAP gave opposite answers (MILo full of floor, INRIA full
    of floaters below and above), and one of the two ended up upside down relative to the mesh.
    """
    import glob
    import json

    def qR(a, b, c, d):
        n = (a * a + b * b + c * c + d * d) ** .5
        a, b, c, d = a / n, b / n, c / n, d / n
        return np.array([[1 - 2 * (c * c + d * d), 2 * (b * c - a * d), 2 * (b * d + a * c)],
                         [2 * (b * c + a * d), 1 - 2 * (b * b + d * d), 2 * (c * d - a * b)],
                         [2 * (b * d - a * c), 2 * (c * d + a * b), 1 - 2 * (b * b + c * c)]])

    lines = [l for l in open(os.path.join(sparse, "images.txt")) if not l.startswith("#")]
    C, names, Ac, Aa, Rwc = [], [], [], [], []
    for p in (l.split() for l in lines[::2]):
        if len(p) < 10:
            continue
        Rw = qR(*map(float, p[1:5]))
        C.append(-Rw.T @ np.array(list(map(float, p[5:8]))))
        Rwc.append(Rw)
        names.append(p[9])
        cj = os.path.join(kf, "cameras", os.path.splitext(os.path.basename(p[9]))[0] + ".json")
        if os.path.exists(cj):
            c = json.load(open(cj))
            Ac.append(Rw.T)
            Aa.append(np.array([[c["t_00"], c["t_01"], c["t_02"]],
                                [c["t_10"], c["t_11"], c["t_12"]],
                                [c["t_20"], c["t_21"], c["t_22"]]]))
    if not Aa:
        raise SystemExit(f"no COLMAP pose found in {kf}/cameras: wrong --kf?")
    C = np.array(C)
    ark = {os.path.basename(f)[:-5]: np.array([(d := json.load(open(f)))["t_03"], d["t_13"], d["t_23"]])
           for f in glob.glob(os.path.join(kf, "cameras", "*.json"))}
    key = lambda n: os.path.splitext(os.path.basename(n))[0]
    A = np.array([ark[key(n)] for n in names if key(n) in ark])
    Cm = np.array([c for c, n in zip(C, names) if key(n) in ark])
    S = float(np.linalg.norm(A - A.mean(0), axis=1).mean() / np.linalg.norm(Cm - Cm.mean(0), axis=1).mean())

    M = sum(Ra @ Rc.T for Rc, Ra in zip(Ac, Aa))
    U, _, Vt = np.linalg.svd(M)
    Rf = U @ Vt
    if np.linalg.det(Rf) < 0:
        U[:, -1] *= -1
        Rf = U @ Vt
    up = Rf.T @ np.array([0, 1, 0.])
    up /= np.linalg.norm(up)
    z = np.array([0, 0, 1.])
    v = np.cross(up, z)
    sn, cs = np.linalg.norm(v), up @ z
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + vx + vx @ vx * ((1 - cs) / sn ** 2) if sn > 1e-6 else np.eye(3)

    probe = np.array([[float(v) for v in l.split()[1:4]]
                      for l in open(os.path.join(sparse, "points3D.txt")) if not l.startswith("#")])
    if np.median((C * S @ R.T)[:, 2]) < np.percentile((probe * S @ R.T)[:, 2], 50):
        R = np.diag([1., -1., -1.]) @ R
        print(f"[frame] vertical axis was flipped: straightened (based on {len(probe):,} SfM points)")
    else:
        print(f"[frame] vertical axis already upright (based on {len(probe):,} SfM points)")
    Cg = C * S @ R.T
    floor = float(np.median(Cg[:, 2]) - phone_height)
    print(f"[frame] scale {S:.4f} m/unit | floor z={floor:.2f} (camera median {np.median(Cg[:, 2]):.2f}) "
          f"| {len(Aa)} poses anchored out of {len(C)}")
    Cg[:, 2] -= floor
    fwd = np.array([(Rw.T @ np.array([0., 0., 1.])) for Rw in Rwc]) @ R.T
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
    order = np.argsort(names)
    return S, R, np.array([0.0, 0.0, -floor]), np.column_stack([Cg, fwd])[order]


g = None
if args.gs:
    g = read_gaussians(args.gs)
    n0 = len(g["xyz"])
    print(f"[gs]   {args.gs}\n       {n0:,} gaussians, SH degree {int(round((g['f_rest'].shape[1] / 3 + 1) ** .5 - 1))}")

if args.frame:
    import json

    fr = json.load(open(args.frame))
    scale, R, t = float(fr["scale"]), np.array(fr["rotation"]), np.array(fr["translation"])
    # crop_environment.py --frame-out records the trajectory too; an object frame does not
    cam_path = np.array(fr["camera_path"]) if "camera_path" in fr else None
    print(f"[frame] from {args.frame}: scale {scale:.4f} m/unit")
elif args.from_capture:
    if not args.kf:
        raise SystemExit("--from-capture also requires --kf (the keyframes folder with cameras/*.json)")
    scale, R, t, cam_path = metric_frame_from_capture(args.from_capture, args.kf, args.phone_height)
elif args.transform and args.scale:
    T = np.loadtxt(args.transform)
    if T.shape != (4, 4):
        raise SystemExit(f"{args.transform}: expected a 4x4, found {T.shape}")
    R, t, scale, cam_path = T[:3, :3], T[:3, 3], args.scale, None
else:
    raise SystemExit("requires --frame, --transform with --scale, or --from-capture with --kf")
if abs(np.linalg.det(R) - 1.0) > 1e-6 or np.abs(R.T @ R - np.eye(3)).max() > 1e-6:
    raise SystemExit("the rotation is not orthonormal: a similarity transform is assumed here "
                     "(uniform scale + rotation + translation)")

if args.gs:
    g["xyz"] = (scale * g["xyz"].astype(np.float64) @ R.T + t).astype(np.float32)
    g["scale"] = g["scale"] + np.log(scale).astype(np.float32)   # in log space scaling is an addition

    qr = rotation_quat(R)
    b = g["rot"].astype(np.float64)
    g["rot"] = np.stack([                                             # Hamilton product q_R * q
        qr[0] * b[:, 0] - qr[1] * b[:, 1] - qr[2] * b[:, 2] - qr[3] * b[:, 3],
        qr[0] * b[:, 1] + qr[1] * b[:, 0] + qr[2] * b[:, 3] - qr[3] * b[:, 2],
        qr[0] * b[:, 2] - qr[1] * b[:, 3] + qr[2] * b[:, 0] + qr[3] * b[:, 1],
        qr[0] * b[:, 3] + qr[1] * b[:, 2] - qr[2] * b[:, 1] + qr[3] * b[:, 0],
    ], axis=1).astype(np.float32)
    g["rot"] /= np.linalg.norm(g["rot"], axis=1, keepdims=True)

    if g["f_rest"].shape[1] == 45:
        rest = g["f_rest"].reshape(n0, 3, 15)          # in the PLY the f_rest are channel-major
        for A, lo, hi in zip(sh_band_rotations(R), (0, 3, 8), (3, 8, 15)):
            rest[:, :, lo:hi] = rest[:, :, lo:hi] @ A.T
        g["f_rest"] = rest.reshape(n0, 45)
    elif g["f_rest"].shape[1]:
        print(f"[sh]   non-standard SH degree ({g['f_rest'].shape[1]} f_rest): harmonics NOT rotated")


# --------------------------------------------------------------------------- mesh and cropping
import trimesh

def load_mesh(path):
    m = trimesh.load(path, process=False)
    V = np.asarray(m.vertices, dtype=np.float32)
    F = np.asarray(m.faces, dtype=np.int32)
    vc = getattr(m.visual, "vertex_colors", None)
    C = (np.asarray(vc)[:, :3] / 255.0).astype(np.float32) if vc is not None and len(vc) == len(V) else None
    return m, V, F, C


mesh, V, F, C = load_mesh(args.mesh)
print(f"[mesh] {args.mesh}\n       {len(V):,} vertices, {len(F):,} faces | "
      f"bbox {V.min(0).round(2).tolist()} .. {V.max(0).round(2).tolist()} m")

if args.gs:
    zlo, zhi = np.percentile(g["xyz"][np.isfinite(g["xyz"]).all(1)][:, 2], [1, 99])
    print(f"[gs]   gaussian heights in the metric frame: {zlo:.2f} .. {zhi:.2f} m (1-99%)")

    keep = np.isfinite(g["xyz"]).all(1)
    if args.crop != "box" and args.keep_dist > 0:
        # The crop must have the SHAPE of the mesh, not its box: the mesh has already
        # been trimmed of all the surrounding space, and the box would put it back in.
        # The vertices alone are not enough to voxelize it - the reconstructed floor is a plane
        # with few vertices and huge triangles - so the surface is sampled by area.
        from scipy import ndimage

        lo = V.min(0) - args.keep_dist - args.cell
        dims = np.ceil((V.max(0) + args.keep_dist + args.cell - lo) / args.cell).astype(int) + 1
        n_samp = max(len(V), int(4 * mesh.area / args.cell ** 2))
        pts, _ = trimesh.sample.sample_surface(mesh, n_samp)
        occ = np.zeros(dims, bool)
        ijk = np.floor((np.asarray(pts) - lo) / args.cell).astype(int)
        occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
        r = int(np.ceil(args.keep_dist / args.cell))
        ax = np.arange(-r, r + 1) * args.cell
        ijk = np.floor((g["xyz"] - lo) / args.cell).astype(int)
        if args.crop == "footprint":
            # Footprint only: the vertical column stays whole. Useful when the ceiling has been
            # removed from the mesh - the 3D crop would also remove the 3DGS ceiling, and
            # the camera would end up looking up into the void.
            occ = occ.any(axis=2)
            disc = (ax[:, None] ** 2 + ax[None, :] ** 2) <= args.keep_dist ** 2
            occ = ndimage.binary_dilation(occ, structure=disc)
            inside = (ijk[:, :2] >= 0).all(1) & (ijk[:, :2] < dims[:2]).all(1)
            hit = np.zeros(len(ijk), bool)
            hit[inside] = occ[ijk[inside, 0], ijk[inside, 1]]
            hit &= g["xyz"][:, 2] >= V[:, 2].min() - args.keep_dist
            if args.max_height is not None:
                hit &= g["xyz"][:, 2] <= args.max_height
            print(f"[crop] mesh footprint: {n_samp:,} samples -> {occ.sum():,} cells of {args.cell} m "
                  f"dilated by {args.keep_dist} m ({100 * occ.mean():.1f}% of the floor plan) | full column"
                  + (f" up to {args.max_height} m" if args.max_height is not None else ""))
        else:
            ball = (ax[:, None, None] ** 2 + ax[None, :, None] ** 2 + ax[None, None, :] ** 2) <= args.keep_dist ** 2
            occ = ndimage.binary_dilation(occ, structure=ball)
            inside = (ijk >= 0).all(1) & (ijk < dims).all(1)
            hit = np.zeros(len(ijk), bool)
            hit[inside] = occ[ijk[inside, 0], ijk[inside, 1], ijk[inside, 2]]
            print(f"[crop] mesh surface: {n_samp:,} samples -> {occ.sum():,} voxels of {args.cell} m "
                  f"dilated by {args.keep_dist} m ({100 * occ.mean():.1f}% of the box)")
        keep &= hit
    else:
        lo, hi = V.min(0) - args.margin, V.max(0) + args.margin
        keep &= (g["xyz"] >= lo).all(1) & (g["xyz"] <= hi).all(1)
        print(f"[crop] bounding box crop + {args.margin} m: the noise in the corners remains")

    opacity = 1.0 / (1.0 + np.exp(-g["opacity"]))
    if args.opacity_boost != 1.0:
        before = opacity.mean()
        opacity = 1.0 - np.power(1.0 - opacity, args.opacity_boost)
        print(f"[gs]   opacity x{args.opacity_boost:g}: mean {before:.3f} -> {opacity.mean():.3f}, "
              f"fraction above 0.9: {(opacity > 0.9).mean() * 100:.0f}%")
    if args.min_opacity > 0:
        keep &= opacity >= args.min_opacity
    if args.min_z is not None:
        below = keep & (g["xyz"][:, 2] < args.min_z)
        keep &= ~below
        print(f"[crop] {below.sum():,} gaussians below z={args.min_z} m dropped (the floor)")
    for k in g:
        g[k] = g[k][keep]
    opacity = opacity[keep]
    n = len(g["xyz"])
    if n == 0:
        raise SystemExit("the crop left no gaussians at all: wrong scale or transform?")
    print(f"[crop] {n:,}/{n0:,} gaussians kept ({100 * n / n0:.1f}%), discarded {n0 - n:,}")
    print(f"       resulting bbox {g['xyz'].min(0).round(2).tolist()} .. {g['xyz'].max(0).round(2).tolist()} m")

# --------------------------------------------------------------------------- mesh appearance
# With a visible mesh (RTX lidar) the semi-transparent gaussians let it show through, and what
# shows through are its per-vertex colors: gray grain. Two levers that touch neither
# visibility nor the fact that the RTX lidar sees it.
if args.mesh_color == "gaussians":
    from scipy.spatial import cKDTree

    _, nn = cKDTree(g["xyz"]).query(V, k=1, workers=-1)
    C = np.clip(0.5 + 0.28209479177387814 * g["f_dc"][nn], 0, 1).astype(np.float32)
    print("[mesh] per-vertex colors taken from the nearest gaussian")
if args.mesh_inset > 0:
    from scipy.spatial import cKDTree

    N = np.asarray(mesh.vertex_normals, dtype=np.float32).copy()
    anchor = cam_path[:, :3] if cam_path is not None else (
        g["xyz"][::50].astype(np.float64) if g is not None else None)
    if anchor is None:
        raise SystemExit("--mesh-inset needs the capture path or the gaussians to know where the cameras were")
    _, ci = cKDTree(anchor).query(V, k=1, workers=-1)
    flip = (N * (anchor[ci] - V)).sum(1) < 0
    N[flip] *= -1                                     # every normal now faces the cameras
    V = (V - args.mesh_inset * N).astype(np.float32)
    print(f"[mesh] surface pushed back by {args.mesh_inset * 100:.1f} cm away from the cameras "
          f"({flip.mean() * 100:.0f}% normals flipped)")

if args.collision:
    _, cV, cF, _ = load_mesh(args.collision)


# --------------------------------------------------------------------------- USD
from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

out = os.path.abspath(args.out)
os.makedirs(out, exist_ok=True)


def new_stage(path):
    s = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(s, 1.0)
    return s


def split_mesh(V, F, C, max_faces):
    """Split the mesh into spatially compact chunks of at most max_faces triangles.

    PhysX builds a BVH for each triangle mesh, and beyond a million-plus
    triangles BV34 cannot cope: 'Too many child nodes, BV4 tree failed to build'.
    Cooking fails, but the stage opens anyway - that collider is simply not
    there, and the robot falls through the floor without anything reporting it.

    Splitting instead of decimating keeps the geometry EXACT: what the lidar sees and
    what the robot bumps into remain the same surface, which is the whole point
    of having a single mesh. The cut is a recursive median along the longest axis, so
    each chunk stays compact and its BVH tight.
    """
    cen = V[F].mean(1)
    groups, stack = [], [np.arange(len(F))]
    while stack:
        idx = stack.pop()
        if len(idx) <= max_faces:
            groups.append(idx)
            continue
        c = cen[idx]
        ax = int(np.argmax(c.max(0) - c.min(0)))
        left = idx[c[:, ax] <= np.median(c[:, ax])]
        right = idx[c[:, ax] > np.median(c[:, ax])]
        if len(left) == 0 or len(right) == 0:      # centroids coincide along the axis
            left, right = idx[:len(idx) // 2], idx[len(idx) // 2:]
        stack += [left, right]
    parts = []
    for idx in sorted(groups, key=lambda g: -len(g)):
        used, inv = np.unique(F[idx], return_inverse=True)
        parts.append((V[used], inv.reshape(-1, 3).astype(np.int32), C[used] if C is not None else None))
    return parts


def define_mesh(stage, path, V, F, C=None):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(V)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(F.reshape(-1)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(F), 3, np.int32)))
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*V.min(0).tolist()), Gf.Vec3f(*V.max(0).tolist())]))
    if C is not None:
        UsdGeom.PrimvarsAPI(m).CreatePrimvar(
            "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex).Set(
            Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(C)))
    return m


if args.gs:
    # --- splats.usd: the gaussians. The renderer reads LINEAR scales and opacity already passed
    # through the sigmoid; in the PLY they are log and logit, so the conversion must happen here.
    sp_stage = new_stage(os.path.join(out, "splats.usd"))
    gs = sp_stage.DefinePrim("/Splats", "ParticleField3DGaussianSplat")
    if gs.GetTypeName() != "ParticleField3DGaussianSplat":
        raise SystemExit("ParticleField3DGaussianSplat schema not registered: omni.usd.schema.usd_particle_field is missing")
    sp_stage.SetDefaultPrim(gs)
    gs.CreateAttribute("positions", Sdf.ValueTypeNames.Point3fArray).Set(
        Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(g["xyz"])))
    gs.CreateAttribute("scales", Sdf.ValueTypeNames.Float3Array).Set(
        Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(np.exp(g["scale"]))))
    # TRAP: Gf.Quatf(w,x,y,z) takes the real part FIRST, but Vt.QuatfArray.FromNumpy
    # reads GfQuatf's memory layout, where the real part comes LAST. The 3DGS PLY stores (w,x,y,z),
    # so here it must be reordered to (x,y,z,w) or every ellipsoid ends up randomly rotated: positions
    # and colors stay correct and the scene just looks "dirty", without any error.
    gs.CreateAttribute("orientations", Sdf.ValueTypeNames.QuatfArray).Set(
        Vt.QuatfArray.FromNumpy(np.ascontiguousarray(g["rot"][:, [1, 2, 3, 0]])))
    gs.CreateAttribute("opacities", Sdf.ValueTypeNames.FloatArray).Set(
        Vt.FloatArray.FromNumpy(np.ascontiguousarray(opacity.astype(np.float32))))

    n_vec = g["f_rest"].shape[1] // 3
    gs.CreateAttribute("radiance:sphericalHarmonicsDegree", Sdf.ValueTypeNames.Int).Set(
        {0: 0, 3: 1, 8: 2, 15: 3}.get(n_vec, 0))
    sh = np.empty((n, 1 + n_vec, 3), np.float32)      # in USD the SH are vec3-major, in the PLY channel-major
    sh[:, 0, :] = g["f_dc"]
    if n_vec:
        sh[:, 1:, :] = g["f_rest"].reshape(n, 3, n_vec).transpose(0, 2, 1)
    sh_attr = gs.CreateAttribute("radiance:sphericalHarmonicsCoefficients", Sdf.ValueTypeNames.Float3Array)
    sh_attr.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(sh.reshape(-1, 3))))
    sh_pv = UsdGeom.Primvar(sh_attr)
    sh_pv.SetElementSize(1 + n_vec)
    sh_pv.SetInterpolation(UsdGeom.Tokens.vertex)

    UsdGeom.Boundable(gs).CreateExtentAttr(
        Vt.Vec3fArray([Gf.Vec3f(*g["xyz"].min(0).tolist()), Gf.Vec3f(*g["xyz"].max(0).tolist())]))
    UsdGeom.PrimvarsAPI(gs).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex).Set(
        Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(np.clip(0.5 + 0.28209479177387814 * g["f_dc"], 0, 1))))
    sp_stage.GetRootLayer().Save()

# --- mesh.usd: the visual mesh stays visible because the RTX lidar traces the rendered
# scene; if you hide it, the lidar stops seeing it. The gaussians sit in front of it and
# compositing covers it where they are dense, so the camera sees the photograph.
me_stage = new_stage(os.path.join(out, "mesh.usd"))
root = UsdGeom.Xform.Define(me_stage, "/Mesh")
me_stage.SetDefaultPrim(root.GetPrim())
def make_collider(prim):
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")       # triangle mesh


def read_obj(path):
    vs, fs = [], []
    for line in open(path):
        if line.startswith("v "):
            vs.append(line.split()[1:4])
        elif line.startswith("f "):
            fs.append([int(t.split("/")[0]) - 1 for t in line.split()[1:4]])
    return np.array(vs, np.float32), np.array(fs, np.int32)


if args.convex_dir:
    # Convex pieces, each cooked as its own hull. The shape is the decomposition's, not
    # recomputed: "convexDecomposition" here would redo coacd's work with other settings,
    # and the collision would stop being the one the URDF/MJCF and their checks describe.
    import glob

    define_mesh(me_stage, "/Mesh/Visual", V, F, C)          # whole: the visual mesh is not cooked
    holder = UsdGeom.Xform.Define(me_stage, "/Mesh/Collision")
    UsdGeom.Imageable(holder).MakeInvisible()
    pieces = sorted(glob.glob(os.path.join(args.convex_dir, "piece_*.obj")))
    if not pieces:
        raise SystemExit(f"no piece_*.obj in {args.convex_dir}")
    parts = []
    for i, f in enumerate(pieces):
        pv, pf = read_obj(f)
        prim = define_mesh(me_stage, f"/Mesh/Collision/hull_{i:03d}", pv, pf).GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
        # PhysX trims a hull to 64 vertices unless told otherwise; coacd's go up to ~140
        PhysxSchema.PhysxConvexHullCollisionAPI.Apply(prim).CreateHullVertexLimitAttr(255)
        parts.append((pv, pf, None))
    if args.rigid_body:
        phys = json.load(open(args.rigid_body))
        mat = UsdShade.Material.Define(me_stage, "/Mesh/PhysicsMaterial")
        pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        pm.CreateStaticFrictionAttr(phys["friction"])
        pm.CreateDynamicFrictionAttr(phys["friction"])
        pm.CreateRestitutionAttr(0.0)
        UsdShade.MaterialBindingAPI.Apply(holder.GetPrim()).Bind(
            mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    cV, cF = V, F
elif args.collision:
    define_mesh(me_stage, "/Mesh/Visual", V, F, C)          # whole: the visual mesh is not cooked
    holder = UsdGeom.Xform.Define(me_stage, "/Mesh/Collision")
    UsdGeom.Imageable(holder).MakeInvisible()               # collision does not depend on visibility
    parts = split_mesh(cV, cF, None, args.max_collision_faces)
    for i, (pv, pf, _) in enumerate(parts):
        make_collider(define_mesh(me_stage, f"/Mesh/Collision/part_{i:03d}", pv, pf).GetPrim())
else:
    # a single geometry doing both jobs: writing it twice would double
    # file size and cooking for nothing, but it still has to be split so PhysX can cook it
    holder = UsdGeom.Xform.Define(me_stage, "/Mesh/Visual")
    parts = split_mesh(V, F, C, args.max_collision_faces)
    for i, (pv, pf, pc) in enumerate(parts):
        make_collider(define_mesh(me_stage, f"/Mesh/Visual/part_{i:03d}", pv, pf, pc).GetPrim())
    cV, cF = V, F

if args.mesh_emissive > 0 and C is not None:
    # UsdPreviewSurface with emissiveColor read from the primvar: the mesh lights itself,
    # no lights, no Monte Carlo noise. The binding on the Xform is inherited by the chunks.
    for p in me_stage.Traverse():
        if p.IsA(UsdGeom.Mesh) and p.GetPath().HasPrefix("/Mesh/Visual"):
            dc = UsdGeom.PrimvarsAPI(p).GetPrimvar("displayColor")
            if dc:
                UsdGeom.PrimvarsAPI(p).CreatePrimvar("unlitColor", Sdf.ValueTypeNames.Color3fArray,
                                                     UsdGeom.Tokens.vertex).Set(
                    Vt.Vec3fArray.FromNumpy(np.clip(np.asarray(dc.Get(), np.float32) * args.mesh_emissive, 0, 8)))
    mat = UsdShade.Material.Define(me_stage, "/Mesh/Unlit")
    surf = UsdShade.Shader.Define(me_stage, "/Mesh/Unlit/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    surf.CreateInput("specular", Sdf.ValueTypeNames.Float).Set(0.0)
    rd = UsdShade.Shader.Define(me_stage, "/Mesh/Unlit/Color")
    rd.CreateIdAttr("UsdPrimvarReader_float3")
    rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("unlitColor")
    rd.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    surf.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rd.ConnectableAPI(), "result")
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(me_stage.GetPrimAtPath("/Mesh/Visual")).Bind(mat)
    print(f"[mesh] self-illuminated material, colors x{args.mesh_emissive:g}")
print(f"[phys] collision in {len(parts)} chunks of at most {args.max_collision_faces:,} triangles "
      f"(largest: {max(len(p[1]) for p in parts):,})")
me_stage.GetRootLayer().Save()

def make_rigid(prim):
    """The body is the prim holding BOTH the splats and the mesh: PhysX writes the pose
    on the rigid body's own transform, and only what hangs under it moves with it. Put it
    on /Mesh and the collision flies off while the gaussians stay where they were."""
    phys = json.load(open(args.rigid_body))
    UsdPhysics.RigidBodyAPI.Apply(prim)
    ma = UsdPhysics.MassAPI.Apply(prim)
    ma.CreateMassAttr(phys["mass"])
    ma.CreateCenterOfMassAttr(Gf.Vec3f(*phys["center_of_mass"]))
    ma.CreateDiagonalInertiaAttr(Gf.Vec3f(*phys["principal_moments"]))
    w, x, y, z = phys["principal_axes_wxyz"]
    ma.CreatePrincipalAxesAttr(Gf.Quatf(w, x, y, z))
    return phys


# --- scene.usd: the one you open. RELATIVE references, so the folder can be moved.
sc_stage = new_stage(os.path.join(out, "scene.usd"))
world = UsdGeom.Xform.Define(sc_stage, "/World")
sc_stage.SetDefaultPrim(world.GetPrim())
scene = UsdPhysics.Scene.Define(sc_stage, "/World/PhysicsScene")
scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
scene.CreateGravityMagnitudeAttr(9.81)
UsdGeom.Xform.Define(sc_stage, "/World/Environment")
if args.gs:
    sc_stage.DefinePrim("/World/Environment/Splats").GetReferences().AddReference("./splats.usd")
mesh_prim = sc_stage.DefinePrim("/World/Environment/Mesh")
mesh_prim.GetReferences().AddReference("./mesh.usd")
if args.hide_mesh:
    UsdGeom.Imageable(sc_stage.GetPrimAtPath("/World/Environment/Mesh/Visual")).MakeInvisible()
if args.rigid_body:
    phys = make_rigid(sc_stage.GetPrimAtPath("/World/Environment"))
    print(f"[phys] rigid body: {phys['mass']:g} kg, centre of mass "
          f"{np.round(phys['center_of_mass'], 3).tolist()} m, friction {phys['friction']:g}")
if not args.no_ground:
    plane = UsdGeom.Plane.Define(sc_stage, "/World/GroundPlane")   # floor at z=0, from mesh_info
    plane.CreateAxisAttr(UsdGeom.Tokens.z)
    UsdGeom.Imageable(plane).MakeInvisible()
    UsdPhysics.CollisionAPI.Apply(plane.GetPrim())
if args.dome_intensity > 0:      # for the mesh, not the gaussians: see --dome-intensity
    UsdLux.DomeLight.Define(sc_stage, "/World/DomeLight").CreateIntensityAttr(args.dome_intensity)
sc_stage.GetRootLayer().Save()

# --- asset.usd: what another stage references to contain this object. Only the object:
# a ground plane or a PhysicsScene brought in by a reference would be a second floor and a
# second gravity in the host scene. Origin at the footprint centre, on the floor, so the
# prim's own transform in the host stage is where the object stands.
if args.asset:
    from pxr import Kind

    as_stage = new_stage(os.path.join(out, "asset.usd"))
    obj = UsdGeom.Xform.Define(as_stage, f"/{args.asset}")
    as_stage.SetDefaultPrim(obj.GetPrim())
    Usd.ModelAPI(obj.GetPrim()).SetKind(Kind.Tokens.component)
    if args.gs:
        as_stage.DefinePrim(f"/{args.asset}/Splats").GetReferences().AddReference("./splats.usd")
    as_stage.DefinePrim(f"/{args.asset}/Mesh").GetReferences().AddReference("./mesh.usd")
    if args.hide_mesh:
        UsdGeom.Imageable(as_stage.GetPrimAtPath(f"/{args.asset}/Mesh/Visual")).MakeInvisible()
    if args.rigid_body:
        make_rigid(obj.GetPrim())
    as_stage.GetRootLayer().Save()

if args.write_ply:
    write_gaussians(os.path.join(out, "splats_zup_m.ply"), g)

cf_line = (f"{len(cF):,} collision faces (invisible) -> felt by PhysX"
           if args.collision else "the same geometry also carries the collision -> PhysX")
lidar_note = ("""The mesh is HIDDEN from the camera (--hide-mesh): the camera sees only the
  gaussians, without the gray grain of the mesh showing through from underneath. The lidar
  must therefore be the PhysX one, which casts rays against the COLLISION and not against
  the render - measured: 4,713 hits out of 7,200 rays with the mesh hidden, identical to
  a visible mesh, zero with the mesh removed. The RTX lidar, on the other hand, sees nothing here.

    from isaacsim.sensors.experimental.physics import Raycast, RaycastSensor
    s = RaycastSensor(Raycast.create("/World/robot/lidar", translations=[[x, y, z]],
            min_range=0.1, max_range=50.0, ray_origins=O, ray_directions=D))
    f = s.get_data()          # after timeline.play() and a few update() calls
    hits = f["hit_positions"] # Nx3 in the sensor frame; [0,0,0] = no return
    # NB: f["depths"] is a single repeated value - unusable. Use hit_positions.

  To go back to the RTX lidar, just make /World/Environment/Mesh/Visual visible:
  it is an attribute, no new export needed. The grain comes back too."""
  if args.hide_mesh else
  """The mesh is VISIBLE: the RTX lidar needs it, since it traces the rendered scene and
  sees nothing when the mesh is hidden. The price is the gray grain of the mesh showing
  through the semi-transparent gaussians. To remove it: --hide-mesh + PhysX lidar
  (Raycast/RaycastSensor), which sees the collision even when it is invisible.""")
if cam_path is not None:
    np.savetxt(os.path.join(out, "camera_path.txt"), cam_path, fmt="%.4f",
               header="capture trajectory in the scene's metric frame: x y z  dx dy dz\n"
                      "A 3DGS is constrained only where it was seen: here the camera renders at its\n"
                      "best, and moving away from it quality degrades. Use it to pick preview poses and to\n"
                      "know which part of the scene the robot can trust when looking.")
    print(f"[path] camera_path.txt: {len(cam_path)} poses, "
          f"height {cam_path[:, 2].min():.2f}..{cam_path[:, 2].max():.2f} m")

asset_line = ("" if not args.asset else
              f"""  asset.usd     /{args.asset}: splats + mesh only, origin at the footprint centre on
                the floor. To place it in another stage:
                  prim = stage.DefinePrim("/World/{args.asset}_1")
                  prim.GetReferences().AddReference("<path>/asset.usd")
                  UsdGeom.XformCommonAPI(prim).SetTranslate((x, y, 0))
                  UsdGeom.XformCommonAPI(prim).SetRotate((0, 0, yaw_deg))
                The collision is a static triangle mesh: it can be bumped into, not pushed.
""")
splats_line = (f"  splats.usd    {n:,} 3DGS gaussians -> seen by the CAMERA\n" if args.gs else
               "  (no gaussians: mesh only, lit by a dome light - see --gs)\n")
readme = f"""SIMULATION FOLDER - {os.path.basename(out)}
{'=' * 60}
Self-contained: references are relative, copy it anywhere and it works.
Z up, meters, floor at z=0.

  scene.usd     the stage to open (physics, light, floor, the two references)
{asset_line}{splats_line}  mesh.usd      {len(F):,} visual faces -> seen by the RTX LIDAR
                {cf_line}
                split into {len(parts)} chunks: above a million triangles PhysX
                cannot build the BVH and the collision silently disappears

OPENING
  $ISAAC_DIR/isaac-sim.sh --enable omni.rtx.spg \\
      --/renderer/multiGpu/enabled=false {out}/scene.usd

  The renderer must be RTX - Real-Time: in Storm the gaussians are not visible.
  From a script, launch SimulationApp with those same extra_args and then call
  isaacsim.replicator.nurec_utils.rendering_setup.setup_for_rendering(stage)
  BEFORE the first update(): the engine reads the NuRec overrides only once.

CHECKING
  $ISAAC_PY tools/isaac/render_isaac_preview.py \\
      --usd {out}/scene.usd --out {out}/preview \\
      --nurec --only splats --pos 0,0,1.6 --look 10,0,1.4 --tag splats
  (--only mesh for the other layer: same camera, objects must land on the
   same pixels. Without --only they are shown overlaid.)

LIDAR: WHICH ONE, AND WHY
  {lidar_note}
"""
open(os.path.join(out, "README.txt"), "w").write(readme)

size = sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out)
           if os.path.isfile(os.path.join(out, f)))
print(f"\n[sim]  {out}/  ({size / 1e6:.0f} MB)")
print(f"       scene.usd    physics + light + references")
if args.gs:
    print(f"       splats.usd   {n:,} gaussians  -> camera")
print(f"       mesh.usd     {len(F):,} faces  -> RTX lidar{'  (HIDDEN)' if args.hide_mesh else ''}"
      f" | {len(cF):,} collision -> PhysX")
if args.asset:
    print(f"       asset.usd    /{args.asset}, to reference into another stage")
print(f"       README.txt   how to open it\n")
app.close()
