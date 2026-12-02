"""Open a USD in headless Isaac Sim and save PNG previews of it.

With --settle, N physics steps are simulated before rendering, so you can see
whether objects stay where they belong or fall.

With --nurec, the 3DGS stages from export_isaac_nurec.py are rendered too: the
gaussians are drawn by omni.rtx.spg, which must be enabled at launch and requires
multi-GPU to be off, and on top of that the carb overrides must be applied BEFORE the
first update (the NuRec engine reads them only once, at the first Hydra Sync). Without
--nurec the stage still opens, but none of the gaussians are visible.

With --only a single layer is rendered, and that is how the alignment between 3DGS
and mesh is checked: same camera, two images, objects must land on the same pixels.

Usage:
  $ISAAC_PY tools/isaac/render_isaac_preview.py \
      --usd output/<scene>/5_isaac_usd/scene.usd \
      --out output/<scene>/3_overlay/preview --tag manip --settle 600
"""
import argparse
import glob
import math
import os
import shutil
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument("--usd", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tag", default="view", help="prefix for the PNG files")
ap.add_argument("--settle", type=int, default=0, help="physics steps before rendering")
ap.add_argument("--angles", default="35,215", help="orbit angles in degrees, comma-separated")
ap.add_argument("--show-collision", action="store_true",
                help="show the COLLISION geometry instead of the visual one: "
                     "this is the world as the robot perceives it")
ap.add_argument("--res", default="1600x900")
ap.add_argument("--elev", type=float, default=0.0,
                help="camera elevation in degrees: 0 = at scene height, 90 = straight down")
ap.add_argument("--dist", type=float, default=1.0, help="camera distance multiplier")
ap.add_argument("--focal", type=float, default=18.0, help="focal length (lower = wider)")
ap.add_argument("--nurec", action="store_true",
                help="stage with 3DGS gaussians: enables omni.rtx.spg and the NuRec overrides")
ap.add_argument("--only", choices=["splats", "mesh"], default=None,
                help="render only the gaussians or only the mesh, to compare alignment")
ap.add_argument("--pos", default=None, help="fixed camera 'x,y,z' instead of the orbit: the only way "
                                            "to get the SAME framing across two --only runs")
ap.add_argument("--look", default=None, help="point the fixed camera looks at, 'x,y,z'")
ap.add_argument("--frames", type=int, default=0,
                help="render N frames instead of a single pose: with --pos it is a 360-degree "
                     "pan from a fixed spot, without --pos it is an orbit around the scene")
ap.add_argument("--video", action="store_true", help="assemble the frames into an mp4 next to the PNGs")
ap.add_argument("--fps", type=int, default=24)
ap.add_argument("--path", default=None,
                help="camera_path.txt: render along the capture trajectory instead of orbiting. "
                     "That is where the 3DGS was trained, so that is where it renders best")
ap.add_argument("--bg", default="0.35,0.35,0.37",
                help="background color 'r,g,b' where there is no geometry, or 'off' to leave it black. "
                     "Needed because a DomeLight would indeed fill the void, but it would also light the "
                     "gaussians, which already carry their own radiance: in tests the contrast "
                     "dropped from std 78 to 43. This colors the background without turning on any light")
ap.add_argument("--light", action="store_true",
                help="add the preview lights on a NuRec stage too (only useful to see "
                     "the mesh where the 3DGS does not reach: it flattens the gaussians)")
args = ap.parse_args()

# Kit changes the working directory while it starts up, so a relative path given here
# resolves somewhere else by the time the stage is opened: open_stage() then silently
# yields an EMPTY stage, and the render goes on to write four pictures of nothing over
# the good ones. Absolute from the start, before Kit is given a chance.
args.usd, args.out = os.path.abspath(args.usd), os.path.abspath(args.out)
if args.path:
    args.path = os.path.abspath(args.path)

W, H = (int(x) for x in args.res.split("x"))

from isaacsim import SimulationApp

cfg = {"headless": True, "renderer": "RaytracedLighting", "width": W, "height": H}
if args.nurec:
    cfg["multi_gpu"] = False
    cfg["extra_args"] = ["--enable", "isaacsim.replicator.nurec_utils",
                         "--enable", "omni.rtx.spg", "--/renderer/multiGpu/enabled=false"]
app = SimulationApp(launch_config=cfg)

import omni.usd
import omni.replicator.core as rep
from pxr import Usd, UsdGeom, UsdLux, UsdPhysics, Gf

os.makedirs(args.out, exist_ok=True)
if args.nurec:
    from isaacsim.replicator.nurec_utils.rendering_setup import classify_stage, enable_omni_rtx_spg, setup_for_rendering

    enable_omni_rtx_spg(app)

omni.usd.get_context().open_stage(args.usd)
stage = omni.usd.get_context().get_stage()
if args.nurec and args.bg.lower() != "off":
    import carb.settings

    _cs, _bg = carb.settings.get_settings(), [float(v) for v in args.bg.split(",")]
    _cs.set("/rtx/post/backgroundZeroAlpha/enabled", True)
    _cs.set("/rtx/post/backgroundZeroAlpha/backgroundComposite", True)
    _cs.set("/rtx/post/backgroundZeroAlpha/blackBackgroundInComposite", False)
    _cs.set("/rtx/post/backgroundZeroAlpha/backgroundDefaultColor", _bg)
    print(f">> background {_bg} instead of black", flush=True)

if args.nurec:
    kinds = classify_stage(stage)
    if not kinds.is_nurec:
        print(">> WARNING: --nurec given but the stage contains no gaussians", flush=True)
    # before update(): the overrides must be applied before the first Hydra Sync
    ok, _, spg, problems = setup_for_rendering(stage)
    if not ok:
        raise SystemExit(">> NuRec cannot be rendered: " + "; ".join(problems))
    print(f">> NuRec active (particle_field={kinds.particle_field}, spg={spg})", flush=True)
for _ in range(5):
    app.update()

# lights (the photogrammetric mesh has a near-white albedo: keep intensities low or it blows out).
# On a NuRec stage they must be OMITTED: the gaussians already carry their own radiance, and
# turning a dome on over them makes auto-exposure close down on the dome, flattening them.
if args.nurec and not args.light:
    print(">> preview lights omitted (NuRec stage): use --light to turn them back on", flush=True)
else:
    UsdLux.DomeLight.Define(stage, "/World/_previewDome").CreateIntensityAttr(180.0)
    key = UsdLux.DistantLight.Define(stage, "/World/_previewKey")
    key.CreateIntensityAttr(350.0)
    key.CreateAngleAttr(3.0)
    UsdGeom.Xformable(key.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-50, 0, 40))

if args.show_collision:
    n_on = n_off = 0
    for p in stage.Traverse():
        if not p.IsA(UsdGeom.Mesh):
            continue
        if p.HasAPI(UsdPhysics.CollisionAPI):
            UsdGeom.Imageable(p).MakeVisible()
            n_on += 1
        else:
            UsdGeom.Imageable(p).MakeInvisible()
            n_off += 1
    print(f">> collisions visible: {n_on} meshes, {n_off} visual meshes hidden", flush=True)

if args.settle:
    from isaacsim.core.api import SimulationContext

    sim = SimulationContext(stage_units_in_meters=1.0)
    sim.initialize_physics()
    sim.play()
    for _ in range(args.settle):
        sim.step(render=False)
    print(f">> simulated {args.settle} steps", flush=True)

app.update()
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
bb = cache.ComputeWorldBound(stage.GetPrimAtPath("/World/Environment")).ComputeAlignedRange()
mn, mx = Gf.Vec3d(bb.GetMin()), Gf.Vec3d(bb.GetMax())
ctr, size = (mn + mx) * 0.5, mx - mn
print(f">> environment bbox {size} m", flush=True)
if not all(math.isfinite(v) and abs(v) < 1e6 for v in size):
    raise SystemExit(f">> ABORT: {args.usd} opened without renderable geometry - nothing to "
                     "frame, and the images would be written over good ones")

if args.only:   # after the bbox: hiding a layer would change it, and the camera along with it
    # we only HIDE: making things visible could reveal the collision geometry,
    # which is hidden on purpose, and besides, visual and collision can be the same prim
    n = 0
    for p in stage.Traverse():
        gs = str(p.GetTypeName()).startswith("ParticleField")
        if (gs and args.only == "mesh") or (p.IsA(UsdGeom.Mesh) and args.only == "splats"):
            UsdGeom.Imageable(p).MakeInvisible()
            n += 1
    print(f">> --only {args.only}: hid {n} prims", flush=True)

radius = max(size[0], size[1]) * 0.9 * args.dist
el = math.radians(args.elev)

p3 = lambda s: tuple(float(v) for v in s.split(","))

if args.path:
    # the trajectory is dense and messy (457 poses): subsample it to --frames and
    # look AHEAD along the recorded viewing direction, not toward a fixed center
    import numpy as _np

    P = _np.loadtxt(args.path)
    if P.ndim == 1:
        P = P[None, :]
    n = args.frames if args.frames > 0 else len(P)
    sel = _np.linspace(0, len(P) - 1, min(n, len(P))).astype(int)
    views = [(f"{i:04d}", tuple(P[k, :3]), tuple(P[k, :3] + 3.0 * P[k, 3:6])) for i, k in enumerate(sel)]
    print(f">> path: {len(views)} poses out of {len(P)} from {args.path}", flush=True)
elif args.pos and args.frames > 0:
    # pan from a fixed spot: the camera stays where it is and rotates in place. This is the
    # view that matters for navigation, because it is what the robot would see at that spot.
    pos = p3(args.pos)
    look0 = p3(args.look) if args.look else (ctr[0], ctr[1], ctr[2])
    dx, dy = look0[0] - pos[0], look0[1] - pos[1]
    rad, a0 = math.hypot(dx, dy) or 1.0, math.atan2(dy, dx)
    views = [(f"{i:04d}",
              pos,
              (pos[0] + rad * math.cos(a0 + 2 * math.pi * i / args.frames),
               pos[1] + rad * math.sin(a0 + 2 * math.pi * i / args.frames),
               look0[2]))
             for i in range(args.frames)]
elif args.frames > 0:
    views = [(f"{i:04d}",
              (ctr[0] + radius * math.cos(el) * math.cos(2 * math.pi * i / args.frames),
               ctr[1] + radius * math.cos(el) * math.sin(2 * math.pi * i / args.frames),
               ctr[2] + size[2] * 0.55 + radius * math.sin(el)),
              (ctr[0], ctr[1], ctr[2]))
             for i in range(args.frames)]
elif args.pos:
    # fixed camera: the orbit depends on the bbox, which changes with --only, and two images
    # framed differently prove nothing about alignment
    views = [("fixed", p3(args.pos), p3(args.look) if args.look else (ctr[0], ctr[1], ctr[2]))]
else:
    views = []
    for ang in (float(a) for a in args.angles.split(",")):
        a = math.radians(ang)
        # azimuth + elevation: elev 0 = at scene height, 90 = straight down from above
        views.append((f"{int(ang)}deg",
                      (ctr[0] + radius * math.cos(el) * math.cos(a),
                       ctr[1] + radius * math.cos(el) * math.sin(a),
                       ctr[2] + size[2] * 0.55 + radius * math.sin(el)),
                      (ctr[0], ctr[1], ctr[2])))

for label, pos, look in views:
    cam = rep.create.camera(position=pos, look_at=look, focal_length=args.focal)
    rp = rep.create.render_product(cam, (W, H))
    writer = rep.WriterRegistry.get("BasicWriter")
    sub = os.path.join(args.out, f"_{args.tag}_{label}")
    writer.initialize(output_dir=sub, rgb=True)
    writer.attach([rp])
    for _ in range(30):
        app.update()
    rep.orchestrator.step(rt_subframes=24)
    rep.orchestrator.wait_until_complete()
    writer.detach()
    rp.destroy()
    src = os.path.join(sub, "rgb_0000.png")
    dst = os.path.join(args.out, f"{args.tag}_{label}.png")
    if os.path.exists(src):
        os.replace(src, dst)
    shutil.rmtree(sub, ignore_errors=True)
    print(f">> {dst}", flush=True)

if args.video and args.frames > 0:
    # ffmpeg is not on PATH: use the one bundled with imageio_ffmpeg
    # in the genesis env, the same one used to assemble the project's other videos
    import glob as _glob
    exe = shutil.which("ffmpeg") or next(iter(sorted(_glob.glob(
        os.path.expanduser("~/miniconda3/envs/*/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-*")))), None)
    if not exe:
        print(">> ffmpeg not found: the PNGs are there, the video is not", flush=True)
    else:
        mp4 = os.path.join(args.out, f"{args.tag}.mp4")
        cmd = [exe, "-y", "-loglevel", "error", "-framerate", str(args.fps),
               "-i", os.path.join(args.out, f"{args.tag}_%04d.png"),
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", mp4]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            for f in sorted(glob.glob(os.path.join(args.out, f"{args.tag}_[0-9][0-9][0-9][0-9].png"))):
                os.remove(f)
            print(f">> {mp4}  ({args.frames} frames at {args.fps} fps)", flush=True)
        else:
            print(f">> ffmpeg failed, the PNGs are kept: {r.stderr.strip()[:200]}", flush=True)

print(">> DONE", flush=True)
app.close()
