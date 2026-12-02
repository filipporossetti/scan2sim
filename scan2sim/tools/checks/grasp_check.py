"""Prove a dynamic object can be handled: it rests, it holds, it can be picked up.

A body with a mass and a free joint loads and falls without complaint whether or not
any of it is right. Wrong inertia shows only when it is tipped, a collision without a
bottom only when something is put in it, too little friction only when it is lifted.
So three tests, each on one of those:

  SETTLE   dropped from 3 cm, it must come to rest upright on the floor - not sink,
           not rock forever, not tip over.
  CONTAIN  a 4 cm cube dropped into it must land on its bottom, not on the floor under
           it and not on something floating inside it.
  GRASP    a two-finger gripper squeezes it across its short side with a limited force
           and lifts it 10 cm. Its centre of mass must go up with the fingers. The pads
           have LESS friction than the object, because MuJoCo takes the larger of the two:
           that way it is the object's own friction that holds it. They also have
           torsional friction (condim 4), which a rubber pad has and a point contact does
           not: without it a pinch a few mm off the centre of mass is a hinge, and the
           scatola swung 18 degrees around the fingers while still being held.

Runs on the scene.xml export_sim.py writes with --mass. The visual mesh is dropped
before compiling: it is never in contact, and MuJoCo would still build a hull of its
2.5 million faces.

With --video the three tests are filmed one after the other into one mp4, offscreen
through EGL. What is seen is what MuJoCo simulates: the convex collision pieces, not the
visual mesh.

Usage:
  python tools/checks/grasp_check.py output/<scene>/4_urdf/scene.xml [--force 15] [--pad-friction 0.3]
      [--video output/<scene>/4_urdf/grasp.mp4]
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")           # headless: no display to open a context on
import mujoco
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("xml")
ap.add_argument("--body", default="object")
ap.add_argument("--force", type=float, default=15.0, help="squeeze per finger, N")
ap.add_argument("--pad-friction", type=float, default=0.3)
ap.add_argument("--lift", type=float, default=0.10, help="metres")
ap.add_argument("--video", default=None, metavar="MP4", help="film the three tests into this file")
ap.add_argument("--fps", type=int, default=30)
a = ap.parse_args()

src = open(a.xml).read()
src = re.sub(r'\s*<mesh name="visual"[^>]*/>', "", src)
src = re.sub(r'\s*<geom type="mesh" mesh="visual"[^>]*/>', "", src)
if "<freejoint" not in src:
    raise SystemExit("[grasp] no freejoint: the body is static - export it with --mass")
meshdir = os.path.join(os.path.dirname(os.path.abspath(a.xml)), "meshes")
src = src.replace('meshdir="meshes"', f'meshdir="{meshdir}"')


def model(extra_world="", extra_actuators=""):
    x = src.replace("  </worldbody>", extra_world + "  </worldbody>")
    if extra_actuators:
        x = x.replace("</mujoco>", f"  <actuator>\n{extra_actuators}  </actuator>\n</mujoco>")
    m = mujoco.MjModel.from_xml_string(x)
    return m, mujoco.MjData(m)


def body_pose(m, d, name):
    b = m.body(name).id
    z_axis = d.xmat[b].reshape(3, 3)[:, 2]
    return d.xpos[b].copy(), np.degrees(np.arccos(np.clip(z_axis[2], -1, 1)))


class Film:
    """Frames of every run() since the last cut(), in one list for the whole check."""

    def __init__(self, fps):
        self.fps, self.frames, self.r = fps, [], None

    def cut(self, m, label):
        if self.r:
            self.r.close()
        self.r, self.label, self.next = mujoco.Renderer(m, 720, 960), label, 0.0
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = (0, 0, 0.07)
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 0.55, 35, -22
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = 1                 # the collision pieces sit in a hidden group

    def shoot(self, d):
        if d.time + 1e-9 < self.next:
            return
        self.next += 1.0 / self.fps
        self.r.update_scene(d, self.cam, self.opt)
        f = np.ascontiguousarray(self.r.render())
        cv2.putText(f, f"{self.label}  t={d.time:.2f}s", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (255, 255, 255), 2, cv2.LINE_AA)
        self.frames.append(f)

    def hold(self, text, seconds=1.0):
        """Freeze the last frame with the verdict written on it."""
        f = self.frames[-1].copy()
        cv2.putText(f, text, (20, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
        self.frames += [f] * int(seconds * self.fps)

    def save(self, mp4):
        self.r.close()
        # ffmpeg is not on PATH: the one bundled with imageio_ffmpeg in one of the conda envs
        exe = shutil.which("ffmpeg") or next(iter(sorted(glob.glob(os.path.join(
            os.environ.get("CONDA_ENVS", "/data/conda_envs"),
            "*/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-*")))), None)
        if not exe:
            raise SystemExit("[grasp] ffmpeg not found: no video")
        h, w, _ = self.frames[0].shape
        r = subprocess.run([exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{w}x{h}", "-r", str(self.fps), "-i", "-", "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", "-crf", "20", mp4],
                           input=np.stack(self.frames).tobytes(), capture_output=True)
        if r.returncode:
            raise SystemExit(f"[grasp] ffmpeg failed: {r.stderr.decode()[:200]}")
        print(f"[grasp] video: {mp4} ({len(self.frames) / self.fps:.1f} s)")


film = None
if a.video:
    import cv2
    film = Film(a.fps)


def run(m, d, seconds, ctrl=None):
    for _ in range(int(seconds / m.opt.timestep)):
        if ctrl:
            ctrl(d, d.time)
        mujoco.mj_step(m, d)
        if film:
            film.shoot(d)


ok = True
m0, _ = model()
b0 = m0.body(a.body).id
com = m0.body_ipos[b0]
print(f"[grasp] {a.body}: {m0.body_mass[b0]:g} kg, centre of mass {np.round(com, 3).tolist()} m, "
      f"{sum(m0.geom_bodyid == b0)} collision pieces")

# --- SETTLE
m, d = model()
jq = m.jnt_qposadr[m.body(a.body).jntadr[0]]
d.qpos[jq + 2] = 0.03
if film:
    film.cut(m, "SETTLE: dropped from 3 cm")
run(m, d, 2.0)
p, tilt = body_pose(m, d, a.body)
v = np.linalg.norm(d.qvel[m.jnt_dofadr[m.body(a.body).jntadr[0]]:][:6])
good = abs(p[2]) < 0.005 and tilt < 2 and v < 0.01
ok &= good
print(f"[grasp] SETTLE  {'ok  ' if good else 'FAIL'} rests at z={p[2]*1000:+.1f} mm, tilted {tilt:.1f} deg, "
      f"speed {v:.4f}")
if film:
    film.hold(f"{'ok' if good else 'FAIL'}: z={p[2]*1000:+.1f} mm, tilted {tilt:.1f} deg")

# --- CONTAIN: where is the bottom? the lowest thing a ray from above the centre meets
ray_geom = np.zeros(1, np.int32)
dist = mujoco.mj_ray(m, d, np.array([com[0], com[1], 0.5]), np.array([0, 0, -1.0]),
                     None, 1, -1, ray_geom)
bottom = 0.5 - dist
cube = (f'    <body name="probe" pos="{com[0]:.4f} {com[1]:.4f} {bottom + 0.15:.4f}">\n'
        f'      <freejoint/><geom type="box" size="0.02 0.02 0.02" mass="0.05" rgba="1 .5 0 1"/>\n'
        f'    </body>\n')
m, d = model(cube)
if film:
    film.cut(m, "CONTAIN: 4 cm cube dropped inside")
run(m, d, 2.0)
pc, _ = body_pose(m, d, "probe")
good = abs(pc[2] - 0.02 - bottom) < 0.006
ok &= good
print(f"[grasp] CONTAIN {'ok  ' if good else 'FAIL'} cube rests at z={pc[2]*1000:.1f} mm, "
      f"expected {(bottom + 0.02)*1000:.1f} (bottom {bottom*1000:.1f} mm + half cube)")
if film:
    film.hold(f"{'ok' if good else 'FAIL'}: cube at {pc[2]*1000:.1f} mm, expected {(bottom + 0.02)*1000:.1f}")

# --- GRASP: fingers along Y, the object's short side once in the asset frame
# Extent from the pieces' vertices placed in the world, NOT from geom_aabb: MuJoCo
# recentres every mesh on its own centroid and keeps the box in that frame, so the
# boxes put the scatola at 9 cm wide and centred on the floor - the fingers started
# inside its walls and flipped it over.
d0 = mujoco.MjData(m0); mujoco.mj_forward(m0, d0)
P = []
for g in np.where(m0.geom_bodyid == b0)[0]:
    k = m0.geom_dataid[g]
    v = m0.mesh_vert[m0.mesh_vertadr[k]:m0.mesh_vertadr[k] + m0.mesh_vertnum[k]]
    P.append(v @ d0.geom_xmat[g].reshape(3, 3).T + d0.geom_xpos[g])
P = np.vstack(P); lo, hi = P.min(0), P.max(0)
open_y = hi[1] + 0.04
gz = 0.5 * (lo[2] + hi[2])
fr = a.pad_friction
gripper = f'''    <body name="hand" pos="{com[0]:.4f} {com[1]:.4f} {gz:.4f}" gravcomp="1">
      <joint name="lift" type="slide" axis="0 0 1" damping="50"/>
      <geom type="box" size="0.01 0.01 0.01" contype="0" conaffinity="0" mass="0.1"/>
      <body name="left" pos="0 0 0" gravcomp="1">
        <joint name="left" type="slide" axis="0 1 0" range="0 {open_y:.3f}" damping="20"/>
        <geom type="box" size="0.03 0.005 0.025" pos="0 0 0" mass="0.05" condim="4" friction="{fr} 0.01 0.0001" rgba=".85 .15 .15 1"/>
      </body>
      <body name="right" pos="0 0 0" gravcomp="1">
        <joint name="right" type="slide" axis="0 -1 0" range="0 {open_y:.3f}" damping="20"/>
        <geom type="box" size="0.03 0.005 0.025" pos="0 0 0" mass="0.05" condim="4" friction="{fr} 0.01 0.0001" rgba=".85 .15 .15 1"/>
      </body>
    </body>
'''
acts = (f'    <position joint="lift" kp="3000" forcerange="-100 100"/>\n'
        f'    <position joint="left" kp="2000" forcerange="-{a.force} {a.force}"/>\n'
        f'    <position joint="right" kp="2000" forcerange="-{a.force} {a.force}"/>\n')
m, d = model(gripper, acts)
d.qpos[m.jnt_qposadr[m.joint("left").id]] = open_y
d.qpos[m.jnt_qposadr[m.joint("right").id]] = open_y
start, _ = body_pose(m, d, a.body)
b = m.body(a.body).id
mujoco.mj_forward(m, d); com0 = d.xipos[b].copy()


def ctrl(d, t):
    close = t > 0.3                                   # settle on the floor first
    d.ctrl[1] = d.ctrl[2] = 0.0 if close else open_y  # aim past the wall: force-limited
    d.ctrl[0] = 0.0 if t < 1.0 else min(a.lift, a.lift * (t - 1.0) / 1.0)


d.ctrl[1] = d.ctrl[2] = open_y
if film:
    film.cut(m, f"GRASP: {a.force:g} N per finger, lift {a.lift*100:g} cm")
run(m, d, 3.5, ctrl)
p, tilt = body_pose(m, d, a.body)
hand = d.qpos[m.jnt_qposadr[m.joint("lift").id]]
rise = d.xipos[b][2] - com0[2]            # the centre of mass, not the origin at its base
good = hand > 0.9 * a.lift and abs(rise - hand) < 0.01 and tilt < 10
ok &= good
print(f"[grasp] GRASP   {'ok  ' if good else 'FAIL'} fingers {a.force:g} N each, pad friction {fr:g}: "
      f"hand up {hand*1000:.0f} mm, centre of mass up {rise*1000:.0f} mm, tilted {tilt:.1f} deg")
if film:
    film.hold(f"{'ok' if good else 'FAIL'}: hand up {hand*1000:.0f} mm, centre of mass up {rise*1000:.0f} mm", 1.5)
    film.save(a.video)
print(f"[grasp] {'handles' if ok else 'DOES NOT handle'}: {a.xml}")
raise SystemExit(0 if ok else 1)
