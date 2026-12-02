# Pipeline notes — why each step is the way it is

The [README](../../README.md) says how to run the pipelines. This page records *why* they
are built the way they are: each choice below exists because something went wrong
once, and the numbers are the measurements that settled it.

The pipeline that fits a capture is decided by **what was captured and what it is
for**, not by which site it came from:

| | `object.sh` | `environment.sh` (and `hybrid.sh`) |
|---|---|---|
| Capture | close orbit around one subject | walkthrough of a space |
| Matching | exhaustive | exhaustive up to 600 images, then sequential + loop detection |
| Output | isolated subject mesh, URDF/MJCF | full environment, URDF/MJCF, Isaac USD, **floor plan** |
| Leads to | articulated URDF (parts + joints) | static collider for navigation |

## Why the two differ

**Matching.** A closed orbit returns to where it started, and sequential matching does
not see that loop closure — 93 of 222 images registered on one orbit versus 222 of 222
with exhaustive. A walkthrough is the opposite case: two frames at opposite ends of a
387 m path share nothing, and exhaustive matching grows with the square of the image
count (1281 images = 819,840 pairs, roughly six hours) to compare them for nothing.

**Cropping.** Orbiting a machine also reconstructs the hall around it, which is noise
for that purpose. Walking a hall reconstructs the hall, which *is* the purpose.

It takes two cuts, because distance does not separate them: the hall surrounds the
subject at every radius. `tools/geometry/crop_object.py` cuts a cylinder around the point the optical
axes converge on, and `tools/geometry/isolate_subject.py` then keeps only the column of space the
subject's own footprint occupies — read over the whole height, from just above the floor
to below the roof, so that what the machine rests on and reaches out with is counted as
the machine. On the Brembo scan the cylinder alone left 100 m² of surface, of which the
machine was 33.

Both cuts stand on knowing where the floor is, and the camera height does not know it.
`crop_object.py` used to place the floor 1.35 m below the median camera centre — how
high a phone is held — and shave everything below. On the Brembo scan that plane landed
40 cm too high and took the base of the machine with it: the enclosure survived and the
plinth it stands on did not, so the machine came out floating and a fifth shorter than
it is. The floor is now read off the subject instead — descend its own column in slabs
and stop where the machine stops — because the floor cannot be asked directly:
featureless concrete reconstructs as a dish a metre deep, and any rule that looked for
the lowest surface would follow that dish down.

Even with the floor found correctly, the seam where the machine meets it is often
missing outright rather than merely cropped: no camera position in a handheld orbit
looks straight down into that seam, so there is no surface to keep there — a hole,
not a cut. On the Brembo scan it was a ragged 0.4 m opening under the middle of the
machine, and `open3d`'s `fill_holes()` could not close it at any radius up to 1.5 m —
the boundary was not a simple loop. `isolate_subject.py` does not try to close the
hole's actual shape: it plates the whole footprint at the floor instead, coloured from
the subject's own lowest band. Real geometry sits on top of the plate wherever the scan
has any, so it is invisible there; where the scan has nothing, the plate is what you
see instead of the void.

That plate took three attempts to actually work, each failure invisible until the
export was checked, not when it was built:
  - the same occlusion that leaves the hole in the mesh also starves the 2D footprint
    test of surface at that exact spot, notching it inward - so the first plate, cut
    to the raw footprint, had a hole of its own sized to match. Closing the *chosen*
    patch by a few more cells (after picking, not before - beforehand it reached the
    unrelated clutter 0.18 m away and pulled it in) recovers the notch.
  - the plate's grid coordinates were swapped (x for y), which nothing at the isolate
    step catches - a roughly-square footprint transposes into something that still
    looks plausible on its own. It only showed as a hole once laid over the real mesh.
  - built as one quad per grid cell instead of a welded sheet, it looked solid at this
    stage and then lost pieces to `export_sim.py`'s quadric decimation, which saw
    thousands of disconnected scraps rather than one surface and was free to thin any
    of them to nothing - including, this time, the one sitting exactly over the hole
    it existed to cover.

Even a correct plate is not the same as a correct wall. Straight down, the plate is
the first surface any ray meets - but real geometry does not end flush with it, it
ends wherever the scan happened to stop, usually several centimetres above. From any
angle but directly overhead - which is how a person actually orbits a model in a
viewer to check whether it sits on the floor - that gap between the real mesh's
ragged edge and the plate below it is a visible crevice, invisible to a straight-down
check and still reported as a hole. `isolate_subject.py` now stands a short wall
(`--skirt-height`, default 0.20 m) on the plate's own outline for exactly this reason.

None of that touches the rest of the machine. A CNC's control window, its cable
glands, its mount brackets are the low-texture or steeply-angled surfaces a photo
reconstruction loses everywhere, not just at the floor - and unlike the floor seam
these are simple loops, so `fill_holes()` closes them outright once given a sane
radius (`--fill-holes`, default 0.4 m - comfortably under the crop's own cuts, which
are metres across). It is not unconditionally safe: on the Brembo scan one difficult
loop came back with a vertex at a coordinate around 10¹³ m, an open3d bug in the
ear-clipping itself, thirteen triangles out of 2.6 million. Anything that far from
the scene is never the subject, whatever put it there, so faces with a coordinate
past 50 m are dropped after the fill rather than trusted.

**What comes after.** An object may need to articulate — parts, joints, masses, all
authored by hand on top of the mesh. An environment needs none of that: one static body
the robot cannot move but can collide with.

**The .glb was never actually loading.** `export_sim.py` and `object.sh` both wrote
`visual.glb` with `open3d.io.write_triangle_mesh`, and on a mesh this size that writer
produces a file that reports itself corrupt to every other reader - assimp: "buffer
view ... out of range" - with no error at write time, only wherever the file is next
opened. Every `.glb` this pipeline had ever written was affected, back to the first
Brembo export. Both now build the glb with `trimesh` instead, which does not have the
bug and was already a dependency for the collision pieces. If a `.glb` from before this
fix does not load, that is why - regenerate it, the `.obj` next to it was fine.

## What both do, and why

Everything else is shared in `common.sh`, and each step is there because of something
that went wrong once:

- **PINHOLE, one shared camera.** Polycam images are already undistorted; forcing
  `OPENCV` makes COLMAP estimate distortion that is not there and SfM fragments —
  56 of 264 images registered, against 264 of 264 with PINHOLE.
- **Intrinsics seeded from the ARKit JSONs.** COLMAP otherwise starts from its default
  guess of 1.2 × the longer side, which on these captures is off by about 58%.
- **Best SfM group only.** Large scenes can break into islands; the run aborts below 50
  registered images rather than reconstructing a fragment.
- **Bundle adjustment with the focal length fixed.** It cuts reprojection error
  substantially (1.383 → 0.899 px on one scene) without folding the scene. Freeing the
  focal length instead rescales everything by about 20% and costs the metric scale that
  ARKit provides — the thing that makes the output usable as a collider.
- **Depth-order and decoupled appearance.** Chosen by comparing three reconstructions of
  the same scene: the monocular depth prior fixes textureless surfaces, and the
  exposure-aware loss stops the model explaining lighting changes with geometry. That
  variant used 2.7M faces where the baseline used 4.7M, kept 94% of its geometry inside
  the subject where a competing method kept 57%, and looked cleaner.

## Adding a third shape

If a capture fits neither — a long conveyor, a facade, a turntable rig — copy the closer
of the two and change only the steps that differ. The steps in `common.sh` are meant to
be composed, not edited per scene.
