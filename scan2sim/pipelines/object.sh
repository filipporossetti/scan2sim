#!/bin/bash
# SINGLE OBJECT — close orbit around a machine, a bench, a piece of equipment.
#
# What this case implies:
#  - EXHAUSTIVE matching: an orbit closes on itself and sequential matching misses
#    the loop closure (93/222 registered against 222/222).
#  - crop around the subject: the reconstruction also covers the hall around it,
#    which here is noise. Twice: a cylinder from the camera poses, then the subject's
#    own footprint - a radius is a guess, and the hall surrounds the subject at every
#    distance. Both cuts are measured from the floor, which crop_object.py finds on the
#    subject itself: guessing it from how high the phone was held put it 40 cm too high
#    on the Brembo scan and cut the base off the machine.
#  - leads to an articulated URDF (parts + joints), not to navigation.
#  - is an ASSET, meant to be placed in other scenes: origin at the centre of its footprint,
#    on the floor, sides along X and Y (long side on X). The 3DGS follows it into that frame
#    through object_frame.json, and is cut down to the subject alone.
#
# Deliverables, in output/<scene>/:
#   1_mesh/       the isolated subject: metric, +Z up, floor at z=0 (.ply, light .ply, .glb)
#   2_gaussians/  only with --gaussians: INRIA 3DGS of the whole capture, COLMAP frame
#   3_overlay/    only with --gaussians: the 3DGS cut to the subject, in the mesh frame + previews
#   4_urdf/       static URDF + MJCF of the subject, convex collision - the starting point for
#                 the articulated one (tools/export/build_urdf.py, see docs/pipeline-notes.md)
#   5_isaac_usd/  scene.usd to look at it, asset.usd to reference it into another stage
#
# Usage: bash pipelines/object.sh <scene> [keyframes_dir] [--support floor|table]
#          [--radius 2.5] [--top Z] [--floor-offset -1.35] [--crop-top 3.2] [--crop-bottom 0.02]
#          [--no-refine-floor]
#          [--isolate-args "..."] [--skip-colmap | --post-only] [--no-isaac] [--keep 0.08]
#          [--iterations 30000] [--gpu 0] [--mass KG]
#   --mass KG makes it a DYNAMIC body - free, with that mass and the inertia of its convex
#     pieces, in the URDF, the MJCF and the Isaac asset - so a robot can pick it up. Weigh it:
#     the geometry gives the shape of the mass, not how much there is. Without it: static.
#   --top caps the subject's height, for when it is fused to whatever hangs over it
#   --keep is how far from the mesh surface a gaussian may sit and still belong to the subject
#
# --support says what the subject stands on, and that is the one thing the defaults below
# the mesh cannot guess. On the FLOOR (the default) the floor is looked for 1.35 m under
# the camera and a 2.5 m cylinder is cut around the subject, which is right for a machine.
# Run the same numbers on a bin filmed on a bench and the crop returns the bench, the
# chairs and the room behind them, then isolate_subject calls the whole lot the subject.
# --support table moves the floor up to the bench and shrinks every length to match.
# Anything passed explicitly still wins over the preset.
set -o pipefail
source "$(dirname "$0")/common.sh"

SCENE="$1"; KF="$2"; shift 2 2>/dev/null || shift $#
SUPPORT=floor
RADIUS=
TOP=
FLOOR_OFFSET=        # where the support surface is, relative to the camera centre
CROP_TOP=            # how far above it the cylinder reaches
CROP_BOTTOM=         # how far above it the cylinder starts
NO_REFINE_FLOOR=
ISOLATE_EXTRA=()     # raw arguments appended to isolate_subject.py
while [ $# -gt 0 ]; do case "$1" in --support) SUPPORT="$2"; shift 2;;
  --radius) RADIUS="$2"; shift 2;;
  --top) TOP="$2"; shift 2;;
  --floor-offset) FLOOR_OFFSET="$2"; shift 2;;
  --crop-top) CROP_TOP="$2"; shift 2;;
  --crop-bottom) CROP_BOTTOM="$2"; shift 2;;
  --no-refine-floor) NO_REFINE_FLOOR=1; shift;;
  --isolate-args) read -r -a ISOLATE_EXTRA <<< "$2"; shift 2;;
  --skip-colmap) SKIP_COLMAP=1; shift;;
  --post-only) SKIP_COLMAP=1; POST_ONLY=1; shift;;
  --gpu) export PL_GPU="$2"; shift 2;;   # exported: isaac_scene.sh and splat_inria.sh read it
  --no-isaac) NO_ISAAC=1; shift;;
  --gaussians) GAUSS=1; shift;;          # 3DGS on top of the mesh: off since 2026-10-16
  --keep) GS_KEEP="$2"; shift 2;;
  --mass) MASS="$2"; shift 2;;
  --iterations) GS_ITER="$2"; shift 2;;
  --depth-order) PL_DEPTH_ORDER=1; shift;;
  --mesh-config) PL_MESH_CONFIG="$2"; shift 2;;
  --max-images) PL_MAX_IMAGES="$2"; shift 2;;
  --sift-default) PL_SIFT_DEFAULT=1; shift;;
  *) shift;; esac; done

# --support picks the scale of the whole post-processing, because every default below the
# mesh assumes one. A machine on the floor is metres across and stands under a ceiling; a
# bin on a bench is centimetres across and sits 35 cm under the phone. Same chain, same
# tools, two sets of numbers - and anything given explicitly on the command line wins.
case "$SUPPORT" in
  floor)
    RADIUS="${RADIUS:-2.5}"
    ISOLATE_DEFAULTS=()                       # isolate_subject's own, tuned for machines
    ASSET_ABOVE=0.205                         # just above its 0.20 m floor skirt
    SIM_ARGS=()
    ;;
  table)
    RADIUS="${RADIUS:-0.35}"
    # The support is not the floor, so the floor guess has to move with it: -0.35 m is
    # about where a phone rides when orbiting something small on a bench. Nothing refines
    # it: refine_floor reads the subject from 0.60 m up, and teaching it bench scale did not
    # hold - under the scatola the four cups it stood on kept the gap full, and an object
    # flush on the bench has no gap, so the descent runs through the bench top. The guess
    # is the cut, so check the base and pass --floor-offset when it is off.
    FLOOR_OFFSET="${FLOOR_OFFSET:--0.35}"
    NO_REFINE_FLOOR=1
    CROP_TOP="${CROP_TOP:-0.30}"
    # The floor is the subject's own underside, so the crop cuts right at it: the 2 cm a
    # machine's floor sheet needs are the whole bottom of a bin.
    CROP_BOTTOM="${CROP_BOTTOM:-0.0}"
    # No footprint: the 0.35 m cylinder over a bench already holds the subject alone, and
    # the footprint test cannot see an open bin - its inside holds no surface but a thin
    # bottom, only the ring of walls qualifies, and one gap in the ring cut a quarter of
    # the scatola away. With no footprint there is no floor cap or skirt either, which on
    # something lifted off the bench were a blue plate and a 3 cm wall hanging under it.
    ISOLATE_DEFAULTS=(--no-footprint --fill-holes 0.02)
    ASSET_ABOVE=0.01                          # above whatever of the support grazes the base
    # export_sim swaps everything under 5 cm for an analytic ground plane - on a machine
    # that is the floor cap, on a bin it is its own bottom, and the collision came out
    # with none: whatever went in the bin would fall through it.
    # And the collision is the enclosed volume, not the surface: a surface cut open at the
    # base decomposes into hollow walls a gripper finger pushes straight through.
    SIM_ARGS=(--floor-plane 0 --solid-collision 0.002)
    ;;
  *) echo "--support must be floor or table"; exit 1;;
esac
ISOLATE_ARGS=("${ISOLATE_DEFAULTS[@]}" ${ISOLATE_EXTRA[@]+"${ISOLATE_EXTRA[@]}"})

pl_init "$SCENE" "$KF"
if [ "$SKIP_COLMAP" = 1 ]; then
  pl_log "=== skipping COLMAP stages (--skip-colmap): reusing $DS/sparse/0 ==="
  [ -f "$DS/sparse_txt/images.txt" ] || pl_fail "no COLMAP model to reuse in $DS"
else
pl_features
pl_seed_intrinsics
pl_match_exhaustive
pl_sfm
pl_bundle_adjust
fi
if [ "$POST_ONLY" = 1 ]; then
  [ -f "$OUT/mesh_learnable_sdf.ply" ] || pl_fail "--post-only needs a mesh at $OUT/mesh_learnable_sdf.ply"
  pl_log "=== --post-only: reusing the mesh, no training ==="
else
  pl_reconstruct
fi
pl_scale

pl_log "=== cropping around the subject (on the $SUPPORT, radius ${RADIUS}m) ==="
$PL_PYLR "$PL_T/tools/geometry/crop_object.py" "$OUT/mesh_learnable_sdf.ply" "$OUTROOT/object_crop.ply" \
  --sparse "$DS/sparse_txt" --kf "$IN" --radius "$RADIUS" --frame-out "$OUTROOT/object_frame.json" \
  ${FLOOR_OFFSET:+--floor-offset "$FLOOR_OFFSET"} ${CROP_TOP:+--top "$CROP_TOP"} ${CROP_BOTTOM:+--bottom "$CROP_BOTTOM"} \
  ${NO_REFINE_FLOOR:+--no-refine-floor} \
  >> "$LOG" 2>&1 || pl_fail "crop"

pl_log "=== isolating the subject from the hall it stands in ==="
$PL_PYLR "$PL_T/tools/geometry/isolate_subject.py" "$OUTROOT/object_crop.ply" "$OUTROOT/object.ply" \
  ${TOP:+--top "$TOP"} ${ISOLATE_ARGS[@]+"${ISOLATE_ARGS[@]}"} \
  >> "$LOG" 2>&1 || pl_fail "isolate"

pl_log "=== asset frame: origin at the footprint centre, sides along X and Y ==="
$PL_PYLR "$PL_T/tools/geometry/asset_frame.py" "$OUTROOT/object.ply" --frame "$OUTROOT/object_frame.json" \
  --above "$ASSET_ABOVE" \
  2>&1 | tee -a "$LOG" | grep -a "^\[asset\]" | sed 's/^/  /' || pl_fail "asset frame"
$PL_PYLR - "$OUTROOT" >> "$LOG" 2>&1 <<'PY'
import open3d as o3d, trimesh, numpy as np, sys
r=sys.argv[1]; m=o3d.io.read_triangle_mesh(f"{r}/object.ply")
w=m.simplify_vertex_clustering(0.010, o3d.geometry.SimplificationContraction.Average)
for f in (w.remove_degenerate_triangles,w.remove_duplicated_triangles,
          w.remove_duplicated_vertices,w.remove_unreferenced_vertices): f()
w.compute_vertex_normals()
o3d.io.write_triangle_mesh(f"{r}/object_light.ply", w)   # for Blender
# NOT o3d's own .glb writer: on a mesh this size it miscomputes the index buffer view
# and writes a file every other reader calls corrupt (assimp: "buffer view ... out of
# range"), silently - no error here, only wherever the file is opened next. trimesh's
# writer does not have the bug.
trimesh.Trimesh(np.asarray(w.vertices), np.asarray(w.triangles),
                vertex_colors=np.asarray(w.vertex_colors)).export(f"{r}/object.glb")  # for the viewer
PY

pl_log "=== 1_mesh + 4_urdf ==="
pl_deliver "$OUTROOT/object.ply"       "$OUTROOT/1_mesh/mesh.ply"
pl_deliver "$OUTROOT/object_light.ply" "$OUTROOT/1_mesh/mesh_light.ply"
pl_deliver "$OUTROOT/object.glb"       "$OUTROOT/1_mesh/mesh.glb"
$PL_PYLR "$PL_T/tools/export/export_sim.py" "$OUTROOT/object.ply" "$OUTROOT/4_urdf" --name object \
  ${SIM_ARGS[@]+"${SIM_ARGS[@]}"} ${MASS:+--mass "$MASS"} \
  2>&1 | tee -a "$LOG" | grep -a "sim\]" || pl_fail "simulator package"

# The Isaac asset - deliverable 5; with --gaussians also a 3DGS on the same COLMAP model,
# moved into the asset frame and cut down to the subject - deliverables 2 and 3.
if [ "$NO_ISAAC" != 1 ]; then
  pl_log "=== Isaac asset${GAUSS:+ + 3DGS} (log: isaac_scene.log) ==="
  bash "$PL_T/pipelines/isaac_scene.sh" "$SCENE" "$IN" --object --mesh "$OUTROOT/object.ply" \
    ${GAUSS:+--gaussians} ${GS_KEEP:+--keep "$GS_KEEP"} ${GS_ITER:+--iterations "$GS_ITER"} 2>&1 \
    | grep -aE "^\[..:..:..\]" | tee -a "$LOG" | grep -aq "FAILED" && pl_fail "Isaac asset"
fi

pl_log "########## DONE ##########"
pl_log "  1 mesh        : $OUTROOT/1_mesh/mesh.ply  (before isolation: $OUTROOT/object_crop.ply)"
[ "$NO_ISAAC" = 1 ] || [ "$GAUSS" != 1 ] || {
pl_log "  2 gaussians   : $OUTROOT/2_gaussians/point_cloud.ply"
pl_log "  3 overlay     : $OUTROOT/3_overlay/  (gaussians_aligned.ply: the subject alone)"
}
pl_log "  4 URDF / MJCF : $OUTROOT/4_urdf/object.urdf  and scene.xml  (static)"
[ "$NO_ISAAC" = 1 ] || pl_log "  5 Isaac USD   : $OUTROOT/5_isaac_usd/scene.usd  and asset.usd (to place elsewhere)"
pl_log "  articulated   : segment the parts, then tools/export/build_urdf.py (docs/pipeline-notes.md)"
