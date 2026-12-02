#!/bin/bash
# ENVIRONMENT — a hall, a workshop, a corridor walked through.
#
# What this case implies:
#  - SEQUENTIAL matching + loop detection: over a long path two frames at opposite
#    ends share nothing, and exhaustive grows with the square of the image count
#    (1281 images = 819,840 pairs, roughly six hours).
#  - no cropping to a subject: the environment IS the subject.
#  - produces the floor plan, which is what navigation actually needs.
#
# Deliverables, in output/<scene>/:
#   1_mesh/       the cleaned mesh: metric, +Z up, continuous floor at z=0
#   2_gaussians/  only with --gaussians: the INRIA 3DGS at its final iteration (COLMAP frame)
#   3_overlay/    only with --gaussians: that 3DGS on the mesh frame, beside the mesh, + previews
#   4_urdf/       URDF + MJCF package, convex collision
#   5_isaac_usd/  Isaac Sim stage: the mesh for camera, lidar and PhysX (+ gaussians with --gaussians)
# Intermediate work (colmap/, recon/, gs_inria/, nav maps, logs) stays beside them.
#
# Usage: bash pipelines/environment.sh <scene> [keyframes_dir] [--robot-height 1.30]
#          [--robot-radius 0.30] [--margin 4.0] [--orbit] [--skip-colmap | --post-only] [--no-isaac] [--gaussians]
#          [--matcher auto|exhaustive|sequential] [--max-images 600] [--mesh-config NAME]
#          [--depth-order] [--iterations 30000] [--gpu 0]
set -o pipefail
source "$(dirname "$0")/common.sh"

SCENE="$1"; KF="$2"; shift 2 2>/dev/null || shift $#
ROBOT_H=1.30          # robot height: above this, geometry is not an obstacle
ROBOT_R=0.30          # robot radius: safety margin around obstacles
CELL=0.05
MARGIN=4.0            # metres around the walked path to keep
CEILING_CUT=2.6       # drop the ceiling: useless to a robot, and it hides the room
FLOOR_CLEAR=0.08      # drop the shreds left near the ground once the plane is the floor
OBSERVED_BAND=0.12    # coverage is where FLOOR was reconstructed, not where anything was
while [ $# -gt 0 ]; do case "$1" in
  --robot-height) ROBOT_H="$2"; shift 2;; --robot-radius) ROBOT_R="$2"; shift 2;;
  --cell) CELL="$2"; shift 2;; --margin) MARGIN="$2"; shift 2;;
  # a workspace walked around, not a space walked through: keep what the loop encloses
  # and only a strip outside it (--margin then defaults to 0.8)
  --orbit) ORBIT=1; shift;;
  --ceiling-cut) CEILING_CUT="$2"; shift 2;; --floor-clear) FLOOR_CLEAR="$2"; shift 2;;
  --observed-band) OBSERVED_BAND="$2"; shift 2;;
  --skip-colmap) SKIP_COLMAP=1; shift;;
  # everything after the mesh, for a reconstruction produced elsewhere - hybrid.sh
  # ends at the mesh, and retraining it just to crop and export would be absurd
  --post-only) SKIP_COLMAP=1; POST_ONLY=1; shift;;
  --matcher) MATCHER="$2"; shift 2;;
  --max-images) PL_MAX_IMAGES="$2"; shift 2;;
  --sift-default) PL_SIFT_DEFAULT=1; shift;;
  --mesh-config) PL_MESH_CONFIG="$2"; shift 2;;
  --depth-order) PL_DEPTH_ORDER=1; shift;;
  --no-isaac) NO_ISAAC=1; shift;;
  --gaussians) GAUSS=1; shift;;          # 3DGS on top of the mesh: off since 2026-10-16
  --gpu) export PL_GPU="$2"; shift 2;;   # exported: isaac_scene.sh and splat_inria.sh read it
  --iterations) GS_ITER="$2"; shift 2;;
  *) shift;; esac; done

[ "$ORBIT" = 1 ] && [ "$MARGIN" = 4.0 ] && MARGIN=0.8
pl_init "$SCENE" "$KF"
if [ "$SKIP_COLMAP" = 1 ]; then
  pl_log "=== skipping COLMAP stages (--skip-colmap): reusing $DS/sparse/0 ==="
  [ -f "$DS/sparse_txt/images.txt" ] || pl_fail "no COLMAP model to reuse in $DS"
  [ "$POST_ONLY" = 1 ] && { [ -f "$OUT/mesh_learnable_sdf.ply" ] || \
    pl_fail "--post-only needs a mesh at $OUT/mesh_learnable_sdf.ply"; \
    pl_log "=== --post-only: reusing the mesh, no training ==="; }
else
pl_features
pl_seed_intrinsics
# Exhaustive is quadratic but catches loop closures that sequential misses; below
# ~600 images the cost is minutes, so it wins on any space small enough to loop
# around. Above that it becomes hours and sequential + loop detection is the answer.
case "${MATCHER:-auto}" in
  exhaustive) pl_match_exhaustive ;;
  sequential) pl_match_sequential ;;
  *) if [ "$NIMG" -le 600 ]; then
       pl_log "  $NIMG images: exhaustive (cheap at this size, catches loop closures)"
       pl_match_exhaustive
     else pl_match_sequential; fi ;;
esac
pl_sfm
pl_bundle_adjust
fi
[ "$POST_ONLY" = 1 ] || pl_reconstruct

pl_log "=== cropping to the walked area (margin ${MARGIN}m${ORBIT:+, orbit}) ==="
$PL_PYLR "$PL_T/tools/geometry/crop_environment.py" "$OUT/mesh_learnable_sdf.ply" "$OUTROOT/environment.ply" \
  --sparse "$DS/sparse_txt" --kf "$IN" --margin "$MARGIN" ${ORBIT:+--orbit} \
  --frame-out "$OUTROOT/environment_frame.json" 2>&1 | tee -a "$LOG" | grep -a "crop\]" || pl_fail "crop"

pl_log "=== laying a continuous floor plane under the environment ==="
$PL_PYLR "$PL_T/tools/geometry/fill_floor.py" "$OUTROOT/environment.ply" "$OUTROOT/environment_floor.ply" \
  --solid --replace-floor --extent all --ceiling-cut "$CEILING_CUT" \
  --floor-clear "$FLOOR_CLEAR" 2>&1 | tee -a "$LOG" | grep -a "floor\]" || pl_fail "floor fill"

# Hand-picked regions to drop, written once for the scene: whatever the crop's margin took
# in that is in the way. Applied on every run, so a rerun does not bring them back.
if [ -f "$OUTROOT/remove_regions.json" ]; then
  pl_log "=== removing the regions in remove_regions.json ==="
  $PL_PYLR "$PL_T/tools/geometry/remove_regions.py" "$OUTROOT/environment_floor.ply" \
    "$OUTROOT/environment_floor.ply" "$OUTROOT/remove_regions.json" 2>&1 | tee -a "$LOG" \
    | grep -a "regions\]" || pl_fail "region removal"
fi

pl_log "=== navigable map (robot ${ROBOT_H}m tall, radius ${ROBOT_R}m) ==="
$PL_PYLR "$PL_T/tools/navigation/nav_map.py" "$OUTROOT/environment_floor.ply" "$OUTROOT/nav_map.png" \
  --cell "$CELL" --robot-height "$ROBOT_H" --robot-radius "$ROBOT_R" \
  --npz "$OUTROOT/nav_grid.npz" 2>&1 | tee -a "$LOG" | grep -a ">>" || pl_fail "nav map"

pl_log "=== collider and simulator package ==="
# The height field is the collider: exact on the floor, and with no volume to inflate
# into the corridors the robot has to drive along. The convex decomposition is written
# alongside it, since that is what an object-level or manipulation task wants instead.
$PL_PYLR "$PL_T/tools/navigation/export_heightfield.py" "$OUTROOT/environment_floor.ply" \
  "$OUTROOT/heightfield.npz" --cell "$CELL" 2>&1 | tee -a "$LOG" | grep -a "hfield\]" \
  || pl_fail "height field"
$PL_PYLR "$PL_T/tools/export/export_sim.py" "$OUTROOT/environment_floor.ply" \
  "$OUTROOT/4_urdf" 2>&1 | tee -a "$LOG" | grep -a "sim\]" || pl_fail "simulator package"

pl_log "=== walkable map ==="
$PL_PYLR "$PL_T/tools/navigation/walkable_map.py" "$OUTROOT/environment_floor.ply" \
  "$OUTROOT/walkable" --cell "$CELL" --robot-height "$ROBOT_H" \
  --robot-radius "$ROBOT_R" --observed-from "$OUTROOT/environment.ply" \
  --observed-band "$OBSERVED_BAND" \
  --npz "$OUTROOT/walkable.npz" 2>&1 | tee -a "$LOG" | grep -aE "m2|->" || pl_fail "walkable map"

pl_log "=== 1_mesh: cleaned mesh, floor at z=0 ==="
pl_deliver "$OUTROOT/environment_floor.ply" "$OUTROOT/1_mesh/mesh.ply"
# A lighter copy for viewers. Written with trimesh, NOT open3d: o3d's .glb writer produces
# files every other reader reports as corrupt on meshes this size, with no error here.
$PL_PYLR - "$OUTROOT" >> "$LOG" 2>&1 <<'PY' || pl_log "  !! mesh.glb not written (see log)"
import open3d as o3d, trimesh, numpy as np, sys
r=sys.argv[1]; m=o3d.io.read_triangle_mesh(f"{r}/environment_floor.ply")
w=m.simplify_vertex_clustering(0.020, o3d.geometry.SimplificationContraction.Average)
for f in (w.remove_degenerate_triangles,w.remove_duplicated_triangles,
          w.remove_duplicated_vertices,w.remove_unreferenced_vertices): f()
trimesh.Trimesh(np.asarray(w.vertices), np.asarray(w.triangles),
                vertex_colors=np.asarray(w.vertex_colors)).export(f"{r}/1_mesh/mesh.glb")
PY

# The URDF package is collision only. The Isaac stage of this same mesh is isaac_scene.sh:
# deliverable 5, and 2 and 3 with --gaussians.
if [ "$NO_ISAAC" != 1 ]; then
  pl_log "=== Isaac scene${GAUSS:+ + 3DGS} (log: isaac_scene.log) ==="
  bash "$PL_T/pipelines/isaac_scene.sh" "$SCENE" "$IN" --mesh "$OUTROOT/environment_floor.ply" \
    ${GAUSS:+--gaussians} ${GS_ITER:+--iterations "$GS_ITER"} 2>&1 | grep -aE "^\[..:..:..\]" | tee -a "$LOG" \
    | grep -aq "FAILED" && pl_fail "Isaac scene"
fi

pl_log "########## DONE ##########"
pl_log "  1 mesh        : $OUTROOT/1_mesh/mesh.ply  (+ mesh.glb)"
[ "$NO_ISAAC" = 1 ] || [ "$GAUSS" != 1 ] || {
pl_log "  2 gaussians   : $OUTROOT/2_gaussians/point_cloud.ply"
pl_log "  3 overlay     : $OUTROOT/3_overlay/"
}
pl_log "  4 URDF / MJCF : $OUTROOT/4_urdf/environment.urdf  and scene.xml"
[ "$NO_ISAAC" = 1 ] || pl_log "  5 Isaac USD   : $OUTROOT/5_isaac_usd/scene.usd"
pl_log "  navigation    : nav_map.png, nav_grid.npz, walkable.png, heightfield.npz"
