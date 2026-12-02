#!/bin/bash
# ISAAC SCENE — the environment as Isaac Sim sees it: the mesh, for the camera, the lidar
# and PhysX, in the same metric frame as the URDF/MJCF package of 4_urdf/.
#
# Since 2026-10-16 that is all it builds by default. Until then a photometric 3DGS, trained
# by splat_inria.sh on the COLMAP model the mesh came from, was stacked on top of the mesh
# for the camera; it was a second, semi-transparent skin the robot work did not need, and
# half an hour of GPU per scene. --gaussians brings it back exactly as it was:
#   writes 2_gaussians/ (the trained 3DGS) and 3_overlay/ (3DGS in the mesh frame + the mesh
#   + preview renders), and 5_isaac_usd/ gets splats.usd as well.
#
# --object is the same thing for a subject isolated by object.sh. Its frame is not rebuilt
# from the capture but read from object_frame.json, the one the mesh was actually moved
# into; with --gaussians they are cut to within --keep metres of its surface and above the
# floor, since anything left around it travels with it into every scene it is placed in; and
# 5_isaac_usd/ also gets asset.usd, the object alone, to reference from other stages.
#
# Usage: bash pipelines/isaac_scene.sh <scene> [keyframes_dir]
#          [--mesh output/<scene>/environment_floor.ply] [--gpu 0] [--no-preview]
#          [--gaussians [--iterations 30000] [--retrain]]
#          [--object [--keep 0.08] [--min-z 0.02]]
#   writes output/<scene>/5_isaac_usd/  {scene,mesh}.usd + README.txt (+ asset.usd)
#                                       (+ splats.usd, 2_gaussians/, 3_overlay/ with --gaussians)
set -o pipefail
source "$(dirname "$0")/common.sh"

SCENE="$1"; KF="$2"; shift 2 2>/dev/null || shift $#
case "$KF" in --*) set -- "$KF" "$@"; KF="";; esac
ITER=30000; GPU="${PL_GPU:-0}"; PREVIEW=1; KEEP=0.08; MINZ=0.02; GAUSS="${PL_GAUSSIANS:-0}"
while [ $# -gt 0 ]; do case "$1" in --mesh) MESH="$2"; shift 2;;
  --object) OBJECT=1; shift;; --keep) KEEP="$2"; shift 2;; --min-z) MINZ="$2"; shift 2;;
  --iterations) ITER="$2"; shift 2;; --gpu) GPU="$2"; shift 2;; --gaussians) GAUSS=1; shift;;
  --retrain) RETRAIN=1; shift;; --no-preview) PREVIEW=0; shift;; *) shift;; esac; done

[ -n "$SCENE" ] || { echo "usage: isaac_scene.sh <scene> [keyframes_dir]"; exit 1; }
OUTROOT="$PL_T/output/$SCENE"; DS="$OUTROOT/colmap"; LOG="$OUTROOT/isaac_scene.log"
USD="$OUTROOT/5_isaac_usd"; OVL="$OUTROOT/3_overlay"
FRAME="$OUTROOT/object_frame.json"
if [ "$OBJECT" = 1 ]; then MESH="${MESH:-$OUTROOT/object.ply}"; else MESH="${MESH:-$OUTROOT/environment_floor.ply}"; fi
GS="$OUTROOT/gs_inria/point_cloud/iteration_$ITER/point_cloud.ply"
mkdir -p "$OUTROOT"
[ -s "$LOG" ] && mv "$LOG" "$LOG.$(date +%Y%m%d-%H%M%S)"
: > "$LOG"
if [ -z "$KF" ]; then       # the keyframes the scene was run on, as pipeline.log recorded them
  KF=$(grep -aoE "images from [^ ]+ #" "$OUTROOT/pipeline.log" 2>/dev/null | head -1 | awk '{print $3}')
  [ -n "$KF" ] && [ "${KF:0:1}" != / ] && KF="$PL_T/$KF"
fi
if [ "$OBJECT" = 1 ]; then
  [ -f "$FRAME" ]                 || pl_fail "no $FRAME: rerun object.sh --post-only to write it"
else
  [ -d "$KF/cameras" ]            || pl_fail "no keyframes with cameras/ (got '$KF'): pass it as 2nd argument"
fi
[ -f "$DS/sparse_txt/images.txt" ] || pl_fail "no COLMAP model in $DS"
[ -f "$MESH" ]                    || pl_fail "no mesh at $MESH"
[ -x "$ISAAC_PY" ]                || pl_fail "Isaac Sim interpreter missing: $ISAAC_PY (set ISAAC_DIR)"
pl_log "########## isaac scene $SCENE ##########"

GS_ARGS=()
if [ "$GAUSS" = 1 ]; then
  # The gaussians are what costs: half an hour of GPU. Reuse them unless asked not to.
  if [ -f "$GS" ] && [ "$RETRAIN" != 1 ]; then
    pl_log "=== 3DGS: reusing $GS ==="
  else
    pl_log "=== 3DGS: training INRIA $ITER iterations on GPU$GPU (log: splat_inria.log) ==="
    bash "$PL_T/pipelines/splat_inria.sh" "$SCENE" --iterations "$ITER" --gpu "$GPU" >> "$LOG" 2>&1 \
      || pl_fail "3DGS training (see $OUTROOT/splat_inria.log)"
    [ -f "$GS" ] || pl_fail "no gaussians at $GS"
  fi
  pl_deliver "$GS" "$OUTROOT/2_gaussians/point_cloud.ply"
  pl_log "  -> 2_gaussians/point_cloud.ply (iteration $ITER)"
  GS_ARGS=(--gs "$GS" --write-ply)
else
  # a folder of gaussians left by an older run would pass for part of this one
  for d in "$OUTROOT/2_gaussians" "$OVL"; do
    [ -e "$d" ] && { rm -rf "$d"; pl_log "  removed $(basename "$d")/ of an earlier run with gaussians"; }
  done
  pl_log "=== no 3DGS: the stage holds the mesh only (--gaussians to add them) ==="
fi
pl_log "=== USD: ${GS_ARGS:+gaussians + }mesh, collision split for PhysX ==="
rm -rf "$USD"; mkdir -p "$USD"
if [ "$OBJECT" = 1 ]; then
  # 2 cm voxels: at the environment's 15 cm the dilated surface swallows a gap between
  # two parts of the machine whole, and with it whatever was seen through the gap
  FRAME_ARGS=(--frame "$FRAME" --crop shape --keep-dist "$KEEP" --cell 0.02 --min-z "$MINZ" --asset object)
  # object.sh --mass had export_sim write the mass properties: the asset is then a rigid
  # body a robot can pick up, colliding through the same convex pieces as the URDF/MJCF
  if [ -f "$OUTROOT/4_urdf/inertia.json" ]; then
    FRAME_ARGS+=(--rigid-body "$OUTROOT/4_urdf/inertia.json"
                 --convex-dir "$OUTROOT/4_urdf/meshes/collision")
  fi
elif [ -f "$OUTROOT/environment_frame.json" ]; then
  # the frame crop_environment.py actually moved the mesh into, levelled on the floor:
  # rebuilt from the capture it would be the ARKit vertical alone, and the 3DGS would tilt
  FRAME_ARGS=(--frame "$OUTROOT/environment_frame.json")
else
  FRAME_ARGS=(--from-capture "$DS/sparse_txt" --kf "$KF")
fi
"$ISAAC_PY" "$PL_T/tools/isaac/export_isaac_nurec.py" \
  "${GS_ARGS[@]}" --mesh "$MESH" "${FRAME_ARGS[@]}" --out "$USD" >> "$LOG" 2>&1 || pl_fail "USD export (see $LOG)"
[ -f "$USD/scene.usd" ] || pl_fail "export ended without $USD/scene.usd"
grep -aE "^\[(frame|crop|phys|sim)\]" "$LOG" | sed 's/^/  /'
if [ "$GAUSS" = 1 ]; then
  # The overlay: the cropped gaussians in the mesh's metric frame, next to the mesh itself,
  # so both open together in any 3DGS viewer (SuperSplat) and should coincide.
  mkdir -p "$OVL"
  mv -f "$USD/splats_zup_m.ply" "$OVL/gaussians_aligned.ply" || pl_fail "aligned gaussians missing"
  pl_deliver "$MESH" "$OVL/mesh.ply"
  pl_log "  -> 3_overlay/gaussians_aligned.ply + mesh.ply"
  PREV="$OVL/preview"; PREV_ARGS=(--nurec --tag overlay)
else
  PREV="$USD/preview"; PREV_ARGS=(--light --tag mesh)
fi
# A preview is a check, not a product: its failure must not throw away a good export.
if [ "$PREVIEW" = 1 ]; then
  pl_log "=== preview render ==="
  "$ISAAC_PY" "$PL_T/tools/isaac/render_isaac_preview.py" \
    --usd "$USD/scene.usd" --out "$PREV" "${PREV_ARGS[@]}" >> "$LOG" 2>&1 \
    && pl_log "  -> ${PREV#$OUTROOT/}/*.png" \
    || pl_log "  !! preview failed (see $LOG) - the scene itself is written"
  # an object is judged by its gaussians alone, all the way round: what the crop left on it
  # and around it is what every scene it goes into will show
  [ "$OBJECT" = 1 ] && [ "$GAUSS" = 1 ] && "$ISAAC_PY" "$PL_T/tools/isaac/render_isaac_preview.py" \
    --usd "$USD/scene.usd" --out "$OVL/preview" --nurec --only splats --tag splats \
    --angles 0,90,180,270 --elev 15 --dist 3.2 --focal 24 >> "$LOG" 2>&1 \
    && pl_log "  -> 3_overlay/preview/splats_*.png"
fi
pl_log "########## DONE ##########"
[ "$GAUSS" = 1 ] && pl_log "  2 gaussians  : $OUTROOT/2_gaussians/point_cloud.ply"
[ "$GAUSS" = 1 ] && pl_log "  3 overlay    : $OVL/"
pl_log "  5 Isaac USD  : $USD/scene.usd"
[ "$OBJECT" = 1 ] && pl_log "  asset        : $USD/asset.usd  (reference it from another stage)"
# isaac-sim.sh needs a display: on a headless server it starts no WebRTC stream and the
# client connects to a black screen. isaac-sim.streaming.sh is the one to use there.
pl_log "  open with    : $ISAAC_DIR/isaac-sim.streaming.sh ${GS_ARGS:+--enable omni.rtx.spg }--/renderer/multiGpu/enabled=false $USD/scene.usd"
pl_log "                 (isaac-sim.sh instead of .streaming.sh only on a machine with a display)"
