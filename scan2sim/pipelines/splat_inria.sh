#!/bin/bash
# SPLAT INRIA — a second, photometric-only 3DGS on a COLMAP model MILo has already solved.
#
# MILo trains its Gaussians as a means to a mesh, with the 'fast' preset: 18k iterations
# and densification switched off at 3k. Good enough to carve a surface, not to look at -
# one reference model sat at PSNR 21.5. The original INRIA trainer does
# nothing but appearance, densifies until 15k and runs to 30k, and on the SAME sparse
# model it lands in the SAME frame: export_isaac_nurec.py --from-capture aligns it to the
# MILo mesh with no extra registration. So the mesh stays what the lidar and PhysX see,
# and this replaces only what the camera sees.
#
# Usage: bash pipelines/splat_inria.sh <scene> [--iterations 30000] [--gpu 0] [--res 1]
#   reads  output/<scene>/colmap/{images,sparse/0}
#   writes output/<scene>/gs_inria/point_cloud/iteration_<N>/point_cloud.ply
set -o pipefail
source "$(dirname "$0")/common.sh"
SCENE="$1"; shift 1 2>/dev/null || shift $#
ITER=30000; GPU="${PL_GPU:-0}"; RES=1
while [ $# -gt 0 ]; do case "$1" in --iterations) ITER="$2"; shift 2;;
  --gpu) GPU="$2"; shift 2;; --res) RES="$2"; shift 2;; *) shift;; esac; done

DS="$SCAN2SIM_ROOT/output/$SCENE/colmap"
OUT="$SCAN2SIM_ROOT/output/$SCENE/gs_inria"
LOG="$SCAN2SIM_ROOT/output/$SCENE/splat_inria.log"
[ -f "$DS/sparse/0/images.bin" ] || pl_fail "no COLMAP model in $DS"
[ -f "$GS_REPO/train.py" ]      || pl_fail "INRIA repo missing: $GS_REPO"
# rotate, as pl_init does: a failed attempt's traceback must not sit under a good run's log
[ -s "$LOG" ] && mv "$LOG" "$LOG.$(date +%Y%m%d-%H%M%S)"
: > "$LOG"
pl_log "########## splat_inria $SCENE — $(ls "$DS/images" | wc -l) images, $ITER iterations, GPU$GPU ##########"

# The hybrid capture registers its images as anchor/<ts>.jpg and detail/photo_N.jpg, but
# the undistorted files sit flat in images/. MILo matches on the basename; the INRIA
# loader joins the recorded name to images/ and stops at the first missing file. A
# symlink from each recorded subfolder back to images/ itself makes both spellings
# resolve to the same file, with nothing copied.
for sub in $(grep -v "^#" "$DS/sparse_txt/images.txt" | awk 'NR%2==1{print $10}' | xargs -n1 dirname | sort -u); do
  [ "$sub" = "." ] && continue
  [ -e "$DS/images/$sub" ] || { ln -s . "$DS/images/$sub" && pl_log "  images/$sub -> images/ (symlink)"; }
done

source "$CONDA_ROOT/etc/profile.d/conda.sh"; conda activate "$ENV_3DGS" || pl_fail "env $ENV_3DGS (optional, install it with: bash setup_env.sh 3dgs)"
pl_wait_gpu "$GPU" 12000
export CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# -r 1 keeps the images at full size: the trainer would otherwise shrink anything wider
# than 1600 px, and the detail photos are the whole point of the hybrid capture.
# --data_device cpu: 457 images at 1500 px do not fit on the GPU next to the model.
( cd "$GS_REPO" && python train.py -s "$DS" -m "$OUT" -r "$RES" --data_device cpu \
    --iterations "$ITER" --save_iterations 7000 15000 "$ITER" --test_iterations 7000 15000 "$ITER" \
    >> "$LOG" 2>&1 ) || pl_fail "training (see $LOG)"
PLY="$OUT/point_cloud/iteration_$ITER/point_cloud.ply"
[ -f "$PLY" ] || pl_fail "no point cloud at iteration $ITER"
pl_log "  -> $PLY ($(du -h "$PLY" | cut -f1))"
grep -aoE "\[ITER $ITER\] Evaluating train: L1 [0-9.]+ PSNR [0-9.]+" "$LOG" | tail -1 | sed 's/^/  /'
pl_log "next: bash pipelines/isaac_scene.sh $SCENE  (packages it for Isaac Sim)"
