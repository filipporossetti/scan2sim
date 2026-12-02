#!/bin/bash
# HYBRID — full-resolution photos anchored to a Polycam scan of the same scene.
#
# The problem this solves: Polycam's keyframes export is fixed at 1024x768, which is
# 1.6x fewer pixels than the datasets that reconstruct well, and resolution is the one
# variable left once feature thresholds are tuned. Plain photos give ten times the
# pixels but no poses, so no metric scale and no vertical.
#
# So both go into ONE COLMAP reconstruction. Exhaustive matching binds them through
# what they see in common — capture order is irrelevant — and the Polycam subset,
# whose ARKit poses are metric and gravity-aligned by construction, hands scale and
# the up axis to the whole joint model, photos included.
#
# The catch is intrinsics: 1024x768 at fx~776 against ~1500 px at another focal
# length. --single_camera would fit one focal to both and get both wrong, so the two
# folders each get their own camera.
#
# Once the mesh exists, the run carries straight on into the post-processing of the
# chosen shape, on this same COLMAP model and mesh - no retraining:
#   --as environment (default)  environment.sh --post-only -> the numbered deliverables
#   --as object                 object.sh --post-only      -> subject mesh + URDF
#   --mesh-only                 stop at the mesh
# Options this script does not know (--robot-height, --no-isaac, --radius, ...) are
# passed through to that second stage.
#
# Usage: bash pipelines/hybrid.sh <scene> <keyframes_dir> <photos_dir>
#          [--width 1500] [--anchors 80] [--skip-colmap] [--as environment|object]
#          [--mesh-only] [--gpu 0] [options of environment.sh / object.sh]
set -o pipefail
source "$(dirname "$0")/common.sh"

SCENE="$1"; KF="$2"; PHOTOS="$3"; shift 3 2>/dev/null || shift $#
WIDTH=1500
ANCHORS=80        # how many Polycam frames to keep as the metric anchor
SHAPE=environment
PASS=()
while [ $# -gt 0 ]; do case "$1" in --width) WIDTH="$2"; shift 2;;
  --anchors) ANCHORS="$2"; shift 2;;
  --skip-colmap) SKIP_COLMAP=1; shift;;
  --as) SHAPE="$2"; shift 2;;
  --mesh-only) MESH_ONLY=1; shift;;
  --gpu) export PL_GPU="$2"; shift 2;;   # exported: the second stage inherits it
  --depth-order) PL_DEPTH_ORDER=1; shift;;
  --mesh-config) PL_MESH_CONFIG="$2"; shift 2;;
  *) PASS+=("$1"); shift;; esac; done
case "$SHAPE" in environment|object) ;; *) echo "--as must be environment or object"; exit 1;; esac

[ -d "$PHOTOS" ] || { echo "usage: hybrid.sh <scene> <keyframes_dir> <photos_dir>"; exit 1; }
pl_init "$SCENE" "$KF"
NPHOTO=$(ls "$PHOTOS" 2>/dev/null | grep -icE "\.(jpg|jpeg|png|heic|heif)$")
[ "$NPHOTO" -ge 20 ] || pl_fail "only $NPHOTO photos in $PHOTOS"
pl_log "  anchor: $NIMG Polycam keyframes | detail: $NPHOTO photos"

if [ "$SKIP_COLMAP" = 1 ]; then
  pl_log "=== skipping COLMAP stages (--skip-colmap) ==="
  [ -f "$DS/sparse_txt/images.txt" ] || pl_fail "no COLMAP model to reuse in $DS"
else
  rm -rf "$DS"; mkdir -p "$DS/input/anchor" "$DS/input/detail" "$DS/images" "$DS/sparse"
  # The anchor set only has to carry scale and the up axis, and eighty frames do that
  # comfortably. Keeping all of them would spend training iterations on 1024x768 images
  # at the expense of the 1500 px ones, which are the whole point of this pipeline.
  local_all=( $(ls "$IN/images"/*.jpg | sort) )
  local_n=${#local_all[@]}
  if [ "$ANCHORS" -gt 0 ] && [ "$local_n" -gt "$ANCHORS" ]; then
    local_step=$(( (local_n + ANCHORS - 1) / ANCHORS ))
    i=0; for f in "${local_all[@]}"; do
      [ $((i % local_step)) -eq 0 ] && cp "$f" "$DS/input/anchor/"
      i=$((i+1)); done
    pl_log "  anchors: $local_n -> $(ls "$DS/input/anchor" | wc -l) (1 every $local_step)"
  else
    cp "$IN/images"/*.jpg "$DS/input/anchor/"
  fi

  # Downscaling is not a loss: it is what the reference datasets ship. It steadies the
  # descriptors, cuts sensor noise, and keeps matching in the minutes rather than hours
  # that 12 Mpx would cost.
  pl_log "=== downscaling $NPHOTO photos to ${WIDTH}px ==="
  $PL_PYLR - "$PHOTOS" "$DS/input/detail" "$WIDTH" >> "$LOG" 2>&1 <<'PY' || pl_fail "downscale"
import sys, glob, os
from PIL import Image
try:                                   # iPhone photos come as HEIC, which Pillow
    import pillow_heif                 # cannot open without this plugin
    pillow_heif.register_heif_opener()
except ImportError:
    pass
src, dst, w = sys.argv[1], sys.argv[2], int(sys.argv[3])
files = sorted(sum([glob.glob(os.path.join(src, e))
                    for e in ("*.jpg","*.JPG","*.jpeg","*.JPEG","*.png","*.PNG",
                              "*.heic","*.HEIC","*.heif","*.HEIF")], []))
sizes = set()
for i, f in enumerate(files):
    im = Image.open(f); im = im.convert("RGB")
    sizes.add(im.size)
    s = w / max(im.size)
    if s < 1:
        im = im.resize((round(im.width*s), round(im.height*s)), Image.LANCZOS)
    im.save(os.path.join(dst, f"photo_{i:05d}.jpg"), quality=92)
print(f"[downscale] {len(files)} photos, source sizes {sorted(sizes)} -> longest side {w}")
PY
  grep -a "\[downscale\]" "$LOG" | tail -1 | sed 's/^/  /' | tee -a "$LOG"
  cp "$DS/input/anchor"/*.jpg "$DS/input/detail"/*.jpg "$DS/images/" 2>/dev/null

  # one camera per folder: the two sets have genuinely different intrinsics
  pl_log "=== feature extraction (one camera per folder) ==="
  local_sift="--SiftExtraction.peak_threshold 0.002 --SiftExtraction.first_octave -2 \
    --SiftExtraction.estimate_affine_shape 1 --SiftExtraction.domain_size_pooling 1"
  [ "$PL_SIFT_DEFAULT" = 1 ] && local_sift=""
  colmap feature_extractor --database_path "$DS/database.db" --image_path "$DS/input" \
    --ImageReader.camera_model PINHOLE --ImageReader.single_camera_per_folder 1 \
    --SiftExtraction.use_gpu 0 $local_sift >> "$LOG" 2>&1 || pl_fail "feature extraction"

  # seed only the anchor camera; the photo camera is left for COLMAP to estimate
  $PL_PYLR - "$DS/database.db" "$IN" >> "$LOG" 2>&1 <<'PY' || pl_fail "seed intrinsics"
import sqlite3, numpy as np, json, glob, sys
db, kf = sys.argv[1], sys.argv[2]
V = np.array([[(d:=json.load(open(f)))["fx"], d["fy"], d["cx"], d["cy"]]
              for f in glob.glob(f"{kf}/cameras/*.json")])
med = np.median(V, axis=0)
c = sqlite3.connect(db)
rows = c.execute("select camera_id, width, height from cameras").fetchall()
anchor = [cid for cid, w, h in rows if (w, h) == (1024, 768)]
if anchor:
    c.execute("update cameras set params=?, prior_focal_length=1 where camera_id=?",
              (med[:4].astype(np.float64).tobytes(), anchor[0]))
    c.commit()
    print(f"[seed] anchor camera {anchor[0]}: fx={med[0]:.1f}")
else:
    print("[seed] no 1024x768 camera found, leaving intrinsics to COLMAP")
PY
  grep -a "\[seed\]" "$LOG" | tail -1 | sed 's/^/  /'

  pl_match_exhaustive
  NIMG=$(ls "$DS/input"/*/*.jpg "$DS/input"/*.jpg 2>/dev/null | wc -l)
  pl_sfm
  # scale and gravity come from the ARKit subset, so the joint model is metric
  pl_bundle_adjust
fi
pl_reconstruct
pl_scale
pl_log "  mesh : $OUT/mesh_learnable_sdf.ply"
pl_log "  scale: $SCALE m/unit (from the Polycam anchor images)"
if [ "$MESH_ONLY" = 1 ]; then
  pl_log "########## DONE (--mesh-only) ##########"
  exit 0
fi

# The second stage opens its own pipeline.log; this one is rotated aside, not lost.
pl_log "=== continuing with $SHAPE.sh --post-only ==="
exec bash "$PL_T/pipelines/$SHAPE.sh" "$SCENE" "$IN" --post-only "${PASS[@]}"
