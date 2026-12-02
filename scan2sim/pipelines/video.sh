#!/bin/bash
# VIDEO — a scene filmed by walking through it, instead of photographed.
#
# The third input shape, beside the other two:
#   environment.sh  Polycam keyframes only      (poses -> metric, but fixed 1024x768)
#   hybrid.sh       Polycam keyframes + photos  (photo resolution, Polycam scale)
#   video.sh        video + Polycam keyframes as the anchor (the anchor is required)
#
# A video buys coverage for free - nobody stops to frame four hundred photos - and pays
# for it in two ways.
#
# First, the frames. At 30 fps the neighbours of a frame are copies of it, and whatever
# was filmed while turning is motion-blurred. Both are poison for COLMAP, so the frames
# are not taken at a fixed step: video_to_frames.py samples candidates, splits them into
# as many windows as the frames wanted, and keeps the sharpest of each window.
#
# Second, and this is why --anchor is REQUIRED here: a plain video carries NO poses. No
# ARKit JSONs means no metric scale and no gravity, and everything downstream of the mesh
# - the floor at z=0, the navigation map, the collider, Isaac - is defined in metres. A
# video on its own can only ever produce a mesh in arbitrary units.
#
# So the same room must also be filmed with Polycam, and that scan passed with --anchor:
# the keyframes join the frames in ONE COLMAP reconstruction, exactly as in hybrid.sh, and
# their ARKit poses hand scale and the up axis to the whole model. The run then carries
# on into environment.sh --post-only and produces the numbered deliverables.
#
# --mesh-only is the one way to run without an anchor, and it stops at the mesh in
# arbitrary units: good for inspecting geometry or comparing reconstruction methods,
# useless for simulation.
#
# Usage: bash pipelines/video.sh <scene> <video|dir_of_videos> [more videos ...]
#          --anchor <keyframes_dir> [--fps 4] [--target 600] [--width 1500]
#          [--anchors 80] [--matcher auto|exhaustive|sequential] [--skip-frames]
#          [--skip-colmap] [--mesh-only] [--as environment|object] [--gpu 0]
#          [--depth-order] [--mesh-config NAME] [options of environment.sh / object.sh]
set -o pipefail
source "$(dirname "$0")/common.sh"

SCENE="$1"; shift 2>/dev/null || true
[ -n "$SCENE" ] || { echo "usage: video.sh <scene> <video|dir> [--anchor <keyframes_dir>]"; exit 1; }

VIDEOS=()
FPS=4; TARGET=600; WIDTH=1500
ANCHORS=80        # how many Polycam frames to keep when --anchor is given
KF=""             # Polycam keyframes: the only source of scale and gravity, so required
SHAPE=environment
PASS=()
while [ $# -gt 0 ]; do case "$1" in
  --anchor) KF="$2"; shift 2;;
  --fps) FPS="$2"; shift 2;;
  --target) TARGET="$2"; shift 2;;
  --width) WIDTH="$2"; shift 2;;
  --anchors) ANCHORS="$2"; shift 2;;
  --matcher) MATCHER="$2"; shift 2;;
  --skip-frames) SKIP_FRAMES=1; shift;;     # reuse the frames already extracted
  --skip-colmap) SKIP_COLMAP=1; shift;;
  --mesh-only) MESH_ONLY=1; shift;;
  --as) SHAPE="$2"; shift 2;;
  --gpu) export PL_GPU="$2"; shift 2;;
  --depth-order) PL_DEPTH_ORDER=1; shift;;
  --mesh-config) PL_MESH_CONFIG="$2"; shift 2;;
  --max-images) PL_MAX_IMAGES="$2"; shift 2;;
  # handed on to environment.sh / object.sh, with its value if it has one: a word that
  # is neither a flag nor a file on disk belongs to the flag, not to the list of videos
  -*) PASS+=("$1")
      if [ $# -gt 1 ] && [[ "$2" != -* ]] && [ ! -e "$2" ]; then PASS+=("$2"); shift; fi
      shift;;
  *) VIDEOS+=("$1"); shift;; esac; done
case "$SHAPE" in environment|object) ;; *) echo "--as must be environment or object"; exit 1;; esac

# Checked BEFORE anything runs: without the anchor the run can only end at a mesh in
# arbitrary units, and finding that out after the frames, COLMAP and an hour of training
# would be a waste. Whoever really wants that mesh says so with --mesh-only.
if [ -z "$KF" ] && [ "$MESH_ONLY" != 1 ]; then
  cat >&2 <<'MSG'
video.sh: --anchor <keyframes_dir> is required.

A video has no poses, so on its own it gives a mesh in arbitrary units: no metric scale,
no vertical, and therefore no floor at z=0, no navigation map, no URDF and no Isaac scene.
Film the same scene with Polycam as well and pass that export:

  bash pipelines/video.sh <scene> <video> --anchor <keyframes_dir>

To build the mesh anyway, in arbitrary units, ask for it explicitly with --mesh-only.
MSG
  exit 1
fi

# --- init: like pl_init, minus the ARKit keyframes it cannot have ---
OUTROOT="$PL_T/output/$SCENE"; DS="$OUTROOT/colmap"; OUT="$OUTROOT/recon"
FRAMES="$OUTROOT/frames"            # $FRAMES/images: what pl_select_images reads
IN="$FRAMES"
LOG="$OUTROOT/pipeline.log"
mkdir -p "$OUTROOT"
[ -s "$LOG" ] && mv "$LOG" "$LOG.$(date +%Y%m%d-%H%M%S)"
: > "$LOG"
source "$CONDA_ROOT/etc/profile.d/conda.sh"; conda activate "$ENV_MILO" || pl_fail "env $ENV_MILO"
export TORCH_CUDA_ARCH_LIST="$(pl_cuda_arch)" PYOPENGL_PLATFORM=egl QT_QPA_PLATFORM=offscreen
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CPATH="$CONDA_PREFIX/include:$CPATH" LIBRARY_PATH="$CONDA_PREFIX/lib:$LIBRARY_PATH"
pl_log "########## $SCENE — video ##########"

# --- frames ---
if [ "$SKIP_FRAMES" = 1 ] || [ "$SKIP_COLMAP" = 1 ]; then
  [ -d "$FRAMES/images" ] || pl_fail "no frames to reuse in $FRAMES/images"
  pl_log "=== reusing the frames already in $FRAMES/images ==="
else
  [ ${#VIDEOS[@]} -gt 0 ] || pl_fail "no video given"
  for v in "${VIDEOS[@]}"; do [ -e "$v" ] || pl_fail "no such video: $v"; done
  rm -rf "$FRAMES"; mkdir -p "$FRAMES/images"
  pl_log "=== extracting frames (sampling ${FPS}/s, keeping the sharpest ${TARGET}) ==="
  # cv2 lives in the geometry env, which is also the one with no torch to load
  $PL_PYLR "$PL_T/tools/reconstruction/video_to_frames.py" "${VIDEOS[@]}" "$FRAMES/images" \
    --fps "$FPS" --target "$TARGET" --width "$WIDTH" 2>&1 | tee -a "$LOG" | grep -a "frames\]" \
    || pl_fail "frame extraction"
fi
NIMG=$(ls "$FRAMES/images"/*.jpg 2>/dev/null | wc -l)
[ "$NIMG" -ge 20 ] || pl_fail "only $NIMG frames extracted"
pl_log "  $NIMG frames${KF:+ + Polycam anchor from $KF}"

# --- COLMAP ---
if [ "$SKIP_COLMAP" = 1 ]; then
  pl_log "=== skipping COLMAP stages (--skip-colmap): reusing $DS/sparse/0 ==="
  [ -f "$DS/sparse_txt/images.txt" ] || pl_fail "no COLMAP model to reuse in $DS"
elif [ -z "$KF" ]; then
  # Video alone: one camera for every frame - they all come from the same lens.
  # Nothing seeds the intrinsics, so COLMAP starts from its own guess (1.2x the longer
  # side) and refines it during SfM. That is the price of having no ARKit JSONs.
  pl_features
  case "${MATCHER:-auto}" in
    exhaustive) pl_match_exhaustive ;;
    sequential) pl_match_sequential ;;
    # frames are named in capture order, so sequential is the natural fit for a walk;
    # below ~600 exhaustive still wins because it catches every revisit of a room
    *) if [ "$NIMG" -le 600 ]; then
         pl_log "  $NIMG frames: exhaustive (cheap at this size, catches loop closures)"
         pl_match_exhaustive
       else pl_match_sequential; fi ;;
  esac
  pl_sfm
  pl_bundle_adjust
else
  # Video + Polycam: one joint reconstruction, one camera per folder. The two sets have
  # genuinely different intrinsics (1024x768 at fx~776 against the video's own lens), and
  # --single_camera would fit one focal to both and get both wrong.
  [ -d "$KF/images" ] && [ -d "$KF/cameras" ] || pl_fail "missing $KF/images or $KF/cameras"
  rm -rf "$DS"; mkdir -p "$DS/input/anchor" "$DS/input/detail" "$DS/images" "$DS/sparse"
  all=( $(ls "$KF/images"/*.jpg | sort) ); n=${#all[@]}
  if [ "$ANCHORS" -gt 0 ] && [ "$n" -gt "$ANCHORS" ]; then
    step=$(( (n + ANCHORS - 1) / ANCHORS ))
    i=0; for f in "${all[@]}"; do
      [ $((i % step)) -eq 0 ] && cp "$f" "$DS/input/anchor/"
      i=$((i+1)); done
    pl_log "  anchors: $n -> $(ls "$DS/input/anchor" | wc -l) (1 every $step)"
  else
    cp "$KF/images"/*.jpg "$DS/input/anchor/"
  fi
  cp "$FRAMES/images"/*.jpg "$DS/input/detail/"
  cp "$DS/input/anchor"/*.jpg "$DS/input/detail"/*.jpg "$DS/images/" 2>/dev/null

  pl_log "=== feature extraction (one camera per folder) ==="
  sift="--SiftExtraction.peak_threshold 0.002 --SiftExtraction.first_octave -2 \
    --SiftExtraction.estimate_affine_shape 1 --SiftExtraction.domain_size_pooling 1"
  [ "$PL_SIFT_DEFAULT" = 1 ] && sift=""
  colmap feature_extractor --database_path "$DS/database.db" --image_path "$DS/input" \
    --ImageReader.camera_model PINHOLE --ImageReader.single_camera_per_folder 1 \
    --SiftExtraction.use_gpu 0 $sift >> "$LOG" 2>&1 || pl_fail "feature extraction"

  # seed only the anchor camera; the video camera is left for COLMAP to estimate
  $PL_PYLR - "$DS/database.db" "$KF" >> "$LOG" 2>&1 <<'PY' || pl_fail "seed intrinsics"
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

  NIMG=$(ls "$DS/input"/*/*.jpg 2>/dev/null | wc -l)
  # exhaustive: it is what binds the two sets through what they see in common,
  # regardless of the order in which each was captured
  case "${MATCHER:-exhaustive}" in
    sequential) pl_match_sequential ;;
    *) pl_match_exhaustive ;;
  esac
  pl_sfm
  pl_bundle_adjust
fi

pl_reconstruct
pl_log "  mesh : $OUT/mesh_learnable_sdf.ply"

# --- what comes after the mesh needs metres, which only the anchor can give ---
if [ -z "$KF" ]; then
  pl_log "########## DONE (--mesh-only, no anchor) ##########"
  pl_log "  mesh: $OUT/mesh_learnable_sdf.ply"
  pl_log "  ARBITRARY UNITS: no Polycam anchor, so no metric scale and no vertical. The"
  pl_log "  floor, the navigation map, the URDF and the Isaac scene are NOT produced."
  pl_log "  Film the scene with Polycam too and rerun with --anchor <keyframes_dir>,"
  pl_log "  adding --skip-frames to reuse the frames already extracted."
  exit 0
fi
IN="$KF"            # from here on the ARKit poses are what the tools read
pl_scale
pl_log "  scale: $SCALE m/unit (from the Polycam anchor images)"
if [ "$MESH_ONLY" = 1 ]; then
  pl_log "########## DONE (--mesh-only) ##########"
  exit 0
fi
pl_log "=== continuing with $SHAPE.sh --post-only ==="
exec bash "$PL_T/pipelines/$SHAPE.sh" "$SCENE" "$KF" --post-only "${PASS[@]}"
