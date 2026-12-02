# Shared pipeline functions. Not runnable on its own: `source` it.
#
# Everything common to objects and environments lives here. The real differences
# are only two: how matching is done, and what comes out at the end.

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/config.sh"
PL_T="$SCAN2SIM_ROOT"
PL_PYLR="$PY_GEO"
PL_MILO="$MILO_DIR"
PL_VOCAB="$VOCAB_TREE"

pl_log(){ echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }
pl_fail(){ pl_log "!! FAILED: $*"; exit 1; }

pl_wait_gpu(){ local g=$1 need=$2
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g 2>/dev/null)
    [ "${free:-0}" -ge "$need" ] && break
    pl_log "  GPU$g: ${free}MB free, waiting for ${need}MB..."; sleep 120
  done; }

# Compute capability of the training GPU, for the CUDA extensions MILo JIT-compiles.
# Override with TORCH_CUDA_ARCH_LIST; falls back to 8.9 (L40S, the reference machine).
pl_cuda_arch(){
  [ -n "$TORCH_CUDA_ARCH_LIST" ] && { echo "$TORCH_CUDA_ARCH_LIST"; return; }
  local c=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "${PL_GPU:-0}" 2>/dev/null | head -1)
  echo "${c:-8.9}"
}

# pl_deliver <src> <dst>: publish an artifact into one of the numbered deliverable
# folders. A hard link, not a copy: the meshes and gaussians run to hundreds of MB, and
# a link costs nothing while still surviving the working file being deleted. Falls back
# to a copy when the two paths are on different filesystems.
pl_deliver(){
  mkdir -p "$(dirname "$2")"; rm -f "$2"
  ln "$1" "$2" 2>/dev/null || cp "$1" "$2"
}

# pl_init <scene> <keyframes_dir>
pl_init(){
  SCENE="$1"; IN="$2"
  [ -n "$SCENE" ] || pl_fail "missing scene name"
  if [ -z "$IN" ]; then
    IN=$(find -L "$PL_T/input" -maxdepth 4 -type d -name cameras -printf '%h\n' 2>/dev/null | head -1)
    [ -n "$IN" ] || pl_fail "no keyframes export found in $PL_T/input/"
  fi
  OUTROOT="$PL_T/output/$SCENE"; DS="$OUTROOT/colmap"; OUT="$OUTROOT/recon"
  LOG="$OUTROOT/pipeline.log"
  mkdir -p "$OUTROOT"
  # Rotate rather than truncate. A scene is often processed in two passes - the mesh,
  # then --post-only - and truncating means the second pass destroys the record of the
  # first, which is exactly the one you want when the first is what failed.
  [ -s "$LOG" ] && mv "$LOG" "$LOG.$(date +%Y%m%d-%H%M%S)"
  : > "$LOG"
  [ -d "$IN/images" ]  || pl_fail "missing $IN/images"
  [ -d "$IN/cameras" ] || pl_fail "missing $IN/cameras (ARKit poses: export in keyframes format)"
  NIMG=$(ls "$IN/images"/*.jpg 2>/dev/null | wc -l)
  [ "$NIMG" -ge 20 ] || pl_fail "only $NIMG .jpg images in $IN/images"
  source "$CONDA_ROOT/etc/profile.d/conda.sh"; conda activate "$ENV_MILO" || pl_fail "env $ENV_MILO"
  export TORCH_CUDA_ARCH_LIST="$(pl_cuda_arch)" PYOPENGL_PLATFORM=egl QT_QPA_PLATFORM=offscreen
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  # nvdiffrast compiles its GL plugin at runtime: without these it cannot find EGL/egl.h
  export CPATH="$CONDA_PREFIX/include:$CPATH" LIBRARY_PATH="$CONDA_PREFIX/lib:$LIBRARY_PATH"
  pl_log "########## $SCENE — $NIMG images from $IN ##########"
}

# PINHOLE because Polycam images are already undistorted: forcing OPENCV makes COLMAP
# estimate distortion that is not there and SfM fragments (56/264 against 264/264).
#
# The SIFT thresholds are lowered from COLMAP's defaults. The defaults discard
# low-contrast features, which on painted machine panels is most of what there is.
# Measured on a real scene, same images, same matching:
#
#            features/image   3D points   points/image   track   reproj error
#   default        2,547         54,821         108       5.50      0.723 px
#   lowered        8,337        143,509         280       5.62      0.823 px
#
# 2.6x the points, and the extra ones are real: track length went UP, so they are
# seen by as many views as before. The error cost is a tenth of a pixel and stays
# well below the reference datasets (1.05 px). Set PL_SIFT_DEFAULT=1 to revert.
pl_features(){
  local sift=""
  if [ "$PL_SIFT_DEFAULT" != 1 ]; then
    sift="--SiftExtraction.peak_threshold 0.002 --SiftExtraction.first_octave -2 \
          --SiftExtraction.estimate_affine_shape 1 --SiftExtraction.domain_size_pooling 1"
    pl_log "=== feature extraction (PINHOLE, shared camera, low thresholds) ==="
  else
    pl_log "=== feature extraction (PINHOLE, shared camera, COLMAP defaults) ==="
  fi
  rm -rf "$DS"; mkdir -p "$DS/input" "$DS/images" "$DS/sparse"
  pl_select_images
  colmap feature_extractor --database_path "$DS/database.db" --image_path "$DS/input" \
    --ImageReader.camera_model PINHOLE --ImageReader.single_camera 1 \
    --SiftExtraction.use_gpu 0 $sift >> "$LOG" 2>&1 || pl_fail "feature extraction"
  local nf=$($PL_PYLR -c "
import sqlite3,numpy as np
r=np.array([x[0] for x in sqlite3.connect('$DS/database.db').execute('select rows from keypoints')])
print(f'{int(np.median(r)):,} median, {r.sum():,} total')" 2>/dev/null)
  [ -n "$nf" ] && pl_log "  features: $nf"
}

# One training iteration consumes ONE image, and the iteration count is fixed at
# 18,000. So passes per image = 18000 / n_images, and doubling the images halves
# the supervision each one gets. The reference datasets sit at 40-50 passes:
#
#   Barn 410 img -> 44    MeetingRoom 371 -> 49    a 1281-image scene -> 14
#
# Beyond PL_MAX_IMAGES the stack is subsampled uniformly in time. On a walkthrough
# with 90% overlap the dropped frames are near-duplicates, so coverage barely moves
# while each surviving image gets three times the optimisation. Set 0 to disable.
pl_select_images(){
  local all=( $(ls "$IN/images"/*.jpg | sort) )
  local n=${#all[@]} cap=${PL_MAX_IMAGES:-600}
  if [ "$cap" -gt 0 ] && [ "$n" -gt "$cap" ]; then
    local step=$(( (n + cap - 1) / cap ))
    pl_log "  $n images -> keeping 1 every $step (~$((n/step)) images, "
    pl_log "  $((18000*step/n)) training passes each instead of $((18000/n)))"
    local i=0
    for f in "${all[@]}"; do
      [ $((i % step)) -eq 0 ] && { cp "$f" "$DS/input/"; cp "$f" "$DS/images/"; }
      i=$((i+1))
    done
    NIMG=$(ls "$DS/input"/*.jpg | wc -l)
  else
    cp "$IN/images"/*.jpg "$DS/input/"; cp "$IN/images"/*.jpg "$DS/images/"
  fi
}

# COLMAP starts from a default guess (1.2 x the longer side) which on Polycam captures
# is off by ~58%. The true intrinsics are in the ARKit JSONs: write them into the database.
pl_seed_intrinsics(){
  pl_log "=== seeding true intrinsics from the ARKit JSONs ==="
  $PL_PYLR - "$DS/database.db" "$IN" >> "$LOG" 2>&1 <<'PY' || pl_fail "seed intrinseci"
import sqlite3, numpy as np, json, glob, sys
db, kf = sys.argv[1], sys.argv[2]
V = np.array([[(d:=json.load(open(f)))['fx'], d['fy'], d['cx'], d['cy']]
              for f in glob.glob(f"{kf}/cameras/*.json")])
med = np.median(V, axis=0)
c = sqlite3.connect(db)
c.execute("update cameras set params=?, prior_focal_length=1", (med.astype(np.float64).tobytes(),))
c.commit()
print(f"[seed] fx={med[0]:.1f} fy={med[1]:.1f} cx={med[2]:.1f} cy={med[3]:.1f}")
PY
}

# Closed orbits: sequential matching misses the loop closure (93/222), exhaustive
# recovers everything (222/222). Quadratic cost: only acceptable below ~600 images.
#
# Matching runs on the GPU. Besides being far faster (25,651 pairs in 45 s against
# minutes on CPU), it avoids COLMAP's CPU FLANN path, which segfaults on the
# descriptors produced by --SiftExtraction.domain_size_pooling.
pl_match_exhaustive(){
  local p=$(( NIMG*(NIMG-1)/2 ))
  pl_log "=== EXHAUSTIVE matching ($p pairs) ==="
  [ "$NIMG" -gt 800 ] && pl_log "  WARNING: $NIMG images, exhaustive costs hours here. Consider 'environment'."
  CUDA_VISIBLE_DEVICES="${PL_GPU:-0}" colmap exhaustive_matcher \
    --database_path "$DS/database.db" --SiftMatching.use_gpu 1 >> "$LOG" 2>&1 || pl_fail "matching"
}

# Walkthroughs: two frames at opposite ends share nothing. Sequential over frames
# close in time + vocab tree to recognise revisits. Linear cost.
pl_match_sequential(){
  [ -f "$PL_VOCAB" ] || pl_fail "missing vocab tree: $PL_VOCAB"
  pl_log "=== SEQUENTIAL matching + loop detection ==="
  CUDA_VISIBLE_DEVICES="${PL_GPU:-0}" colmap sequential_matcher \
    --database_path "$DS/database.db" --SiftMatching.use_gpu 1 \
    --SequentialMatching.overlap 20 --SequentialMatching.quadratic_overlap 1 \
    --SequentialMatching.loop_detection 1 --SequentialMatching.vocab_tree_path "$PL_VOCAB" \
    >> "$LOG" 2>&1 || pl_fail "matching"
}

pl_sfm(){
  pl_log "=== SfM mapper ==="
  colmap mapper --database_path "$DS/database.db" --image_path "$DS/input" \
    --output_path "$DS/sparse" --Mapper.ba_refine_principal_point 0 >> "$LOG" 2>&1 || pl_fail "mapper"
  # on large scenes SfM can break into islands: keep the largest group
  local best n model
  best=$(for d in "$DS/sparse"/*/; do
           n=$(colmap model_analyzer --path "$d" 2>&1 | grep -oE "Registered images: [0-9]+" | grep -oE "[0-9]+")
           echo "${n:-0} $d"; done | sort -rn | head -1)
  n=${best%% *}; model=${best#* }
  [ "${n:-0}" -ge 50 ] || pl_fail "SfM fragmented: only $n images in the largest group"
  local err=$(colmap model_analyzer --path "$model" 2>&1 | grep -oE "reprojection error: [0-9.]+" | grep -oE "[0-9.]+")
  pl_log "  largest group: $n/$NIMG images | error ${err}px"
  rm -rf "$DS/sparse/_best"; cp -r "$model" "$DS/sparse/_best"
  rm -rf "$DS/sparse/0"; mv "$DS/sparse/_best" "$DS/sparse/0"
}

# Poses drift -> high error -> soft mesh. Bundle adjustment refines them without folding
# the scene. Focal length FIXED: freeing it rescales everything (-20%) and loses metric scale.
# Bundle adjustment straightens a reconstruction that drifted. On one that did not, it
# has nothing to gain and only redistributes the error: measured five times in this
# project, it made a good model worse every time (0.666->0.696, 0.995->1.071,
# 0.881->0.936, 0.761->0.807, 1.043->1.120). So it now runs only when the model is
# actually loose, and the result is kept only if it improved.
pl_bundle_adjust(){
  local e0=$(colmap model_analyzer --path "$DS/sparse/0" 2>&1 | grep -oE "reprojection error: [0-9.]+" | grep -oE "[0-9.]+")
  local thr="${PL_BA_THRESHOLD:-1.2}"
  if awk "BEGIN{exit !($e0 < $thr)}"; then
    pl_log "=== skipping bundle adjustment: ${e0}px is already below ${thr}px ==="
    rm -rf "$DS/sparse_txt"; mkdir -p "$DS/sparse_txt"
    colmap model_converter --input_path "$DS/sparse/0" --output_path "$DS/sparse_txt" \
      --output_type TXT >> "$LOG" 2>&1
    return 0
  fi
  pl_log "=== bundle adjustment + re-triangulation (${e0}px is above ${thr}px) ==="
  rm -rf "$DS/sparse/0_raw" "$DS/sparse/ba"
  mv "$DS/sparse/0" "$DS/sparse/0_raw"; mkdir -p "$DS/sparse/ba" "$DS/sparse/0"
  colmap bundle_adjuster --input_path "$DS/sparse/0_raw" --output_path "$DS/sparse/ba" \
    --BundleAdjustment.refine_extrinsics 1 --BundleAdjustment.refine_focal_length 0 \
    --BundleAdjustment.refine_principal_point 0 --BundleAdjustment.max_num_iterations 200 >> "$LOG" 2>&1
  colmap point_triangulator --database_path "$DS/database.db" --image_path "$DS/input" \
    --input_path "$DS/sparse/ba" --output_path "$DS/sparse/0" \
    --Mapper.ba_refine_focal_length 0 --Mapper.ba_refine_principal_point 0 \
    --Mapper.ba_refine_extra_params 0 >> "$LOG" 2>&1 || pl_fail "re-triangulation"
  rm -rf "$DS/sparse_txt"; mkdir -p "$DS/sparse_txt"
  colmap model_converter --input_path "$DS/sparse/0" --output_path "$DS/sparse_txt" --output_type TXT >> "$LOG" 2>&1
  local e1=$(colmap model_analyzer --path "$DS/sparse/0" 2>&1 | grep -oE "reprojection error: [0-9.]+" | grep -oE "[0-9.]+")
  pl_log "  reprojection error: ${e0}px -> ${e1}px"
  # Keep the adjustment only if it helped; otherwise put the original model back.
  if awk "BEGIN{exit !($e1 > $e0)}"; then
    pl_log "  it made things worse: reverting to the model before adjustment"
    rm -rf "$DS/sparse/0"; mv "$DS/sparse/0_raw" "$DS/sparse/0"
    rm -rf "$DS/sparse_txt"; mkdir -p "$DS/sparse_txt"
    colmap model_converter --input_path "$DS/sparse/0" --output_path "$DS/sparse_txt" \
      --output_type TXT >> "$LOG" 2>&1
  fi
}

# Flags chosen by comparing three variants of the same scene: depth-order (monocular prior,
# fixes textureless surfaces) + appearance (varying exposure) won.
#
# depth_order_config 'default' and not 'strong': 'strong' applies full weight from the
# first iteration, onto still-random Gaussians whose rendered depth is meaningless ->
# exploding gradient -> NaN that poisons the whole run (seen at 600 on one scene, at 110
# and 370 on another). 'default' holds the weight at ZERO until 600, then raises it on a
# model that already has sane geometry. Override with PL_DO_CONFIG=strong if needed.
# Depth-order is OFF by default. It is optional - the MILo paper does not use it - and
# on indoor scenes with plain walls it reliably poisons the run: the loss goes NaN and
# the NaN reaches the Gaussian scales, where torch.normal rejects a NaN std. Seen on
# three separate indoor captures, with both the 'strong' and the gentle 'default' ramp.
# DepthAnything returns near-degenerate priors on large uniform surfaces, and the
# gradient explodes. Set PL_DEPTH_ORDER=1 to enable it on textured scenes, where it
# helps: it was what made the difference on the machine-tool capture.
pl_reconstruct(){
  local PL_DO=""
  [ "$PL_DEPTH_ORDER" = 1 ] && PL_DO="--depth_order --depth_order_config ${PL_DO_CONFIG:-default}"
  # Mesh configs live in milo/configs/mesh/, our own (veryhighres_lowmem) included
  local MC="${PL_MESH_CONFIG:-veryhighres}"
  [ -f "$PL_MILO/configs/mesh/$MC.yaml" ] || pl_fail "unknown mesh config: $MC"
  pl_log "=== surface reconstruction (mesh config $MC, waiting for GPU${PL_GPU:-0}) ==="
  pl_wait_gpu "${PL_GPU:-0}" 12000
  export CUDA_VISIBLE_DEVICES="${PL_GPU:-0}"
  # Depth-order supervision turns the loss to NaN now and then - not always, and not on
  # every scene, but when it does it happens in the first thousand iterations and the run
  # is worthless. Since the failure is early and stochastic, retrying costs a minute and
  # usually gets past it. Only a run that saved nothing is worth redoing.
  # PL_RESUME=1 picks the training up from the last chkpnt*.pth in $OUT instead of from
  # zero - for a run killed half-way (the machine rebooted under two runs on 2026-09-25).
  # Opt-in only: a checkpoint belongs to the COLMAP model it was trained on, and a run
  # that redoes COLMAP in the same folder must not resume from it.
  local RESUME=""
  if [ "$PL_RESUME" = 1 ]; then
    local CK0
    CK0=$(ls "$OUT"/chkpnt*.pth 2>/dev/null | sed 's/.*chkpnt//;s/\.pth//' | sort -n | tail -1)
    if [ -n "$CK0" ]; then
      RESUME="--start_checkpoint $OUT/chkpnt${CK0}.pth"
      pl_log "  resuming the training from chkpnt${CK0}.pth (PL_RESUME=1)"
    else
      pl_log "  PL_RESUME=1 but no checkpoint in $OUT: training from zero"
    fi
  fi
  local try=1 maxtry="${PL_RETRIES:-3}" mark
  while :; do
    mark=$(stat -c%s "$LOG" 2>/dev/null || echo 0)
    ( cd "$PL_MILO"
      python "$PL_T/tools/reconstruction/gpu_hold.py" train.py -s "$DS" -m "$OUT" --rasterizer radegs --mesh_config "$MC" \
        --data_device cpu --log_interval 200 --imp_metric indoor \
        $PL_DO --decoupled_appearance --dense_gaussians $RESUME \
        --checkpoint_iterations 4000 8000 12000 16000 >> "$LOG" 2>&1
    ) && break
    pl_log "  training stopped early (attempt $try/$maxtry)"
    ls "$OUT"/point_cloud/iteration_* >/dev/null 2>&1 && break
    ls "$OUT"/chkpnt*.pth        >/dev/null 2>&1 && break
    tail -c "+$((mark+1))" "$LOG" | tr '\r' '\n' | grep -aq "Loss=nan" || break
    try=$((try+1)); [ "$try" -gt "$maxtry" ] && { pl_log "  NaN on every attempt"; break; }
    pl_log "  the loss went NaN and nothing was saved: starting over"
  done

  # Training writes point_cloud/ only at its save iterations, so a run that dies near the
  # end leaves the extractor nothing to read - even though the model itself survived in a
  # checkpoint. Rebuild the point cloud from the last one rather than retraining.
  local ITER CK
  ITER=$(ls -d "$OUT"/point_cloud/iteration_* 2>/dev/null | sed 's/.*iteration_//' | sort -n | tail -1)
  if [ -z "$ITER" ]; then
    CK=$(ls "$OUT"/chkpnt*.pth 2>/dev/null | sed 's/.*chkpnt//;s/\.pth//' | sort -n | tail -1)
    [ -n "$CK" ] || pl_fail "training produced neither a point cloud nor a checkpoint"
    pl_log "  no point cloud was saved: recovering from chkpnt${CK}.pth"
    ( cd "$PL_MILO"
      PYTHONPATH="$PL_MILO" python "$PL_T/tools/reconstruction/export_ckpt_ply.py" -s "$DS" -m "$OUT" \
        --data_device cpu --decoupled_appearance \
        --start_checkpoint "$OUT/chkpnt${CK}.pth" >> "$LOG" 2>&1
    ) || pl_fail "checkpoint recovery"
    ITER=$CK
  fi
  # --imp_metric is not optional here, though nothing says so until a model is big
  # enough to need it: above 1.5M Gaussians the extractor must discard some to fit
  # the Delaunay pivot cap, and it refuses to choose without an importance metric.
  pl_log "  extracting the mesh from iteration $ITER"

  ( cd "$PL_MILO"
    python "$PL_T/tools/reconstruction/gpu_hold.py" mesh_extract_sdf.py -s "$DS" -m "$OUT" --iteration "$ITER" --rasterizer radegs \
      --config "$MC" --init learnable --refine_iter 3000 --imp_metric indoor >> "$LOG" 2>&1
  ) || true
  # Marching tetrahedra runs out of GPU memory on large models - it died twice for want of
  # 80 MB, after hours of training. --mtet_on_cpu moves that one step to the CPU: the same
  # computation and the same mesh, only slower, and it cannot run out of memory.
  if [ ! -f "$OUT/mesh_learnable_sdf.ply" ]; then
    pl_log "  extraction failed (likely GPU OOM): retrying with --mtet_on_cpu"
    ( cd "$PL_MILO"
      python "$PL_T/tools/reconstruction/gpu_hold.py" mesh_extract_sdf.py -s "$DS" -m "$OUT" --iteration "$ITER" --rasterizer radegs \
        --config "$MC" --init learnable --refine_iter 3000 --imp_metric indoor \
          --mtet_on_cpu >> "$LOG" 2>&1
    ) || pl_fail "reconstruction (also on CPU)"
  fi
  [ -f "$OUT/mesh_learnable_sdf.ply" ] || pl_fail "mesh not produced"
  pl_log "  mesh: $(( $(stat -c%s "$OUT/mesh_learnable_sdf.ply")/1048576 )) MB"
}

pl_scale(){
  SCALE=$($PL_PYLR "$PL_T/tools/reconstruction/compute_scale.py" "$DS/sparse_txt/images.txt" "$IN")
  pl_log "  scale: $SCALE m/unit"
}
