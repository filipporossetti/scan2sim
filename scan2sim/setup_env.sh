#!/bin/bash
# Rebuild the pipeline environment from scratch.
#
# Everything goes onto the data volume, so it survives the machine being rebuilt.
# Only symlinks are left in $HOME, pointing at the paths the scripts expect.
# Paths come from config.sh and can be overridden: SCAN2SIM_DATA=/mnt/scratch bash setup_env.sh
#
# Usage: bash setup_env.sh [phase]
#   phases: conda | repos | colmap | milo | geo | isaac | all (default: these six, in order)
#   optional: 3dgs (only for --gaussians) | genesis (only for tools/checks)
#   isaac only verifies an existing install.
#
# MILo is not cloned: it is this repository (../milo). The repos phase fetches its two git
# submodules, the DepthAnything checkpoint it needs, and the INRIA gaussian-splatting checkout.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"
LOG="${LOG:-$SCAN2SIM_DATA/setup_env.log}"
PHASE="${1:-all}"
# CUDA architecture of the GPU the extensions are compiled for (e.g. 8.9 for L40S/RTX 4090,
# 8.6 for A6000/RTX 3090). Detected from the first GPU unless set.
CUDA_ARCH="${TORCH_CUDA_ARCH_LIST:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1)}"
CUDA_ARCH="${CUDA_ARCH:-8.9}"

log(){ echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }
die(){ log "!! FAILED: $*  (details in $LOG)"; exit 1; }
# run it, log EVERYTHING, and actually stop on failure
run(){ local what="$1"; shift
  log "  -> $what"
  if ! "$@" >> "$LOG" 2>&1; then die "$what"; fi; }
have_env(){ [ -d "$CONDA_ENVS/$1" ] || [ -d "$CONDA_ROOT/envs/$1" ]; }

# ---------------------------------------------------------------- conda
if [ "$PHASE" = conda ] || [ "$PHASE" = all ]; then
  if [ ! -x "$CONDA_ROOT/bin/conda" ]; then
    log "=== miniconda -> $CONDA_ROOT ==="
    run "download installer" curl -sSL -o /tmp/mc.sh https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
    run "install miniconda" bash /tmp/mc.sh -b -p "$CONDA_ROOT"
  fi
  # conda-forge ONLY. The default channels (repo.anaconda.com) require accepting
  # Anaconda's ToS, which impose a paid licence on organisations above a certain
  # size. conda-forge is community-run, without that constraint.
  # Cache and environments on the data volume: they survive a rebuild.
  cat > "$HOME/.condarc" <<RC
channels:
  - conda-forge
channel_priority: strict
default_channels:
  - https://conda.anaconda.org/conda-forge
pkgs_dirs:
  - $CONDA_PKGS
envs_dirs:
  - $CONDA_ENVS
RC
  ln -sfn "$CONDA_ROOT" "$HOME/miniconda3"
  # envs_dirs points at $CONDA_ENVS, but anything looking under $CONDA_ROOT/envs
  # would not find them: these bridges make both forms resolve.
  mkdir -p "$CONDA_ROOT/envs"
  for e in "$ENV_COLMAP" "$ENV_MILO" "$ENV_3DGS" "$ENV_GEO" "$ENV_GENESIS"; do ln -sfn "$CONDA_ENVS/$e" "$CONDA_ROOT/envs/$e"; done
  log "conda: $($CONDA_ROOT/bin/conda --version) (conda-forge only)"
fi

source "$CONDA_ROOT/etc/profile.d/conda.sh" || die "cannot source conda.sh"

# ---------------------------------------------------------------- submodules and checkouts
if [ "$PHASE" = repos ] || [ "$PHASE" = all ]; then
  log "=== MILo submodules, DepthAnything checkpoint, gaussian-splatting ==="
  run "MILo submodules" git -C "$REPO_ROOT" submodule update --init --recursive
  [ -f "$MILO_DIR/train.py" ] || die "train.py does not resolve from $MILO_DIR"
  # the depth-order prior (--depth-order) needs DepthAnythingV2-Large; MILo does not fetch it.
  # Kept on the data volume, linked where MILo looks for it.
  DA_CKPT="$SCAN2SIM_DATA/models/depth_anything_v2_vitl.pth"
  if [ ! -f "$DA_CKPT" ]; then
    mkdir -p "$(dirname "$DA_CKPT")"
    run "DepthAnythingV2 vitl checkpoint (~1.3 GB)" curl -sSL -o "$DA_CKPT" \
      "https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/main/depth_anything_v2_vitl.pth"
  fi
  mkdir -p "$REPO_ROOT/submodules/Depth-Anything-V2/checkpoints"
  ln -sfn "$DA_CKPT" "$REPO_ROOT/submodules/Depth-Anything-V2/checkpoints/depth_anything_v2_vitl.pth"
  mkdir -p "$REPOS"
  [ -d "$GS_REPO/.git" ] || run "clone gaussian-splatting" git clone --recursive https://github.com/graphdeco-inria/gaussian-splatting.git "$GS_REPO"
  # gaussian-splatting's own submodules are declared over git@: without an SSH key they need https
  run "gaussian-splatting submodules" git -C "$GS_REPO" -c url."https://github.com/".insteadOf="git@github.com:" \
    submodule update --init --recursive
  log "checkouts ready"
fi

# ---------------------------------------------------------------- env milo
if [ "$PHASE" = milo ] || [ "$PHASE" = all ]; then
  log "=== env '$ENV_MILO' (MILo: surface reconstruction) ==="
  have_env "$ENV_MILO" || run "create env $ENV_MILO" conda create -y -n "$ENV_MILO" python=3.10
  conda activate "$ENV_MILO" || die "activate $ENV_MILO"
  # nvcc to build the CUDA rasterizers, matched to the cu121 torch wheels
  run "cuda-toolkit 12.1" conda install -y -c nvidia/label/cuda-12.1.0 cuda-toolkit
  # nvcc 12.1 refuses gcc > 12, and Ubuntu 24.04 ships 13. gcc 12 inside the env, no sudo.
  run "gcc 12 for nvcc" conda install -y -c conda-forge gxx_linux-64=12
  run "torch 2.3.1 cu121" pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
  run "requirements MILo" pip install -r "$REPO_ROOT/requirements.txt"
  # the rasterizers' setup.py import torch at build time: without --no-build-isolation pip
  # builds in an isolated env where torch is absent and fails with ModuleNotFoundError
  run "toolchain build" pip install setuptools wheel ninja
  export TORCH_CUDA_ARCH_LIST="$CUDA_ARCH"
  export CUDA_HOME="$CONDA_PREFIX"
  export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
  export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
  export NVCC_PREPEND_FLAGS="-ccbin $CXX"
  for s in diff-gaussian-rasterization_ms diff-gaussian-rasterization diff-gaussian-rasterization_gof \
           simple-knn fused-ssim nvdiffrast; do
    [ -d "$REPO_ROOT/submodules/$s" ] || { log "  submodule missing, skipping: $s"; continue; }
    run "build $s" pip install --no-build-isolation "$REPO_ROOT/submodules/$s"
  done
  # tetra_triangulation does NOT install with a plain pip: its setup.py uses
  # CMakeBuild(Command) instead of build_ext, so pip builds the wheel without ever
  # invoking cmake -> package installed but no .so -> MILo silently drops mesh
  # regularisation (the core of the method) with only a warning.
  # nvdiffrast builds its GL plugin at RUNTIME (JIT) and needs the EGL/GL headers:
  # without them the training dies mid-run with "fatal error: EGL/egl.h: No such file".
  run "EGL/GL headers for nvdiffrast" conda install -y -c conda-forge libegl-devel libglvnd-devel mesa-libgl-devel-cos7-x86_64
  run "CGAL/gmp/cmake for tetra" conda install -y -c conda-forge cmake gmp cgal
  ( cd "$REPO_ROOT/submodules/tetra_triangulation"
    GCC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"; GXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
    rm -rf CMakeCache.txt CMakeFiles
    # CMAKE_CUDA_HOST_COMPILER: without it cmake hands nvcc the system gcc 13, which fails
    # CMAKE_POLICY_VERSION_MINIMUM: cmake 4.x no longer accepts this project's minimum_required
    cmake . -DCMAKE_C_COMPILER="$GCC" -DCMAKE_CXX_COMPILER="$GXX" \
      -DCMAKE_CUDA_HOST_COMPILER="$GXX" -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH/./}" \
      -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
      -DCMAKE_PREFIX_PATH="$(python -c 'import torch;print(torch.utils.cmake_prefix_path)')" >> "$LOG" 2>&1 \
      && make -j8 >> "$LOG" 2>&1 && pip install -e . >> "$LOG" 2>&1 ) || die "tetra_triangulation"
  run "verify tetranerf" python -c "from tetranerf.utils.extension import cpp; cpp.triangulate"
  run "verify torch+cuda" python -c "import torch;assert torch.cuda.is_available();print('torch',torch.__version__,'cuda',torch.version.cuda,torch.cuda.get_device_name(0))"
  conda deactivate
  log "env $ENV_MILO OK"
fi

# ---------------------------------------------------------------- env 3dgs
# Optional, only for --gaussians: INRIA 3DGS, trained on the same COLMAP model after MILo. Same torch
# and toolchain as the MILo env, so this env is a clone of it with INRIA's own rasterizer on top
# (a different build from MILo's, under the same package name - hence a separate env).
if [ "$PHASE" = 3dgs ]; then
  log "=== env '$ENV_3DGS' (INRIA 3D Gaussian Splatting) ==="
  have_env "$ENV_MILO" || die "$ENV_3DGS is cloned from $ENV_MILO: run 'bash setup_env.sh milo' first"
  have_env "$ENV_3DGS" || run "clone env $ENV_MILO -> $ENV_3DGS" \
    conda create -y -p "$CONDA_ENVS/$ENV_3DGS" --clone "$CONDA_ENVS/$ENV_MILO"
  conda activate "$CONDA_ENVS/$ENV_3DGS" || die "activate $ENV_3DGS"
  export TORCH_CUDA_ARCH_LIST="$CUDA_ARCH" CUDA_HOME="$CONDA_PREFIX"
  export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc" CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
  export NVCC_PREPEND_FLAGS="-ccbin $CXX"
  for s in diff-gaussian-rasterization simple-knn fused-ssim; do
    run "build $s (INRIA)" pip install --no-build-isolation --force-reinstall --no-deps "$GS_REPO/submodules/$s"
  done
  run "packages" pip install plyfile tqdm opencv-python joblib
  run "verify" python -c "import diff_gaussian_rasterization, simple_knn, fused_ssim; print('3dgs ok')"
  conda deactivate
  log "env $ENV_3DGS OK"
fi

# ---------------------------------------------------------------- env geo
if [ "$PHASE" = geo ] || [ "$PHASE" = all ]; then
  log "=== env '$ENV_GEO' (geometry, navigation maps, simulator export) ==="
  have_env "$ENV_GEO" || run "create env $ENV_GEO" conda create -y -n "$ENV_GEO" python=3.10
  conda activate "$ENV_GEO" || die "activate $ENV_GEO"
  run "packages" pip install numpy scipy open3d trimesh coacd xatlas opencv-python pillow pillow-heif pyyaml plyfile mujoco
  run "verify" python -c "import open3d,trimesh,coacd,scipy,cv2,xatlas,mujoco;print('geo ok')"
  conda deactivate
  log "env $ENV_GEO OK"
fi

# ---------------------------------------------------------------- env genesis
if [ "$PHASE" = genesis ]; then
  log "=== env '$ENV_GENESIS' (optional: simulation checks in tools/checks) ==="
  have_env "$ENV_GENESIS" || run "create env $ENV_GENESIS" conda create -y -n "$ENV_GENESIS" python=3.10
  conda activate "$ENV_GENESIS" || die "activate $ENV_GENESIS"
  run "torch" pip install torch --index-url https://download.pytorch.org/whl/cu121
  run "genesis" pip install genesis-world
  run "verify" python -c "import genesis;print('genesis ok')"
  conda deactivate
  log "env $ENV_GENESIS OK"
fi

# ---------------------------------------------------------------- colmap
if [ "$PHASE" = colmap ] || [ "$PHASE" = all ]; then
  # environment.sh uses the vocabulary tree for loop detection on long walkthroughs
  if [ ! -f "$VOCAB_TREE" ]; then
    log "=== vocabulary tree for loop detection ==="
    mkdir -p "$(dirname "$VOCAB_TREE")"
    run "download vocab tree (~112 MB)" curl -sSL -o "$VOCAB_TREE" "$VOCAB_URL"
  fi

  log "=== COLMAP (conda-forge, no sudo) ==="
  # PINNED to 3.11.1: COLMAP 4.x renames the options (--SiftExtraction -> --FeatureExtraction)
  # and changes the model format (rigs/frames), breaking every command in pipelines/common.sh.
  have_env "$ENV_COLMAP" || run "create env $ENV_COLMAP" conda create -y -n "$ENV_COLMAP" -c conda-forge "colmap=3.11.1" openimageio
  # conda-forge's colmap package does not pull openimageio: without it the binary
  # dies with "libOpenImageIO.so.3.1: cannot open shared object file"
  # the scripts call a bare `colmap`. A symlink is NOT enough: the binary needs its
  # env's .so files, hence a wrapper setting LD_LIBRARY_PATH. $BIN_DIR should be on PATH.
  CB=$(ls -d "$CONDA_ENVS/$ENV_COLMAP/bin/colmap" "$CONDA_ROOT/envs/$ENV_COLMAP/bin/colmap" 2>/dev/null | head -1)
  [ -n "$CB" ] || die "colmap binary not found"
  mkdir -p "$BIN_DIR"
  cat > "$BIN_DIR/colmap" <<WRAP
#!/bin/bash
export LD_LIBRARY_PATH="$(dirname $(dirname $CB))/lib:\${LD_LIBRARY_PATH}"
exec $CB "\$@"
WRAP
  chmod +x "$BIN_DIR/colmap"
  run "verify colmap" "$BIN_DIR/colmap" help
  log "colmap OK -> $CB"
fi

# ---------------------------------------------------------------- isaac (verify only)
# Isaac Sim is not installed by this script: it is NVIDIA's download, under NVIDIA's licence.
# Install Isaac Sim 6.x standalone at $ISAAC_DIR (or set ISAAC_DIR), then this checks it.
if [ "$PHASE" = isaac ] || [ "$PHASE" = all ]; then
  log "=== Isaac Sim at $ISAAC_DIR ==="
  if [ -x "$ISAAC_PY" ]; then
    log "Isaac Sim OK: $(cat "$ISAAC_DIR/VERSION" 2>/dev/null)"
  else
    log "!! Isaac Sim not found at $ISAAC_DIR - deliverable 5 (and 2, 3) need it."
    log "   Install Isaac Sim 6.x and set ISAAC_DIR, or run the pipelines with --no-isaac."
  fi
fi

log "########## SETUP COMPLETE ##########"
