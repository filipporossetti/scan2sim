# Project paths. Every value can be overridden from the environment:
#
#   SCAN2SIM_DATA=/mnt/scratch bash setup_env.sh
#
# SCAN2SIM_ROOT is the scan2sim/ folder of the repository, derived from this file's location, so
# the repository works wherever it is cloned, with no edits. MILo is the rest of the repository:
# this is a fork of it, and train.py / mesh_extract_sdf.py run from ../milo.

SCAN2SIM_ROOT="${SCAN2SIM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
REPO_ROOT="${REPO_ROOT:-$(dirname "$SCAN2SIM_ROOT")}"

# Volume for heavy data and environments. Keeping it OFF the system disk means
# nothing is lost when the machine or container is rebuilt.
SCAN2SIM_DATA="${SCAN2SIM_DATA:-/data}"

CONDA_ROOT="${CONDA_ROOT:-$SCAN2SIM_DATA/miniconda3}"
CONDA_ENVS="${CONDA_ENVS:-$SCAN2SIM_DATA/conda_envs}"
CONDA_PKGS="${CONDA_PKGS:-$SCAN2SIM_DATA/conda_pkgs}"
REPOS="${REPOS:-$SCAN2SIM_DATA/repos}"          # external checkouts (gaussian-splatting, teleop)
BIN_DIR="${BIN_DIR:-$HOME/.local/bin}"       # executable wrappers (colmap)

MILO_DIR="${MILO_DIR:-$REPO_ROOT/milo}"      # where train.py and mesh_extract_sdf.py live
GS_REPO="${GS_REPO:-$REPOS/gaussian-splatting}"   # INRIA 3DGS, only for --gaussians
ISAAC_DIR="${ISAAC_DIR:-$SCAN2SIM_DATA/isaacsim}"   # Isaac Sim 6.x standalone install
ISAAC_PY="${ISAAC_PY:-$ISAAC_DIR/python.sh}"
VOCAB_TREE="${VOCAB_TREE:-$SCAN2SIM_DATA/vocab_tree_flickr100K_words256K.bin}"
VOCAB_URL="https://demuc.de/colmap/vocab_tree_flickr100K_words256K.bin"

# Conda environments, one per job (built by setup_env.sh)
ENV_COLMAP="${ENV_COLMAP:-scan2sim-colmap}"     # COLMAP 3.11.1
ENV_MILO="${ENV_MILO:-scan2sim-milo}"           # MILo: gaussians -> mesh
ENV_3DGS="${ENV_3DGS:-scan2sim-3dgs}"           # optional: INRIA 3DGS, only for --gaussians
ENV_GEO="${ENV_GEO:-scan2sim-geo}"              # geometry, navigation maps, URDF/MJCF export
ENV_GENESIS="${ENV_GENESIS:-scan2sim-genesis}"  # optional: simulation checks
PY_GEO="${PY_GEO:-$CONDA_ENVS/$ENV_GEO/bin/python}"
