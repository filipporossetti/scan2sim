# scan2sim: full guide

Everything needed to install, run and use the pipeline. For an overview, see the
[README](../../README.md). For *why* each step is the way it is, with the measurements behind it, see
[pipeline-notes.md](pipeline-notes.md).

All commands run from `scan2sim/`.

## Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Capturing a scene](#capturing-a-scene)
- [Running the pipeline](#running-the-pipeline)
- [Using the outputs](#using-the-outputs)
- [Configuration reference](#configuration-reference)
- [Tools](#tools)
- [Troubleshooting](#troubleshooting)

---

## Requirements

| | Minimum | Reference machine |
|---|---|---|
| OS | Linux x86-64 | Ubuntu 24.04 |
| GPU | NVIDIA, CUDA 12.1-capable; 46 GB for the default mesh config | 2 × L40S 46 GB |
| Disk | ~35 GB for the environments + ~10–20 GB per scene | separate data volume |
| Tools | `git`, `curl` (**no `sudo` needed**) | |
| Isaac Sim | **6.x** standalone (for deliverable 5; NuRec for `--gaussians`) | 6.0.1 |

MILo's default mesh config (`veryhighres`) holds 13.5 M Delaunay pivots and fits a 46 GB GPU.
On smaller GPUs use `--mesh-config veryhighres_lowmem` (4.5 M pivots).

Measured run times on one L40S:

| Stage | area3 (330 keyframes) | mc70 (hybrid, 423 images) |
|---|---|---|
| COLMAP (features, matching, mapping) | | ~40 min |
| MILo training + mesh extraction | 5 h 23 min | 5 h 35 min |
| Crop, floor, maps, URDF | 16 min | |
| INRIA 3DGS, 30k iterations (`--gaussians`) | 29 min | |
| USD export + preview | 2 min | |

---

## Installation

### 1. Clone

```bash
git clone https://github.com/filipporossetti/scan2sim.git
cd scan2sim/scan2sim        # the pipeline folder inside the repository
```

**All the commands in this guide run from `scan2sim/`.**

### 2. Choose where heavy data lives

Everything heavy goes to a **data volume**: conda, environments, external checkouts,
scans and outputs. Point it at a disk that outlives the machine:

```bash
export SCAN2SIM_DATA=/data          # default
mkdir -p $SCAN2SIM_DATA/scan2sim_data/{input,output}
ln -s $SCAN2SIM_DATA/scan2sim_data/input  input
ln -s $SCAN2SIM_DATA/scan2sim_data/output output
```

### 3. Install the dependencies

```bash
bash setup_env.sh            # everything required, ~45–75 min (mostly compiling CUDA extensions)
```

Or phase by phase, in this order:

```bash
bash setup_env.sh conda      # Miniconda on $SCAN2SIM_DATA, conda-forge only
bash setup_env.sh repos      # MILo's submodules + DepthAnything checkpoint, INRIA gaussian-splatting
bash setup_env.sh colmap     # COLMAP 3.11.1 (+ vocabulary tree) and a `colmap` wrapper in ~/.local/bin
bash setup_env.sh milo       # env scan2sim-milo: torch 2.3.1+cu121, MILo CUDA extensions
bash setup_env.sh geo        # env scan2sim-geo: open3d, trimesh, coacd, pillow-heif, mujoco
bash setup_env.sh isaac      # verifies the Isaac Sim install

# optional
bash setup_env.sh 3dgs       # env scan2sim-3dgs: only needed for --gaussians
bash setup_env.sh genesis    # env scan2sim-genesis: only for the Genesis checks in tools/checks/
```

Make sure `~/.local/bin` is on your `PATH` (that is where the `colmap` wrapper goes).

| Environment | Holds | Used by |
|---|---|---|
| `scan2sim-colmap` | COLMAP 3.11.1 with CUDA (pinned: 4.x changes options and model format) | Structure from Motion |
| `scan2sim-milo` | MILo (this repository), torch 2.3.1 + cu121, gcc 12 | Mesh reconstruction |
| `scan2sim-geo` | open3d, trimesh, coacd, scipy, pillow-heif, mujoco | Crop, floor, maps, URDF/MJCF |
| `scan2sim-3dgs` | [INRIA gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting) | `--gaussians` only |
| `scan2sim-genesis` | [Genesis](https://github.com/Genesis-Embodied-AI/Genesis) | Optional checks in `tools/checks/` |

### 4. Isaac Sim

Isaac Sim is NVIDIA software under NVIDIA's licence, so the script does not install it.
Install **Isaac Sim 6.x** (standalone) at `$SCAN2SIM_DATA/isaacsim`, or anywhere else and set
`ISAAC_DIR`. Then check it with `bash setup_env.sh isaac`.

Without Isaac Sim the pipeline still produces deliverables 1 and 4: run with `--no-isaac`.

<details>
<summary><b>Build problems <code>setup_env.sh</code> already works around</b></summary>

- pip's build isolation hides torch from the CUDA extensions' `setup.py` → `--no-build-isolation`
- nvcc 12.1 refuses gcc 13 → gcc 12 inside the env
- CMake 4.x rejects `tetra_triangulation`'s minimum version → `CMAKE_POLICY_VERSION_MINIMUM`
- `tetra_triangulation` needs `cmake && make` before `pip install`, otherwise MILo
  silently drops mesh regularisation
- nvdiffrast JIT-compiles its GL plugin and needs EGL/GL headers
- conda-forge's `colmap` does not pull `openimageio` and needs its env on `LD_LIBRARY_PATH`
- MILo does not download the DepthAnything checkpoint the depth-order prior needs

</details>

---

## Capturing a scene

**Polycam**, exported in **keyframes** format (Raw Data). It must contain:

```
<keyframes>/
├── images/     *.jpg      1024×768 frames
├── cameras/    *.json     ARKit pose (t_00 … t_23) and intrinsics (fx, fy, cx, cy) per frame
└── depth/      …          (not required)
```

For the **hybrid** pipeline, also take a folder of photos of the same scene with the
phone's normal camera (JPG, PNG or HEIC, 200–500 photos). The order and the positions
don't matter: exhaustive matching finds what the photos share with the keyframes.

Mesh quality is decided at capture time and cannot be recovered afterwards:

- **Orbit, don't walk in a straight line.** Every surface should be seen from several
  directions. Track length (views per 3D point) should be **≥ 5**.
- **Walk to cover, orbit to resolve.** Walk the whole area for coverage, then circle the
  parts that need accurate geometry.
- **Point the phone at the floor and at the base of walls on purpose.** They are the
  collision geometry, and they are the first thing missed when the phone is held
  forward at chest height. Anything not scanned ends up as *unobserved* in the maps.
- **Long subjects** (conveyors, benches, corridors): several passes (one side, the
  other, overhead), sweeping left–right, with 70–80 % overlap between frames.
- **Use the original video file.** Messaging apps re-encode a 4K video to about 460 × 830 px
  at under 1 Mbit/s (a file named `VIDEO-YYYY-MM-DD-hh-mm-ss.mp4` is the usual sign). Large
  geometry survives, thin parts do not. Transfer the original (`IMG_xxxx.MOV`) by cable,
  AirDrop, or as a *document*.

Put exports under `input/`, e.g. `input/Area_3/` and `input/Area_3_photos/`.

---

## Running the pipeline

> **Long runs:** a full run takes hours. Start it detached, or it dies with your
> terminal session:
> ```bash
> setsid nohup bash pipelines/environment.sh <scene> <keyframes> > /dev/null 2>&1 < /dev/null &
> ```
> Progress goes to `output/<scene>/pipeline.log` either way. Check it with `bash status.sh -w`.
> Do not edit a `pipelines/*.sh` file while a run is using it: bash reads scripts as it goes.

### Standard: keyframes only

```bash
bash pipelines/environment.sh <scene> <keyframes_dir>
bash pipelines/environment.sh area3 input/Area_3                      # example
bash pipelines/environment.sh area3 input/Area_3 --gaussians          # + 3DGS (deliverables 2, 3)
```

### Hybrid: keyframes + photos

```bash
bash pipelines/hybrid.sh <scene> <keyframes_dir> <photos_dir>

# workshop map from 162 keyframes + 416 photos
bash pipelines/hybrid.sh made_map input/Mappa_MADE input/Mappa_MADE_foto
# a single machine tool, textured, depth-order regularisation on
bash pipelines/hybrid.sh mc70 input/MC70_Polycam input/MC70_FOTO --depth-order --as object
```

### Video: filmed while walking through

```bash
bash pipelines/video.sh <scene> <video_or_directory> --anchor <keyframes_dir>
bash pipelines/video.sh hall input/hall.mov --anchor input/Hall_Polycam   # example
```

**The Polycam anchor is required.** A video carries no poses, so on its own it can only give
a mesh in arbitrary units: no metric scale and no vertical, hence no floor at z = 0, no maps,
no URDF and no Isaac scene. The script refuses to start without `--anchor`; `--mesh-only`
builds that unscaled mesh anyway, for inspection.

Frames are not taken at a fixed step. `tools/reconstruction/video_to_frames.py` samples
candidates at `--fps`, splits them into as many windows as the frames wanted (`--target`),
and keeps the sharpest of each, dropping frames too similar to the previous one. For a
workspace filmed by walking **around** it, add `--orbit`: the crop keeps the inside of the
path plus 0.8 m instead of a 4 m band.

Every pipeline ends with the same summary:

```
[18:42:10] ########## DONE ##########
[18:42:10]   1 mesh        : output/area3/1_mesh/mesh.ply  (+ mesh.glb)
[18:42:10]   4 URDF / MJCF : output/area3/4_urdf/environment.urdf  and scene.xml
[18:42:10]   5 Isaac USD   : output/area3/5_isaac_usd/scene.usd
```

### Common options

| Option | Scripts | Effect |
|---|---|---|
| `--gaussians` | all | Also train the INRIA 3DGS and stack it on the mesh: deliverables 2, 3 and `splats.usd` |
| `--iterations 30000` | all, with `--gaussians` | 3DGS iterations |
| `--robot-height 1.30` | environment | Above this height, geometry is not an obstacle |
| `--robot-radius 0.30` | environment | Safety margin around obstacles in the maps |
| `--depth-order` | all | Monocular depth prior. Helps textured scenes, can make the loss NaN on plain walls |
| `--mesh-config NAME` | all | MILo mesh config: `veryhighres` (default), `veryhighres_lowmem`, `highres`, `default`, `lowres` |
| `--gpu N` | all | GPU for COLMAP matching, MILo and 3DGS training (default 0) |
| `--no-isaac` | all | Stop after deliverables 1 and 4 (no Isaac Sim needed) |
| `--orbit` | environment, video | Capture walked around a workspace: keep the inside of the path plus `--margin` (0.8 m) |
| `--margin 4.0` | environment, video | How far beyond the walked path the crop reaches, in metres |
| `--skip-colmap` | all | Reuse `output/<scene>/colmap`, retrain the mesh |
| `--post-only` | environment, object | Reuse COLMAP **and** the mesh: only crop, floor, maps and exports |
| `--as object` | hybrid, video | Post-process as a single object (`object.sh`) instead of an environment |
| `--mesh-only` | hybrid, video | Stop at the MILo mesh |
| `--width 1500` / `--anchors 80` | hybrid, video | Photo or frame resolution / number of Polycam anchor frames |
| `--matcher exhaustive\|sequential` | environment, video | Force the matcher (default: exhaustive up to 600 images) |
| `--anchor <keyframes_dir>` | video | **Required.** Polycam scan of the same scene: metric scale and gravity |
| `--fps 4` / `--target 600` | video | Candidate frames per second of video / frames kept in total |
| `--skip-frames` | video | Reuse the frames already extracted in `output/<scene>/frames` |

Hybrid and video pass any option they do not know on to `environment.sh` / `object.sh`.

**GPU.** `--gpu N` (or `PL_GPU=N`) selects the GPU for matching and training. Before training,
the pipeline waits until that GPU has 12 GB free, logging `GPU<N>: <free>MB free, waiting...`
every two minutes: a busy GPU makes a run wait, not fail. Isaac Sim always uses the first GPU.

### Partial runs

```bash
# only the Isaac stage (and 3DGS with --gaussians), on a scene that already has its mesh
bash pipelines/isaac_scene.sh <scene> [keyframes_dir] [--gaussians [--retrain] [--iterations 30000]]

# only the 3DGS training
bash pipelines/splat_inria.sh <scene> [--iterations 30000]

# redo everything after the mesh (e.g. new robot size), no retraining
bash pipelines/environment.sh <scene> <keyframes_dir> --post-only --robot-height 1.10
```

### Single objects

For one machine or piece of equipment captured in a close orbit, use `object.sh`. It cuts the
subject away from the hall around it and turns it into an **asset** to place in other scenes:

```bash
bash pipelines/object.sh <scene> <keyframes_dir> [--radius 2.5] [--top Z]

# a plastic crate filmed on a bench, 1.1 kg, that a robot can pick up
bash pipelines/object.sh crate input/Crate --support table --mass 1.1
```

| Option | Effect |
|---|---|
| `--support floor\|table` | What the subject stands on. `floor` (default) looks for the floor 1.35 m below the camera and crops 2.5 m around the subject; `table` moves the floor up to the bench and shrinks every length to match |
| `--floor-offset -0.35` | Height of the support below the camera centre. With `--support table` it is a guess, not measured: check the base of the result and set it |
| `--mass KG` | Make the asset a **dynamic** rigid body with this mass. Without it the asset is static |
| `--keep 0.08` | With `--gaussians`: how far from the mesh surface a gaussian may sit and still count as part of the object, in metres |
| `--isolate-args "..."` | Extra arguments for `isolate_subject.py`, e.g. `--box CX CY L W YAW` and `--open-top INSET ZMIN` for an open container |

The asset frame is metres, +Z up, with the **origin at the centre of the object's footprint on
the floor**, long side on X: placing the object means giving it one position and one yaw.
`5_isaac_usd/asset.usd` holds a single prim, `/object`, with no ground plane and no physics
scene, so it adds nothing to the stage it is placed in except the object:

```python
from pxr import UsdGeom
prim = stage.DefinePrim("/World/mc70_1")
prim.GetReferences().AddReference("output/mc70/5_isaac_usd/asset.usd")
UsdGeom.XformCommonAPI(prim).SetTranslate((4.0, -2.5, 0.0))   # floor of the host scene
UsdGeom.XformCommonAPI(prim).SetRotate((0.0, 0.0, 90.0))       # yaw, degrees
```

`--mass KG` writes mass, centre of mass and inertia in `4_urdf/inertia.json`, a floating link
in the URDF, a free joint in the MJCF and a `RigidBodyAPI` with convex colliders in
`asset.usd`. Weigh the object: the geometry gives the shape of the mass, not its amount. With
`--support table` the collision is built from the enclosed volume, so an open container keeps
its bottom. Check the dimensions of `1_mesh/mesh.ply` against the real object before going
further: the table height is a guess.

**Articulated machines.** The static URDF is the starting point: describe links and joints in
a `machine.yaml` (see `tools/export/machine.yaml.example`), then run `tools/export/build_urdf.py`.

### Cleaning a scene by hand

List the regions to remove in `output/<scene>/remove_regions.json` (polygons, circles, boxes,
structures such as racks, wall patches; metres in the final frame). `environment.sh` applies
them on every run, `--post-only` included. The format is documented at the top of
`tools/geometry/remove_regions.py`. `crop_region.py`, `split_floor.py` and `merge_floor.py`
help with hand-drawn crops.

---

## Using the outputs

### Isaac Sim (deliverable 5)

```bash
# on a headless server: the WebRTC streaming app, opened on the stage
$ISAAC_DIR/isaac-sim.streaming.sh --/renderer/multiGpu/enabled=false \
    --/isaac/startup/create_new_stage=false \
    --exec "tools/isaac/open_stage.py $PWD/output/<scene>/5_isaac_usd/scene.usd"
```

Add `--enable omni.rtx.spg` for a stage with gaussians. A `.usd` handed to `isaac-sim.sh` as a
plain argument is ignored; `--exec tools/isaac/open_stage.py` is the way in, and also applies
the viewport settings below. Give it an **absolute** path: with a relative one the stage's
`./mesh.usd` references do not compose and the collision silently disappears.

- Use the **RTX – Real-Time** renderer. Gaussians do not show in Storm.
- The folder is self-contained, with relative references, so it can be copied anywhere.
- **PhysX** collides with the mesh, split into pieces of ≤ 250 k triangles (above ~1 M PhysX
  silently fails to cook the collider). **RTX lidar** hits the mesh too.
- In the GUI, the default light rig casts shadows that show through the gaussians as grey
  patches. Turn it off (*Window → Script Editor*) before judging the render:

  ```python
  import carb.settings
  s = carb.settings.get_settings()
  s.set("/rtx/shadows/enabled", False)
  s.set("/rtx/ambientOcclusion/enabled", False)
  s.set("/rtx/indirectDiffuse/enabled", False)
  s.set("/rtx/sceneDb/ambientLightIntensity", 1.0)
  ```

### URDF / MJCF (deliverable 4)

| Simulator | How |
|---|---|
| Isaac Sim | *File → Import → URDF*, `environment.urdf`, **static base**, collision approximation **convex hull** (the pieces are already convex) |
| ROS / RViz | `environment.urdf` (mesh paths are relative) |
| MuJoCo | `python -m mujoco.viewer --mjcf output/<scene>/4_urdf/scene.xml` |
| Genesis | `scene.add_entity(gs.morphs.MJCF(file="output/<scene>/4_urdf/scene.xml"))` |

For a wheeled or legged robot driving on the floor, `heightfield.npz` is the better collider:
exact on the ground, and it cannot bulge into corridors the way convex pieces do
(Genesis: `gs.morphs.Terrain`).

### 3DGS and overlay (deliverables 2, 3; `--gaussians`)

`3_overlay/gaussians_aligned.ply` is the 3DGS cropped to the mesh's shape and moved into its
metric, Z-up frame: positions, scales, rotations and spherical harmonics are all transformed.
It opens in any 3DGS viewer ([SuperSplat](https://superspl.at/editor)), and
`3_overlay/mesh.ply` in any mesh viewer, with identical coordinates.

---

## Configuration reference

All paths come from [`scan2sim/config.sh`](../config.sh). Any of them can be overridden from
the environment.

| Variable | Default | Meaning |
|---|---|---|
| `SCAN2SIM_DATA` | `/data` | Data volume for everything heavy |
| `CONDA_ROOT` / `CONDA_ENVS` | `$SCAN2SIM_DATA/miniconda3` / `$SCAN2SIM_DATA/conda_envs` | Conda install and environments |
| `MILO_DIR` | `<repo>/milo` | MILo's `train.py` and `mesh_extract_sdf.py` |
| `REPOS` | `$SCAN2SIM_DATA/repos` | External checkouts: gaussian-splatting, teleop |
| `ISAAC_DIR` | `$SCAN2SIM_DATA/isaacsim` | Isaac Sim install |
| `ENV_MILO`, `ENV_GEO`, `ENV_COLMAP`, `ENV_3DGS`, `ENV_GENESIS` | `scan2sim-*` | Environment names |

Pipeline tuning (environment variables):

| Variable | Default | Meaning |
|---|---|---|
| `PL_GPU` | `0` | GPU for matching and training (same as `--gpu`) |
| `PL_MESH_CONFIG` | `veryhighres` | MILo mesh config (same as `--mesh-config`) |
| `PL_DEPTH_ORDER` | off | `1` enables the depth-order prior (same as `--depth-order`) |
| `PL_GAUSSIANS` | off | `1` for `isaac_scene.sh` is the same as `--gaussians` |
| `PL_MAX_IMAGES` | `600` | Above this, images are subsampled evenly in time (0 = never) |
| `PL_BA_THRESHOLD` | `1.2` | Bundle adjustment runs only above this reprojection error (px) |
| `PL_SIFT_DEFAULT` | off | `1` restores COLMAP's default SIFT thresholds |
| `PL_RETRIES` | `3` | Retries when MILo's loss goes NaN before anything was saved |
| `PL_RESUME` | off | `1` resumes MILo training from the last `chkpnt*.pth` (4000, 8000, 12000, 16000) |
| `PL_GPU_HOLD_MB` | `30000` | GPU memory MILo reserves up front on a shared GPU (`0` disables, see `gpu_hold.py`) |
| `TORCH_CUDA_ARCH_LIST` | detected | CUDA architecture for JIT-compiled extensions |

---

## Tools

Every script documents its own usage in its docstring (or `--help`). Python tools run in
`scan2sim-geo` unless they say `$ISAAC_PY` (Isaac Sim's interpreter).

| Folder | What | Main scripts |
|---|---|---|
| `tools/reconstruction/` | Around MILo | `compute_scale.py` (metric scale from ARKit), `video_to_frames.py`, `export_ckpt_ply.py` (recover a run from its checkpoint), `gpu_hold.py` (keep GPU memory on a shared GPU) |
| `tools/geometry/` | Mesh processing | `crop_environment.py`, `fill_floor.py`, `crop_object.py`, `isolate_subject.py`, `asset_frame.py`, `remove_regions.py`, hand-editing helpers |
| `tools/navigation/` | Maps for planners | `nav_map.py`, `walkable_map.py`, `export_heightfield.py`, `make_collider.py` |
| `tools/export/` | Simulator packages | `export_sim.py` (URDF + MJCF), `build_urdf.py` (articulated machines), `check_parts.py` |
| `tools/isaac/` | Isaac stage | `export_isaac_nurec.py` (deliverable 5), `render_isaac_preview.py`, `open_stage.py` |
| `tools/scene/` | Task scenes | `place_asset.py` (an object on a table), `add_rack.py` (a synthetic rack with bars), `bar_from_cad.py` (a bar from CAD), `place_robot.py` (a robot in a posture) |
| `tools/robot/` | Robots | `build_x2_urdf.py`, `import_robot.py` (URDF → USD articulation), `plan_x2_pick.py` / `plan_x2_transfer.py` (IK two-handed picks), `play_x2_pick.py` (replay in PhysX), `urdf_kin.py` |
| `tools/checks/` | Verification | MuJoCo/Genesis: `physics_check.py`, `grasp_check.py`, `render_*.py`. Isaac: `physics_check_isaac.py`, `grasp_check_isaac.py`, `settle_check_isaac.py` |

A task scene, for example:

```bash
# put the asset on the largest table-height surface of the environment
$ISAAC_PY tools/scene/place_asset.py output/<scene>/5_isaac_usd \
    output/<object>/5_isaac_usd/asset.usd --name crate [--surface N]
# let PhysX run and confirm it stays where it was put
$ISAAC_PY tools/checks/settle_check_isaac.py \
    --usd output/<scene>/5_isaac_usd/task.usda --prim /World/crate --out /tmp/settle
```

---

## Troubleshooting

<details>
<summary><b>A run died halfway: how to resume</b></summary>

- **Log cut off mid progress bar, with no traceback, no OOM and no CUDA error:** the process
  was killed from outside, typically because it was not started with `setsid`. Nothing is
  wrong with the scene.
- **Resume the training where it stopped:** `PL_RESUME=1 bash pipelines/<script>.sh ...
  --skip-colmap` (plus `--skip-frames` for video) restarts MILo from the last checkpoint.
- **Restart the training from zero, keeping COLMAP:** move the old `output/<scene>/recon`
  aside first, or its checkpoints get picked up as a finished run. Then add `--skip-colmap`.
- **The mesh exists and only post-processing failed:** use `--post-only`.
- **Training died after saving a checkpoint:** the pipeline rebuilds the point cloud from the
  last `chkpnt*.pth` by itself (`tools/reconstruction/export_ckpt_ply.py`).

</details>

<details>
<summary><b>The scene comes out tilted, or the floor fill cuts through the floor</b></summary>

Read the line `[crop] level: floor plane N deg off the ARKit vertical` in the log. More than a
couple of degrees means ARKit's vertical was wrong and the scene was levelled on the floor
instead. If no floor plane was found, the ARKit vertical is kept: check that the capture shows
enough floor. `--no-level` on `tools/geometry/crop_environment.py` disables the correction.

</details>

<details>
<summary><b>Loss goes NaN</b></summary>

Almost always the depth-order prior on plain walls. Run without `--depth-order`. The pipeline
already retries up to `PL_RETRIES` times when nothing was saved.

</details>

<details>
<summary><b>GPU out of memory</b></summary>

During mesh extraction the pipeline retries marching tetrahedra on the CPU by itself. If
training runs out of memory, use `--mesh-config veryhighres_lowmem`. On a GPU shared with other
jobs, `gpu_hold.py` (on by default) keeps the memory MILo reached instead of releasing it
between peaks.

</details>

<details>
<summary><b>SfM registers few images</b></summary>

- Keep the PINHOLE model. Polycam images are already undistorted, and `OPENCV` made one scene
  register 56 / 264 images instead of 264 / 264.
- Closed orbits need exhaustive matching. Sequential matching missed the loop closure: 93 / 222.
- Below 50 registered images the run stops rather than reconstruct a fragment.

</details>

<details>
<summary><b>Isaac shows an empty stage, or the render looks grainy or grey</b></summary>

Open the stage with `--exec tools/isaac/open_stage.py <absolute path>` (a plain `.usd` argument
is ignored), and apply the four viewport settings in [Using the outputs](#isaac-sim-deliverable-5).
On a headless server use `isaac-sim.streaming.sh`: `isaac-sim.sh` starts no stream there.

</details>

More background, with the measurements behind each choice:
[`scan2sim/docs/pipeline-notes.md`](pipeline-notes.md).

---

