<div align="center">

# scan2sim

**Phone scan in, simulation-ready digital twin out.**

Walk through a room with a phone. One command turns that capture into a metric, gravity-aligned
environment that loads straight into **Isaac Sim**, **MuJoCo**, **Genesis** and **ROS**, with
collision geometry and navigation maps.

<p>
  <img alt="COLMAP" src="https://img.shields.io/badge/SfM-COLMAP%203.11-2E7D32">
  <img alt="MILo" src="https://img.shields.io/badge/surface-MILo-6A4CE2">
  <img alt="3DGS" src="https://img.shields.io/badge/appearance-3D%20Gaussian%20Splatting-F47230">
  <img alt="Isaac Sim" src="https://img.shields.io/badge/Isaac%20Sim-6.x-76B900?logo=nvidia&logoColor=white">
  <img alt="Formats" src="https://img.shields.io/badge/exports-USD%20%7C%20URDF%20%7C%20MJCF-257DE0">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white">
</p>

<img src="scan2sim/docs/assets/orbit.gif" width="90%" alt="Orbit around a reconstructed workshop mesh">

<sub>A 17 × 21 m workshop reconstructed from 162 phone keyframes and 416 photos, at metric scale, with the floor at z = 0.</sub>

[What you get](#what-you-get) ·
[Gallery](#gallery) ·
[How it works](#how-it-works) ·
[Quick start](#quick-start) ·
[Full guide](scan2sim/docs/GUIDE.md) ·
[Design notes](scan2sim/docs/pipeline-notes.md)

</div>

---

## From capture to simulator

<p align="center">
  <img src="scan2sim/docs/assets/scan_to_sim.jpg" width="100%" alt="Phone keyframe, depth prior, reconstructed mesh normals, Isaac Sim scene">
</p>

A robot needs more from a digital twin than a pretty picture. Its size has to be right, gravity has to point
down, and it has to know where it can collide, where it can drive, and what was never seen at all. scan2sim
is built around those requirements:

- **Metric and gravity-aligned by construction.** The scale and the vertical come from the phone's ARKit poses, so
  a doorway in the mesh is as wide as the real one. The vertical is then checked against the floor plane, because
  ARKit can be off by tens of degrees, and the scene is re-levelled on the floor when it is.
- **Geometry and appearance in one frame.** MILo produces the mesh used for collision and lidar. With
  `--gaussians`, a photometric 3DGS is trained on the *same* camera model, so it lines up with the mesh exactly,
  with no registration step.
- **Unknown is not free.** The navigation maps keep *never scanned* as its own class, so a planner never drives
  into a blind spot.
- **Checked, not just exported.** Every scene can be tested in PhysX: cubes dropped and thrown at it, objects left
  to settle, robots imported to run a pick.

---

## What you get

One command runs the whole chain. Each scene ends with numbered deliverables in `output/<scene>/`:

| # | Deliverable | Use it for |
|:-:|---|---|
| **1** | `1_mesh/`: cleaned mesh, continuous floor at **z = 0**, `.ply` + light `.glb` | Blender, CAD, any viewer |
| **4** | `4_urdf/`: `environment.urdf` + `scene.xml` (MJCF), convex collision pieces | ROS, MuJoCo, Genesis, Isaac URDF importer |
| **5** | `5_isaac_usd/`: `scene.usd` with visual + PhysX collision (+ splats) | Isaac Sim: cameras, RTX lidar, physics |
| 2 · 3 | with `--gaussians`: INRIA 3DGS, and the same 3DGS aligned to the mesh frame | SuperSplat, 3DGS viewers, Isaac NuRec |
| + | `nav_map.png` / `nav_grid.npz`, `walkable.png`, `heightfield.npz` | Path planners, wheeled and legged robots |

---

## Gallery

<table>
  <tr>
    <td width="50%"><img src="scan2sim/docs/assets/mesh_dollhouse.jpg" alt="Coloured mesh of the workshop seen from above"></td>
    <td width="50%"><img src="scan2sim/docs/assets/walkthrough.gif" alt="Camera walk-through of the 3DGS layer"></td>
  </tr>
  <tr>
    <td><b>Mesh</b>: geometry for collision and lidar, with vertex colour</td>
    <td><b>3DGS layer</b> (<code>--gaussians</code>): what a camera sees, walking through</td>
  </tr>
  <tr>
    <td><img src="scan2sim/docs/assets/collision.jpg" alt="Convex collision decomposition of a scene"></td>
    <td><img src="scan2sim/docs/assets/walkable.jpg" alt="Walkable map for a robot"></td>
  </tr>
  <tr>
    <td><b>Collision</b>: convex pieces (CoACD) for URDF/MJCF, floor kept as one plane</td>
    <td><b>Walkable map</b> for a 1.30 m robot of radius 0.30 m. Grey means never scanned, which is not the same as free</td>
  </tr>
  <tr>
    <td><img src="scan2sim/docs/assets/object_orbit.gif" alt="A CNC machining centre isolated as a standalone asset"></td>
    <td><img src="scan2sim/docs/assets/overlay.jpg" alt="Isaac Sim render: 3DGS over the collision mesh"></td>
  </tr>
  <tr>
    <td><b>Object mode</b>: one machine cut out of the hall, on its own floor plate, ready to place in another scene</td>
    <td><b>Isaac Sim</b>, RTX Real-Time: gaussians for the camera over the mesh used for physics</td>
  </tr>
</table>

---

## How it works

```mermaid
flowchart LR
    C["📱 Capture<br/>Polycam keyframes<br/>(+ photos or video)"] --> S["Structure from Motion<br/>COLMAP<br/>adaptive matching"]
    S --> M["Surface<br/>MILo<br/>Gaussians → SDF mesh"]
    M --> E["Environment<br/>metric scale · levelled floor<br/>crop · cleanup"]
    E --> N["Navigation<br/>nav grid · walkable<br/>height field"]
    E --> U["URDF / MJCF<br/>convex decomposition"]
    E --> I["Isaac USD<br/>collision split for PhysX"]
    S -. "--gaussians" .-> G["3DGS<br/>same cameras,<br/>aligned to mesh"]
    G -.-> I
```

Three capture modes, one set of deliverables:

| Pipeline | Input | Choose it when |
|---|---|---|
| `environment.sh` | Polycam keyframes | quick captures, large walkthroughs |
| `hybrid.sh` | keyframes **+** a folder of full-resolution photos | the detail matters: machines, texture, small objects |
| `video.sh` | video(s) **+** a Polycam scan as metric anchor | filming is quicker, or the capture already exists as video |
| `object.sh` / `--as object` | a close orbit around one subject | a single machine or object as a standalone asset |

The photos and the video frames are tied to the keyframes' metric ARKit poses through one joint COLMAP model.
The video frames are picked automatically for sharpness and coverage.

---

## Quick start

**Requirements:** Linux x86-64 and an NVIDIA GPU with CUDA 12.1. 46 GB of GPU memory is needed for the default mesh
config, and `veryhighres_lowmem` runs on less. Isaac Sim 6.x is needed for deliverable 5. No `sudo` needed.

```bash
git clone https://github.com/filipporossetti/scan2sim.git
cd scan2sim/scan2sim

bash setup_env.sh                                   # conda envs, COLMAP, MILo CUDA extensions (~45–75 min)

bash pipelines/environment.sh area3 input/Area_3    # keyframes only
bash pipelines/hybrid.sh lab input/Lab input/Lab_photos            # keyframes + photos
bash pipelines/video.sh hall input/hall.mov --anchor input/Hall    # video, anchored to a scan

bash status.sh -w                                   # follow running jobs and deliverables
```

Then open the result in a simulator:

```bash
python -m mujoco.viewer --mjcf output/area3/4_urdf/scene.xml        # MuJoCo
# Isaac Sim: output/area3/5_isaac_usd/scene.usd (see the guide for the headless streaming app)
```

Capture tips, every option, partial re-runs, hand-cleaning a scene, task scenes and troubleshooting are in the
**[full guide](scan2sim/docs/GUIDE.md)**.

### Run times (one L40S)

| Stage | 330 keyframes | hybrid, 423 images |
|---|---|---|
| COLMAP | | ~40 min |
| MILo training + mesh extraction | 5 h 23 min | 5 h 35 min |
| Crop, floor, maps, URDF | 16 min | |
| 3DGS, 30k iterations (`--gaussians`) | 29 min | |
| USD export + preview | 2 min | |

---

## Repository layout

This repository is a **fork of [MILo](https://github.com/Anttwo/MILo)** (Mesh-in-the-Loop Gaussian Splatting),
the surface reconstruction at the core of the pipeline. The pipeline itself lives in `scan2sim/`:

```
.
├── scan2sim/            ← the pipeline
│   ├── pipelines/       entry points: environment, hybrid, video, object, isaac_scene, …
│   ├── tools/           Python stages: reconstruction, geometry, navigation, export, isaac, robot, checks
│   ├── docs/            GUIDE.md (how to use it) · pipeline-notes.md (why it works this way)
│   ├── setup_env.sh     installer, phase by phase
│   ├── config.sh        paths and environment names, all overridable
│   └── status.sh        running jobs, GPUs, deliverables per scene
├── milo/                MILo (upstream) + the fixes below
├── submodules/          MILo's CUDA extensions, Depth-Anything-V2, nvdiffrast
└── README_MILo.md       MILo's original README
```

<details>
<summary><b>What this fork changes in MILo</b> (one commit on top of upstream)</summary>

| File | Change |
|---|---|
| `milo/regularization/regularizer/depth_order.py` | The depth prior is normalised by its own range, which is zero on a uniform image (a blown-out wall, a backlit window). The resulting NaN silently poisoned the loss. A constant prior is now used instead. |
| `milo/regularization/regularizer/mesh.py` | `>=` instead of `>`: a run resumed with `--start_checkpoint` past `learnable_sdf_reset_stop_iter` no longer asserts on its first step. |
| `milo/configs/mesh/veryhighres_lowmem.yaml` | `veryhighres` with 4.5 M Delaunay pivots instead of 13.5 M, for GPUs under 46 GB. |
| `.gitmodules` | Submodules over https, so they clone without an SSH key. |

To pull in new MILo work: `git remote add upstream https://github.com/Anttwo/MILo.git && git fetch upstream && git merge upstream/master`.
Upstream only touches MILo's files, so `scan2sim/` never conflicts.

</details>

---

## Licences

This repository **contains MILo**, so MILo's licence ([`LICENSE.md`](LICENSE.md)) applies to it as a whole.

| Component | Licence | Note |
|---|---|---|
| [MILo](https://github.com/Anttwo/MILo) (this fork) | Inria / MPII Gaussian-Splatting License | **Non-commercial: research and evaluation only** |
| [gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting) | Inria / MPII Gaussian-Splatting License | **Non-commercial: research and evaluation only** |
| [COLMAP](https://colmap.github.io) | BSD-3-Clause | |
| [Isaac Sim](https://developer.nvidia.com/isaac/sim) | NVIDIA Isaac Sim licence | installed separately |
| [coacd](https://github.com/SarahWeiii/CoACD), [open3d](https://www.open3d.org), [trimesh](https://trimesh.org) | MIT | |

> **Commercial use.** MILo and INRIA 3DGS forbid commercial use without prior consent from the
> licensors (Inria: `stip-sophia.transfert@inria.fr`). This includes delivering scans or
> derived assets to a customer. Settle it before any paid engagement.

## Acknowledgements

Built on [MILo](https://github.com/Anttwo/MILo) by Guédon et al., [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
by Kerbl et al., [COLMAP](https://colmap.github.io), [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)
and [CoACD](https://github.com/SarahWeiii/CoACD).
