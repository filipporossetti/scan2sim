"""Write the point cloud a training run would have saved, from one of its checkpoints.

Training only writes `point_cloud/iteration_N/point_cloud.ply` at its save iterations.
If a run dies after the last checkpoint but before the finish line, the checkpoint holds
a perfectly good model that the mesh extractor cannot read. This rebuilds the model
exactly as train.py does, restores the checkpoint into it, and calls the same save_ply.

Run from the MILo directory, with the same flags the training used, e.g.

    python export_ckpt_ply.py -s <colmap> -m <recon> --rasterizer radegs \
        --decoupled_appearance --dense_gaussians --data_device cpu \
        --start_checkpoint <recon>/chkpnt16000.pth
"""
import os
import sys
import torch
from argparse import ArgumentParser
from arguments import ModelParams, OptimizationParams, PipelineParams
from scene import Scene, GaussianModel
from utils.general_utils import safe_state

parser = ArgumentParser(description="Export a point cloud from a training checkpoint")
lp = ModelParams(parser)
op = OptimizationParams(parser)
pp = PipelineParams(parser)
parser.add_argument("--start_checkpoint", type=str, required=True)
parser.add_argument("--no_mesh_regularization", action="store_true")
parser.add_argument("--dense_gaussians", action="store_true")
parser.add_argument("--decoupled_appearance", action="store_true", default=False)
parser.add_argument("--disable_mip_filter", action="store_true", default=False)
parser.add_argument("--warn_until_iter", type=int, default=3_000)
parser.add_argument("--rasterizer", type=str, default="radegs")
parser.add_argument("--quiet", action="store_true")
args = parser.parse_args(sys.argv[1:])
safe_state(args.quiet)

dataset, opt = lp.extract(args), op.extract(args)
use_mip_filter = not args.disable_mip_filter
learn_occupancy = not args.no_mesh_regularization

gaussians = GaussianModel(
    sh_degree=0,
    use_mip_filter=use_mip_filter,
    learn_occupancy=learn_occupancy,
    use_appearance_network=args.decoupled_appearance,
)
scene = Scene(dataset, gaussians, resolution_scales=[1, 2])
gaussians.training_setup(opt)

model_params, first_iter = torch.load(args.start_checkpoint)
gaussians.restore(model_params, opt)
print(f"[INFO] Restored {gaussians._xyz.shape[0]} Gaussians from iteration {first_iter}.")

# The 3D Mip filter is recomputed from the cameras, not stored in the checkpoint.
gaussians.init_culling(len(scene.getTrainCameras()))
if use_mip_filter:
    gaussians.compute_3D_filter(
        cameras=scene.getTrainCameras_warn_up(
            first_iter + 1, args.warn_until_iter, scale=1.0, scale2=2.0
        ).copy()
    )

path = os.path.join(dataset.model_path, "point_cloud", f"iteration_{first_iter}", "point_cloud.ply")
gaussians.save_ply(path)
print(f"[INFO] Wrote {path}")
