"""Run a PyTorch script while holding on to the GPU memory it gets.

The GPUs here are shared with jobs we do not control, and CUDA has no notion of who was
there first: memory belongs to whoever asks while it is free. MILo frees its cache all
the time - train.py and the mesh regularizer call torch.cuda.empty_cache() every few
iterations - so between two peaks the memory it just used looks free to everyone else.
On 2026-10-13 another job took 16.5 GB in one of those gaps, and the next peak of
marching tetrahedra ran out of memory: five times in one night, hours of training lost.

So, before the script starts:
  - torch.cuda.empty_cache() becomes a no-op: what the script reaches, it keeps;
  - --hold-mb of memory is allocated and released into PyTorch's cache, which keeps it
    reserved: the peak is ours from the first second, not from when it is first reached.
    The hold is capped at the free memory minus --margin-mb, left for allocations that
    bypass PyTorch (nvdiffrast's GL buffers, CUDA extensions).

PyTorch still releases its cache by itself before raising an out-of-memory error, so
holding the memory cannot make the script itself fail where it would have succeeded.

Usage (from the directory of the script, as the script expects):
    python gpu_hold.py [--hold-mb 30000] [--margin-mb 4000] train.py <its arguments>
Environment: PL_GPU_HOLD_MB / PL_GPU_MARGIN_MB as defaults, PL_GPU_HOLD_MB=0 disables.
"""
import os
import runpy
import sys


def main():
    hold = int(os.environ.get("PL_GPU_HOLD_MB", 30000))
    margin = int(os.environ.get("PL_GPU_MARGIN_MB", 4000))
    args = sys.argv[1:]
    while args and args[0] in ("--hold-mb", "--margin-mb"):
        if args[0] == "--hold-mb":
            hold = int(args[1])
        else:
            margin = int(args[1])
        args = args[2:]
    if not args:
        sys.exit(__doc__)
    script = os.path.abspath(args[0])

    if hold > 0:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            mb = min(hold, free // 2**20 - margin)
            if mb > 0:
                block = torch.empty(mb * 2**20, dtype=torch.uint8, device="cuda")
                del block                      # back into the cache, still reserved
            torch.cuda.empty_cache = lambda: None
            print(f"[gpu_hold] GPU{os.environ.get('CUDA_VISIBLE_DEVICES', '?')}: "
                  f"{free / 2**30:.1f} GB free of {total / 2**30:.1f}, holding "
                  f"{max(mb, 0) / 1024:.1f} GB; empty_cache disabled", flush=True)

    # run the script as if it had been started directly
    sys.argv = [script] + args[1:]
    sys.path.insert(0, os.path.dirname(script))
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
