"""Drop the floating debris a Gaussian reconstruction leaves around the real surface.

Surface extraction produces one large connected component for the scene plus thousands
of tiny islands - Gaussians that settled in mid-air where no camera could contradict
them. They are a few percent of the faces but they dominate the bounding box and show
up as visible dirt. Anything smaller than --min-faces goes.

    python clean_mesh.py in.ply out.ply [--min-faces 1000]
"""
import argparse
import numpy as np
import trimesh


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--min-faces", type=int, default=1000,
                    help="drop connected components smaller than this (default: 1000)")
    args = ap.parse_args()

    mesh = trimesh.load(args.input, process=False)
    print(f"in : {len(mesh.faces):,} faces, {len(mesh.vertices):,} vertices")

    components = trimesh.graph.connected_components(mesh.face_adjacency, min_len=1)
    keep = [c for c in components if len(c) >= args.min_faces]
    if not keep:
        raise SystemExit(f"no component reaches {args.min_faces} faces - lower --min-faces")

    mask = np.zeros(len(mesh.faces), dtype=bool)
    mask[np.concatenate(keep)] = True
    dropped = len(components) - len(keep)
    print(f"     dropping {dropped:,} components, {(~mask).sum():,} faces "
          f"({(~mask).mean() * 100:.2f}%)")

    mesh.update_faces(mask)
    mesh.remove_unreferenced_vertices()
    mesh.export(args.output)
    print(f"out: {len(mesh.faces):,} faces, {len(mesh.vertices):,} vertices -> {args.output}")

    extent = mesh.bounds[1] - mesh.bounds[0]
    print(f"     extent {extent[0]:.2f} x {extent[1]:.2f} x {extent[2]:.2f}")


if __name__ == "__main__":
    main()
