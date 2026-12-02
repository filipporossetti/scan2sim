"""Put a cleaned-up objects mesh back together with the floor split_floor.py set aside.

The floor is not regenerated: it is exactly the plane split_floor.py wrote out, welded
back on unchanged. Whatever editing happened to the objects mesh in between - deleting
scan debris, fixing a bad triangle, anything a modelling tool did to it - is carried
through untouched; only the two pieces are concatenated.

Usage:
  python tools/geometry/merge_floor.py <objects_in> <floor_in.ply> <out.ply>
"""
import argparse

import open3d as o3d


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("objects")
    ap.add_argument("floor")
    ap.add_argument("out")
    a = ap.parse_args()

    objects = o3d.io.read_triangle_mesh(a.objects)
    floor = o3d.io.read_triangle_mesh(a.floor)
    if objects.is_empty():
        raise SystemExit(f"[merge] mesh empty or unreadable: {a.objects}")
    if floor.is_empty():
        raise SystemExit(f"[merge] mesh empty or unreadable: {a.floor}")
    print(f"[merge] objects: {len(objects.triangles):,} faces, "
          f"floor: {len(floor.triangles):,} faces")

    out = objects + floor
    out.compute_vertex_normals()
    o3d.io.write_triangle_mesh(a.out, out)
    print(f"[merge] -> {len(out.triangles):,} faces -> {a.out}")


if __name__ == "__main__":
    main()
