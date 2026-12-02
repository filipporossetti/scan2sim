"""Check the hand-segmented parts before building the URDF.

The typical failure is silent: Blender exports OBJ with the Y-up axis conversion, and
the parts come out rotated 90 degrees relative to the original mesh. The URDF is then
generated without a single error and the machine lies on its side. This catches it by
comparing every part against the reference mesh.

Usage:
  python tools/export/check_parts.py [--ref output/<scene>/object.ply]
"""
import argparse
import os
import sys

import numpy as np
import open3d as o3d
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=os.path.join(HERE, "machine.yaml"))
    ap.add_argument("--ref", required=True, help="reference mesh the parts were cut from")
    a = ap.parse_args()

    spec = yaml.safe_load(open(a.spec))
    pdir = os.path.normpath(os.path.join(os.path.dirname(a.spec), spec.get("mesh_dir", "parts")))
    ref = o3d.io.read_triangle_mesh(a.ref)
    if ref.is_empty():
        sys.exit(f"[ERROR] reference unreadable: {a.ref}")
    RV = np.asarray(ref.vertices)
    rlo, rhi = RV.min(0), RV.max(0)
    print(f"reference : {a.ref}")
    print(f"              {len(ref.triangles):,} faces | x {rlo[0]:.2f}..{rhi[0]:.2f}  "
          f"y {rlo[1]:.2f}..{rhi[1]:.2f}  z {rlo[2]:.2f}..{rhi[2]:.2f} m\n")

    problemi = 0
    tot_f = 0
    print(f"{'part':14} {'faces':>9}  {'extent XYZ (m)':>22}  {'z base':>7}  status")
    print("-" * 78)
    for l in spec["links"]:
        name, fn = l["name"], l["mesh"]
        p = os.path.join(pdir, fn)
        if not os.path.exists(p):
            print(f"{name:14} {'-':>9}  {'':>22}  {'':>7}  MISSING ({fn})")
            problemi += 1
            continue
        m = o3d.io.read_triangle_mesh(p)
        if m.is_empty():
            print(f"{name:14} {'-':>9}  {'':>22}  {'':>7}  EMPTY")
            problemi += 1
            continue
        V = np.asarray(m.vertices)
        lo, hi = V.min(0), V.max(0)
        ext = hi - lo
        tot_f += len(m.triangles)
        note = []
        # outside the reference volume (with margin): axes converted or part moved
        if (lo < rlo - 0.5).any() or (hi > rhi + 0.5).any():
            note.append("OUT OF PLACE (axes converted on export?)")
        # a part flatter in Z than expected suggests a Y<->Z swap
        if ext[2] < 0.05 and max(ext[0], ext[1]) > 0.5:
            note.append("flattened on Z (Y-up?)")
        if lo[2] < -0.1:
            note.append(f"below the floor (z={lo[2]:.2f})")
        if not m.has_vertex_colors():
            note.append("no colours")
        status = "; ".join(note) if note else "ok"
        if note:
            problemi += 1
        print(f"{name:14} {len(m.triangles):9,}  "
              f"{ext[0]:6.2f} x{ext[1]:6.2f} x{ext[2]:6.2f}  {lo[2]:7.2f}  {status}")

    print("-" * 78)
    print(f"total faces across parts: {tot_f:,}  (reference {len(ref.triangles):,}, "
          f"{100*tot_f/max(len(ref.triangles),1):.0f}%)")
    if tot_f < len(ref.triangles) * 0.3:
        print("[WARNING] you exported less than a third of the mesh: parts missing?")
    print(f"\n{'ALL OK' if not problemi else f'{problemi} problems to fix'}")
    return 1 if problemi else 0


if __name__ == "__main__":
    sys.exit(main())
