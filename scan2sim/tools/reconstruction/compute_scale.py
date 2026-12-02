"""Print the COLMAP-to-metres scale, comparing COLMAP camera centres with the Polycam poses.

Distances between pairs of camera centres are scale-free in shape, so the median ratio of
metric (ARKit) to COLMAP distances is the scale factor, robust to a few bad poses.

Usage:
  python tools/reconstruction/compute_scale.py <colmap_images_txt> <keyframes_dir>
"""
import json
import os
import sys

import numpy as np


def qR(qw, qx, qy, qz):
    n = np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
                     [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
                     [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)]])


COLMAP_TXT, KF = sys.argv[1], sys.argv[2]
lines = [l for l in open(COLMAP_TXT) if not l.startswith("#")]
Cc, names = {}, []
for i in range(0, len(lines), 2):
    p = lines[i].split()
    if len(p) < 10:
        continue
    R = qR(*map(float, p[1:5]))
    t = np.array(list(map(float, p[5:8])))
    # Match on the basename: a hybrid capture registers its images as anchor/<ts>.jpg,
    # and with the folder prefix no name ever matched a keyframe - the scale came out empty.
    nm = os.path.splitext(os.path.basename(p[9]))[0]
    Cc[nm] = -R.T @ t
    names.append(nm)
Cp = {}
for f in os.listdir(f"{KF}/cameras"):
    if f.endswith(".json"):
        c = json.load(open(f"{KF}/cameras/{f}"))
        Cp[os.path.splitext(f)[0]] = np.array([c["t_03"], c["t_13"], c["t_23"]])
common = [n for n in names if n in Cp]
if len(common) < 2:
    sys.exit(f"only {len(common)} COLMAP images match a keyframe in {KF}/cameras")
A = np.array([Cc[n] for n in common])
B = np.array([Cp[n] for n in common])
rng = np.random.default_rng(0)
idx = rng.choice(len(A), (30000, 2))
idx = idx[idx[:, 0] != idx[:, 1]]
da = np.linalg.norm(A[idx[:, 0]] - A[idx[:, 1]], axis=1)
db = np.linalg.norm(B[idx[:, 0]] - B[idx[:, 1]], axis=1)
ok = da > 1e-6
print(f"{np.median(db[ok] / da[ok]):.4f}")
