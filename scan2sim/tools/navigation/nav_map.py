"""A clean navigation map from a metric environment mesh (floor at z=0).

The raw plan is unusable for navigation: single noisy triangles become isolated
obstacle cells, and the result is a speckle that hides the real structure. Here the
grid is cleaned morphologically:

  - opening  : removes isolated obstacles (noise), keeps extended ones (machines)
  - closing  : fills holes inside obstacles, which would otherwise look like passages
  - distance : how far each cell is from the nearest obstacle, which gives both the
               safety margin (the robot radius) and the cost map

It always distinguishes FREE / OCCUPIED / UNOBSERVED: "no data" is not "it is free",
and sending a robot where you never looked is the fastest way to make it crash.

Free is not one thing either. Skimming a machine and taking the middle of the aisle
both reach the far end, and a binary map calls them equal; the cost map does not. It
follows the ROS/Nav2 convention, so a planner can read it with no translation:

  254 LETHAL     the cell holds an obstacle
  253 INSCRIBED  closer than the robot radius: its body is in the obstacle already
  1..252         decaying with distance, out to the inflation radius
  0              free, and far enough that the obstacle stops mattering
  255 UNKNOWN    never scanned

Usage:
  python tools/navigation/nav_map.py <environment.ply> <out.png> [--robot-height 1.30]
                              [--robot-radius 0.30] [--cell 0.05]
                              [--inflation-radius 0.60] [--cost-scaling-factor 10]
"""
import argparse, sys
import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw
from scipy import ndimage

# Cost values follow the ROS/Nav2 convention, so the grid can go to a planner as it is.
LETHAL, INSCRIBED, MAX_INFLATED, UNKNOWN = 254, 253, 252, 255
# 6 * 0.05 is 0.30000000000000004, which is not <= 0.30. Comparing metres exactly costs
# a whole ring of cells at the edge of the margin, so every comparison gets this slack.
EPS = 1e-9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh"); ap.add_argument("out")
    ap.add_argument("--cell", type=float, default=0.05, help="cell side in metres")
    ap.add_argument("--robot-height", type=float, default=1.30)
    ap.add_argument("--robot-radius", type=float, default=0.30,
                    help="safety margin around obstacles")
    ap.add_argument("--clearance", type=float, default=0.05,
                    help="below this height it is floor, not an obstacle")
    ap.add_argument("--min-obstacle", type=float, default=0.05,
                    help="minimum area in m2 for an obstacle to be real rather than noise")
    ap.add_argument("--inflation-radius", type=float, default=None,
                    help="how far an obstacle makes the floor expensive, in metres. "
                         "Within --robot-radius the cost is flat, since the robot hits it "
                         "there whatever the planner thinks; from there out to here it "
                         "decays. Default: twice the robot radius")
    ap.add_argument("--cost-scaling-factor", type=float, default=10.0,
                    help="how fast the cost decays past the robot radius. High sends the "
                         "robot close to the machines, low keeps it mid-aisle. The curve "
                         "is cut off at the inflation radius, so too low a value leaves a "
                         "step there, from an expensive cell to a free one with nothing "
                         "between them. The printout says how big that step is")
    ap.add_argument("--npz", default=None, help="also save the grid for a planner")
    a = ap.parse_args()

    m = o3d.io.read_triangle_mesh(a.mesh)
    if m.is_empty():
        sys.exit(f"[ERROR] mesh unreadable: {a.mesh}")
    V = np.asarray(m.vertices); F = np.asarray(m.triangles)
    T = V[F]; cen = T.mean(1)

    lo = V[:, :2].min(0); hi = V[:, :2].max(0)
    nx, ny = (np.ceil((hi - lo) / a.cell).astype(int) + 1)
    gx = np.clip(((cen[:, 0] - lo[0]) / a.cell).astype(int), 0, nx - 1)
    gy = np.clip(((cen[:, 1] - lo[1]) / a.cell).astype(int), 0, ny - 1)

    seen = np.zeros((nx, ny), bool)      # cell with geometry: we observed it
    block = np.zeros((nx, ny), bool)     # cell with an obstacle in the robot band
    np.logical_or.at(seen, (gx, gy), True)
    hband = (cen[:, 2] > a.clearance) & (cen[:, 2] < a.robot_height)
    np.logical_or.at(block, (gx[hband], gy[hband]), True)

    raw_block = block.sum()
    # opening: a real obstacle spans several contiguous cells; noise does not
    k = max(1, int(round(np.sqrt(a.min_obstacle) / a.cell)))
    st = np.ones((k, k), bool)
    block = ndimage.binary_opening(block, st)
    # closing: holes inside a machine are not passages
    block = ndimage.binary_closing(block, np.ones((k + 2, k + 2), bool))
    # drop obstacle components that are too small
    lab, n = ndimage.label(block)
    if n:
        sizes = ndimage.sum(block, lab, range(1, n + 1))
        small = np.isin(lab, 1 + np.where(sizes * a.cell**2 < a.min_obstacle)[0])
        block[small] = False
    # the observed mask needs closing too, or the floor is full of pinholes
    seen = ndimage.binary_closing(seen, np.ones((k + 4, k + 4), bool))
    seen = ndimage.binary_fill_holes(seen)

    # Distance from every cell to the nearest obstacle, in metres. One pass, whatever
    # the radius, and it subsumes the disk dilation that used to be here: dilating by a
    # disk of radius r IS `dist <= r`, except this works in metres, where the disk had
    # to round the radius to a whole number of cells and quietly lost the remainder.
    if block.any():
        dist = ndimage.distance_transform_edt(~block, sampling=a.cell)
    else:
        # With no obstacle to measure from, edt has no zero to find and returns the
        # distance from a phantom one outside the corner. Everything is far instead.
        dist = np.full(block.shape, np.inf)

    # safety margin: the robot has a radius
    inflated = dist <= a.robot_radius + EPS

    # The cost map grades the floor the margin leaves over. Hugging a machine and
    # taking the middle of the aisle are both "free", and only a cost tells a planner
    # which one to prefer when both get there.
    infl_r = a.inflation_radius if a.inflation_radius is not None else 2 * a.robot_radius
    cost = np.zeros((nx, ny), np.uint8)
    band = (dist > a.robot_radius + EPS) & (dist <= infl_r + EPS)
    decay = MAX_INFLATED * np.exp(-a.cost_scaling_factor * (dist - a.robot_radius))
    cost[band] = decay[band].astype(np.uint8)
    # Order matters, and it goes from the weakest claim to the strongest. Unknown comes
    # before the obstacles, not after: an obstacle was reconstructed FROM the capture,
    # so a cell holding one was observed by definition, whatever the closing of the
    # observed mask did to it at the border of the grid. Letting unknown win there would
    # hand a planner configured to treat unknown as free a known machine to drive into.
    cost[~seen] = UNKNOWN          # never scanned is neither free nor cheap
    cost[inflated] = INSCRIBED     # the robot's body reaches the obstacle from here
    cost[block] = LETHAL           # the obstacle itself: stronger than anything above

    free = seen & ~inflated
    # only free space REACHABLE from the main region counts as navigable
    lab2, n2 = ndimage.label(free)
    if n2:
        sizes2 = ndimage.sum(free, lab2, range(1, n2 + 1))
        free = lab2 == (1 + int(np.argmax(sizes2)))

    c2 = a.cell ** 2
    print(f">> grid {nx}x{ny} cells of {a.cell*100:.0f} cm")
    print(f">> observed         {seen.sum()*c2:7.1f} m2")
    print(f">> obstacles        {block.sum()*c2:7.1f} m2  (raw {raw_block*c2:.1f} -> cleaned)")
    print(f">> with margin {a.robot_radius:.2f}m {inflated.sum()*c2:7.1f} m2")
    graded = ((cost > 0) & (cost < INSCRIBED)).sum()
    edge = MAX_INFLATED * np.exp(-a.cost_scaling_factor * (infl_r - a.robot_radius))
    print(f">> cost out to {infl_r:.2f}m {graded*c2:7.1f} m2  graded 252..{edge:.0f} "
          f"(f={a.cost_scaling_factor:.1f}; {edge:.0f} is the step down to free)")
    print(f">> NAVIGABLE        {free.sum()*c2:7.1f} m2")

    if a.npz:
        np.savez_compressed(a.npz, free=free, block=block, seen=seen, cost=cost,
                            cell=a.cell, origin=lo, robot_radius=a.robot_radius,
                            inflation_radius=infl_r,
                            cost_scaling_factor=a.cost_scaling_factor)
        print(f">> grid saved: {a.npz}")

    PX, PAD = max(1, int(round(0.04 / a.cell)) * 2), 60
    W, H = nx * PX + 2*PAD, ny * PX + 2*PAD
    # The four shades run monotonically from free to obstacle, so the plan reads as one
    # scale rather than as unrelated colours: white -> blue -> dark blue -> near black.
    COL = {"bg": (250, 250, 249), "unseen": (216, 219, 222), "free": (255, 255, 255),
           "inflate": (150, 178, 196), "margin": (112, 146, 168), "block": (44, 62, 72),
           "cutoff": (198, 190, 214), "text": (32, 44, 52), "grid": (208, 215, 219)}
    cut = seen & ~inflated & ~free       # clear of obstacles, but cut off from the rest
    im = Image.new("RGB", (W, H), COL["bg"]); d = ImageDraw.Draw(im)
    for i in range(nx):
        for j in range(ny):
            v = cost[i, j]
            if v == LETHAL:      c = COL["block"]
            elif v == UNKNOWN:   c = COL["unseen"]     # drawn, not skipped: never scanned
            elif v == INSCRIBED: c = COL["margin"]     # has to read as blocked, and does
            elif cut[i, j]:      c = COL["cutoff"]
            else:                # the graded band: white at no cost, blue at the wall
                t = v / MAX_INFLATED
                c = tuple(int(round(f + (g - f) * t))
                          for f, g in zip(COL["free"], COL["inflate"]))
            x = PAD + i*PX; y = H - PAD - (j+1)*PX
            d.rectangle([x, y, x+PX-1, y+PX-1], fill=c)
    for gm in range(0, int(max(nx, ny)*a.cell) + 1, 5):     # grid every 5 m
        p = PAD + int(gm/a.cell)*PX
        if p < W-PAD: d.line([p, PAD, p, H-PAD], fill=COL["grid"])
        if p < H-PAD: d.line([PAD, H-PAD-int(gm/a.cell)*PX, W-PAD, H-PAD-int(gm/a.cell)*PX], fill=COL["grid"])
    d.text((PAD, 14), f"Navigable map - {a.cell*100:.0f} cm cells - robot {a.robot_height:.2f} m tall, "
                      f"{a.robot_radius:.2f} m radius - grid every 5 m",
           fill=COL["text"])
    d.text((PAD, 30), f"white = navigable {free.sum()*c2:.1f} m2, the blue in it the cost of "
                      f"passing there, rising to {infl_r:.2f} m from an obstacle    "
                      f"dark blue = within the {a.robot_radius:.2f} m body radius    "
                      f"dark = obstacle", fill=COL["text"])
    d.text((PAD, 46), f"grey = never scanned {(cost == UNKNOWN).sum()*c2:.1f} m2, which is not "
                      f"the same as free    violet = clear but unreachable "
                      f"{cut.sum()*c2:.1f} m2", fill=COL["text"])
    im.save(a.out)
    print(f">> WROTE {a.out} ({W}x{H})")


if __name__ == "__main__":
    main()
