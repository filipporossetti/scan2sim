"""Turn one or more videos into a folder of frames ready for COLMAP.

A video is not a photo set: at 30 fps most frames are near-duplicates of their
neighbours, and the ones taken while the camera swings are motion-blurred. Feeding all
of them to COLMAP costs hours of matching and gives nothing back, and blurred frames are
worse than useless - they match badly and drag the poses with them.

So frames are not taken at a fixed step. The video is sampled at --fps to get candidates,
those candidates are split into --target windows, and from each window only the SHARPEST
frame survives (variance of the Laplacian, the standard blur measure). Coverage stays
even in time, which on a walkthrough means even in space, while the blur is dropped.

Two more filters:
  - frames below --min-sharpness times the median sharpness of the window winners go out
    even if they won their window: a window entirely inside a fast pan has nothing to offer.
  - a frame too similar to the one kept before it goes out, so a camera standing still
    does not fill the dataset with copies of one viewpoint.

The videos are decoded TWICE: once to measure every candidate, once to write the winners.
Decoding is cheap compared with COLMAP, while holding a thousand full-resolution frames
in RAM is not - that is tens of GB on any capture long enough to be interesting.

Usage:
  python tools/reconstruction/video_to_frames.py <video|dir> [<video> ...] <out_dir>
         [--fps 4] [--target 600] [--width 1500] [--min-sharpness 0.4] [--min-diff 2.0]
"""
import argparse, os, sys, glob
import cv2
import numpy as np

VIDEO_EXT = (".mp4", ".mov", ".m4v", ".avi", ".mkv")


def sharpness(gray):
    # variance of the Laplacian on a small copy: the measure is scale dependent, so every
    # frame is reduced to the same width and the numbers stay comparable between videos
    small = cv2.resize(gray, (320, max(1, round(320 * gray.shape[0] / gray.shape[1]))))
    return float(cv2.Laplacian(small, cv2.CV_64F).var())


def thumb(gray):
    return cv2.resize(gray, (64, 64)).astype(np.float32)


def open_video(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"[ERROR] cannot open video: {path}")
    return cap


def measure(path, fps):
    """First pass: sharpness and a thumbnail for one frame every 1/fps seconds."""
    cap = open_video(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(src_fps / fps))
    out, idx = [], 0
    while cap.grab():                     # grab() skips decoding the frames we drop
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                out.append(dict(video=path, idx=idx, sharp=sharpness(gray), thumb=thumb(gray)))
        idx += 1
    cap.release()
    print(f"[frames] {os.path.basename(path)}: {idx} frames at {src_fps:.1f} fps "
          f"({idx/max(src_fps,1e-6):.0f}s) -> {len(out)} candidates, 1 every {step}", flush=True)
    return out


def write_selected(selected, out_dir, width, quality):
    """Second pass: decode again and write only the chosen frames, in capture order."""
    wanted = {}
    for name, c in selected:
        wanted.setdefault(c["video"], {})[c["idx"]] = name
    written = 0
    for video, by_idx in wanted.items():
        cap = open_video(video)
        idx, left = 0, len(by_idx)
        while left and cap.grab():
            if idx in by_idx:
                ok, img = cap.retrieve()
                if ok:
                    s = width / max(img.shape[0], img.shape[1])
                    if s < 1:
                        img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)),
                                         interpolation=cv2.INTER_AREA)
                    cv2.imwrite(os.path.join(out_dir, by_idx[idx]), img,
                                [cv2.IMWRITE_JPEG_QUALITY, quality])
                    written += 1
                left -= 1
            idx += 1
        cap.release()
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+",
                    help="video files, or a directory of videos; the LAST path is the output directory")
    ap.add_argument("--fps", type=float, default=4.0, help="candidate frames per second of video")
    ap.add_argument("--target", type=int, default=600, help="how many frames to keep in total")
    ap.add_argument("--width", type=int, default=1500, help="longest side of the written frames")
    ap.add_argument("--min-sharpness", type=float, default=0.4,
                    help="drop frames below this fraction of the median sharpness of the window winners")
    ap.add_argument("--min-diff", type=float, default=2.0,
                    help="drop a frame whose mean pixel difference from the last kept one is below this")
    ap.add_argument("--quality", type=int, default=92)
    a = ap.parse_args()

    *sources, out_dir = a.paths
    videos = []
    for s in sources:
        if os.path.isdir(s):
            videos += sorted(f for f in glob.glob(os.path.join(s, "*"))
                             if os.path.splitext(f)[1].lower() in VIDEO_EXT)
        else:
            videos.append(s)
    if not videos:
        sys.exit("[ERROR] no video found")
    os.makedirs(out_dir, exist_ok=True)

    cands = []
    for v in videos:
        cands += measure(v, a.fps)
    if not cands:
        sys.exit("[ERROR] no frame could be read")

    # one window per wanted frame, sharpest of each window wins
    n_win = min(a.target, len(cands))
    edges = np.linspace(0, len(cands), n_win + 1).astype(int)
    windows = [cands[edges[i]:edges[i + 1]] for i in range(n_win)]
    winners = [max(w, key=lambda c: c["sharp"]) for w in windows if w]

    # The floor is measured on the WINNERS, not on every candidate: in a video filmed
    # while walking, most candidates are blurred, and a median dragged down by them would
    # wave through the blurred winner of a window that had nothing better to offer.
    med = float(np.median([c["sharp"] for c in cands]))
    med_win = float(np.median([c["sharp"] for c in winners]))
    floor = med_win * a.min_sharpness

    kept, dropped_blur, dropped_dup = [], 0, 0
    last = None
    for best in winners:
        if best["sharp"] < floor:
            dropped_blur += 1
            continue
        if last is not None and float(np.abs(best["thumb"] - last).mean()) < a.min_diff:
            dropped_dup += 1
            continue
        kept.append(best)
        last = best["thumb"]

    selected = [(f"frame_{i:05d}.jpg", c) for i, c in enumerate(kept)]
    written = write_selected(selected, out_dir, a.width, a.quality)

    sh = np.array([c["sharp"] for c in kept])
    print(f"[frames] kept {written} frames in {out_dir} "
          f"(dropped {dropped_blur} blurred, {dropped_dup} static)")
    print(f"[frames] sharpness: median of candidates {med:.0f}, of window winners {med_win:.0f}, "
          f"of kept {np.median(sh):.0f}, "
          f"worst kept {sh.min():.0f}")
    if written < 0.5 * a.target:
        print(f"[frames] WARNING: only {written} of the {a.target} requested frames survived. "
              f"The video is probably blurred, or filmed from a standstill.")


if __name__ == "__main__":
    main()
