#!/usr/bin/env python3
"""Draw what the network finds over the frames, as a film.

    python -m fishnet.video --model RUN/model.pt --store /data/fishnet/real/clips/tub28-test-3930 --out RUN/tub28-test-3930.mp4
    python -m fishnet.video --model RUN/model.pt --packed /data/fishnet/packed/set3-0312 --out RUN/set3-0312.mp4

Each fish: its mask tinted in its track's colour, its centre with the track number, key points joined head to tail,
an arrow for its motion since the last frame (times six) and a trail of where its centre has been.
"""
import argparse
import colorsys
import os
import subprocess
import sys

import cv2
import numpy as np

from . import config as C
from .decode import decode
from .infer import Runner, drop_short, follow
from .real import open_store


def colour(track):
    r, g, b = colorsys.hsv_to_rgb((track * 0.618034) % 1.0, 0.75, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def draw(frame, label, fish, ids, trails, dim=0.8, tint=0.45):
    """frame (H, W, 3) RGB uint8, label (H, W) uint8 from decode, ids: the track of each fish. Returns the drawn frame."""
    out = (frame.astype(np.float32) * dim).astype(np.uint8)
    lut = np.zeros((256, 3), np.float32)
    for j, tid in enumerate(ids):
        lut[j + 1] = colour(int(tid)) if tid else (200, 200, 200)
    m = label > 0
    out[m] = ((1 - tint) * frame[m] + tint * lut[label[m]]).astype(np.uint8)
    edges = cv2.morphologyEx(label, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    out[edges] = lut[label[edges]].astype(np.uint8)
    for j, tid in enumerate(ids):
        if not tid:
            continue
        col = colour(int(tid))
        x, y = fish["xy"][j].tolist()
        kp = fish["kpt"][j].numpy()
        for a, b in C.SKELETON:
            cv2.line(out, tuple(int(round(v)) for v in kp[a]), tuple(int(round(v)) for v in kp[b]), (255, 255, 255), 1, cv2.LINE_AA)
        fx, fy = (fish["bwd"][j] * -6).tolist()
        cv2.arrowedLine(out, (int(round(x)), int(round(y))), (int(round(x + fx)), int(round(y + fy))), (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.3)
        trail = trails.setdefault(int(tid), [])
        trail.append((int(round(x)), int(round(y))))
        del trail[:-45]
        if len(trail) > 1:
            cv2.polylines(out, [np.array(trail, np.int32)], False, col, 2, cv2.LINE_AA)
        cv2.circle(out, (int(round(x)), int(round(y))), 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(out, str(int(tid)), (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(out, str(int(tid)), (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA)
    return out


def write_film(path, frames, size, fps):
    h, w = size
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-",
                             "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(np.ascontiguousarray(f).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")


def film(runner, source, path, fps, frames=None):
    n = min(len(source), frames or len(source))
    per_frame, labels = [], []
    for t, out in runner.outputs(source[:n]):
        fish, label = decode(out)
        per_frame.append(fish)
        labels.append(label.to("cpu").numpy().astype(np.uint8))
    ids = drop_short(follow(per_frame))
    trails = {}
    write_film(path, (draw(np.asarray(source[t]), labels[t], per_frame[t], ids[t], trails) for t in range(n)), (source.shape[1], source.shape[2]), fps)
    return per_frame, ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--store")
    ap.add_argument("--packed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int)
    a = ap.parse_args()
    runner = Runner(a.model)
    if a.store:
        source, meta = open_store(a.store)
        fps = meta["fps"]
    else:
        source, fps = np.load(os.path.join(a.packed, "rgb.npy"), mmap_mode="r"), 29.97
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    film(runner, source, a.out, fps, a.frames)
    print(a.out, flush=True)


if __name__ == "__main__":
    sys.exit(main())
