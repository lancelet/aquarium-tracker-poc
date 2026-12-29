#!/usr/bin/env python3
"""Turn the real video into frame stores at the size the network works at (1920x1080, as the synthetic frames).

    python -m fishnet.real pool VIDEO OUT/pool-train --split train --fps 2     frames spread thinly through a split
    python -m fishnet.real clip VIDEO OUT/clips/NAME --start 00:39:30 --seconds 20   every frame of one stretch
    python -m fishnet.real clips VIDEO OUT/clips CLIPS.tsv                     every clip of footage/clips.tsv
    python -m fishnet.real plates OUT/pool-train                               empty-tub pictures and where the fish are

A store is a folder with frames.u8 (raw uint8, (N, 1080, 1920, 3) RGB), meta.json (shape, the time of each frame) and,
after `plates`, plates.npy (one median picture per run of `--chunk` frames: the tub without its fish), plate_of.npy
(which plate each frame uses) and interest.npy (uint8 (N, 135, 240): how much of each 8x8 cell differs from the plate
as a fish does; used to aim crops at fish, not as a detector).

The splits are those of footage/clips.tsv: blocks of time with gaps between them.
"""
import argparse
import json
import os
import subprocess
import sys

import cv2
import numpy as np

W, H = 1920, 1080
SPLITS = {"train": [("00:02:00", "00:10:30"), ("00:12:00", "00:28:00")],
          "val": [("00:30:00", "00:36:00")],
          "test": [("00:38:00", "00:45:00")]}


def seconds(hms):
    h, m, s = hms.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def decode(video, start, duration, fps, sink):
    """Append the frames of [start, start + duration) to the open file `sink`; returns how many."""
    vf = (f"fps={fps}," if fps else "") + f"scale={W}:{H}:flags=area"
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", video,
           "-vf", vf, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n, size = 0, W * H * 3
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        sink.write(buf)
        n += 1
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed: " + " ".join(cmd))
    return n


def write_store(video, out, spans, fps, source_fps):
    os.makedirs(out, exist_ok=True)
    times = []
    with open(os.path.join(out, "frames.u8"), "wb") as sink:
        for start, end in spans:
            n = decode(video, start, end - start, fps, sink)
            times += [start + i / (fps or source_fps) for i in range(n)]
    meta = {"frames": len(times), "height": H, "width": W, "fps": fps or source_fps, "video": os.path.basename(video),
            "spans": spans, "times": [round(t, 4) for t in times], "commit": os.environ.get("GIT_COMMIT", "unknown")}
    with open(os.path.join(out, "meta.json"), "w") as fh:
        json.dump(meta, fh)
    print(f"{out}: {len(times)} frames", flush=True)


def source_fps(video):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", video],
                       capture_output=True, text=True, check=True).stdout.strip()
    a, b = r.split("/")
    return float(a) / float(b)


def open_store(path):
    with open(os.path.join(path, "meta.json")) as fh:
        meta = json.load(fh)
    frames = np.memmap(os.path.join(path, "frames.u8"), np.uint8, "r", shape=(meta["frames"], meta["height"], meta["width"], 3))
    return frames, meta


def fish_like(frame, plate, thr=38):
    """Pixels brighter than the empty tub in every channel, most in blue (simulated-medaka/real/measure_real.py)."""
    d = frame.astype(np.int16) - plate.astype(np.int16)
    return (d.min(axis=2) + 0.5 * d[..., 2]) > thr


def plates(path, chunk):
    frames, meta = open_store(path)
    n = meta["frames"]
    starts = list(range(0, n, chunk))
    if len(starts) > 1 and n - starts[-1] < chunk // 2:
        starts.pop()
    out = np.lib.format.open_memmap(os.path.join(path, "plates.npy"), "w+", np.uint8, (len(starts), H, W, 3))
    plate_of = np.zeros(n, np.int32)
    interest = np.zeros((n, H // 8, W // 8), np.uint8)
    for i, s in enumerate(starts):
        e = n if i == len(starts) - 1 else s + chunk
        out[i] = np.median(frames[s:e], axis=0).astype(np.uint8)
        plate_of[s:e] = i
        for t in range(s, e):
            m = fish_like(frames[t], out[i]).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            interest[t] = np.clip(cv2.resize(m.astype(np.float32), (W // 8, H // 8), interpolation=cv2.INTER_AREA) * 255, 0, 255)
        print(f"plate {i + 1}/{len(starts)}", flush=True)
    out.flush()
    np.save(os.path.join(path, "plate_of.npy"), plate_of)
    np.save(os.path.join(path, "interest.npy"), interest)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pool")
    p.add_argument("video"), p.add_argument("out"), p.add_argument("--split", required=True, choices=list(SPLITS)), p.add_argument("--fps", type=float, default=2)
    p = sub.add_parser("clip")
    p.add_argument("video"), p.add_argument("out"), p.add_argument("--start", required=True), p.add_argument("--seconds", type=float, required=True)
    p = sub.add_parser("clips")
    p.add_argument("video"), p.add_argument("out"), p.add_argument("list")
    p = sub.add_parser("plates")
    p.add_argument("store"), p.add_argument("--chunk", type=int, default=120)
    a = ap.parse_args()
    if a.cmd == "pool":
        write_store(a.video, a.out, [(seconds(s), seconds(e)) for s, e in SPLITS[a.split]], a.fps, None)
    elif a.cmd == "clip":
        write_store(a.video, a.out, [(seconds(a.start), seconds(a.start) + a.seconds)], None, source_fps(a.video))
    elif a.cmd == "clips":
        fps = source_fps(a.video)
        stem = os.path.splitext(os.path.basename(a.video))[0]
        for line in open(a.list):
            if line.startswith("#") or not line.strip():
                continue
            name, source, start, secs, split = line.rstrip("\n").split("\t")
            if source == stem and not os.path.exists(os.path.join(a.out, name, "meta.json")):
                write_store(a.video, os.path.join(a.out, name), [(seconds(start), seconds(start) + float(secs))], None, fps)
    else:
        plates(a.store, a.chunk)


if __name__ == "__main__":
    sys.exit(main())
