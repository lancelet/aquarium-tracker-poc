#!/usr/bin/env python3
"""The two clips that show the result side by side in time: real footage, and synthetic footage with its labels.

    python view/deliver.py real [--start SECONDS] [--seconds 5]
    python view/deliver.py synthetic SEQ [--seconds 5] [--first FRAME_INDEX]

Both go to data/deliver/ as H.264 mp4, yuv420p, 1920x1080, at the footage's frame rate (30000/1001):
  real_5s.mp4                           the stretch of the real tub footage from --start
  synthetic_5s_then_labels_5s.mp4       SEQ's finished frames (after the post step, as for training), then the same
                                        frames again as a label view: the picture darkened to DARK of its brightness,
                                        each fish filled in a pastel colour that stays with it for the whole clip, as
                                        strongly as it is visible at each pixel (the render's visibility channel; for
                                        older renders the visible mask in full and the hidden rest faintly), its whole
                                        (amodal) outline as a 2 px line in the same pastel, and its centre of mass as
                                        the quartered-circle mark (fainter for a wholly hidden fish). The label
                                        view is pulled over the footage from the left during the first 0.6 s of the
                                        replay (both sides keep playing in step)
  deliver.json                          what was used: source time range, sequence, frame counts
"""
import argparse
import colorsys
import json
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import labels as L  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("SIMULATED_MEDAKA_DATA", os.path.join(ROOT, "data"))
OUT = os.path.join(DATA, "deliver")
# the real footage is not part of this folder: name it, or put (or link) it at data/footage/
VIDEO = os.environ.get("MEDAKA_FOOTAGE", os.path.join(DATA, "footage", "medaka-tub-28.mkv"))
RATE = "30000/1001"
DARK = 0.22
WIPE_S, FEATHER = 0.6, 14          # the pull-over at the start of the label half: seconds, and its soft edge in pixels
W, H = 1920, 1080


def note(key, value):
    path = os.path.join(OUT, "deliver.json")
    d = json.load(open(path)) if os.path.isfile(path) else {}
    d[key] = value
    with open(path, "w") as fh:
        json.dump(d, fh, indent=1)


def pastel(k):
    """A bright pastel for track k; neighbours in number are far apart in hue."""
    r, g, b = colorsys.hsv_to_rgb((k * 0.61803398875) % 1.0, 0.42, 1.0)
    return np.array([b, g, r]) * 255


def real_cmd(start, seconds):
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, "real_5s.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-i", VIDEO, "-t", str(seconds + 0.5), "-an",
                    "-vf", f"scale={W}:{H}:flags=area", "-r", RATE, "-c:v", "libx264", "-crf", "17", "-preset", "slow",
                    "-frames:v", str(int(round(seconds * 30000 / 1001))), "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], check=True)
    note("real", {"file": out, "source": "medaka-tub-28", "start_s": start, "end_s": start + seconds})
    print(out)


def synthetic_cmd(seq, seconds, first):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(seq, "labels.json")) as fh:
        data = json.load(fh)
    n = int(round(seconds * 30000 / 1001))
    images = [im for im in data["images"] if im["frame_index"] >= first][:n]
    if len(images) < n:
        print(f"warning: {len(images)} frames from index {first}, {n} wanted for {seconds} s")
    by = {}
    for a in data["annotations"]:
        by.setdefault(a["image_id"], []).append(a)
    hidden = {}
    for a in data.get("hidden", []):
        hidden.setdefault(a["image_id"], []).append(a)
    with open(os.path.join(seq, "sequence.json")) as fh:
        start = json.load(fh)["frame_start"]
    first_truth = os.path.join(seq, "truth", f"{images[0]['frame_index'] + start:04d}.npz")
    graded = "visibility" in np.load(first_truth).files
    out = os.path.join(OUT, "synthetic_5s_then_labels_5s.mp4")
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", RATE, "-i", "-",
                            "-c:v", "libx264", "-crf", "17", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out],
                           stdin=subprocess.PIPE)
    frames = []
    for im in images:
        f = cv2.imread(os.path.join(seq, im["file_name"]))
        if f.shape[1] != W:
            f = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
        frames.append(f)
        enc.stdin.write(f.tobytes())
    for k, (im, f) in enumerate(zip(images, frames)):
        sx = W / im["width"]
        v = (f.astype(np.float32) * DARK)
        anns = sorted(by.get(im["id"], []) + hidden.get(im["id"], []), key=lambda a: -(a.get("depth_m") or 1.0))        # deepest first

        def full(m):
            return m if m.shape[1] == W else cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        for a in anns:
            col = pastel(a["track_id"])
            am = full(L.rle_decode(a["amodal_segmentation"]))
            if graded:                                         # fill strength = the share of the fish's light that arrives
                _, share, _ = L.fish_maps(seq, im["frame_index"], a["track_id"])
                st = share if share.shape[1] == W else cv2.resize(share, (W, H), interpolation=cv2.INTER_LINEAR)
                st = np.minimum(cv2.GaussianBlur(st, (0, 0), 1.3), am)      # the veil, not its pixel flicker
            else:                                              # older renders: seen part full, hidden part faint
                st = am * (0.15 + 0.35 * (1 - a.get("occlusion", 1.0)))
                if a.get("segmentation"):
                    st = np.where(full(L.rle_decode(a["segmentation"])), 1.0, st)
            v = v * (1 - st[..., None]) + col * st[..., None]
        for a in anns:                                         # the whole outline, readable under cover
            am = full(L.rle_decode(a["amodal_segmentation"])).astype(np.uint8)
            soft = (cv2.GaussianBlur(am.astype(np.float32), (0, 0), 1.6) > 0.5).astype(np.uint8)      # lightly smoothed
            cnt, _ = cv2.findContours(soft, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cnt:                                            # the outer outline only
                cv2.drawContours(v, [max(cnt, key=cv2.contourArea)], -1, tuple(float(c) for c in pastel(a["track_id"])), 2, cv2.LINE_AA)
        v = np.clip(v, 0, 255).astype(np.uint8)
        for a in anns:
            cm = a.get("centre_of_mass")
            if cm and cm["visibility"] != "out_of_frame":
                L.com_symbol(v, cm["image"][0] * sx, cm["image"][1] * sx, 15.0, 1.0 if a.get("segmentation") else 0.45)
        # the label view is pulled across the plain footage like a curtain during the first WIPE_S seconds
        u = (k + 1) / max(WIPE_S * 30000 / 1001, 1) if len(images) > 30 else (k + 1) / 2.0
        if u < 1:
            e = u * u * (3 - 2 * u)                                    # eased in and out
            edge = e * (W + 2 * FEATHER) - FEATHER
            alpha = np.clip((edge - np.arange(W)) / FEATHER * 0.5 + 0.5, 0, 1)[None, :, None]
            v = (v * alpha + f * (1 - alpha))
            line = np.exp(-((np.arange(W) - edge) / 2.5) ** 2)[None, :, None]      # a thin bright line on the edge
            v = np.clip(v + 235 * line, 0, 255).astype(np.uint8)
        enc.stdin.write(v.tobytes())
    enc.stdin.close()
    enc.wait()
    note("synthetic", {"file": out, "sequence": os.path.abspath(seq), "first_frame_index": first, "frames_each_half": len(images),
                       "label_view_brightness": DARK, "sequence_fps": data["info"]["fps"]})
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("real", "synthetic"))
    ap.add_argument("seq", nargs="?")
    ap.add_argument("--start", type=float, default=780.0)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--first", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "real":
        real_cmd(a.start, a.seconds)
    else:
        synthetic_cmd(a.seq.rstrip("/"), a.seconds, a.first)
