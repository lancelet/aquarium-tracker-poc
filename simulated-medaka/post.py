#!/usr/bin/env python3
"""Give rendered frames the look of the phone footage, and write them as the clip's frames.

    python post.py SEQ [--params '{"noise": 0.012, ...}'] [--no-codec]

Reads SEQ/render/0001.png ...; writes SEQ/frames/00000.jpg ... and SEQ/preview.mp4. The picture geometry is not
touched (no resize, warp or crop), so the ground truth still fits pixel for pixel.

Steps, each a number in PARAMS (defaults set against the sample video, see real/compare.py):
  1. veil and bloom: a little of the picture's own blurred light added everywhere (flare from a phone lens over
     bright water), which lifts the darks and lowers contrast, and a glow round the brightest things;
  2. softness: the footage is 3840 wide but holds less detail than that (small sensor, noise reduction, video
     encoder), so a slight blur;
  3. tone: exposure, a shoulder for highlights (pale fish in sun clip softly), saturation, white balance;
  4. noise: sensor grain, mostly in brightness, a little in colour, coarser than a pixel after the phone's
     processing; different every frame;
  5. sharpening halo, as phones add;
  6. the video codec: frames are encoded to H.264 at a bitrate chosen to give the footage's amount of blocking
     and smearing, then decoded again, so the JPEG frames carry the compression's marks as the real clip frames do.
"""
import argparse
import json
import os
import subprocess
import sys

import cv2
import numpy as np

PARAMS = dict(veil=0.10, veil_sigma_frac=0.08, black_lift=0.012, bloom=0.30, bloom_threshold=0.55, bloom_sigma_at_1920=7.0, soft_sigma_at_1920=0.7, exposure=1.0, shoulder=0.45, white=0.90, saturation=1.0,
              white_balance=(1.0, 1.0, 1.0), noise=0.010, chroma_noise=0.004, noise_grain_at_1920=1.2,
              sharpen=0.35, sharpen_sigma_at_1920=1.4, crf=27, codec="libx264", seed=0)


# For sequences made over a photograph of the real tub (backdrop "plate"): the photograph already has the phone's
# tone, veil and softness, so only what the plate lost by being a median (noise) and what the fish need (a little
# bloom and softening) is applied. Chosen automatically from sequence.json.
PLATE = dict(veil=0.0, black_lift=0.0, soft_sigma_at_1920=0.35, shoulder=1.0, white=1.0, sharpen=0.0)


def srgb_to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x):
    x = np.clip(x, 0, None)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def grade(img, Q, rng):
    """img: uint8 BGR. Returns uint8 BGR."""
    h, w = img.shape[:2]
    s = w / 1920.0
    x = srgb_to_lin(img.astype(np.float32) / 255.0)
    if Q["veil"]:
        x = x + Q["veil"] * cv2.GaussianBlur(x, (0, 0), Q["veil_sigma_frac"] * w)
    x = x + Q["black_lift"]
    if Q["bloom"]:                                              # bright things (pale fish in sun) glow a little past their edges
        hot = np.clip(x - Q["bloom_threshold"], 0, None)
        x = x + Q["bloom"] * (cv2.GaussianBlur(hot, (0, 0), Q["bloom_sigma_at_1920"] * s) + 0.5 * cv2.GaussianBlur(hot, (0, 0), 3 * Q["bloom_sigma_at_1920"] * s))
    if Q["soft_sigma_at_1920"]:
        x = cv2.GaussianBlur(x, (0, 0), Q["soft_sigma_at_1920"] * s)
    x = x * Q["exposure"] * np.array(Q["white_balance"][::-1], np.float32)
    k = Q["shoulder"]                                           # below k unchanged; above, eased toward 1
    top = Q["white"]                                            # ... the brightest the phone's curve lets anything get
    if k < top:
        x = np.where(x > k, k + (top - k) * (1 - np.exp(-(x - k) / (top - k))), x)
    if Q["saturation"] != 1.0:
        g = x.mean(axis=2, keepdims=True)
        x = g + (x - g) * Q["saturation"]
    y = lin_to_srgb(x)
    if Q["noise"] or Q["chroma_noise"]:
        gs = max(1, int(round(Q["noise_grain_at_1920"] * s)))
        hh, ww = -(-h // gs), -(-w // gs)
        n = rng.normal(0, Q["noise"], (hh, ww, 1)).astype(np.float32) + rng.normal(0, Q["chroma_noise"], (hh, ww, 3)).astype(np.float32)
        if gs > 1:
            n = cv2.resize(n, (ww * gs, hh * gs), interpolation=cv2.INTER_LINEAR)
        y = y + n[:h, :w]
    if Q["sharpen"]:
        y = y + Q["sharpen"] * (y - cv2.GaussianBlur(y, (0, 0), Q["sharpen_sigma_at_1920"] * s))
    return (np.clip(y, 0, 1) * 255 + 0.5).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq")
    ap.add_argument("--params", default="{}")
    ap.add_argument("--no-codec", action="store_true")
    a = ap.parse_args()
    with open(os.path.join(a.seq, "sequence.json")) as fh:
        meta = json.load(fh)
    Q = dict(PARAMS)
    if meta["scene_params"].get("backdrop") in ("plate", "matched"):
        Q.update(PLATE)
    Q.update(json.loads(a.params))
    src = sorted(f for f in os.listdir(os.path.join(a.seq, "render")) if f.endswith(".png"))
    out = os.path.join(a.seq, "frames")
    os.makedirs(out, exist_ok=True)
    first = cv2.imread(os.path.join(a.seq, "render", src[0]))
    h, w = first.shape[:2]
    fps = meta["fps"]
    video = os.path.join(a.seq, "preview.mp4")
    enc = None
    if not a.no_codec:
        enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                                "-c:v", Q["codec"], "-preset", "medium", "-crf", str(Q["crf"]), "-pix_fmt", "yuv420p", "-movflags", "+faststart", video],
                               stdin=subprocess.PIPE)
    for fn in src:
        index = int(fn[:-4]) - meta["frame_start"]
        rng = np.random.default_rng([Q["seed"], meta["seed"], index])
        img = grade(cv2.imread(os.path.join(a.seq, "render", fn)), Q, rng)
        if enc:
            enc.stdin.write(img.tobytes())
        else:
            cv2.imwrite(os.path.join(out, f"{index:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if enc:
        enc.stdin.close()
        if enc.wait() != 0:
            raise SystemExit("ffmpeg failed while encoding")
        first_index = int(src[0][:-4]) - meta["frame_start"]
        # decode again: the frames carry the codec's marks, as the real clip's frames do (cut-clips.sh uses -q:v 2)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-q:v", "2", "-start_number", str(first_index),
                        os.path.join(out, "%05d.jpg")], check=True)
    with open(os.path.join(a.seq, "post.json"), "w") as fh:
        json.dump(Q, fh)
    print(f"post: {len(src)} frames -> {out}")


if __name__ == "__main__":
    main()
