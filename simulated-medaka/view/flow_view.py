#!/usr/bin/env python3
"""A film of a sequence's motion vectors, for looking at and for checking them.

    python view/flow_view.py SEQ_DIR [--out FILE.mp4] [--seconds 5] [--play-fps 30 --arrow 40 --decay 0.978]

What is drawn, over the darkened picture:
  fish colour     hue = direction of the pixel's motion to the next frame (key: the wheel), brightness = speed
  white pixels    fish pixels with no valid motion (the body point is hidden or unmatched in the next frame)
  particles       seeded on the fish and moved ONLY by the motion vectors, frame after frame, leaving a fading
                  trail. Right vectors keep a particle on the same spot of the same fish; wrong ones make it
                  slide off. A particle that reaches a pixel without valid motion dies and another is seeded.
  short streaks   from each particle to where its vector says it will be next frame, at true scale
  per fish        ring at the centre of mass; white arrow = centre-of-mass displacement (computed apart from the
                  dense vectors), cyan arrow = median of the dense vectors over the fish; both drawn x ARROW.
                  They should lie on each other for a fish swimming straight (a turning fish bends: they differ).
Needs flow/NNNNN.npz (labels.py export after a render with the body-coordinate pass).
"""
import argparse
import json
import os
import subprocess

import cv2
import numpy as np

DARK, ARROW, DECAY, SEED_STEP, MAX_AGE = 0.20, 4.0, 0.80, 7, 400


def wheel(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    m = np.hypot(x, y)
    hsv = np.zeros((2 * r + 1, 2 * r + 1, 3), np.uint8)
    hsv[..., 0] = ((np.degrees(np.arctan2(y, x)) % 360) / 2).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = (np.clip(m / r, 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), m <= r


def hue_bgr(fx, fy):
    h = ((np.degrees(np.arctan2(fy, fx)) % 360) / 2).astype(np.uint8)
    hsv = np.stack([h, np.full_like(h, 255), np.full_like(h, 255)], -1)[None]
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0].astype(np.float32)


def main():
    global ARROW, DECAY
    ap = argparse.ArgumentParser()
    ap.add_argument("seq")
    ap.add_argument("--out")
    ap.add_argument("--seconds", type=float, default=5.0, help="of the sequence's own time")
    ap.add_argument("--play-fps", type=float, help="frame rate of the film, if not the sequence's: a sequence generated at "
                    "300 frames a second and played at 30 is slow motion, ten times")
    ap.add_argument("--arrow", type=float, default=ARROW, help="how many times their length the per-fish arrows are drawn")
    ap.add_argument("--decay", type=float, default=DECAY, help="what is left of a trail after one frame")
    a = ap.parse_args()
    ARROW, DECAY = a.arrow, a.decay
    with open(os.path.join(a.seq, "labels.json")) as fh:
        L = json.load(fh)
    fps = L["info"]["fps"]
    images = [im for im in L["images"] if im.get("flow_file")][:int(round(a.seconds * fps))]
    com = {}
    for c in L["centres_of_mass"]:
        com[(c["image_id"], c["track_id"])] = c["image"]
    Z = [np.load(os.path.join(a.seq, im["flow_file"])) for im in images]
    speeds = np.concatenate([np.hypot(*np.moveaxis(z["forward"].astype(np.float32), -1, 0))[z["fish"] > 0][::50] for z in Z[::5]])
    smax = float(np.nanpercentile(speeds, 98))
    H, W = images[0]["height"], images[0]["width"]
    out = a.out or os.path.join(a.seq, "flow_view.mp4")
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", f"{a.play_fps or fps}",
                            "-i", "-", "-c:v", "libx264", "-crf", "15", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    rng = np.random.default_rng(1)
    trail = np.zeros((H, W, 3), np.float32)
    P = np.zeros((0, 2), np.float32)            # particles: x, y
    age = np.zeros(0, np.int32)
    wh, wm = wheel(46)
    stats = []
    for i, (im, z) in enumerate(zip(images, Z)):
        pic = cv2.imread(os.path.join(a.seq, im["file_name"])).astype(np.float32)
        fish = z["fish"]
        fw = z["forward"].astype(np.float32)
        ok = np.isfinite(fw[..., 0]) & (fish > 0)
        fx, fy = np.where(ok, fw[..., 0], 0), np.where(ok, fw[..., 1], 0)
        sp = np.hypot(fx, fy)
        # fish colour by motion
        hsv = np.zeros((H, W, 3), np.uint8)
        hsv[..., 0] = ((np.degrees(np.arctan2(fy, fx)) % 360) / 2).astype(np.uint8)
        hsv[..., 1] = 235
        hsv[..., 2] = (70 + 150 * np.clip(sp / smax, 0, 1)).astype(np.uint8)
        col = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).astype(np.float32)
        frame = pic * DARK
        frame[ok] = 0.25 * frame[ok] + 0.62 * col[ok]
        bad = (fish > 0) & ~ok
        frame[bad] = (235, 235, 235)
        edge = cv2.morphologyEx((fish > 0).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        frame[edge] = frame[edge] * 0.4 + 90
        # particles: seed where the fish has none nearby
        occ = np.zeros((H // SEED_STEP + 1, W // SEED_STEP + 1), bool)
        if len(P):
            occ[(P[:, 1] / SEED_STEP).astype(int).clip(0, occ.shape[0] - 1), (P[:, 0] / SEED_STEP).astype(int).clip(0, occ.shape[1] - 1)] = True
        ys, xs = np.nonzero(ok[SEED_STEP // 2::SEED_STEP, SEED_STEP // 2::SEED_STEP] & ~occ[:ok[SEED_STEP // 2::SEED_STEP, SEED_STEP // 2::SEED_STEP].shape[0],
                                                                                    :ok[SEED_STEP // 2::SEED_STEP, SEED_STEP // 2::SEED_STEP].shape[1]])
        if len(xs):
            new = np.stack([xs * SEED_STEP + SEED_STEP / 2 + rng.uniform(-2, 2, len(xs)), ys * SEED_STEP + SEED_STEP / 2 + rng.uniform(-2, 2, len(xs))], 1)
            P = np.concatenate([P, new.astype(np.float32)])
            age = np.concatenate([age, np.zeros(len(xs), np.int32)])
        xi, yi = np.rint(P[:, 0]).astype(int).clip(0, W - 1), np.rint(P[:, 1]).astype(int).clip(0, H - 1)
        live = ok[yi, xi] & (age < MAX_AGE)
        lost = int((~live).sum() - (age >= MAX_AGE).sum())
        P, age, xi, yi = P[live], age[live], xi[live], yi[live]
        d = np.stack([fx[yi, xi], fy[yi, xi]], 1)
        Q = P + d
        trail *= DECAY
        layer = np.zeros((H, W, 3), np.float32)
        cols = hue_bgr(d[:, 0], d[:, 1]) if len(d) else np.zeros((0, 3), np.float32)
        for (x0, y0), (x1, y1), c in zip(P, Q, cols):
            cv2.line(layer, (int(x0 * 16), int(y0 * 16)), (int(x1 * 16), int(y1 * 16)), [float(v) for v in (0.55 * c + 115)], 1, cv2.LINE_AA, 4)
        trail = np.maximum(trail, layer)
        glow = cv2.GaussianBlur(trail, (0, 0), 2.2)
        frame = frame + 0.95 * trail + 0.55 * glow
        for (x1, y1) in Q:                                   # the streak's tip, where the point should be next frame
            if 0 <= x1 < W and 0 <= y1 < H:
                frame[int(y1), int(x1)] = (255, 255, 255)
        stats.append((len(P), lost))
        P, age = Q.astype(np.float32), age + 1
        # per fish: centre of mass, its displacement, the median dense vector
        if i + 1 < len(images):
            for k in np.unique(fish[fish > 0]):
                c0, c1 = com.get((im["id"], int(k))), com.get((images[i + 1]["id"], int(k)))
                m = ok & (fish == k)
                if c0 is None or m.sum() < 30:
                    continue
                p0 = (int(c0[0] * 16), int(c0[1] * 16))
                cv2.circle(frame, p0, 7 * 16, (255, 255, 255), 1, cv2.LINE_AA, 4)
                med = np.array([np.median(fx[m]), np.median(fy[m])])
                cv2.arrowedLine(frame, p0, (int((c0[0] + ARROW * med[0]) * 16), int((c0[1] + ARROW * med[1]) * 16)), (255, 255, 0), 4, cv2.LINE_AA, 4, 0.3)
                if c1 is not None:
                    dv = np.array(c1) - np.array(c0)
                    cv2.arrowedLine(frame, p0, (int((c0[0] + ARROW * dv[0]) * 16), int((c0[1] + ARROW * dv[1]) * 16)), (255, 255, 255), 2, cv2.LINE_AA, 4, 0.3)
        # key
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        y0, x0 = H - 46 * 2 - 28, 26
        frame[y0 - 10:H - 8, 12:700] = (frame[y0 - 10:H - 8, 12:700] * 0.25).astype(np.uint8)      # a dark panel behind the key
        frame[12:52, 12:560] = (frame[12:52, 12:560] * 0.25).astype(np.uint8)
        roi = frame[y0:y0 + 93, x0:x0 + 93]
        roi[wm] = wh[wm]
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, f"direction; full colour = {smax:.1f} px/frame", (x0 + 104, y0 + 24), font, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(frame, "white pixels: no valid motion", (x0 + 104, y0 + 48), font, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(frame, f"arrows x{ARROW:.0f}: white = centre of mass, cyan = median of vectors", (x0 + 104, y0 + 72), font, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(frame, f"frame {im['frame_index']:03d}   particles ride the vectors only", (26, 38), font, 0.7, (240, 240, 240), 1, cv2.LINE_AA)
        enc.stdin.write(frame.tobytes())
    enc.stdin.close()
    enc.wait()
    n = np.array(stats)
    print(json.dumps({"out": out, "frames": len(images), "full_colour_px_per_frame": round(smax, 2), "particles_mean": int(n[:, 0].mean()),
                      "particles_lost_per_frame_share": round(float(n[5:, 1].sum() / max(1, n[5:, 0].sum())), 4)}))


if __name__ == "__main__":
    main()
