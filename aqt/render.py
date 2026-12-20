"""Render a label file over its frames as an MP4.

Each animal gets a faint tint, an outline, a short fading trail and a small
label, all in a colour that stays with its track ID. A count sits top left.

Styles:
  review        overlay from the first frame; for judging label quality
  presentation  a few seconds of raw footage first, then the overlay fades in,
                with a caption saying the labels are automatic

Usage (inside the container):
  python -m aqt.render --labels /data/trials/video/a-120/labels.json \\
      --frames /data/trials/video/a-120/frames --out /data/trials/video/a-120/review.mp4
"""

import argparse
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

from aqt import labels

# RGB colours that stand out against blue shrimp and green and red plants.
PALETTE = [(255, 225, 0), (255, 0, 255), (255, 140, 0), (255, 255, 255), (255, 90, 150),
           (0, 255, 255), (255, 200, 120), (230, 130, 255), (255, 60, 60), (200, 255, 0)]


def text(img, string, org, scale, colour, thickness=2):
    cv2.putText(img, string, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 4, cv2.LINE_AA)
    cv2.putText(img, string, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thickness, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--frames", required=True, help="folder of numbered JPEGs, one per image in the labels")
    ap.add_argument("--out", required=True)
    ap.add_argument("--style", default="review", choices=["review", "presentation"])
    ap.add_argument("--width", type=int, default=1920, help="output width in pixels")
    ap.add_argument("--trail-seconds", type=float, default=2.5)
    ap.add_argument("--intro-seconds", type=float, default=3.0, help="raw footage before the overlay (presentation)")
    args = ap.parse_args()

    from aqt.video import Writer

    data = labels.load(args.labels)
    fps = data["info"]["fps"]
    names = {c["id"]: c["name"] for c in data["categories"]}
    by_image = defaultdict(list)
    for ann in data["annotations"]:
        by_image[ann["image_id"]].append(ann)

    src_w, src_h = data["info"]["width"], data["info"]["height"]
    scale = args.width / src_w
    out_w, out_h = args.width, int(round(src_h * scale / 2)) * 2
    trail_len = max(1, round(args.trail_seconds * fps))
    trails = defaultdict(lambda: deque(maxlen=trail_len))
    intro = round(args.intro_seconds * fps) if args.style == "presentation" else 0
    fade = round(1.0 * fps)

    with Writer(args.out, out_w, out_h, fps) as writer:
        for n, image in enumerate(data["images"]):
            frame = cv2.imread(str(Path(args.frames) / f"{n:05d}.jpg"))[:, :, ::-1]
            base = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            over = base.copy()
            counts = defaultdict(int)
            for ann in by_image[image["id"]]:
                colour = PALETTE[ann["track_id"] % len(PALETTE)]
                # Tracks a reviewer could not classify are shown as "unsure".
                name = "unsure" if ann.get("needs_human") else names[ann["category_id"]]
                counts[name] += 1
                x, y, w, h = ann["bbox"]
                # Work on the animal's own patch of the frame; full-frame masks are slow.
                pad = 6
                x0, y0 = max(int(x) - pad, 0), max(int(y) - pad, 0)
                x1, y1 = min(int(x + w) + pad, src_w), min(int(y + h) + pad, src_h)
                patch = labels.decode_mask(ann["segmentation"])[y0:y1, x0:x1].astype(np.uint8)
                ox0, oy0 = int(x0 * scale), int(y0 * scale)
                ow, oh = max(int((x1 - x0) * scale), 1), max(int((y1 - y0) * scale), 1)
                small = cv2.resize(patch, (ow, oh), interpolation=cv2.INTER_NEAREST)
                region = over[oy0:oy0 + oh, ox0:ox0 + ow]
                small = small[:region.shape[0], :region.shape[1]]
                if args.style == "presentation":
                    tint = region.astype(np.float32)
                    tint[small > 0] = 0.8 * tint[small > 0] + 0.2 * np.array(colour, np.float32)
                    region[:] = tint.astype(np.uint8)
                # Review draws the outline just outside the mask and no tint, so
                # the animal itself stays fully visible for checking.
                edge = cv2.dilate(small, np.ones((5, 5), np.uint8)) if args.style == "review" else small
                contours, _ = cv2.findContours(edge, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(region, contours, -1, colour, 1 if args.style == "review" else 2, cv2.LINE_AA)
                cx, cy = ann.get("centroid") or (x + w / 2, y + h / 2)
                trails[ann["track_id"]].append((n, (cx * scale, cy * scale)))
                cv2.circle(over, (int(cx * scale), int(cy * scale)), 2, colour, -1, cv2.LINE_AA)
                text(over, f"{name} {ann['track_id']}",
                     (ox0, max(oy0 - 6, 16)), 0.45, colour, 1)
            for track_id, trail in trails.items():
                colour = PALETTE[track_id % len(PALETTE)]
                points = [(p, age) for age, p in ((n - m, p) for m, p in trail) if age < trail_len]
                for (p0, age), (p1, _) in zip(points, points[1:]):
                    # A jump this large in one frame is a tracking error, not
                    # movement; leave a gap instead of a line across the tank.
                    if abs(p1[0] - p0[0]) + abs(p1[1] - p0[1]) > 0.04 * out_w:
                        continue
                    alpha = 1.0 - age / trail_len
                    cv2.line(over, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])),
                             tuple(int(c * alpha) for c in colour), 2, cv2.LINE_AA)
            summary = " | ".join(f"{name}: {counts[name]}" for name in [*names.values(), "unsure"] if counts[name])
            text(over, summary or "nothing detected", (24, 48), 1.0, (255, 255, 255))
            if args.style == "presentation":
                text(over, "Outlines drawn by software - automatic labels, unchecked",
                     (24, out_h - 150), 0.8, (255, 255, 255))
                mix = float(np.clip((n - intro) / fade, 0.0, 1.0))
                over = cv2.addWeighted(over, mix, base, 1.0 - mix, 0)
                if n < intro:
                    text(over, "Raw footage: how many shrimp can you see?", (24, 48), 1.0, (255, 255, 255))
            writer.write(over)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
