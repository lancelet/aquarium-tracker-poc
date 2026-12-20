"""Tidy tracker output so that a track ID follows one animal on one path.

In order:
  1. Drop frames where a track's mask has scattered into far-apart specks
     (its box is many times its usual size).
  2. Split tracks at movements no animal could make: the tracker sometimes
     lets a track jump onto a different animal, or picks one up again far
     from where it was lost.
  3. Remove duplicates: where two tracks outline the same thing in a frame,
     the frame is kept only in the longer track.
  4. Split again at the gaps step 3 left, and drop pieces shorter than
     --min-frames.

Every annotation keeps the ID the tracker gave it as "tracker_id".

Usage (inside the container):
  python -m aqt.clean --labels in/labels.json --out out/labels.json
"""

import argparse
from collections import defaultdict

import numpy as np

from aqt import labels


def split(anns, args, width, fps):
    """Cut one track's annotations (sorted by frame) into physically possible pieces."""
    pieces, piece = [], []
    for ann in anns:
        if piece:
            last = piece[-1]
            gap = ann["image_id"] - last["image_id"]
            move = ((ann["centroid"][0] - last["centroid"][0]) ** 2
                    + (ann["centroid"][1] - last["centroid"][1]) ** 2) ** 0.5
            limit = min(args.max_step * gap, args.gap_reach) * width
            if gap > args.max_gap * fps or move > limit:
                pieces.append(piece)
                piece = []
        piece.append(ann)
    if piece:
        pieces.append(piece)
    return pieces


def iou_matrix(a, b):
    """IoU of every [x, y, w, h] box in a against every box in b."""
    ax0, ay0, ax1, ay1 = a[:, 0, None], a[:, 1, None], (a[:, 0] + a[:, 2])[:, None], (a[:, 1] + a[:, 3])[:, None]
    bx0, by0, bx1, by1 = b[None, :, 0], b[None, :, 1], (b[:, 0] + b[:, 2])[None], (b[:, 1] + b[:, 3])[None]
    inter = (np.clip(np.minimum(ax1, bx1) - np.maximum(ax0, bx0), 0, None)
             * np.clip(np.minimum(ay1, by1) - np.maximum(ay0, by0), 0, None))
    return inter / (a[:, 2, None] * a[:, 3, None] + b[None, :, 2] * b[None, :, 3] - inter + 1e-6)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-step", type=float, default=0.03,
                    help="largest centroid move between consecutive frames, as a fraction of frame width")
    ap.add_argument("--max-gap", type=float, default=1.0,
                    help="seconds a track may be missing and still continue")
    ap.add_argument("--gap-reach", type=float, default=0.06,
                    help="largest centroid move across a gap, as a fraction of frame width")
    ap.add_argument("--scatter", type=float, default=5.0,
                    help="a frame is dropped when its box is this many times the track's median box")
    ap.add_argument("--duplicate-iou", type=float, default=0.5)
    ap.add_argument("--min-frames", type=int, default=15)
    args = ap.parse_args()

    data = labels.load(args.labels)
    info = data["info"]
    width, fps = info["width"], info["fps"]
    by_track = defaultdict(list)
    for ann in data["annotations"]:
        by_track[ann["track_id"]].append(ann)

    scattered = 0
    pieces = []
    for track_id in sorted(by_track):
        anns = sorted(by_track[track_id], key=lambda a: a["image_id"])
        median = float(np.median([a["bbox"][2] * a["bbox"][3] for a in anns]))
        whole = [a for a in anns if a["bbox"][2] * a["bbox"][3] <= args.scatter * max(median, 1.0)]
        scattered += len(anns) - len(whole)
        pieces += split(whole, args, width, fps)
    first_pieces = len(pieces)

    # Longest pieces first: a frame claimed by a longer piece is removed from shorter ones.
    pieces.sort(key=len, reverse=True)
    claimed = defaultdict(list)     # image_id -> boxes already kept
    duplicates = 0
    deduped = []
    for piece in pieces:
        kept = []
        for ann in piece:
            boxes = claimed[ann["image_id"]]
            if boxes and iou_matrix(np.array([ann["bbox"]]), np.array(boxes)).max() > args.duplicate_iou:
                duplicates += 1
            else:
                kept.append(ann)
        # Only pieces that survive as tracks may claim frames.
        for part in split(kept, args, width, fps):
            if len(part) >= args.min_frames:
                deduped.append(part)
                for ann in part:
                    claimed[ann["image_id"]].append(ann["bbox"])

    deduped.sort(key=lambda p: (p[0]["image_id"], p[0]["track_id"]))
    annotations = []
    for new_id, piece in enumerate(deduped, 1):
        for ann in piece:
            annotations.append({**ann, "tracker_id": ann.get("tracker_id", ann["track_id"]), "track_id": new_id})
    annotations.sort(key=lambda a: (a["image_id"], a["track_id"]))
    for n, ann in enumerate(annotations, 1):
        ann["id"] = n
    info["clean"] = {
        "max_step": args.max_step, "max_gap_s": args.max_gap, "gap_reach": args.gap_reach,
        "scatter": args.scatter, "duplicate_iou": args.duplicate_iou, "min_frames": args.min_frames,
        "tracks_in": len(by_track), "annotations_in": len(data["annotations"]),
        "scattered_frames_dropped": scattered, "pieces_after_split": first_pieces,
        "duplicate_frames_dropped": duplicates, "tracks_out": len(deduped), "annotations_out": len(annotations),
    }
    data["annotations"] = annotations
    labels.save(args.out, data)
    print(info["clean"])


if __name__ == "__main__":
    main()
