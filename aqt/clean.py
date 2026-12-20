"""Split tracks at movements no animal could make.

The tracker sometimes lets a track jump onto a different animal, or picks a
track up again far from where it was lost. Each such break ends the track and
starts a new one, so a track ID only ever follows one continuous path. Pieces
shorter than --min-frames are dropped.

Every annotation keeps the ID the tracker gave it as "tracker_id".

Usage (inside the container):
  python -m aqt.clean --labels in/labels.json --out out/labels.json
"""

import argparse
from collections import defaultdict

from aqt import labels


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
    ap.add_argument("--min-frames", type=int, default=8)
    args = ap.parse_args()

    data = labels.load(args.labels)
    info = data["info"]
    width, fps = info["width"], info["fps"]
    by_track = defaultdict(list)
    for ann in data["annotations"]:
        by_track[ann["track_id"]].append(ann)

    pieces = []
    for track_id in sorted(by_track):
        piece = []
        for ann in sorted(by_track[track_id], key=lambda a: a["image_id"]):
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
        pieces.append(piece)

    kept = [p for p in pieces if len(p) >= args.min_frames]
    annotations = []
    for new_id, piece in enumerate(kept, 1):
        for ann in piece:
            annotations.append({**ann, "tracker_id": ann.get("tracker_id", ann["track_id"]), "track_id": new_id})
    annotations.sort(key=lambda a: (a["image_id"], a["track_id"]))
    for n, ann in enumerate(annotations, 1):
        ann["id"] = n
    data["annotations"] = annotations
    info["clean"] = {"max_step": args.max_step, "max_gap_s": args.max_gap, "gap_reach": args.gap_reach,
                     "min_frames": args.min_frames, "tracks_in": len(by_track), "pieces": len(pieces),
                     "tracks_out": len(kept)}
    labels.save(args.out, data)
    print(info["clean"])


if __name__ == "__main__":
    main()
