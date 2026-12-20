"""Review tracks after detection: is each one an animal, and which class?

  sheets  Write contact sheets, a few tracks per image. Each track is a row:
          four moments spread over its life, cropped from the full-resolution
          video, first as-is and then with its mask outlined. Also writes
          tracks.json (one entry per track) for the reviewer to fill in.
  apply   Read one or more verdict files ({"<track id>": verdict}, or
          {"<track id>": {"verdict": verdict, "note": "..."}}, where verdict is
          "shrimp" | "fish" | "snail" | "none" | "unsure"), set each track's
          class, and drop "none".
          "unsure" tracks keep the detector's class and are tagged for a person.

The reviewer can be a person or a vision-language model looking at the sheets.

Usage (inside the container):
  python -m aqt.review sheets --labels d/labels.json --out d/sheets
  python -m aqt.review apply --labels d/labels.json --verdicts d/verdicts/*.json --out d/reviewed.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from aqt import CLASSES, labels
from aqt.video import read_frames

TILE = 200       # pixels per crop on the sheet
SAMPLES = 4      # moments per track
ROWS = 6         # tracks per sheet
MARGIN = 150     # width of the text column


def compose(out, rows, crops, lines_of, key_of, samples=SAMPLES):
    """Write sheets of ROWS rows. crops[(key, slot)] = (raw, marked) tiles; a
    row with fewer than `samples` moments leaves the rest blank."""
    for n in range(0, len(rows), ROWS):
        part = rows[n:n + ROWS]
        sheet = np.full((len(part) * (TILE + 4), MARGIN + 2 * samples * TILE + 12, 3), 30, np.uint8)
        for r, row in enumerate(part):
            top = r * (TILE + 4)
            for k, line in enumerate(lines_of(row)):
                cv2.putText(sheet, line, (6, top + 30 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6 if k == 0 else 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            for slot in range(samples):
                if (key_of(row), slot) not in crops:
                    continue
                raw, marked = crops[(key_of(row), slot)]
                left = MARGIN + slot * TILE
                sheet[top:top + TILE, left:left + TILE] = raw
                left += samples * TILE + 12
                sheet[top:top + TILE, left:left + TILE] = marked
        cv2.imwrite(str(out / f"sheet-{n // ROWS + 1:02d}.jpg"), sheet[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])


def sheets(args):
    data = labels.load(args.labels)
    info = data["info"]
    scale = info["width"] / info["source_width"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    by_track = defaultdict(list)
    for ann in data["annotations"]:
        by_track[ann["track_id"]].append(ann)
    picks = {}      # image_id -> [(track_id, slot, ann)]
    summary = []
    for track_id, anns in sorted(by_track.items()):
        anns.sort(key=lambda a: a["image_id"])
        slots = np.linspace(0, len(anns) - 1, SAMPLES).round().astype(int)
        for slot, k in enumerate(slots):
            picks.setdefault(anns[k]["image_id"], []).append((track_id, slot, anns[k]))
        xs = [a["centroid"][0] for a in anns]
        ys = [a["centroid"][1] for a in anns]
        summary.append({
            "track_id": track_id, "detector_class": CLASSES[anns[0]["category_id"] - 1],
            "score": round(anns[0]["score"], 2), "frames": len(anns),
            "first_s": round((anns[0]["image_id"] - 1) / info["fps"], 2),
            "moved_px": round(max(max(xs) - min(xs), max(ys) - min(ys))),
            "mean_area_px": round(float(np.mean([a["area"] for a in anns]))),
        })

    crops = {}      # (track_id, slot) -> (raw, outlined)
    for i, frame in enumerate(read_frames(info["video"], info["start_s"], info["duration_s"])):
        for track_id, slot, ann in picks.get(i + 1, []):
            x, y, w, h = [v / scale for v in ann["bbox"]]
            side = int(max(3 * max(w, h), 160))
            cx, cy = x + w / 2, y + h / 2
            x0 = int(np.clip(cx - side / 2, 0, frame.shape[1] - side))
            y0 = int(np.clip(cy - side / 2, 0, frame.shape[0] - side))
            raw = cv2.resize(frame[y0:y0 + side, x0:x0 + side], (TILE, TILE), interpolation=cv2.INTER_CUBIC)
            mask = labels.decode_mask(ann["segmentation"]).astype(np.uint8)
            mx0, my0, ms = round(x0 * scale), round(y0 * scale), max(1, round(side * scale))
            part = cv2.resize(mask[my0:my0 + ms, mx0:mx0 + ms], (TILE, TILE), interpolation=cv2.INTER_NEAREST)
            ring = cv2.dilate(part, np.ones((5, 5), np.uint8)) - cv2.dilate(part, np.ones((3, 3), np.uint8))
            outlined = raw.copy()
            outlined[ring > 0] = (255, 255, 0)
            crops[(track_id, slot)] = (raw, outlined)

    compose(out, summary, crops, lambda row: [
        f"track {row['track_id']}", row["detector_class"], f"score {row['score']}",
        f"{row['frames']} frames", f"moved {row['moved_px']}px"], lambda row: row["track_id"])
    (out / "tracks.json").write_text(json.dumps(summary, indent=1))
    print(f"{len(summary)} tracks on {-(-len(summary) // ROWS)} sheets in {out}")


def apply(args):
    data = labels.load(args.labels)
    verdicts, notes = {}, {}
    for path in args.verdicts:
        for key, value in json.loads(Path(path).read_text()).items():
            if isinstance(value, dict):
                notes[int(key)] = value.get("note", "")
                value = value["verdict"]
            verdicts[int(key)] = value
    allowed = set(CLASSES) | {"none", "unsure"}
    bad = {v for v in verdicts.values() if v not in allowed}
    if bad:
        raise SystemExit(f"unknown verdicts: {sorted(bad)}")
    track_ids = {a["track_id"] for a in data["annotations"]}
    missing = sorted(track_ids - set(verdicts))
    if missing:
        raise SystemExit(f"no verdict for tracks: {missing}")

    kept, counts = [], defaultdict(int)
    seen = set()
    for ann in data["annotations"]:
        verdict = verdicts[ann["track_id"]]
        if ann["track_id"] not in seen:
            seen.add(ann["track_id"])
            counts[verdict] += 1
        if verdict == "none":
            continue
        ann = dict(ann, detector_category_id=ann.get("detector_category_id", ann["category_id"]))
        if verdict == "unsure":
            ann["needs_human"] = True
        else:
            ann["category_id"] = CLASSES.index(verdict) + 1
        ann["source"] = args.source
        kept.append(ann)
    for n, ann in enumerate(kept, 1):
        ann["id"] = n
    data["annotations"] = kept
    data["info"]["review"] = {
        "reviewer": args.reviewer, "tracks": dict(counts),
        "verdicts": {str(t): {"verdict": verdicts[t], "note": notes.get(t, "")} for t in sorted(track_ids)},
    }
    labels.save(args.out, data)
    print({"reviewer": args.reviewer, "tracks": dict(counts)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sheets")
    s.add_argument("--labels", required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(run=sheets)
    a = sub.add_parser("apply")
    a.add_argument("--labels", required=True)
    a.add_argument("--verdicts", required=True, nargs="+")
    a.add_argument("--out", required=True)
    a.add_argument("--reviewer", required=True, help="who or what gave the verdicts")
    a.add_argument("--source", default="auto+review")
    a.set_defaults(run=apply)
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
