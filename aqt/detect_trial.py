"""Trial stage A: compare text-prompted detectors on still frames.

Runs each detector on evenly spaced frames of one clip, on the full frame and
on 2x2 and 3x3 tile grids, and writes for each combination:
  <out>/<detector>-<grid>/<frame>.jpg   overlay at the display threshold
  <out>/detections.json                 every detection above the low threshold
  <out>/summary.tsv                     counts per class and seconds per frame

Usage (inside the container):
  python -m aqt.detect_trial --video /data/raw/shrimp-stream-a.mkv --out /data/trials/detect
"""

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import torch

from aqt import CLASSES
from aqt.detect import DETECTORS, detect_tiled
from aqt.draw import draw_boxes
from aqt.video import probe, read_frame

DISPLAY_THRESHOLD = {"gdino": 0.25, "owlv2": 0.15}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=12, help="number of evenly spaced frames")
    ap.add_argument("--detectors", nargs="+", default=list(DETECTORS), choices=list(DETECTORS))
    ap.add_argument("--grids", nargs="+", type=int, default=[1, 2, 3])
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    info = probe(args.video)
    times = [info["duration"] * (i + 0.5) / args.frames for i in range(args.frames)]
    frames = [(round(t * info["fps"]), read_frame(args.video, t)) for t in times]
    for index, frame in frames:
        cv2.imwrite(str(out / f"frame-{index:06d}.jpg"), frame[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])

    record = {
        "git_commit": os.environ.get("GIT_COMMIT", "unknown"),
        "video": str(args.video), "video_info": info, "classes": CLASSES,
        "display_threshold": DISPLAY_THRESHOLD, "runs": [],
    }
    rows = ["detector\tgrid\tframe\t" + "\t".join(CLASSES) + "\tseconds"]
    for name in args.detectors:
        torch.cuda.reset_peak_memory_stats()
        detector = DETECTORS[name]()
        show = DISPLAY_THRESHOLD[name]
        for grid in args.grids:
            run_dir = out / f"{name}-{grid}x{grid}"
            run_dir.mkdir(exist_ok=True)
            run = {"detector": name, "settings": detector.settings(), "grid": grid, "frames": []}
            for index, frame in frames:
                start = time.perf_counter()
                det = detect_tiled(detector, frame, n=grid)
                seconds = time.perf_counter() - start
                shown = det["scores"] >= show
                counts = [int(((det["labels"] == k) & shown).sum()) for k in range(len(CLASSES))]
                rows.append(f"{name}\t{grid}x{grid}\t{index}\t" + "\t".join(map(str, counts)) + f"\t{seconds:.2f}")
                run["frames"].append({
                    "frame_index": index,
                    "boxes": det["boxes"].round(1).tolist(),
                    "scores": det["scores"].round(4).tolist(),
                    "labels": det["labels"].tolist(),
                })
                overlay = draw_boxes(frame, det, CLASSES, min_score=show)
                cv2.imwrite(str(run_dir / f"frame-{index:06d}.jpg"), overlay[:, :, ::-1],
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
            run["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            record["runs"].append(run)
            print(f"{name} {grid}x{grid}: done, peak VRAM {run['peak_vram_gb']} GB", flush=True)
        del detector
        torch.cuda.empty_cache()

    (out / "detections.json").write_text(json.dumps(record))
    (out / "summary.tsv").write_text("\n".join(rows) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
