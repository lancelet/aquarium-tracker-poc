"""Trial stage A: compare text-prompted detectors on still frames.

Runs each detector on evenly spaced frames of one clip, for each prompt set,
prompting mode (classes together or one pass per class) and tile grid, and
writes for each combination:
  <out>/<detector>-<prompts>-<mode>-<grid>/<frame>.jpg   overlay at the display threshold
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
import numpy as np
import torch

from aqt import CLASSES
from aqt.detect import DETECTORS, detect_tiled
from aqt.draw import draw_boxes
from aqt.video import probe, read_frame

DISPLAY_THRESHOLD = {"gdino": 0.25, "owlv2": 0.30}

# Texts given to the detector, each with the class its detections count as.
# "wide" casts a wide net: it is meant to find every animal, including ones of
# an unexpected colour, and leaves the class as a first guess that a later
# review corrects (see aqt/review.py).
PROMPT_SETS = {
    "plain": [("shrimp", "shrimp"), ("fish", "fish"), ("snail", "snail")],
    "described": [("blue shrimp", "shrimp"), ("small striped fish", "fish"), ("snail", "snail")],
    "wide": [("blue shrimp", "shrimp"), ("orange shrimp", "shrimp"), ("red shrimp", "shrimp"),
             ("dark shrimp", "shrimp"), ("shrimp", "shrimp"),
             ("small striped fish", "fish"), ("fish", "fish"), ("snail", "snail")],
}


def split_prompts(name):
    """Return (texts, class_of): class_of[i] is the aqt.CLASSES index for texts[i]."""
    texts = [text for text, _ in PROMPT_SETS[name]]
    return texts, np.array([CLASSES.index(cls) for _, cls in PROMPT_SETS[name]], np.int64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=12, help="number of evenly spaced frames")
    ap.add_argument("--detectors", nargs="+", default=list(DETECTORS), choices=list(DETECTORS))
    ap.add_argument("--grids", nargs="+", type=int, default=[2])
    ap.add_argument("--prompt-sets", nargs="+", default=list(PROMPT_SETS), choices=list(PROMPT_SETS))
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
        "display_threshold": DISPLAY_THRESHOLD, "prompt_sets": PROMPT_SETS, "runs": [],
    }
    rows = ["run\tframe\t" + "\t".join(CLASSES) + "\tseconds"]
    for name in args.detectors:
        for prompt_set in args.prompt_sets:
            # OWLv2 scores prompts independently, so it has only one mode.
            for separate in ([False, True] if name == "gdino" else [False]):
                torch.cuda.reset_peak_memory_stats()
                texts, class_of = split_prompts(prompt_set)
                detector = DETECTORS[name](prompts=texts, separate=separate)
                show = DISPLAY_THRESHOLD[name]
                mode = "separate" if separate else "joint"
                for grid in args.grids:
                    label = f"{name}-{prompt_set}-{mode}-{grid}x{grid}"
                    run_dir = out / label
                    run_dir.mkdir(exist_ok=True)
                    run = {"label": label, "detector": name, "settings": detector.settings(),
                           "grid": grid, "frames": []}
                    for index, frame in frames:
                        start = time.perf_counter()
                        det = detect_tiled(detector, frame, n=grid, class_of=class_of)
                        seconds = time.perf_counter() - start
                        shown = det["scores"] >= show
                        counts = [int(((det["labels"] == k) & shown).sum()) for k in range(len(CLASSES))]
                        rows.append(f"{label}\t{index}\t" + "\t".join(map(str, counts)) + f"\t{seconds:.2f}")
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
                    print(f"{label}: done, peak VRAM {run['peak_vram_gb']} GB", flush=True)
                del detector
                torch.cuda.empty_cache()

    (out / "detections.json").write_text(json.dumps(record))
    (out / "summary.tsv").write_text("\n".join(rows) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
