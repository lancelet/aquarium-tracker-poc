"""Auto-label one chunk of video with SAM 3: one model, prompted by text.

SAM 3 finds every instance of each prompted class and follows it through the
chunk, so there is no separate detector. Output matches aqt.label_video:
  frames/00000.jpg ...   the chunk's frames
  labels.json            boxes, masks and track IDs (see aqt/labels.py)
  stats.json             speed and peak GPU memory

The weights are gated: HF_TOKEN must be set for an account with access.

Usage (inside the container):
  python -m aqt.label_video_sam3 --video /data/raw/shrimp-stream-a.mkv \\
      --start 120 --duration 20 --out /data/trials/video-sam3/a-120
"""

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import torch

from aqt import CLASSES, labels
from aqt.detect_trial import PROMPT_SETS
from aqt.label_video import EXCLUDE_ZONES, TRACKED, in_zone
from aqt.video import probe, read_frames


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--start", type=float, required=True, help="chunk start in seconds")
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="facebook/sam3")
    ap.add_argument("--prompt-set", default="plain", choices=["plain", "described"])
    ap.add_argument("--scale", type=float, default=0.5,
                    help="frame and label resolution as a fraction of the source. Full 4K masks "
                         "for a few dozen animals do not fit in 24 GB of GPU memory.")
    ap.add_argument("--min-area", type=int, default=10, help="masks smaller than this (label px) are dropped")
    args = ap.parse_args()

    from transformers import Sam3VideoModel, Sam3VideoProcessor

    out = Path(args.out)
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    info = probe(args.video)
    fps = info["fps"]
    width, height = round(info["width"] * args.scale), round(info["height"] * args.scale)

    frames = []
    for frame in read_frames(args.video, args.start, args.duration):
        small = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(frames_dir / f"{len(frames):05d}.jpg"), small[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        frames.append(small)
    count = len(frames)
    print(f"extracted {count} frames at {width}x{height}", flush=True)

    prompts = {PROMPT_SETS[args.prompt_set][k][0]: k for k in TRACKED}
    torch.cuda.reset_peak_memory_stats()
    model = Sam3VideoModel.from_pretrained(args.model).to("cuda", dtype=torch.bfloat16).eval()
    processor = Sam3VideoProcessor.from_pretrained(args.model)
    started = time.perf_counter()
    session = processor.init_video_session(
        video=frames, inference_device="cuda", processing_device="cpu",
        video_storage_device="cpu", dtype=torch.bfloat16,
    )
    del frames
    session = processor.add_text_prompt(inference_session=session, text=list(prompts))

    annotations, track_ids = [], set()
    with torch.inference_mode():
        for n, model_outputs in enumerate(model.propagate_in_video_iterator(inference_session=session)):
            frame_idx = getattr(model_outputs, "frame_idx", n)
            res = processor.postprocess_outputs(session, model_outputs)
            label_of = {obj: prompts[text] for text, objs in res["prompt_to_obj_ids"].items() for obj in objs}
            masks = res["masks"]
            big = (masks.flatten(1).sum(1) >= args.min_area).cpu().numpy() if len(masks) else []
            masks = masks.cpu().numpy()
            scores = res["scores"].float().cpu().numpy()
            for k, obj in enumerate(res["object_ids"].tolist()):
                if not big[k]:
                    continue
                segmentation, bbox, area, centroid = labels.encode_mask(masks[k])
                x, y, w, h = bbox
                if in_zone((x, y, x + w, y + h), width, height):
                    continue
                track_ids.add(obj)
                annotations.append({
                    "id": len(annotations) + 1, "image_id": frame_idx + 1,
                    "category_id": label_of[obj] + 1, "track_id": obj + 1,
                    "bbox": bbox, "segmentation": segmentation, "area": area, "centroid": centroid,
                    "score": float(scores[k]), "source": "auto",
                })
            if frame_idx % 30 == 0:
                print(f"frame {frame_idx:5d}: {len(res['object_ids'])} objects", flush=True)
    seconds = time.perf_counter() - started

    data = {
        "info": {
            "git_commit": os.environ.get("GIT_COMMIT", "unknown"),
            "video": str(args.video), "start_s": args.start, "duration_s": args.duration,
            "fps": fps, "width": width, "height": height,
            "source_width": info["width"], "source_height": info["height"],
            "labeller": {"model": args.model, "prompts": {CLASSES[k]: text for text, k in prompts.items()},
                         "exclude_zones": EXCLUDE_ZONES},
        },
        "categories": labels.categories(),
        "images": [{"id": i + 1, "frame_index": round(args.start * fps) + i,
                    "time_s": args.start + i / fps, "width": width, "height": height}
                   for i in range(count)],
        "annotations": annotations,
    }
    labels.save(out / "labels.json", data)
    stats = {
        "frames": count, "tracks": len(track_ids),
        "seconds_total": round(seconds, 1),
        "frames_per_second": round(count / seconds, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "mean_visible_per_frame": round(len(annotations) / max(count, 1), 1),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
