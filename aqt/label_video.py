"""Auto-label one chunk of video: text-prompted detector + a SAM tracker.

The detector runs on the first frame and then at a fixed interval. Each
detection that does not match an animal already being tracked starts a new
track, which the tracker segments and follows through the rest of the chunk.
The tracker is SAM 2.1 (--tracker sam2) or SAM 3's box-prompted tracker
(--tracker sam3; gated weights, needs HF_TOKEN).

Writes into --out:
  frames/00000.jpg ...   the chunk's frames (SAM 2.1 reads them from disk)
  labels.json            boxes, masks and track IDs (see aqt/labels.py)
  stats.json             speed and peak GPU memory

Usage (inside the container):
  python -m aqt.label_video --video /data/raw/shrimp-stream-a.mkv \\
      --start 120 --duration 20 --out /data/trials/video/a-120
"""

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from aqt import CLASSES, labels
from aqt.detect import DETECTORS, detect_tiled
from aqt.detect_trial import PROMPT_SETS, split_prompts
from aqt.video import probe, read_frames

SAM2_MODEL = "facebook/sam2.1-hiera-large"
SAM3_MODEL = "facebook/sam3"


class Sam2Tracker:
    """SAM 2.1 from the official package. Reads frames from a JPEG folder."""

    model_id = SAM2_MODEL

    def __init__(self, frames_dir, count):
        from sam2.sam2_video_predictor import SAM2VideoPredictor

        self.predictor = SAM2VideoPredictor.from_pretrained(SAM2_MODEL)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            # Keep frames and per-object tracking state in system memory: with a
            # few dozen tracks they do not fit in 24 GB of GPU memory.
            self.state = self.predictor.init_state(
                str(frames_dir), offload_video_to_cpu=True, offload_state_to_cpu=True)

    def add_boxes(self, frame_idx, ids, boxes):
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for track_id, box in zip(ids, boxes):
                self.predictor.add_new_points_or_box(self.state, frame_idx=frame_idx, obj_id=track_id, box=box)

    def propagate(self, start, frames):
        """Yield (frame_idx, track ids, bool masks (N, H, W) on the GPU)."""
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for frame_idx, obj_ids, logits in self.predictor.propagate_in_video(
                    self.state, start_frame_idx=start, max_frame_num_to_track=frames):
                yield frame_idx, [int(o) for o in obj_ids], logits[:, 0] > 0


class Sam3Tracker:
    """SAM 3's box-prompted video tracker, through transformers."""

    model_id = SAM3_MODEL

    def __init__(self, frames_dir, count):
        from transformers import Sam3TrackerVideoModel, Sam3TrackerVideoProcessor

        self.model = Sam3TrackerVideoModel.from_pretrained(SAM3_MODEL).to("cuda", dtype=torch.bfloat16).eval()
        self.processor = Sam3TrackerVideoProcessor.from_pretrained(SAM3_MODEL)
        frames = [cv2.imread(str(frames_dir / f"{i:05d}.jpg"))[:, :, ::-1] for i in range(count)]
        self.size = frames[0].shape[:2]
        self.session = self.processor.init_video_session(
            video=frames, inference_device="cuda", processing_device="cpu",
            video_storage_device="cpu", inference_state_device="cpu", dtype=torch.bfloat16)

    def add_boxes(self, frame_idx, ids, boxes):
        if not ids:
            return
        with torch.inference_mode():
            self.processor.add_inputs_to_inference_session(
                inference_session=self.session, frame_idx=frame_idx, obj_ids=list(ids),
                input_boxes=[[[float(v) for v in box] for box in boxes]])
            self.model(inference_session=self.session, frame_idx=frame_idx)

    def propagate(self, start, frames):
        with torch.inference_mode():
            for out in self.model.propagate_in_video_iterator(
                    self.session, start_frame_idx=start, max_frame_num_to_track=frames):
                masks = self.processor.post_process_masks(
                    [out.pred_masks], original_sizes=[list(self.size)], binarize=True)[0]
                yield out.frame_idx, [int(o) for o in self.session.obj_ids], masks[:, 0].bool()


TRACKERS = {"sam2": Sam2Tracker, "sam3": Sam3Tracker}

# Stream overlays (logo bottom left, clock bottom right) as fractions of the
# frame: x0, y0, x1, y1. Detections centred inside them are dropped.
EXCLUDE_ZONES = [(0.0, 0.88, 0.14, 1.0), (0.88, 0.92, 1.0, 1.0)]

# Only these classes are tracked; snails are detected for flagging only.
TRACKED = [CLASSES.index("shrimp"), CLASSES.index("fish")]


def box_iou(box, boxes):
    if len(boxes) == 0:
        return np.zeros((0,), np.float32)
    x0 = np.maximum(box[0], boxes[:, 0])
    y0 = np.maximum(box[1], boxes[:, 1])
    x1 = np.minimum(box[2], boxes[:, 2])
    y1 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area + areas - inter + 1e-6)


def in_zone(box, width, height):
    cx, cy = (box[0] + box[2]) / 2 / width, (box[1] + box[3]) / 2 / height
    return any(x0 <= cx <= x1 and y0 <= cy <= y1 for x0, y0, x1, y1 in EXCLUDE_ZONES)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--start", type=float, required=True, help="chunk start in seconds")
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--detections", help="reviewed key-frame detections (accepted.json from "
                    "aqt.candidates); the detector is then not run")
    ap.add_argument("--tracker", default="sam2", choices=list(TRACKERS))
    ap.add_argument("--detector", default="owlv2", choices=list(DETECTORS))
    ap.add_argument("--prompt-set", default="described", choices=list(PROMPT_SETS))
    ap.add_argument("--grid", type=int, default=2)
    ap.add_argument("--min-score", type=float, default=0.30)
    ap.add_argument("--redetect-every", type=float, default=1.0, help="seconds between detector runs")
    ap.add_argument("--scale", type=float, default=0.5,
                    help="tracking and label resolution as a fraction of the source; the detector "
                         "always sees full-resolution frames. Full 4K masks for a few dozen "
                         "animals do not fit in 24 GB of GPU memory.")
    ap.add_argument("--min-area", type=int, default=10, help="masks smaller than this (label px) are dropped")
    args = ap.parse_args()

    out = Path(args.out)
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    info = probe(args.video)
    fps = info["fps"]
    width, height = round(info["width"] * args.scale), round(info["height"] * args.scale)
    step = max(1, round(args.redetect_every * fps))
    reviewed = None
    if args.detections:
        reviewed = json.loads(Path(args.detections).read_text())
        if (reviewed["info"]["start_s"], reviewed["info"]["duration_s"]) != (args.start, args.duration):
            raise SystemExit("--detections were made for a different chunk")
        reviewed = {key["frame"]: key["detections"] for key in reviewed["keys"]}

    # SAM 2.1 loads a chunk from a folder of numbered JPEGs. Frames the
    # detector will see are also kept at full resolution.
    count = 0
    key_frames = {}
    for frame in read_frames(args.video, args.start, args.duration):
        if reviewed is None and count % step == 0:
            key_frames[count] = frame.copy()
        small = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(frames_dir / f"{count:05d}.jpg"), small[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        count += 1
    print(f"extracted {count} frames at {width}x{height}", flush=True)

    torch.cuda.reset_peak_memory_stats()
    detector = None
    if reviewed is None:
        texts, class_of = split_prompts(args.prompt_set)
        detector = DETECTORS[args.detector](prompts=texts)
    min_score = args.min_score if reviewed is None else 0.0
    started = time.perf_counter()
    tracker = TRACKERS[args.tracker](frames_dir, count)

    tracks = {}       # track_id -> {"label", "score", "born"}
    # frame -> {track_id: (rle, bbox, area, centroid)}. Masks are compressed as they
    # arrive: a chunk's worth of raw 4K masks would not fit in memory.
    masks = {}
    detect_seconds = 0.0
    key_indices = sorted(k for k in reviewed if k < count) if reviewed is not None else list(range(0, count, step))
    for key, next_key in zip(key_indices, key_indices[1:] + [count]):
        step = next_key - key
        t0 = time.perf_counter()
        if reviewed is None:
            det = detect_tiled(detector, key_frames.pop(key), n=args.grid, class_of=class_of)
        else:
            det = {"boxes": np.array([d["box"] for d in reviewed[key]], np.float32).reshape(-1, 4),
                   "scores": np.array([d["score"] for d in reviewed[key]], np.float32),
                   "labels": np.array([d["label"] for d in reviewed[key]], np.int64)}
        det["boxes"] = det["boxes"] * args.scale
        detect_seconds += time.perf_counter() - t0

        current = masks.get(key, {})
        current_boxes = np.array([v[1] for v in current.values()], np.float32).reshape(-1, 4)
        current_boxes[:, 2:] += current_boxes[:, :2]  # x, y, w, h -> x0, y0, x1, y1

        new_ids, new_boxes = [], []
        for box, score, label in zip(det["boxes"], det["scores"], det["labels"]):
            if score < min_score or int(label) not in TRACKED or in_zone(box, width, height):
                continue
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            inside = (len(current_boxes) > 0) and bool(np.any(
                (current_boxes[:, 0] <= cx) & (cx <= current_boxes[:, 2])
                & (current_boxes[:, 1] <= cy) & (cy <= current_boxes[:, 3])))
            if inside or np.any(box_iou(box, current_boxes) > 0.3):
                continue
            track_id = len(tracks) + 1
            tracks[track_id] = {"label": int(label), "score": float(score), "born": key}
            new_ids.append(track_id)
            new_boxes.append(box)
            current_boxes = np.concatenate([current_boxes, box[None].astype(np.float32)])
        added = len(new_ids)
        tracker.add_boxes(key, new_ids, new_boxes)

        if tracks:
            for frame_idx, ids, binary in tracker.propagate(key, step):
                big = (binary.flatten(1).sum(1) >= args.min_area).cpu().numpy()
                binary = binary.cpu().numpy()
                masks[frame_idx] = {track_id: labels.encode_mask(binary[n])
                                    for n, track_id in enumerate(ids) if big[n]}
        print(f"frame {key:5d}: {added} new, {len(tracks)} tracks, "
              f"{len(masks.get(min(key + step, count - 1), {}))} visible", flush=True)
    seconds = time.perf_counter() - started

    data = {
        "info": {
            "git_commit": os.environ.get("GIT_COMMIT", "unknown"),
            "video": str(args.video), "start_s": args.start, "duration_s": args.duration,
            "fps": fps, "width": width, "height": height,
            "source_width": info["width"], "source_height": info["height"],
            "labeller": {
                "detections": args.detections,
                "detector": detector.settings() if detector else None,
                "prompt_set": PROMPT_SETS[args.prompt_set] if detector else None,
                "grid": args.grid, "min_score": min_score,
                "redetect_every_s": args.redetect_every, "tracker": tracker.model_id,
                "exclude_zones": EXCLUDE_ZONES,
            },
        },
        "categories": labels.categories(),
        "images": [{"id": i + 1, "frame_index": round(args.start * fps) + i,
                    "time_s": args.start + i / fps, "width": width, "height": height}
                   for i in range(count)],
        "annotations": [],
    }
    for i in range(count):
        for track_id, (segmentation, bbox, area, centroid) in sorted(masks.get(i, {}).items()):
            data["annotations"].append({
                "id": len(data["annotations"]) + 1, "image_id": i + 1,
                "category_id": tracks[track_id]["label"] + 1, "track_id": track_id,
                "bbox": bbox, "segmentation": segmentation, "area": area, "centroid": centroid,
                "score": tracks[track_id]["score"], "source": "auto",
            })
    labels.save(out / "labels.json", data)

    stats = {
        "frames": count, "tracks": len(tracks),
        "seconds_total": round(seconds, 1), "seconds_detector": round(detect_seconds, 1),
        "frames_per_second": round(count / seconds, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "mean_visible_per_frame": round(len(data["annotations"]) / max(count, 1), 1),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
