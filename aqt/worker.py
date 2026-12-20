"""SAM 2.1 worker for marking animals by hand (the Rust app in mark/ talks to it).

A person clicks each animal once; SAM 2.1 outlines it and follows it through
the chunk. The worker holds one chunk of video and serves, over HTTP:

  GET  /info            chunk size, classes and tracks
  GET  /status          idle or tracking, and how far tracking has got
  GET  /frame/<n>       frame n as a JPEG (label resolution)
  GET  /masks/<n>       outlines on frame n: [{track, class, polygons, centroid}]
  POST /click           {frame, x, y, positive, track|null, class}: start a
                        track at a click, or refine one with another click
  POST /track           follow every marked animal through the chunk
  POST /class           {track, class}
  POST /delete          {track, from_frame|null}: remove a track, or cut it
                        from a frame onward
  POST /save            write labels.json (source "human") into --out

Coordinates are pixels of the label-resolution frame. It listens on all
interfaces inside the container; scripts/in-docker.sh publishes the port on
the host's loopback only, so reach it through an SSH tunnel.

Usage (on the GPU machine):
  AQT_PUBLISH_PORT=8765 scripts/in-docker.sh python -m aqt.worker \\
      --video /data/raw/shrimp-stream-a.mkv --start 120 --duration 20 \\
      --out /data/marked/a-120 [--init /data/.../reviewed.json]
"""

import argparse
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import torch

from aqt import CLASSES, labels
from aqt.video import probe, read_frames

SAM2_MODEL = "facebook/sam2.1-hiera-large"


def polygons(mask, bbox):
    """Outline of a binary mask as [[x, y], ...] rings, searched only inside bbox."""
    x0, y0 = max(int(bbox[0]) - 1, 0), max(int(bbox[1]) - 1, 0)
    x1, y1 = int(bbox[0] + bbox[2]) + 2, int(bbox[1] + bbox[3]) + 2
    contours, _ = cv2.findContours(mask[y0:y1, x0:x1].astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    rings = []
    for contour in contours:
        if len(contour) >= 3:
            contour = cv2.approxPolyDP(contour, 0.5, True)
            rings.append([[float(p[0][0] + x0), float(p[0][1] + y0)] for p in contour])
    return rings


class Session:
    def __init__(self, args):
        from sam2.sam2_video_predictor import SAM2VideoPredictor

        self.args = args
        self.out = Path(args.out)
        self.frames_dir = self.out / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.video = probe(args.video)
        self.fps = self.video["fps"]
        self.width = round(self.video["width"] * args.scale)
        self.height = round(self.video["height"] * args.scale)
        self.count = len(list(self.frames_dir.glob("*.jpg")))
        if self.count == 0:
            for frame in read_frames(args.video, args.start, args.duration):
                small = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(self.frames_dir / f"{self.count:05d}.jpg"), small[:, :, ::-1],
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                self.count += 1
        print(f"{self.count} frames at {self.width}x{self.height}", flush=True)

        self.predictor = SAM2VideoPredictor.from_pretrained(SAM2_MODEL)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            self.state = self.predictor.init_state(
                str(self.frames_dir), offload_video_to_cpu=True, offload_state_to_cpu=True)
        self.gpu = threading.Lock()
        self.tracks = {}      # id -> {"class", "end": first frame it is cut from or None, "first": frame}
        self.masks = {}       # frame -> {track: {"rle", "bbox", "area", "centroid", "polygons"}}
        self.status = {"state": "idle", "frame": 0, "error": None}
        self.next_id = 1
        if args.init:
            self.load_initial(args.init)

    # -- SAM ---------------------------------------------------------------

    def store(self, frame, obj_ids, logits):
        binary = (logits[:, 0] > 0).cpu().numpy()
        current = self.masks.setdefault(frame, {})
        for n, track in enumerate(int(o) for o in obj_ids):
            if binary[n].sum() < 10:
                current.pop(track, None)
                continue
            rle, bbox, area, centroid = labels.encode_mask(binary[n])
            current[track] = {"rle": rle, "bbox": bbox, "area": area, "centroid": centroid,
                              "polygons": polygons(binary[n], bbox)}

    def prompt(self, frame, track, **kwargs):
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            _, obj_ids, logits = self.predictor.add_new_points_or_box(
                self.state, frame_idx=frame, obj_id=track, clear_old_points="box" in kwargs, **kwargs)
        self.store(frame, obj_ids, logits)

    def load_initial(self, path):
        """Start from an existing label file: each shrimp or fish track is
        re-prompted with its box on the first frame it appears in."""
        data = labels.load(path)
        first = {}
        for ann in data["annotations"]:
            if ann.get("needs_human") or CLASSES[ann["category_id"] - 1] not in ("shrimp", "fish"):
                continue
            if ann["track_id"] not in first or ann["image_id"] < first[ann["track_id"]]["image_id"]:
                first[ann["track_id"]] = ann
        for ann in sorted(first.values(), key=lambda a: a["image_id"]):
            x, y, w, h = ann["bbox"]
            track = self.new_track(CLASSES[ann["category_id"] - 1], ann["image_id"] - 1)
            self.prompt(ann["image_id"] - 1, track, box=np.array([x, y, x + w, y + h], np.float32))
        print(f"started from {len(first)} tracks in {path}", flush=True)

    def new_track(self, cls, frame):
        track = self.next_id
        self.next_id += 1
        self.tracks[track] = {"class": cls, "end": None, "first": frame}
        return track

    # -- requests ----------------------------------------------------------

    def info(self):
        return {"frames": self.count, "width": self.width, "height": self.height, "fps": self.fps,
                "classes": ["shrimp", "fish"],
                "tracks": [{"track": t, **v} for t, v in sorted(self.tracks.items())]}

    def frame_masks(self, frame):
        out = []
        for track, m in sorted(self.masks.get(frame, {}).items()):
            meta = self.tracks.get(track)
            if meta is None or (meta["end"] is not None and frame >= meta["end"]):
                continue
            out.append({"track": track, "class": meta["class"], "polygons": m["polygons"],
                        "centroid": m["centroid"]})
        return out

    def click(self, body):
        if body.get("class", "shrimp") not in ("shrimp", "fish"):
            raise ValueError("class must be shrimp or fish")
        frame = int(body["frame"])
        if not 0 <= frame < self.count:
            raise ValueError("no such frame")
        if not self.gpu.acquire(blocking=False):
            raise RuntimeError("busy tracking")
        try:
            track = body.get("track")
            if track is None:
                track = self.new_track(body.get("class", "shrimp"), frame)
            elif track not in self.tracks:
                raise ValueError("no such track")
            else:
                self.tracks[track]["first"] = min(self.tracks[track]["first"], frame)
            self.prompt(frame, track,
                        points=np.array([[body["x"], body["y"]]], np.float32),
                        labels=np.array([1 if body.get("positive", True) else 0], np.int32))
        finally:
            self.gpu.release()
        return {"track": track, "masks": self.frame_masks(frame)}

    def track_all(self):
        if not self.tracks:
            raise ValueError("nothing marked yet")
        if not self.gpu.acquire(blocking=False):
            raise RuntimeError("already tracking")
        self.status = {"state": "tracking", "frame": 0, "error": None}

        def run():
            try:
                # Forward from the earliest mark; then backward, only if some
                # animal was first marked later than that.
                passes = [False]
                firsts = [t["first"] for t in self.tracks.values()]
                if max(firsts) > min(firsts):
                    passes.append(True)
                done = 0
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    for reverse in passes:
                        for frame, obj_ids, logits in self.predictor.propagate_in_video(
                                self.state, reverse=reverse):
                            self.store(frame, obj_ids, logits)
                            done += 1
                            self.status["frame"] = min(done // len(passes), self.count)
                self.status = {"state": "idle", "frame": self.count, "error": None}
            except Exception as error:  # report to the app instead of dying silently
                self.status = {"state": "idle", "frame": 0, "error": repr(error)}
            finally:
                self.gpu.release()

        threading.Thread(target=run, daemon=True).start()
        return {"started": True}

    def set_class(self, body):
        if body["class"] not in ("shrimp", "fish"):
            raise ValueError("class must be shrimp or fish")
        self.tracks[int(body["track"])]["class"] = body["class"]
        return {"ok": True}

    def delete(self, body):
        track = int(body["track"])
        if track not in self.tracks:
            raise ValueError("no such track")
        if body.get("from_frame") is not None:
            self.tracks[track]["end"] = int(body["from_frame"])
            return {"ok": True}
        if not self.gpu.acquire(blocking=False):
            raise RuntimeError("busy tracking")
        try:
            with torch.inference_mode():
                self.predictor.remove_object(self.state, track, strict=False, need_output=False)
        finally:
            self.gpu.release()
        del self.tracks[track]
        for current in self.masks.values():
            current.pop(track, None)
        return {"ok": True}

    def save(self):
        data = {
            "info": {
                "git_commit": os.environ.get("GIT_COMMIT", "unknown"), "video": str(self.args.video),
                "start_s": self.args.start, "duration_s": self.args.duration, "fps": self.fps,
                "width": self.width, "height": self.height,
                "source_width": self.video["width"], "source_height": self.video["height"],
                "labeller": {"method": "marked by hand, outlined and followed by SAM 2.1",
                             "tracker": SAM2_MODEL, "started_from": self.args.init},
            },
            "categories": labels.categories(),
            "images": [{"id": i + 1, "frame_index": round(self.args.start * self.fps) + i,
                        "time_s": self.args.start + i / self.fps, "width": self.width, "height": self.height}
                       for i in range(self.count)],
            "annotations": [],
        }
        for frame in range(self.count):
            for track, m in sorted(self.masks.get(frame, {}).items()):
                meta = self.tracks.get(track)
                if meta is None or (meta["end"] is not None and frame >= meta["end"]):
                    continue
                data["annotations"].append({
                    "id": len(data["annotations"]) + 1, "image_id": frame + 1,
                    "category_id": CLASSES.index(meta["class"]) + 1, "track_id": track,
                    "bbox": m["bbox"], "segmentation": m["rle"], "area": m["area"],
                    "centroid": m["centroid"], "score": 1.0, "source": "human",
                })
        labels.save(self.out / "labels.json", data)
        return {"path": str(self.out / "labels.json"), "tracks": len(self.tracks),
                "annotations": len(data["annotations"])}


def handler_for(session):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, body, kind="application/json"):
            if kind == "application/json":
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def guarded(self, action):
            try:
                self.reply(200, action())
            except (ValueError, KeyError) as error:
                self.reply(400, {"error": str(error)})
            except RuntimeError as error:
                self.reply(409, {"error": str(error)})

        def do_GET(self):
            parts = self.path.strip("/").split("/")
            if parts == ["info"]:
                self.reply(200, session.info())
            elif parts == ["status"]:
                self.reply(200, session.status)
            elif len(parts) == 2 and parts[0] == "frame" and parts[1].isdigit():
                path = session.frames_dir / f"{int(parts[1]):05d}.jpg"
                if path.exists():
                    self.reply(200, path.read_bytes(), "image/jpeg")
                else:
                    self.reply(404, {"error": "no such frame"})
            elif len(parts) == 2 and parts[0] == "masks" and parts[1].isdigit():
                self.reply(200, session.frame_masks(int(parts[1])))
            else:
                self.reply(404, {"error": "unknown path"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            routes = {"/click": lambda: session.click(body), "/track": session.track_all,
                      "/class": lambda: session.set_class(body), "/delete": lambda: session.delete(body),
                      "/save": session.save}
            if self.path in routes:
                self.guarded(routes[self.path])
            else:
                self.reply(404, {"error": "unknown path"})

        def log_message(self, *args):
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--start", type=float, required=True)
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--init", help="label file whose shrimp and fish tracks are loaded as a starting point")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    session = Session(args)
    print(f"ready on port {args.port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", args.port), handler_for(session)).serve_forever()


if __name__ == "__main__":
    main()
