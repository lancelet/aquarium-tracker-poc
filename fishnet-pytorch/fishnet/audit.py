#!/usr/bin/env python3
"""A check by eye on real frames, for want of labels.

    python -m fishnet.audit tiles --video V --clips /data/fishnet/real/clips --only val,test --out /data/fishnet/audit
    python -m fishnet.audit score --marks audit/marks --results RUN/real --out RUN/real/audit.json

`tiles` takes the same frames of each clip that `evaluate_real --stills 6` writes (here the 2nd and 5th of the six)
and cuts each, at the video's full 3840x2160, into four overlapping quarters with a grid drawn every 100 pixels of
the 1920x1080 frame the network sees, so that someone looking can write down where the fish are: one JSON file per
frame in the marks folder,
    {"clip": NAME, "frame": T, "fish": [{"x": 812, "y": 455, "clear": true, "note": ""}, ...]}
with x, y the middle of the fish's body in 1920x1080 coordinates. `clear` is false for a fish the marker is unsure of
or that is mostly hidden.

`score` compares the fish the network found in those frames with the marks: a found fish and a mark pair up if they
are within half the found fish's length (at least 40 pixels). It reports how many clear marks were found, how many
found fish have a mark of either kind, and lists the rest for a second look.

The marks so far were made by Claude from the tiles before the network was trained, not by a person. They are a
rough check, not ground truth.
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import cv2
import numpy as np

from .metrics import pair_up
from .real import open_store

TILE_W, TILE_H = 1000, 580                                   # in 1920x1080 pixels; cut at twice that from the video


def still_frames(frames, count):
    return np.linspace(frames * 0.05, frames * 0.95, count).astype(int)


def full_frame(video, time, fps, like):
    """The video frame, at full size, that the store's frame `like` (1080p RGB) was made from."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{max(time - 1.5 / fps, 0):.4f}", "-i", video, "-frames:v", "4", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    shots = np.frombuffer(raw, np.uint8).reshape(-1, 2160, 3840, 3)
    diff = [np.abs(cv2.resize(s, (1920, 1080), interpolation=cv2.INTER_AREA).astype(np.int16) - like).mean() for s in shots]
    best = int(np.argmin(diff))
    return shots[best], float(diff[best])


def with_grid(tile, x0, y0):
    """Lines every 100 pixels of the 1080p frame, labelled, on a tile cut at twice that size from (x0, y0)."""
    out = tile.copy()
    h, w = out.shape[:2]
    lines = np.zeros((h, w), bool)
    xs = [x for x in range(0, 1921, 100) if x0 < x < x0 + w // 2]
    ys = [y for y in range(0, 1081, 100) if y0 < y < y0 + h // 2]
    for x in xs:
        lines[:, (x - x0) * 2] = True
    for y in ys:
        lines[(y - y0) * 2, :] = True
    out[lines] = (0.65 * out[lines] + 0.35 * 255).astype(np.uint8)
    for x in xs:
        for y in (16, h - 6):
            cv2.putText(out, str(x), ((x - x0) * 2 + 3, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, str(x), ((x - x0) * 2 + 3, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
    for y in ys:
        for x in (3, w - 44):
            cv2.putText(out, str(y), (x, (y - y0) * 2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, str(y), (x, (y - y0) * 2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
    return out


def tiles(a):
    os.makedirs(a.out, exist_ok=True)
    listing = []
    for name in sorted(os.listdir(a.clips)):
        if not os.path.exists(os.path.join(a.clips, name, "meta.json")) or not any(s in name for s in a.only.split(",")):
            continue
        frames, meta = open_store(os.path.join(a.clips, name))
        for t in still_frames(len(frames), 6)[[int(i) for i in a.pick.split(",")]]:
            shot, diff = full_frame(a.video, meta["times"][t], meta["fps"], np.asarray(frames[t]))
            assert diff < 4.0, f"{name} frame {t}: the full-size frame does not match the stored one ({diff:.1f})"
            stem = os.path.join(a.out, f"{name}-f{t:04d}")
            cv2.imwrite(stem + ".jpg", np.asarray(frames[t])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
            for q, (x0, y0) in enumerate(((0, 0), (1920 - TILE_W, 0), (0, 1080 - TILE_H), (1920 - TILE_W, 1080 - TILE_H))):
                tile = shot[2 * y0:2 * (y0 + TILE_H), 2 * x0:2 * (x0 + TILE_W)]
                cv2.imwrite(f"{stem}-q{q}.jpg", with_grid(tile, x0, y0)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            listing.append({"clip": name, "frame": int(t), "time": meta["times"][t], "match": round(diff, 2)})
            print(f"{name} frame {t}: full-size frame matches to {diff:.2f} levels", flush=True)
    with open(os.path.join(a.out, "frames.json"), "w") as fh:
        json.dump({"commit": os.environ.get("GIT_COMMIT", "unknown"), "tile": [TILE_W, TILE_H], "frames": listing}, fh, indent=1)


def score(a):
    rows, totals = [], dict(clear=0, clear_found=0, unsure=0, unsure_found=0, found=0, found_marked=0)
    for path in sorted(glob.glob(os.path.join(a.marks, "*.json"))):
        with open(path) as fh:
            marks = json.load(fh)
        result = os.path.join(a.results, marks["clip"] + ".json")
        if not os.path.exists(result):
            continue
        with open(result) as fh:
            found = [f for f in json.load(fh)["frames"][marks["frame"]] if f["track"] or a.untracked]
        mxy = np.array([[m["x"], m["y"]] for m in marks["fish"]], np.float64).reshape(-1, 2)
        fxy = np.array([f["xy"] for f in found], np.float64).reshape(-1, 2)
        reach = np.array([max(40.0, 0.5 * f["length_px"]) for f in found])
        pairs = [(j, i) for i, j in pair_up(mxy, fxy, reach)] if len(mxy) and len(fxy) else []       # (found, mark)
        clear = np.array([bool(m.get("clear", True)) for m in marks["fish"]], bool)
        got = {i for _, i in pairs}
        row = {"clip": marks["clip"], "frame": marks["frame"], "split": "test" if "test" in marks["clip"] else "val",
               "clear": int(clear.sum()), "clear_found": int(sum(clear[i] for i in got)),
               "unsure": int((~clear).sum()), "unsure_found": int(sum(not clear[i] for i in got)),
               "found": len(found), "found_marked": len(pairs),
               "marks_not_found": [dict(marks["fish"][i]) for i in range(len(mxy)) if i not in got],
               "found_not_marked": [{"x": f["xy"][0], "y": f["xy"][1], "track": f["track"], "score": f["score"], "length_px": f["length_px"]}
                                    for j, f in enumerate(found) if j not in {j for j, _ in pairs}]}
        rows.append(row)
    out = {"marks": a.marks, "results": a.results, "frames": rows}
    for split in ("val", "test", "all"):
        part = [r for r in rows if split in (r["split"], "all")]
        s = {k: sum(r[k] for r in part) for k in totals}
        s["share_of_clear_marks_found"] = s["clear_found"] / max(s["clear"], 1)
        s["share_of_found_with_a_mark"] = s["found_marked"] / max(s["found"], 1)
        out[split] = s
        print(f"{split}: {len(part)} frames; clear marks found {s['clear_found']}/{s['clear']}, unsure marks found {s['unsure_found']}/{s['unsure']}, "
              f"found fish with a mark {s['found_marked']}/{s['found']}", flush=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("tiles")
    p.add_argument("--video", required=True)
    p.add_argument("--clips", required=True)
    p.add_argument("--only", default="val,test")
    p.add_argument("--pick", default="1,4")
    p.add_argument("--out", required=True)
    p = sub.add_parser("score")
    p.add_argument("--marks", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--untracked", action="store_true", help="count found fish that belong to no track as well")
    a = ap.parse_args()
    {"tiles": tiles, "score": score}[a.what](a)


if __name__ == "__main__":
    sys.exit(main())
