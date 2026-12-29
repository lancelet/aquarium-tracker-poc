#!/usr/bin/env python3
"""A check by eye on real frames, for want of labels.

    python -m fishnet.audit tiles --video V --clips /data/fishnet/real/clips --only val,test --out /data/fishnet/audit
    python -m fishnet.audit score --marks audit/marks --results RUN/real --out RUN/real/audit.json
    python -m fishnet.audit sweep --marks audit/marks --model RUN/model.pt --clips /data/fishnet/real/clips --out RUN/real/sweep.json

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
        strict = {}
        tracks = os.path.join(a.results, "tracks", f"{marks['clip']}-f{marks['frame']:04d}.png")
        if os.path.exists(tracks):
            under = covering(cv2.imread(tracks, cv2.IMREAD_UNCHANGED), mxy)
            seen = np.unique(cv2.imread(tracks, cv2.IMREAD_UNCHANGED))
            seen = seen[seen > 0]
            first = {}                                       # one mark for each track: a track over two marks finds one of them
            for i, tid in enumerate(under):
                if tid and tid not in first:
                    first[tid] = i
            ok = set(first.values())
            strict = {"clear_found_strict": int(sum(clear[i] for i in ok)), "unsure_found_strict": int(sum(not clear[i] for i in ok)),
                      "found_strict": len(seen), "found_marked_strict": len(first),
                      "marks_sharing_a_track": int(sum(1 for i, tid in enumerate(under) if tid and first[tid] != i)),
                      "marks_not_found_strict": [dict(marks["fish"][i]) for i in range(len(mxy)) if i not in ok]}
        row = {"clip": marks["clip"], "frame": marks["frame"], "split": "test" if "test" in marks["clip"] else "val",
               "clear": int(clear.sum()), "clear_found": int(sum(clear[i] for i in got)),
               "unsure": int((~clear).sum()), "unsure_found": int(sum(not clear[i] for i in got)),
               "found": len(found), "found_marked": len(pairs),
               "marks_not_found": [dict(marks["fish"][i]) for i in range(len(mxy)) if i not in got],
               "found_not_marked": [{"x": f["xy"][0], "y": f["xy"][1], "track": f["track"], "score": f["score"], "length_px": f["length_px"]}
                                    for j, f in enumerate(found) if j not in {j for j, _ in pairs}], **strict}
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
        if part and all("found_strict" in r for r in part):
            t = {k: sum(r[k] for r in part) for k in ("clear_found_strict", "unsure_found_strict", "found_strict", "found_marked_strict", "marks_sharing_a_track")}
            out[split].update(t)
            print(f"{split}, mask over the mark: clear marks found {t['clear_found_strict']}/{s['clear']}, unsure {t['unsure_found_strict']}/{s['unsure']}, "
                  f"found fish with a mark {t['found_marked_strict']}/{t['found_strict']}, marks sharing a fish {t['marks_sharing_a_track']}", flush=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)


def covering(tracks, points, within=8):
    """The track whose mask covers each point, or comes within `within` pixels of it (the commonest there); 0 for none."""
    H, W = tracks.shape
    out = []
    for x, y in np.rint(points).astype(int):
        part = tracks[max(y - within, 0):min(y + within + 1, H), max(x - within, 0):min(x + within + 1, W)]
        part = part[part > 0]
        out.append(int(np.bincount(part).argmax()) if len(part) else 0)
    return out


def sweep(a):
    """How the count of marks found, and of found fish without a mark, changes with the two thresholds of decoding;
    and what the centre map and the fish map say at each mark. No tracking: single frames, after `--warm` frames of run-up."""
    import torch
    from .decode import body_length, decode
    from .infer import Runner
    runner = Runner(a.model)
    centre_grid, fish_grid = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5), (0.3, 0.5)
    table = {(c, f): dict(clear=0, clear_found=0, unsure=0, unsure_found=0, found=0, found_marked=0) for c in centre_grid for f in fish_grid}
    marks_out = []
    for path in sorted(glob.glob(os.path.join(a.marks, "*.json"))):
        with open(path) as fh:
            marks = json.load(fh)
        if a.only and not any(s in marks["clip"] for s in a.only.split(",")):
            continue
        frames, _ = open_store(os.path.join(a.clips, marks["clip"]))
        t0 = max(marks["frame"] - a.warm, 0)
        for _, out in runner.outputs(frames[t0:marks["frame"] + 1]):
            pass
        heat, fishp = torch.sigmoid(out["centre"][0, 0]).cpu().numpy(), torch.sigmoid(out["fish"][0, 0]).cpu().numpy()
        mxy = np.array([[m["x"], m["y"]] for m in marks["fish"]], np.float64).reshape(-1, 2)
        clear = np.array([bool(m.get("clear", True)) for m in marks["fish"]], bool)
        for m in marks["fish"]:
            r = int(max(20, 0.25 * m.get("length", 120)))
            x, y = int(m["x"]), int(m["y"])
            win = (slice(max(y - r, 0), y + r + 1), slice(max(x - r, 0), x + r + 1))
            marks_out.append({"clip": marks["clip"], "frame": marks["frame"], **m, "centre_max": round(float(heat[win].max()), 3),
                              "fish_max": round(float(fishp[win].max()), 3), "fish_share": round(float((fishp[win] > 0.5).mean()), 3)})
        for (c, f), row in table.items():
            fish, _ = decode(out, centre_at=c, fish_at=f)
            fxy = fish["xy"].numpy().astype(np.float64).reshape(-1, 2)
            L = body_length(fish["kpt"]).numpy() if len(fxy) else np.zeros(0)
            pairs = pair_up(mxy, fxy, np.maximum(40.0, 0.5 * L)) if len(mxy) and len(fxy) else []
            got = {i for i, _ in pairs}
            row["clear"] += int(clear.sum()); row["unsure"] += int((~clear).sum())
            row["clear_found"] += int(sum(clear[i] for i in got)); row["unsure_found"] += int(sum(not clear[i] for i in got))
            row["found"] += len(fxy); row["found_marked"] += len(pairs)
    rows = [{"centre_at": c, "fish_at": f, **r} for (c, f), r in table.items()]
    for r in rows:
        print(f"centre {r['centre_at']:.2f} fish {r['fish_at']:.1f}: clear marks found {r['clear_found']}/{r['clear']}, unsure {r['unsure_found']}/{r['unsure']}, "
              f"found without a mark {r['found'] - r['found_marked']}/{r['found']}", flush=True)
    with open(a.out, "w") as fh:
        json.dump({"model": a.model, "commit": os.environ.get("GIT_COMMIT", "unknown"), "thresholds": rows, "marks": marks_out}, fh, indent=1)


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
    p = sub.add_parser("sweep")
    p.add_argument("--model", required=True)
    p.add_argument("--clips", required=True)
    p.add_argument("--marks", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--only", default="")
    p.add_argument("--warm", type=int, default=30)
    a = ap.parse_args()
    {"tiles": tiles, "score": score, "sweep": sweep}[a.what](a)


if __name__ == "__main__":
    sys.exit(main())
