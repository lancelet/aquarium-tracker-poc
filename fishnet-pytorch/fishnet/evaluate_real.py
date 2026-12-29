#!/usr/bin/env python3
"""Run a trained network on real clips, which have no labels, and report what can be measured without them.

    python -m fishnet.evaluate_real --model RUN/model.pt --clips /data/fishnet/real/clips --pools /data/fishnet/real --out RUN/real [--films] [--stills 6]

For each clip, OUT/<clip>.json holds every fish found in every frame (track, centre, key points, length, sex, score),
and OUT/summary.json these numbers. None of them is accuracy; they are consistency, and comparison with a baseline.
--films writes the overlay film of each clip, and --stills N writes N frames of each, evenly spaced, as a plain
picture and one with the found fish drawn on, to be checked by eye.
  fish per frame               the tub's population does not change within a clip, so this should be steady
  tracks                       how many, how long, and how many start or stop away from the picture's edge
  motion                       for the pixels of found fish: how well the last frame, read where the predicted motion
                               says each pixel was, matches this one; against not moving it at all, and against a
                               classical optical flow (OpenCV's DIS) between the same two frames
  classical detector           the background-difference blobs of simulated-medaka/real: how many of its blobs we
                               also find, and how many of ours it has. It is known to be poor; it is a comparison only.
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from .audit import still_frames
from .decode import body_length, decode
from .infer import Runner, drop_short, follow
from .tracker import Tracker
from .metrics import pair_up
from .real import fish_like, open_store
from .video import draw, write_film


def blobs(frame, plate, min_area=250, min_length=35):
    """Centres and lengths of fish-like regions by difference from the empty tub (simulated-medaka/real/measure_real.py)."""
    m = fish_like(frame, plate).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < min_area:
            continue
        ys, xs = np.nonzero(lab[st[k, 1]:st[k, 1] + st[k, 3], st[k, 0]:st[k, 0] + st[k, 2]] == k)
        pts = np.stack([xs, ys], 1).astype(np.float32)
        ev, evec = np.linalg.eigh(np.cov((pts - pts.mean(0)).T))
        along = (pts - pts.mean(0)) @ evec[:, 1]
        length = float(along.max() - along.min())
        if length >= min_length:
            out.append((float(cen[k, 0]), float(cen[k, 1]), length))
    return out


def plate_for(pools, time_s):
    """The empty-tub picture nearest in time to `time_s`, from whichever pool covers it."""
    best = None
    for name in sorted(os.listdir(pools)):
        d = os.path.join(pools, name)
        if not (name.startswith("pool-") and os.path.exists(os.path.join(d, "plates.npy"))):
            continue
        with open(os.path.join(d, "meta.json")) as fh:
            times = np.array(json.load(fh)["times"])
        i = int(np.abs(times - time_s).argmin())
        gap = abs(times[i] - time_s)
        if best is None or gap < best[0]:
            best = (gap, np.load(os.path.join(d, "plates.npy"), mmap_mode="r")[np.load(os.path.join(d, "plate_of.npy"))[i]])
    return None if best is None or best[0] > 120 else np.asarray(best[1])


def pulled_back(other, flow):
    """Another frame sampled at each pixel's position plus its motion. other (1, 3, H, W), flow (H, W, 2) in pixels."""
    H, W = flow.shape[:2]
    ys, xs = torch.meshgrid(torch.arange(H, device=flow.device, dtype=torch.float32), torch.arange(W, device=flow.device, dtype=torch.float32), indexing="ij")
    grid = torch.stack([(xs + flow[..., 0]) / (W - 1) * 2 - 1, (ys + flow[..., 1]) / (H - 1) * 2 - 1], -1)[None]
    return F.grid_sample(other, grid, mode="bilinear", padding_mode="border", align_corners=True)


def run_clip(runner, frames, meta, plate, film_path=None, stills=None, edge=60, centre_at=0.3, start_at=0.4, min_frames=5, keep=None, **how):
    """keep: (path, frames): the track of every pixel at those frames, as pictures, for fishnet.audit. how: options of decode."""
    T, H, W = frames.shape[:3]
    dev = runner.dev
    per_frame, labels, flows = [], [], []
    photo = {"predicted": 0.0, "none": 0.0, "classical": 0.0, "pixels": 0, "agree": []}
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    base = {"blobs": [], "ours_with_blob": 0, "ours": 0, "blobs_with_ours": 0}
    for t, out in runner.outputs(frames):
        fish, label = decode(out, centre_at=centre_at, **how)
        per_frame.append(fish)
        labels.append(label.to("cpu").numpy().astype(np.uint8))
        if t > 0 and t % 5 == 0 and (label > 0).any():
            a = torch.from_numpy(np.ascontiguousarray(frames[t])).to(dev).permute(2, 0, 1)[None].float()
            b = torch.from_numpy(np.ascontiguousarray(frames[t - 1])).to(dev).permute(2, 0, 1)[None].float()
            m = label > 0
            pred = out["flow"][0, 2:].repeat_interleave(2, 1).repeat_interleave(2, 2).permute(1, 2, 0)[:H, :W] * C.FLOW_SCALE
            g0, g1 = (cv2.cvtColor(np.ascontiguousarray(frames[i]), cv2.COLOR_RGB2GRAY) for i in (t, t - 1))
            classical = torch.from_numpy(dis.calc(g0, g1, None)).to(dev)
            err = lambda f: float((pulled_back(b, f) - a).abs().mean(1)[0][m].sum())
            photo["predicted"] += err(pred)
            photo["classical"] += err(classical)
            photo["none"] += float((b - a).abs().mean(1)[0][m].sum())
            photo["pixels"] += int(m.sum())
            photo["agree"].append(float((pred - classical)[m].norm(dim=1).median()))
        if plate is not None and t % 10 == 0:
            bl = blobs(np.asarray(frames[t]), plate)
            xy = fish["xy"].numpy()
            pairs = pair_up(xy, np.array([[x, y] for x, y, _ in bl]).reshape(-1, 2), np.array([max(12.0, 0.3 * L) for *_, L in bl]))
            base["blobs"].append(len(bl))
            base["ours"] += len(xy)
            base["ours_with_blob"] += len(pairs)
            base["blobs_with_ours"] += len(pairs)
    ids = drop_short(follow(per_frame, Tracker(new_at=start_at)), min_frames)
    if film_path:
        trails = {}
        write_film(film_path, (draw(np.asarray(frames[t]), labels[t], per_frame[t], ids[t], trails) for t in range(T)), (H, W), meta["fps"])
    if keep:
        for t in keep[1]:
            if t < T:
                cv2.imwrite(f"{keep[0]}-f{t:04d}.png", np.concatenate([[0], np.minimum(ids[t], 255)]).astype(np.uint8)[labels[t]])
    if stills:
        path, count = stills
        for t in still_frames(T, count):
            cv2.imwrite(f"{path}-f{t:04d}.jpg", np.asarray(frames[t])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(f"{path}-f{t:04d}-found.jpg", draw(np.asarray(frames[t]), labels[t], per_frame[t], ids[t], {}, dim=1.0, tint=0.3)[..., ::-1],
                        [cv2.IMWRITE_JPEG_QUALITY, 92])

    counts = np.array([int((i > 0).sum()) for i in ids])
    raw_counts = np.array([len(f["xy"]) for f in per_frame])
    spans = {}
    for t, (fish, frame_ids) in enumerate(zip(per_frame, ids)):
        for j, tid in enumerate(frame_ids):
            if tid:
                s = spans.setdefault(int(tid), {"first": t, "last": t, "n": 0, "start": fish["xy"][j].tolist(), "end": None})
                s.update(last=t, n=s["n"] + 1, end=fish["xy"][j].tolist())
    inside = lambda p: edge < p[0] < W - edge and edge < p[1] < H - edge
    lengths = np.array([s["n"] for s in spans.values()]) if spans else np.zeros(0)
    seconds = T / meta["fps"]
    summary = {
        "frames": T, "seconds": seconds,
        "fish_per_frame_mean": float(counts.mean()), "fish_per_frame_std": float(counts.std()), "fish_per_frame_min": int(counts.min()), "fish_per_frame_max": int(counts.max()),
        "fish_per_frame_before_tracking_mean": float(raw_counts.mean()),
        "tracks": len(spans), "track_length_frames_median": float(np.median(lengths)) if len(lengths) else 0.0,
        "share_of_fish_in_tracks_of_1s_or_more": float(lengths[lengths >= meta["fps"]].sum() / max(lengths.sum(), 1)),
        "share_of_fish_in_tracks_of_5s_or_more": float(lengths[lengths >= 5 * meta["fps"]].sum() / max(lengths.sum(), 1)),
        "tracks_spanning_the_whole_clip": int(sum(1 for s in spans.values() if s["first"] <= 2 and s["last"] >= T - 3)),
        "starts_away_from_edge_per_second": sum(1 for s in spans.values() if s["first"] > 2 and inside(s["start"])) / seconds,
        "ends_away_from_edge_per_second": sum(1 for s in spans.values() if s["last"] < T - 3 and inside(s["end"])) / seconds,
        "motion_match_error_predicted": photo["predicted"] / max(photo["pixels"], 1), "motion_match_error_not_moving": photo["none"] / max(photo["pixels"], 1),
        "motion_match_error_classical": photo["classical"] / max(photo["pixels"], 1),
        "motion_difference_from_classical_px_median": float(np.median(photo["agree"])) if photo["agree"] else float("nan"),
    }
    if base["blobs"]:
        summary.update({"classical_blobs_per_frame_mean": float(np.mean(base["blobs"])),
                        "share_of_ours_with_a_classical_blob": base["ours_with_blob"] / max(base["ours"], 1),
                        "share_of_classical_blobs_we_also_find": base["blobs_with_ours"] / max(sum(base["blobs"]), 1)})
    rows = []
    for t, (fish, frame_ids) in enumerate(zip(per_frame, ids)):
        L = body_length(fish["kpt"]) if len(fish["xy"]) else torch.zeros(0)
        rows.append([{"track": int(tid), "xy": [round(v, 1) for v in fish["xy"][j].tolist()], "score": round(float(fish["score"][j]), 3),
                      "area": int(fish["area"][j]), "length_px": round(float(L[j]), 1), "length_mm": round(float(np.exp(fish["attr"][j, 0]) * C.LENGTH_REF_MM), 2),
                      "male": bool(fish["attr"][j, 1] > 0), "kpt": [[round(v, 1) for v in p] for p in fish["kpt"][j].tolist()],
                      "from_last": [round(-v, 2) for v in fish["bwd"][j].tolist()]} for j, tid in enumerate(frame_ids)])
    return summary, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--pools")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--films", action="store_true")
    ap.add_argument("--stills", type=int, default=0)
    ap.add_argument("--centre-at", type=float, default=0.3, help="how sure the centre map must be for a fish to be found")
    ap.add_argument("--start-at", type=float, default=0.4, help="how sure for a found fish to start a track")
    ap.add_argument("--min-frames", type=int, default=5, help="tracks seen in fewer frames are dropped")
    ap.add_argument("--frames", type=int)
    ap.add_argument("--restart", type=int, default=0, help="forget the recurrent state every so many frames")
    ap.add_argument("--merge", default="near", choices=("near", "vote"))
    ap.add_argument("--no-rescue", action="store_true", help="drop fish pixels that joined no centre, as decoding first did")
    ap.add_argument("--marks", help="folder of by-eye marks: keep each pixel's track at the marked frames, for fishnet.audit")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runner = Runner(a.model, restart=a.restart)
    marked = {}
    for path in sorted(glob.glob(os.path.join(a.marks, "*.json"))) if a.marks else []:
        with open(path) as fh:
            m = json.load(fh)
        marked.setdefault(m["clip"], []).append(m["frame"])
    summary = {}
    for name in sorted(os.listdir(a.clips)):
        if not os.path.exists(os.path.join(a.clips, name, "meta.json")) or (a.only and name not in a.only.split(",")):
            continue
        frames, meta = open_store(os.path.join(a.clips, name))
        if a.frames:
            frames = frames[:a.frames]
        plate = plate_for(a.pools, meta["times"][len(meta["times"]) // 2]) if a.pools else None
        if a.stills:
            os.makedirs(os.path.join(a.out, "stills"), exist_ok=True)
        if name in marked:
            os.makedirs(os.path.join(a.out, "tracks"), exist_ok=True)
        summary[name], rows = run_clip(runner, frames, meta, plate, os.path.join(a.out, name + ".mp4") if a.films else None,
                                       (os.path.join(a.out, "stills", name), a.stills) if a.stills else None,
                                       centre_at=a.centre_at, start_at=a.start_at, min_frames=a.min_frames,
                                       keep=(os.path.join(a.out, "tracks", name), marked[name]) if name in marked else None,
                                       merge=a.merge, rescue=not a.no_rescue)
        with open(os.path.join(a.out, name + ".json"), "w") as fh:
            json.dump({"clip": name, "fps": meta["fps"], "times": meta["times"][:len(rows)], "frames": rows}, fh)
        s = summary[name]
        print(f"{name}: {s['fish_per_frame_mean']:.1f} +- {s['fish_per_frame_std']:.1f} fish a frame, {s['tracks']} tracks, "
              f"{s['tracks_spanning_the_whole_clip']} for the whole clip, motion match {s['motion_match_error_predicted']:.2f} "
              f"(not moving {s['motion_match_error_not_moving']:.2f}, classical {s['motion_match_error_classical']:.2f})", flush=True)
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump({"model": a.model, "commit": os.environ.get("GIT_COMMIT", "unknown"), "centre_at": a.centre_at, "start_at": a.start_at,
                   "min_frames": a.min_frames, "restart": a.restart, "merge": a.merge, "rescue": not a.no_rescue, "clips": summary}, fh, indent=1)


if __name__ == "__main__":
    sys.exit(main())
