#!/usr/bin/env python3
"""Masks of real fish from Segment Anything 2, started from what the network finds, and one film per fish to review.

    python -m fishnet.teach --model RUN/model.pt --sam /data/fishnet/sam2/sam2.1_hiera_large.pt \
        --clips /data/fishnet/real/clips --only tub28-train-0300 --start 0 --frames 90 --out /data/fishnet/teach

The network is run over the stretch and its fish followed. Each track gives Segment Anything one box and one point, at
the frame where that fish is clearest; Segment Anything then follows every fish through the stretch on its own. Fish
found twice are kept once. Written to OUT/CLIP-fSTART: masks.npz (one packed (T, H, W) mask per fish), meta.json,
overview.jpg and fish-NN.mp4, the fish alone: the picture on the left, the same with its mask on the right.
"""
import argparse
import json
import os
import shutil

import cv2
import numpy as np
import torch

from .decode import decode
from .infer import Runner, drop_short, follow
from .real import open_store
from .tracker import Tracker
from .video import write_film

CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
TINT = np.array([255, 0, 255], np.float32)


def prompts(per_frame, labels, ids, crowd=150.0, pad=0.1, spine=False):
    """One prompt per track: {track, frame, box (x0, y0, x1, y1), points [(x, y)]}, at the frame where the fish scores
    highest, counting less when another fish is within `crowd` pixels. The box is the found mask's, wider by `pad` of
    its longer side (no box if pad < 0). With `spine`, the key points lying on the mask are points too."""
    best = {}
    for t, (fish, frame_ids) in enumerate(zip(per_frame, ids)):
        xy = fish["xy"].numpy().reshape(-1, 2)
        for j, tid in enumerate(frame_ids):
            if not tid:
                continue
            d = np.linalg.norm(xy - xy[j], axis=1)
            d[j] = np.inf
            q = float(fish["score"][j]) * min(1.0, float(d.min()) / crowd if len(d) > 1 else 1.0)
            if q > best.get(int(tid), (-1.0,))[0]:
                best[int(tid)] = (q, t, j)
    out = []
    for tid, (_, t, j) in sorted(best.items()):
        m = (labels[t] == j + 1).astype(np.uint8)
        if not m.any():
            continue
        x, y, w, h = cv2.boundingRect(m)
        H, W = m.shape
        e = 4 + pad * max(w, h)
        box = [max(0.0, x - e), max(0.0, y - e), min(W - 1.0, x + w + e), min(H - 1.0, y + h + e)] if pad >= 0 else None
        px, py = (int(round(v)) for v in per_frame[t]["xy"][j].tolist())
        if not (0 <= px < W and 0 <= py < H and m[py, px]):
            ys, xs = m.nonzero()
            k = ((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2).argmin()
            px, py = int(xs[k]), int(ys[k])
        points = [[px, py]]
        if spine:
            for kx, ky in per_frame[t]["kpt"][j].tolist():
                kx, ky = int(round(kx)), int(round(ky))
                if 0 <= kx < W and 0 <= ky < H and m[ky, kx] and [kx, ky] not in points:
                    points.append([kx, ky])
        out.append({"track": tid, "frame": t, "box": box, "points": points})
    return out


def segment(checkpoint, frames, asked, tmp, device="cuda"):
    """Follow each prompt through `frames` ((T, H, W, 3) RGB uint8). Returns (len(asked), T, H, W) bool."""
    from sam2.build_sam import build_sam2_video_predictor
    T, H, W = frames.shape[:3]
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for t in range(T):
        cv2.imwrite(os.path.join(tmp, f"{t:05d}.jpg"), np.asarray(frames[t])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 98])
    predictor = build_sam2_video_predictor(CONFIG, checkpoint, device=device)
    masks = np.zeros((len(asked), T, H, W), bool)
    first = np.array([p["frame"] for p in asked])
    with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        state = predictor.init_state(video_path=tmp, offload_video_to_cpu=True)
        for i, p in enumerate(asked):
            predictor.add_new_points_or_box(state, frame_idx=p["frame"], obj_id=i, points=np.array(p["points"], np.float32),
                                            labels=np.ones(len(p["points"]), np.int32),
                                            box=None if p["box"] is None else np.array(p["box"], np.float32))
        for reverse in (False, True):
            for t, objs, logits in predictor.propagate_in_video(state, start_frame_idx=T - 1 if reverse else 0, reverse=reverse):
                found = (logits[:, 0] > 0).cpu().numpy()
                for k, i in enumerate(objs):
                    if (t < first[i]) == reverse:
                        masks[i, t] = found[k]
    shutil.rmtree(tmp, ignore_errors=True)
    return masks


def tidy(masks, min_frames=10, most=0.04, same=0.6):
    """Which rows of `masks` to keep: seen in at least `min_frames` frames, never more than `most` of the picture, and
    not the same fish as a kept one (overlap over union above `same` across the frames both are seen in)."""
    N, T, H, W = masks.shape
    area = masks.reshape(N, T, -1).sum(2)
    kept = []
    for i in np.argsort(-(area > 0).sum(1), kind="stable"):
        if (area[i] > 0).sum() < min_frames or area[i].max() > most * H * W:
            continue
        twin = False
        for j in kept:
            both = (area[i] > 0) & (area[j] > 0)
            if both.any():
                inter = (masks[i, both] & masks[j, both]).sum()
                twin = inter / max((masks[i, both] | masks[j, both]).sum(), 1) > same
            if twin:
                break
        if not twin:
            kept.append(int(i))
    return sorted(kept)


def path_of(mask, smooth=7):
    """Where to look to keep one fish in view: (centres (T, 2), half-size of the square), from its (T, H, W) mask."""
    T = len(mask)
    c = np.full((T, 2), np.nan)
    extent = 0
    for t in range(T):
        if mask[t].any():
            x, y, w, h = cv2.boundingRect(mask[t].astype(np.uint8))
            c[t] = (x + w / 2, y + h / 2)
            extent = max(extent, w, h)
    seen = np.flatnonzero(~np.isnan(c[:, 0]))
    for k in range(2):
        c[:, k] = np.interp(np.arange(T), seen, c[seen, k])
    pad = np.pad(c, ((smooth // 2, smooth // 2), (0, 0)), mode="edge")
    c = np.stack([np.convolve(pad[:, k], np.ones(smooth) / smooth, mode="valid") for k in range(2)], 1)
    return c, int(np.clip(0.7 * extent + 30, 90, 420))


def cut(picture, centre, half):
    """The square of side 2 * half about `centre`, black where it leaves the picture."""
    x0, y0 = int(round(centre[0])) - half, int(round(centre[1])) - half
    H, W = picture.shape[:2]
    out = np.zeros((2 * half, 2 * half) + picture.shape[2:], picture.dtype)
    xa, xb, ya, yb = max(x0, 0), min(x0 + 2 * half, W), max(y0, 0), min(y0 + 2 * half, H)
    if xa < xb and ya < yb:
        out[ya - y0:yb - y0, xa - x0:xb - x0] = picture[ya:yb, xa:xb]
    return out


def fish_film(path, frames, mask, name, size=540, fps=10):
    centres, half = path_of(mask)

    def pictures():
        for t in range(len(mask)):
            a = cv2.resize(cut(np.asarray(frames[t]), centres[t], half), (size, size), interpolation=cv2.INTER_CUBIC)
            m = cv2.resize(cut(mask[t].astype(np.uint8) * 255, centres[t], half), (size, size), interpolation=cv2.INTER_LINEAR) > 127
            b = a.copy()
            b[m] = (0.7 * a[m] + 0.3 * TINT).astype(np.uint8)
            edge = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
            b[edge] = TINT.astype(np.uint8)
            both = np.concatenate([a, b], 1)
            for colour, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv2.putText(both, f"{name}  frame {t}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, thick, cv2.LINE_AA)
            yield both

    write_film(path, pictures(), (size, 2 * size), fps)


def overview(path, frame, masks, t):
    out = np.asarray(frame).copy()
    for n, m in enumerate(masks, 1):
        if not m[t].any():
            continue
        edge = cv2.morphologyEx(m[t].astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        out[edge] = TINT.astype(np.uint8)
        x, y, w, h = cv2.boundingRect(m[t].astype(np.uint8))
        for colour, thick in (((0, 0, 0), 6), ((255, 255, 255), 2)):
            cv2.putText(out, str(n), (x + w // 2, max(24, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, thick, cv2.LINE_AA)
    cv2.imwrite(path, out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sam", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--only", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--out", required=True)
    ap.add_argument("--centre-at", type=float, default=0.15)
    ap.add_argument("--start-at", type=float, default=0.15)
    ap.add_argument("--min-frames", type=int, default=10)
    ap.add_argument("--box-pad", type=float, default=0.1, help="how much wider than the found mask the box is; below 0 for no box")
    ap.add_argument("--spine", action="store_true", help="key points as points too")
    a = ap.parse_args()
    runner = Runner(a.model)
    for name in a.only.split(","):
        store, meta = open_store(os.path.join(a.clips, name))
        frames = np.asarray(store[a.start:a.start + a.frames])
        per_frame, labels = [], []
        for t, out in runner.outputs(frames):
            fish, label = decode(out, centre_at=a.centre_at)
            per_frame.append(fish)
            labels.append(label.to("cpu").numpy().astype(np.uint8))
        ids = drop_short(follow(per_frame, Tracker(new_at=a.start_at)), a.min_frames)
        asked = prompts(per_frame, labels, ids, pad=a.box_pad, spine=a.spine)
        seq = f"{name}-f{a.start:04d}"
        folder = os.path.join(a.out, seq)
        os.makedirs(folder, exist_ok=True)
        masks = segment(a.sam, frames, asked, os.path.join(folder, "tmp"), runner.dev.type)
        keep = tidy(masks)
        masks, asked = masks[keep], [asked[i] for i in keep]
        np.savez_compressed(os.path.join(folder, "masks.npz"), shape=np.array(masks.shape), packed=np.packbits(masks))
        with open(os.path.join(folder, "meta.json"), "w") as fh:
            json.dump({"clip": name, "start": a.start, "frames": len(frames), "fps": meta["fps"], "model": a.model, "sam": os.path.basename(a.sam),
                       "git_commit": os.environ.get("GIT_COMMIT"), "prompts": asked,
                       "seen_in_frames": [int(m.reshape(len(m), -1).any(1).sum()) for m in masks]}, fh, indent=1)
        overview(os.path.join(folder, "overview.jpg"), frames[len(frames) // 2], masks, len(frames) // 2)
        for n, m in enumerate(masks, 1):
            fish_film(os.path.join(folder, f"fish-{n:02d}.mp4"), frames, m, f"{seq} fish {n}")
        print(f"{seq}: {len(masks)} of {len(set(int(i) for f in ids for i in f if i))} tracks kept as fish", flush=True)


if __name__ == "__main__":
    main()
