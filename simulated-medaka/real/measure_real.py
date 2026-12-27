#!/usr/bin/env python3
"""Measure the real footage, so the synthetic scenes can be matched to numbers rather than guesses.

    python real/measure_real.py background   # fish-free plate (temporal median)
    python real/measure_real.py tracks       # blobs + tracks in several windows
    python real/measure_real.py stats        # distributions from the tracks

Needs numpy, scipy and opencv (the labelling tools' venv has them). Everything is written under
data/study/. Classical methods only: a temporal median for the empty tub, a colour difference against it
for the fish, nearest-neighbour linking for tracks. The fish are pale on a mostly dark bed, so this is good
enough for distributions (sizes, speeds, turning, counts) though not for labels.

The same blob/track code is reused on synthetic sequences (see real/compare.py), with the rendered
background in place of the median, so real and synthetic numbers come from the same instrument.
"""
import json
import os
import subprocess
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("SIMULATED_MEDAKA_DATA", os.path.join(ROOT, "data"))
# the real footage is not part of this folder: name it, or put (or link) it at data/footage/
VIDEO = os.environ.get("MEDAKA_FOOTAGE", os.path.join(DATA, "footage", "medaka-tub-28.mkv"))
OUT = os.path.join(DATA, "study")
FPS = 30000 / 1001
W, H = 1920, 1080                    # analysis size: half the footage's
# windows of the footage used for motion statistics: (start s, seconds); inside the train block
WINDOWS = [(180, 20), (450, 20), (780, 20), (1050, 20), (1320, 20), (1590, 20)]


def frames(path, start, seconds, w=W, h=H, step=1):
    vf = f"scale={w}:{h}:flags=area" + (f",select='not(mod(n\\,{step}))'" if step > 1 else "")
    cmd = ["ffmpeg", "-v", "fatal", "-ss", str(start), "-i", path, "-t", str(seconds), "-vf", vf,
           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as p:
        while True:
            buf = p.stdout.read(w * h * 3)
            if len(buf) < w * h * 3:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)


def background():
    """Median over frames spread through the train block: the tub without its fish."""
    os.makedirs(OUT, exist_ok=True)
    for (w, h, n, name) in ((W, H, 121, "background_1080.png"), (3840, 2160, 45, "background_2160.png")):
        stack = []
        for t in np.linspace(125, 620, n):          # before the tub is disturbed at 10:30
            stack += list(frames(VIDEO, round(float(t), 2), 0.1, w, h))[:1]
        med = np.median(np.stack(stack), axis=0).astype(np.uint8)
        cv2.imwrite(os.path.join(OUT, name), med)
        print("wrote", name, len(stack), "frames")


def blobs(frame, bg, thr=38, min_area=250, min_length=35):
    """Fish-like regions: paler than the empty tub. Returns a list of dicts (pixels at the analysis size)."""
    d = frame.astype(np.int16) - bg.astype(np.int16)
    # fish are brighter than what is behind them in every channel, most in blue; particles are tiny
    score = d.min(axis=2) + 0.5 * d[..., 0]
    m = (score > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for k in range(1, n):
        area = int(st[k, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        ys, xs = np.nonzero(lab[st[k, 1]:st[k, 1] + st[k, 3], st[k, 0]:st[k, 0] + st[k, 2]] == k)
        pts = np.stack([xs + st[k, 0], ys + st[k, 1]], axis=1).astype(np.float32)
        mean = pts.mean(axis=0)
        ev, evec = np.linalg.eigh(np.cov((pts - mean).T))
        axis = evec[:, 1]
        along = (pts - mean) @ axis
        across = (pts - mean) @ evec[:, 0]
        length = float(along.max() - along.min())
        if length < min_length:
            continue
        width = float(np.percentile(across, 97) - np.percentile(across, 3))
        # head end: the wider half (the tail tapers)
        head_sign = 1.0 if np.abs(across[along > 0]).mean() > np.abs(across[along <= 0]).mean() else -1.0
        px = frame[lab == k].reshape(-1, 3).astype(np.float32)
        out.append({"x": float(mean[0]), "y": float(mean[1]), "area": area, "length": length, "width": width,
                    "angle": float(np.arctan2(axis[1] * head_sign, axis[0] * head_sign)),
                    "bgr": [float(v) for v in px.mean(axis=0)],
                    "edge": bool(st[k, 0] <= 1 or st[k, 1] <= 1 or st[k, 0] + st[k, 2] >= frame.shape[1] - 1
                                 or st[k, 1] + st[k, 3] >= frame.shape[0] - 1)})
    return out, m


def link(per_frame, gate=0.35):
    """Nearest-neighbour linking, frame to frame. gate: the furthest a fish may jump, in its own lengths."""
    tracks, live, next_id = {}, {}, 0
    for f, bl in enumerate(per_frame):
        ids = list(live)
        if ids and bl:
            cost = np.array([[np.hypot(live[i]["x"] - b["x"], live[i]["y"] - b["y"]) for b in bl] for i in ids])
            lim = np.array([[gate * max(live[i]["length"], b["length"]) for b in bl] for i in ids])
            ratio = np.array([[max(live[i]["area"], b["area"]) / min(live[i]["area"], b["area"]) for b in bl] for i in ids])
            cost = np.where((cost < lim) & (ratio < 1.8), cost, 1e6)
            r, c = linear_sum_assignment(cost)
            pairs = [(ids[i], j) for i, j in zip(r, c) if cost[i, j] < 1e5]
        else:
            pairs = []
        used = {j for _, j in pairs}
        live = {}
        for i, j in pairs:
            tracks[i].append((f, bl[j]))
            live[i] = bl[j]
        for j, b in enumerate(bl):
            if j not in used:
                tracks[next_id] = [(f, b)]
                live[next_id] = b
                next_id += 1
    return tracks


def measure(source_frames, bg, fps=FPS):
    """Blobs and tracks for a sequence of frames against a background. Returns (per-frame blobs, tracks)."""
    per = []
    for fr in source_frames:
        per.append(blobs(fr, bg)[0])
    return per, link(per)


def summarise(per, tracks, fps=FPS, min_len=20):
    """Distributions: counts, sizes, speed in body lengths a second, turning, and how movement is spent."""
    res = {"n_frames": len(per)}
    counts = np.array([len(b) for b in per])
    res["blobs_per_frame"] = pct(counts)
    L = np.array([b["length"] for bl in per for b in bl if not b["edge"]])
    Wd = np.array([b["width"] for bl in per for b in bl if not b["edge"]])
    res["length_px_1080"] = pct(L)
    res["width_over_length"] = pct(Wd / np.maximum(L, 1))
    res["blob_bgr_mean"] = [float(v) for v in np.mean([b["bgr"] for bl in per for b in bl], axis=0)] if L.size else None
    speeds, turns, accel, lens, tort = [], [], [], [], []
    burst_gap = []
    for tr in tracks.values():
        if len(tr) < min_len or any(b["edge"] for _, b in tr):
            continue
        f = np.array([t[0] for t in tr])
        if np.any(np.diff(f) != 1):
            continue
        xy = np.array([[b["x"], b["y"]] for _, b in tr])
        bl_len = np.median([b["length"] for _, b in tr])
        k = 3                                            # smooth over 3 frames: the centroid wobbles with the tail beat
        xs = np.stack([np.convolve(xy[:, c], np.ones(k) / k, mode="valid") for c in (0, 1)], axis=1)
        v = np.diff(xs, axis=0) * fps / bl_len            # body lengths a second
        sp = np.hypot(v[:, 0], v[:, 1])
        speeds += list(sp)
        lens.append(len(tr))
        moving = sp > 0.3
        hd = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
        if moving.sum() > 5:
            turns += list(np.abs(np.diff(hd))[moving[1:] & moving[:-1]] * fps)
        accel += list(np.diff(sp) * fps)
        path = np.hypot(*np.diff(xs, axis=0).T).sum()
        if path > 0.5 * bl_len:
            tort.append(float(np.hypot(*(xs[-1] - xs[0])) / path))
        # bursts: local maxima of speed well above their surroundings
        pk = [i for i in range(2, len(sp) - 2) if sp[i] == sp[i - 2:i + 3].max() and sp[i] > 1.0
              and sp[i] > 1.5 * min(sp[max(0, i - 8):i + 8])]
        burst_gap += list(np.diff(pk) / fps)
    sp = np.array(speeds)
    res["tracks_used"] = len(lens)
    res["track_len_frames"] = pct(np.array(lens))
    res["speed_bl_s"] = pct(sp)
    res["frac_still_lt_0.2"] = float((sp < 0.2).mean()) if sp.size else None
    res["frac_slow_0.2_1"] = float(((sp >= 0.2) & (sp < 1)).mean()) if sp.size else None
    res["frac_cruise_1_3"] = float(((sp >= 1) & (sp < 3)).mean()) if sp.size else None
    res["frac_fast_gt_3"] = float((sp >= 3).mean()) if sp.size else None
    res["turn_rad_s_when_moving"] = pct(np.array(turns))
    res["accel_bl_s2"] = pct(np.array(accel))
    res["straightness"] = pct(np.array(tort))
    res["burst_interval_s"] = pct(np.array(burst_gap))
    # how close fish come: nearest-neighbour distance in body lengths, per frame
    nn = []
    for bl in per:
        if len(bl) < 2:
            continue
        p = np.array([[b["x"], b["y"]] for b in bl])
        d = np.hypot(*(p[:, None] - p[None]).transpose(2, 0, 1))
        np.fill_diagonal(d, 1e9)
        nn += list(d.min(axis=1) / np.median([b["length"] for b in bl]))
    res["nearest_neighbour_bl"] = pct(np.array(nn))
    return res


def pct(a):
    a = np.asarray(a, float)
    if a.size == 0:
        return None
    q = np.percentile(a, [5, 25, 50, 75, 95, 99])
    return {"n": int(a.size), "mean": float(a.mean()), "p5": float(q[0]), "p25": float(q[1]), "p50": float(q[2]),
            "p75": float(q[3]), "p95": float(q[4]), "p99": float(q[5])}


def tracks_cmd():
    bg = cv2.imread(os.path.join(OUT, "background_1080.png"))
    allper, alltracks = [], {}
    for wi, (start, secs) in enumerate(WINDOWS):
        fr = list(frames(VIDEO, start, secs))
        per, tr = measure(fr, bg)
        # a picture to check the segmentation by eye
        vis = fr[len(fr) // 2].copy()
        _, m = blobs(vis, bg)
        cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vis, cnt, -1, (0, 0, 255), 1)
        for t in tr.values():
            if len(t) > 20:
                pts = np.array([[b["x"], b["y"]] for _, b in t], np.int32)
                cv2.polylines(vis, [pts], False, (0, 255, 255), 1)
        cv2.imwrite(os.path.join(OUT, f"tracks_{start:04d}.jpg"), vis)
        for k, t in tr.items():
            alltracks[f"{wi}_{k}"] = t
        allper += per
        print("window", start, "frames", len(fr), "tracks", len(tr), flush=True)
    with open(os.path.join(OUT, "real_tracks.json"), "w") as fh:
        json.dump({"per": allper, "tracks": {k: v for k, v in alltracks.items()}}, fh)


def stats_cmd():
    d = json.load(open(os.path.join(OUT, "real_tracks.json")))
    res = summarise(d["per"], {k: [(f, b) for f, b in v] for k, v in d["tracks"].items()})
    with open(os.path.join(OUT, "real_stats.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"background": background, "tracks": tracks_cmd, "stats": stats_cmd}[sys.argv[1]]()
