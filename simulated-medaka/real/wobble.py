#!/usr/bin/env python3
"""How much does the real footage's background move: surface ripple (local wobble) and the camera itself.

    python real/wobble.py ripple [START ...]     # fixed background features followed for 8 s windows
    python real/wobble.py camera                 # the whole picture's motion against the fish-free plate
    python real/wobble.py ripple-synth SEQ       # the same ripple measurement on a rendered sequence's frames

ripple: corners on the background (not on fish) of a window's first frame are followed with pyramidal Lucas-Kanade
from that first frame to every later one. The picture's common motion (a similarity fitted to all points) is the
camera; what is left per point is the wobble the water surface adds. Reported at 1920 px width: RMS and percentiles
of the leftover, its spectrum's peak, and how far apart two points must be before their wobble is unrelated.
camera: ORB matches of frames through the video against data/study/background_1080.png, similarity and
homography; the leftover after the similarity, split by region, says whether there is parallax to triangulate from.
Writes data/study/wobble.json and camera_motion.json.
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure_real as M  # noqa: E402

W, H = 1920, 1080
LK = dict(winSize=(31, 31), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def follow(frames_iter, bg=None, fps=M.FPS):
    """-> points (n,2) on the first frame, displacement (frames, n, 2) with nan where a point was lost or covered."""
    ref, pts, out = None, None, []
    for fr in frames_iter:
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        if ref is None:
            ref = g
            mask = np.full(g.shape, 255, np.uint8)
            if bg is not None:
                d = np.abs(fr.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
                mask[cv2.dilate((d > 30).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0] = 0
            mask[int(0.90 * g.shape[0]):] = 0                    # the blurred blue edge
            pts = cv2.goodFeaturesToTrack(g, 900, 0.01, 22, mask=mask, blockSize=9)
            out.append(np.zeros((len(pts), 2)))
            continue
        p1, st, _ = cv2.calcOpticalFlowPyrLK(ref, g, pts, None, **LK)
        p0, st2, _ = cv2.calcOpticalFlowPyrLK(g, ref, p1, None, **LK)
        ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(p0 - pts, axis=2)[:, 0] < 0.7)
        d = (p1 - pts)[:, 0].astype(float)
        d[~ok] = np.nan
        out.append(d)
    return pts[:, 0], np.array(out)


def split(pts, disp):
    """Take the camera's share (a similarity per frame, robustly fitted) out of the displacements."""
    cam, rest = [], np.full_like(disp, np.nan)
    for i, d in enumerate(disp):
        ok = ~np.isnan(d[:, 0])
        if ok.sum() < 30:
            cam.append([np.nan] * 4)
            continue
        A, _ = cv2.estimateAffinePartial2D(pts[ok].astype(np.float32), (pts[ok] + d[ok]).astype(np.float32), method=cv2.RANSAC, ransacReprojThreshold=3.0)
        pred = pts @ A[:, :2].T + A[:, 2]
        rest[i] = pts + d - pred
        centre = np.array([W / 2, H / 2])
        cam.append([*(centre @ A[:, :2].T + A[:, 2] - centre), float(np.hypot(A[0, 0], A[1, 0])), float(np.degrees(np.arctan2(A[1, 0], A[0, 0])))])
    return np.array(cam), rest


def describe(pts, rest, fps):
    keep = np.isnan(rest[:, :, 0]).mean(axis=0) < 0.15           # points seen nearly throughout
    r = rest[:, keep]
    mag = np.linalg.norm(r, axis=2)
    clean = mag < np.nanpercentile(mag, 99.5)                     # a fish crossing a point sends it flying
    r = np.where(clean[..., None], r, np.nan)
    r = r - np.nanmean(r, axis=0)                                 # about each point's own mean place
    mag = np.linalg.norm(r, axis=2)
    res = {"points": int(keep.sum()), "rms_px": float(np.sqrt(np.nanmean(mag ** 2))),
           "p50_px": float(np.nanpercentile(mag, 50)), "p95_px": float(np.nanpercentile(mag, 95)), "p99_px": float(np.nanpercentile(mag, 99))}
    per_point = np.sqrt(np.nanmean(mag ** 2, axis=0))
    res["per_point_rms_p10_p50_p90"] = [float(np.percentile(per_point, q)) for q in (10, 50, 90)]
    # spectrum: mean power over points and both axes
    x = np.nan_to_num(r, nan=0.0)
    x = x * np.hanning(len(x))[:, None, None]
    P = (np.abs(np.fft.rfft(x, axis=0)) ** 2).mean(axis=(1, 2))
    f = np.fft.rfftfreq(len(x), 1 / fps)
    band = f > 0.3
    res["peak_hz"] = float(f[band][np.argmax(P[band])])
    res["mean_hz"] = float((f[band] * P[band]).sum() / P[band].sum())
    cum = np.cumsum(P[band]) / P[band].sum()
    res["power_half_below_hz"] = float(f[band][np.searchsorted(cum, 0.5)])
    res["power_90_below_hz"] = float(f[band][np.searchsorted(cum, 0.9)])
    # frame-to-frame speed of the wobble
    v = np.linalg.norm(np.diff(r, axis=0), axis=2) * fps
    res["speed_px_s_p50_p95"] = [float(np.nanpercentile(v, 50)), float(np.nanpercentile(v, 95))]
    # how alike is the wobble of two points, by their distance
    p = pts[keep]
    rr = np.nan_to_num(r, nan=0.0)
    n = min(len(p), 400)
    idx = np.random.default_rng(0).choice(len(p), n, replace=False)
    dist = np.linalg.norm(p[idx, None] - p[None, idx], axis=2)
    flat = rr[:, idx].transpose(1, 0, 2).reshape(n, -1)
    flat = flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-9)
    corr = flat @ flat.T
    res["correlation_by_distance_px"] = {str(b): float(corr[(dist > a) & (dist <= b)].mean()) for a, b in ((0, 40), (40, 80), (80, 160), (160, 320), (320, 640), (640, 2000))}
    return res, keep, per_point


def ripple_cmd(starts, seconds=8.0):
    bg = cv2.imread(os.path.join(M.OUT, "background_1080.png"))
    out = {}
    for t0 in starts:
        pts, disp = follow(M.frames(M.VIDEO, t0, seconds, W, H), bg)
        cam, rest = split(pts, disp)
        res, keep, per_point = describe(pts, rest, M.FPS)
        res["camera_shift_px_rms"] = float(np.sqrt(np.nanmean((cam[:, :2] - np.nanmean(cam[:, :2], axis=0)) ** 2) * 2))
        res["camera_shift_px_range"] = [float(np.nanmax(cam[:, 0]) - np.nanmin(cam[:, 0])), float(np.nanmax(cam[:, 1]) - np.nanmin(cam[:, 1]))]
        out[str(t0)] = res
        print(t0, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if k != "correlation_by_distance_px"}))
        print("   correlation by distance", {k: round(v, 2) for k, v in res["correlation_by_distance_px"].items()})
        # a picture: where the wobble is large
        first = next(M.frames(M.VIDEO, t0, 0.1, W, H)).copy()
        for (x, y), a in zip(pts[keep], per_point):
            cv2.circle(first, (int(x), int(y)), int(2 + 6 * a), (0, 255, 255) if a < 1.5 else (0, 0, 255), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(M.OUT, f"wobble_{int(t0):04d}.jpg"), first, [cv2.IMWRITE_JPEG_QUALITY, 88])
    with open(os.path.join(M.OUT, "wobble.json"), "w") as fh:
        json.dump(out, fh, indent=1)


def ripple_synth_cmd(seq):
    with open(os.path.join(seq, "sequence.json")) as fh:
        meta = json.load(fh)
    names = sorted(os.listdir(os.path.join(seq, "frames")))

    def it():
        for n in names:
            yield cv2.resize(cv2.imread(os.path.join(seq, "frames", n)), (W, H), interpolation=cv2.INTER_AREA)
    pts, disp = follow(it())
    cam, rest = split(pts, disp)
    res, _, _ = describe(pts, rest, meta["fps"])
    print(os.path.basename(seq), json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}))
    with open(os.path.join(seq, "wobble.json"), "w") as fh:
        json.dump(res, fh, indent=1)


def camera_cmd():
    bg = cv2.imread(os.path.join(M.OUT, "background_1080.png"))
    gb = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(6000)
    kb, db = orb.detectAndCompute(gb, None)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    rows = []
    for t in list(range(5, 2700, 45)):
        fr = next(M.frames(M.VIDEO, t, 0.1, W, H), None)
        if fr is None:
            continue
        kf, df = orb.detectAndCompute(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), None)
        m = bf.match(db, df)
        a = np.float32([kb[x.queryIdx].pt for x in m])
        b = np.float32([kf[x.trainIdx].pt for x in m])
        A, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=4.0)
        if A is None:
            continue
        inl = inl[:, 0] > 0
        centre = np.array([W / 2, H / 2])
        shift = centre @ A[:, :2].T + A[:, 2] - centre
        Hm, hin = cv2.findHomography(a, b, cv2.RANSAC, 4.0)
        # leftover after the similarity for matches the homography accepts: perspective change or parallax
        hin = hin[:, 0] > 0
        left = b[hin] - (a[hin] @ A[:, :2].T + A[:, 2])
        rows.append({"t": t, "matches": int(len(m)), "inliers": int(inl.sum()), "dx": float(shift[0]), "dy": float(shift[1]),
                     "scale": float(np.hypot(A[0, 0], A[1, 0])), "rot_deg": float(np.degrees(np.arctan2(A[1, 0], A[0, 0]))),
                     "homography_inliers": int(hin.sum()), "leftover_rms_px": float(np.sqrt((left ** 2).sum(axis=1).mean()))})
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}))
    with open(os.path.join(M.OUT, "camera_motion.json"), "w") as fh:
        json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "ripple":
        ripple_cmd([float(x) for x in sys.argv[2:]] or [180.0, 450.0, 1320.0])
    elif cmd == "ripple-synth":
        ripple_synth_cmd(sys.argv[2])
    elif cmd == "camera":
        camera_cmd()
