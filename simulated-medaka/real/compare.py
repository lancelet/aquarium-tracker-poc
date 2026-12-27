#!/usr/bin/env python3
"""Put synthetic sequences beside the real footage: pictures to look at and numbers to compare.

    python real/compare.py sheet SEQ [--real-time 180] [--frame 0]   # SEQ/compare_sheet.jpg
    python real/compare.py clip  SEQ [--real-time 180]               # SEQ/compare_clip.mp4 (real | synthetic)
    python real/compare.py stats SEQ [SEQ ...]                       # SEQ/compare_stats.json, and a table

sheet: the real frame and a synthetic frame at the same size, and under them close crops of single fish from
each (real fish found by the same classical blob finder used for the motion study; synthetic fish from the
ground truth), all at the footage's own scale so size, sharpness and colour can be judged directly.

stats: for both, colour and contrast of the whole picture and of fish, fish size in pixels, sharpness, noise,
and the motion numbers of real/measure_real.py measured the same way on both (blobs against a
fish-free background, linked into tracks). The real side is read from data/study/.
"""
import argparse
import json
import os
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import measure_real as real      # noqa: E402
import labels                    # noqa: E402

STUDY = real.OUT


def real_frame(t, w, h):
    return next(real.frames(real.VIDEO, t, 0.2, w, h))


def seq_frames(seq):
    d = os.path.join(seq, "frames")
    return [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".jpg")]


def fish_crops_real(img, bg, n, size):
    """Crops round the n largest whole fish-like blobs of a real frame (frame and background at the same size)."""
    s = 1920 / img.shape[1]
    small = cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_AREA)
    bl, _ = real.blobs(small, cv2.resize(bg, (1920, 1080), interpolation=cv2.INTER_AREA))
    bl = [b for b in bl if not b["edge"] and 0.08 < b["width"] / b["length"] < 0.45]
    bl.sort(key=lambda b: -b["length"])
    pick = bl[::max(1, len(bl) // n)][:n]
    return [crop(img, b["x"] / s, b["y"] / s, size) for b in pick], [b["length"] / s for b in pick]


def crop(img, x, y, size):
    h, w = img.shape[:2]
    x0 = int(np.clip(x - size / 2, 0, w - size))
    y0 = int(np.clip(y - size / 2, 0, h - size))
    return img[y0:y0 + size, x0:x0 + size]


def sheet(seq, real_time, frame):
    files = seq_frames(seq)
    syn = cv2.imread(files[min(frame, len(files) - 1)])
    h, w = syn.shape[:2]
    rl = real_frame(real_time, w, h)
    bg = cv2.imread(os.path.join(STUDY, "background_2160.png"))
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_AREA)
    size = w // 6
    rc, _ = fish_crops_real(rl, bg, 6, size)
    with open(os.path.join(seq, "labels.json")) as fh:
        data = json.load(fh)
    index = int(os.path.basename(files[min(frame, len(files) - 1)])[:-4])
    image_id = next(im["id"] for im in data["images"] if im["frame_index"] == index)
    anns = [a for a in data["annotations"] if a["image_id"] == image_id and not a["truncated"] and a["occlusion"] < 0.3]
    anns.sort(key=lambda a: -a["area"])
    anns = anns[::max(1, len(anns) // 6)][:6]
    sc_ = [crop(syn, a["centroid"][0], a["centroid"][1], size) for a in anns]
    blank = np.zeros((size, size, 3), np.uint8)
    row_r = np.concatenate((rc + [blank] * 6)[:6], axis=1)
    row_s = np.concatenate((sc_ + [blank] * 6)[:6], axis=1)

    def tag(img, text):
        img = img.copy()
        cv2.putText(img, text, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, text, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        return img

    half = lambda im: cv2.resize(im, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    top = np.concatenate([tag(half(rl), f"real  t={real_time}s"), tag(half(syn), f"synthetic  {os.path.basename(seq)} #{index}")], axis=1)
    rows = [top, tag(row_r, "real fish, footage pixels 1:1"), tag(row_s, "synthetic fish, 1:1")]
    wmin = min(r.shape[1] for r in rows)
    out = np.concatenate([r[:, :wmin] for r in rows], axis=0)
    path = os.path.join(seq, "compare_sheet.jpg")
    cv2.imwrite(path, out, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(path)


def clip(seq, real_time):
    files = seq_frames(seq)
    first = cv2.imread(files[0])
    h, w = first.shape[:2]
    with open(os.path.join(seq, "sequence.json")) as fh:
        fps = json.load(fh)["fps"]
    n = len(files)
    path = os.path.join(seq, "compare_clip.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(real_time), "-i", real.VIDEO, "-framerate", str(fps), "-start_number",
                    str(int(os.path.basename(files[0])[:-4])), "-i", os.path.join(seq, "frames", "%05d.jpg"),
                    "-filter_complex", f"[0:v]scale={w // 2 * 2 // 2}:{h // 2},setsar=1[a];[1:v]scale={w // 2}:{h // 2},setsar=1[b];[a][b]hstack",
                    "-frames:v", str(n), "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], check=True)
    print(path)


def picture_stats(frames_bgr, masks=None):
    """Colour, contrast, sharpness, and (from successive frames) noise, of a list of same-size BGR frames."""
    lab = [cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32) for f in frames_bgr]
    L = np.stack([x[..., 0] * 100 / 255 for x in lab])
    a = np.stack([x[..., 1] - 128 for x in lab])
    b = np.stack([x[..., 2] - 128 for x in lab])
    res = {"L_mean": float(L.mean()), "L_std": float(L.std()), "L_p1": float(np.percentile(L, 1)), "L_p99": float(np.percentile(L, 99)),
           "a_mean": float(a.mean()), "b_mean": float(b.mean()), "chroma_mean": float(np.hypot(a, b).mean()),
           "bgr_mean": [float(v) for v in np.mean([f.reshape(-1, 3).mean(0) for f in frames_bgr], axis=0)]}
    # sharpness: mean gradient magnitude of lightness at 1920-wide scale, and the share of energy in fine detail
    g = []
    for f in frames_bgr:
        y = cv2.cvtColor(cv2.resize(f, (1920, 1080), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx, gy = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3) / 8
        g.append(float(np.hypot(gx, gy).mean()))
    res["gradient_mean_at_1920"] = float(np.mean(g))
    y0 = cv2.cvtColor(frames_bgr[0], cv2.COLOR_BGR2GRAY).astype(np.float32)
    res["fine_detail_std"] = float((y0 - cv2.GaussianBlur(y0, (0, 0), 1.0 * y0.shape[1] / 1920)).std())
    if len(frames_bgr) >= 3:
        # noise: what differs between neighbouring frames where nothing moves (the quietest half of the picture)
        y = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames_bgr[:3]]
        d = (2 * y[1] - y[0] - y[2]) / np.sqrt(6)
        blk = np.abs(d)[: d.shape[0] // 16 * 16, : d.shape[1] // 16 * 16].reshape(d.shape[0] // 16, 16, d.shape[1] // 16, 16).mean((1, 3))
        res["noise_sigma"] = float(np.median(blk) * 1.2533)
    return res


def fish_stats_real(n_frames=12):
    bg = cv2.imread(os.path.join(STUDY, "background_1080.png"))
    out = []
    for t in np.linspace(185, 1600, n_frames):
        fr = next(real.frames(real.VIDEO, float(t), 0.2))
        bl, m = real.blobs(fr, bg)
        for b in bl:
            if not b["edge"] and 0.08 < b["width"] / b["length"] < 0.45:
                out.append(b)
    return out


def stats(seqs):
    table = {}
    # ---- real
    cache = os.path.join(STUDY, "real_picture_stats.json")
    if os.path.exists(cache):
        table["real"] = json.load(open(cache))
    else:
        fr = list(real.frames(real.VIDEO, 300.0, 0.12, 1920, 1080))[:3]
        r = picture_stats(fr)
        fb = fish_stats_real()
        r["fish_length_px_at_1920"] = real.pct([b["length"] for b in fb])
        r["fish_bgr_mean"] = [float(v) for v in np.mean([b["bgr"] for b in fb], axis=0)]
        r["motion"] = json.load(open(os.path.join(STUDY, "real_stats.json")))
        json.dump(r, open(cache, "w"), indent=1)
        table["real"] = r
    # ---- synthetic
    for seq in seqs:
        seq = seq.rstrip("/")
        files = seq_frames(seq)
        fr = [cv2.resize(cv2.imread(f), (1920, 1080), interpolation=cv2.INTER_AREA) for f in files]
        r = picture_stats(fr[len(fr) // 2: len(fr) // 2 + 3] if len(fr) >= 3 else fr)
        if len(fr) >= 30:
            bg = np.median(np.stack(fr[:: max(1, len(fr) // 40)]), axis=0).astype(np.uint8)
            cv2.imwrite(os.path.join(seq, "background_median.jpg"), bg)
            with open(os.path.join(seq, "sequence.json")) as fh:
                fps = json.load(fh)["fps"]
            per, tr = real.measure(fr, bg, fps)
            r["motion"] = real.summarise(per, tr, fps)
            fb = [b for bl in per for b in bl if not b["edge"] and 0.08 < b["width"] / b["length"] < 0.45]
            r["fish_length_px_at_1920"] = real.pct([b["length"] for b in fb])
            r["fish_bgr_mean"] = [float(v) for v in np.mean([b["bgr"] for b in fb], axis=0)] if fb else None
        json.dump(r, open(os.path.join(seq, "compare_stats.json"), "w"), indent=1)
        table[os.path.basename(seq)] = r
    # ---- print
    names = list(table)

    def row(label, get, fmt="{:.2f}"):
        cells = []
        for n in names:
            try:
                v = get(table[n])
                cells.append(fmt.format(v) if not isinstance(v, (list, tuple)) else "/".join(f"{x:.0f}" for x in v))
            except (KeyError, TypeError):
                cells.append("-")
        print(f"{label:34s}" + "".join(f"{c:>18s}" for c in cells))

    print(f"{'':34s}" + "".join(f"{n:>18s}" for n in names))
    row("lightness mean (L*)", lambda r: r["L_mean"])
    row("lightness spread (sd)", lambda r: r["L_std"])
    row("L* 1st / 99th percentile", lambda r: [r["L_p1"], r["L_p99"]])
    row("a* (green-red) mean", lambda r: r["a_mean"])
    row("b* (blue-yellow) mean", lambda r: r["b_mean"])
    row("chroma mean", lambda r: r["chroma_mean"])
    row("gradient mean @1920", lambda r: r["gradient_mean_at_1920"])
    row("fine detail sd", lambda r: r["fine_detail_std"])
    row("noise sigma (8-bit)", lambda r: r["noise_sigma"])
    row("fish colour B/G/R", lambda r: r["fish_bgr_mean"])
    row("fish length px @1920 p25", lambda r: r["fish_length_px_at_1920"]["p25"], "{:.0f}")
    row("fish length px @1920 p50", lambda r: r["fish_length_px_at_1920"]["p50"], "{:.0f}")
    row("fish length px @1920 p75", lambda r: r["fish_length_px_at_1920"]["p75"], "{:.0f}")
    row("blobs per frame p50", lambda r: r["motion"]["blobs_per_frame"]["p50"], "{:.0f}")
    row("width/length p50", lambda r: r["motion"]["width_over_length"]["p50"])
    for q in ("p25", "p50", "p75", "p95"):
        row(f"speed BL/s {q}", lambda r, q=q: r["motion"]["speed_bl_s"][q])
    row("share still (<0.2 BL/s)", lambda r: r["motion"]["frac_still_lt_0.2"])
    row("share 0.2-1", lambda r: r["motion"]["frac_slow_0.2_1"])
    row("share 1-3", lambda r: r["motion"]["frac_cruise_1_3"])
    row("share >3", lambda r: r["motion"]["frac_fast_gt_3"], "{:.3f}")
    row("turning rad/s p50", lambda r: r["motion"]["turn_rad_s_when_moving"]["p50"])
    row("turning rad/s p75", lambda r: r["motion"]["turn_rad_s_when_moving"]["p75"])
    row("straightness p50", lambda r: r["motion"]["straightness"]["p50"])
    row("nearest neighbour BL p50", lambda r: r["motion"]["nearest_neighbour_bl"]["p50"])
    row("burst interval s p50", lambda r: r["motion"]["burst_interval_s"]["p50"])


# ------------------------------------------------------------------------------------------------ fish pixels

def srgb_to_lin(x):
    x = np.asarray(x, np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def one_fish(img, mask):
    """Pixel statistics of one fish: img BGR uint8, mask bool, same size (a crop is fine). None if unusable."""
    m8 = mask.astype(np.uint8)
    if m8.sum() < 150:
        return None
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[..., 0] * 100 / 255, lab[..., 1] - 128, lab[..., 2] - 128
    core = cv2.erode(m8, np.ones((5, 5), np.uint8)) > 0            # away from the soft edge
    if core.sum() < 60:
        core = mask
    k = max(9, int(0.12 * np.sqrt(m8.sum())) | 1)
    ring = (cv2.dilate(m8, np.ones((4 * k + 1, 4 * k + 1), np.uint8)) > 0) & ~(cv2.dilate(m8, np.ones((k, k), np.uint8)) > 0)
    px = img[core].astype(np.float32)
    lin = srgb_to_lin(px)
    res = {"area": int(m8.sum()), "L_mean": float(L[core].mean()), "L_p10": float(np.percentile(L[core], 10)),
           "L_p50": float(np.percentile(L[core], 50)), "L_p90": float(np.percentile(L[core], 90)), "L_p99": float(np.percentile(L[core], 99)),
           "a": float(a[core].mean()), "b": float(b[core].mean()), "chroma": float(np.hypot(a[core], b[core]).mean()),
           "srgb_mean_rgb": [float(v) for v in px.mean(0)[::-1]], "linear_mean_rgb": [float(v) for v in lin.mean(0)[::-1]],
           "clipped_share": float((px.max(1) >= 250).mean()),
           "ring_L": float(L[ring].mean()) if ring.any() else None}
    res["contrast_L"] = res["L_mean"] - res["ring_L"] if ring.any() else None
    # edge softness: lightness against distance from the outline; how many pixels the rise from 10% to 90% takes
    d_in, d_out = cv2.distanceTransform(m8, cv2.DIST_L2, 5), cv2.distanceTransform(1 - m8, cv2.DIST_L2, 5)
    dist = np.where(m8 > 0, d_in - 0.5, 0.5 - d_out)          # 0 on the outline, positive inside
    top = int(min(10, np.floor(d_in.max()) - 1))
    if top >= 3:
        d = np.arange(-10, top + 1)
        prof = np.array([float(L[(dist > q - 0.5) & (dist <= q + 0.5)].mean()) if ((dist > q - 0.5) & (dist <= q + 0.5)).any() else np.nan for q in d])
        if not np.isnan(prof).any():
            lo, hi = prof[:3].mean(), prof[-2:].mean()
            if hi - lo > 5:
                t = np.maximum.accumulate((prof - lo) / (hi - lo))
                res["edge_10_90_px"] = float(np.interp(0.9, t, d) - np.interp(0.1, t, d))
                res["edge_mid_px"] = float(np.interp(0.5, t, d))      # where the rise is half done, relative to the outline
    return res


def fish_pixels_real(times, w=3840, h=2160, save_crops=None):
    bg_small = cv2.imread(os.path.join(STUDY, "background_1080.png"))
    out = []
    for t in times:
        fr = next(real.frames(real.VIDEO, float(t), 0.2, w, h))
        small = cv2.resize(fr, (1920, 1080), interpolation=cv2.INTER_AREA)
        bl, m = real.blobs(small, bg_small)
        n, lab = cv2.connectedComponents(m, connectivity=8)
        for b in bl:
            if b["edge"] or not (0.08 < b["width"] / b["length"] < 0.45):
                continue
            k = lab[int(b["y"]), int(b["x"])]
            if k == 0:
                continue
            s = w / 1920
            pad = int(0.35 * b["length"] + 14)
            ys, xs = np.nonzero(lab == k)
            x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, 1919)
            y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, 1079)
            X0, X1, Y0, Y1 = int(x0 * s), int(x1 * s), int(y0 * s), int(y1 * s)
            crop_ = fr[Y0:Y1, X0:X1]
            mk = cv2.resize((lab[y0:y1, x0:x1] == k).astype(np.uint8), (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_LINEAR) > 0
            r = one_fish(crop_, mk)
            if r:
                r.update(length_px=b["length"] * s, time=float(t), centre=[b["x"] * s, b["y"] * s],
                         off_axis=float(np.hypot(b["x"] - 960, b["y"] - 540) / 960))
                r["_crop"] = crop_
                out.append(r)
    return out


def fish_pixels_synth(seq, max_frames=8):
    with open(os.path.join(seq, "labels.json")) as fh:
        data = json.load(fh)
    ims = data["images"][:: max(1, len(data["images"]) // max_frames)]
    by = {}
    for a in data["annotations"]:
        by.setdefault(a["image_id"], []).append(a)
    out = []
    for im in ims:
        img = cv2.imread(os.path.join(seq, im["file_name"]))
        if img is None:
            continue
        for a in by.get(im["id"], []):
            if a["truncated"] or a["occlusion"] > 0.15:
                continue
            x, y, w, h = (int(v) for v in a["bbox"])
            pad = int(0.35 * max(w, h) + 14)
            x0, y0, x1, y1 = max(x - pad, 0), max(y - pad, 0), min(x + w + pad, img.shape[1]), min(y + h + pad, img.shape[0])
            mk = labels.rle_decode(a["segmentation"])[y0:y1, x0:x1]
            r = one_fish(img[y0:y1, x0:x1], mk)
            if r:
                for key in ("edge_10_90_px", "edge_mid_px"):          # in footage (3840-wide) pixels, as the real ones are
                    if key in r:
                        r[key] *= 3840 / img.shape[1]
                kp = np.array(a["keypoints"]).reshape(-1, 3)
                r.update(length_px=float(np.hypot(*(kp[0, :2] - kp[5, :2]))) * 3840 / img.shape[1], look=a["attributes"]["look"], depth_m=a["depth_m"])
                out.append(r)
    return out


def fish(seqs):
    """Real fish against synthetic fish, pixel for pixel: lightness, colour, contrast with the surround, edge softness."""
    keys = ("L_mean", "L_p10", "L_p50", "L_p90", "L_p99", "a", "b", "chroma", "clipped_share", "ring_L", "contrast_L", "edge_10_90_px", "edge_mid_px", "length_px")
    cache = os.path.join(STUDY, "real_fish_pixels.json")
    if os.path.exists(cache):
        rl = json.load(open(cache))
    else:
        rl = fish_pixels_real(np.linspace(185, 1600, 16))
        crops_dir = os.path.join(STUDY, "fish_crops")
        os.makedirs(crops_dir, exist_ok=True)
        # a spread for the shading work: large (near the surface) and small (deep), centre and edge
        order = sorted(range(len(rl)), key=lambda i: rl[i]["length_px"])
        picks = [order[int(q * (len(order) - 1))] for q in (0.1, 0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.88, 0.94, 0.99)]
        for n, i in enumerate(picks):
            r = rl[i]
            name = f"real_{n:02d}_len{r['length_px']:.0f}px_offaxis{r['off_axis']:.2f}_t{r['time']:.0f}s.png"
            cv2.imwrite(os.path.join(crops_dir, name), r["_crop"])
            r["crop_file"] = name
        for r in rl:
            r.pop("_crop", None)
        json.dump(rl, open(cache, "w"))
    table = {"real": rl}
    for seq in seqs:
        seq = seq.rstrip("/")
        table[os.path.basename(seq)] = fish_pixels_synth(seq)

    def med(rows, k):
        v = [r[k] for r in rows if r.get(k) is not None]
        return float(np.median(v)) if v else float("nan")

    summary = {n: {k: med(rows, k) for k in keys} | {"n_fish": len(rows),
                   "srgb_mean_rgb": [float(v) for v in np.median([r["srgb_mean_rgb"] for r in rows], axis=0)] if rows else None,
                   "linear_mean_rgb": [float(v) for v in np.median([r["linear_mean_rgb"] for r in rows], axis=0)] if rows else None}
               for n, rows in table.items()}
    print(f"{'median over fish':22s}" + "".join(f"{n:>14s}" for n in table))
    for k in keys:
        print(f"{k:22s}" + "".join(f"{summary[n][k]:14.2f}" for n in table))
    for k in ("srgb_mean_rgb", "linear_mean_rgb"):
        print(f"{k:22s}" + "".join(f"{'/'.join(f'{v:.2f}' if k.startswith('lin') else f'{v:.0f}' for v in summary[n][k]):>14s}" if summary[n][k] else f"{'-':>14s}" for n in table))
    print(f"{'n_fish':22s}" + "".join(f"{summary[n]['n_fish']:14d}" for n in table))
    json.dump(summary, open(os.path.join(STUDY, "fish_pixels_summary.json"), "w"), indent=1)
    for seq in seqs:
        json.dump(summary, open(os.path.join(seq.rstrip("/"), "compare_fish.json"), "w"), indent=1)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("sheet", "clip", "stats", "fish"))
    ap.add_argument("seq", nargs="*")
    ap.add_argument("--real-time", type=float, default=180.0)
    ap.add_argument("--frame", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "sheet":
        sheet(a.seq[0].rstrip("/"), a.real_time, a.frame)
    elif a.cmd == "clip":
        clip(a.seq[0].rstrip("/"), a.real_time)
    elif a.cmd == "fish":
        fish(a.seq)
    else:
        stats(a.seq)
