#!/usr/bin/env python3
"""Pack labelled synthetic sequences into flat arrays that a loader can crop from without decoding anything.

    python -m fishnet.pack SEQ_DIR OUT_DIR [--frames N]           one sequence
    python -m fishnet.pack --all SEQ_ROOT OUT_ROOT [--jobs 8]     every finished sequence under SEQ_ROOT

Reads SEQ/frames/%05d.jpg, SEQ/labels.json and, where present, SEQ/flow/%05d.npz (simulated-medaka/labels.py
describes them). Writes OUT/:
  rgb.npy     uint8   (T, H, W, 3)  the frames, RGB
  ids.npy     uint8   (T, H, W)     1 + index into `track_ids` of the fish seen at the pixel, 0 for none
  flags.npy   uint8   (T, H, W)     bits IGNORE, BODY, AMODAL, FWD, BWD, UV of fishnet.config
  flow.npy    float16 (T, H, W, 4)  forward dx, dy and backward dx, dy in pixels; 0 where FWD / BWD is unset   [with flow]
  uv.npy      uint8   (T, H, W, 3)  body coordinates of the seen surface, 0..255                                [with flow]
  tables.npz  numbers per frame and fish (T, K, ...) and per fish (K, ...)
  meta.json   sizes, what is present, where it came from
Points (centres of mass, key points) are kept as the label file gives them: x right, y down, in pixels.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

from . import config as C

COM_CODE = {"out_of_frame": C.COM_OUT, "occluded_scene": C.COM_SCENE, "occluded_fish": C.COM_FISH, "visible": C.COM_SEEN}


def rle_pixels(seg):
    """Row and column indices of the set pixels of a COCO compressed RLE mask."""
    if seg is None:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    h = seg["size"][0]
    s = seg["counts"]
    counts, p = [], 0
    while p < len(s):
        x, k, more = 0, 0, True
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and c & 0x10:
                x |= -1 << (5 * k)
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    counts = np.asarray(counts, np.int64)
    starts = np.cumsum(counts) - counts
    s1, n1 = starts[1::2], counts[1::2]          # runs of ones, in column-major order
    if n1.sum() == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    before = np.concatenate([[0], np.cumsum(n1)[:-1]])
    idx = np.repeat(s1 - before, n1) + np.arange(n1.sum())
    return idx % h, idx // h


def pack(seq, out, frames=None):
    with open(os.path.join(seq, "labels.json")) as fh:
        lab = json.load(fh)
    with open(os.path.join(seq, "sequence.json")) as fh:
        meta = json.load(fh)
    images = sorted(lab["images"], key=lambda im: im["frame_index"])[:frames]
    T, H, W = len(images), images[0]["height"], images[0]["width"]
    t_of = {im["id"]: t for t, im in enumerate(images)}
    track_ids = sorted({c["track_id"] for c in lab["centres_of_mass"]})
    K = len(track_ids)
    assert K <= C.K_MAX and K < 255, f"{seq}: {K} fish"
    k_of = {tid: k for k, tid in enumerate(track_ids)}
    has_flow = all("flow_file" in im and os.path.exists(os.path.join(seq, im["flow_file"])) for im in images)
    has_body = any(a.get("body_segmentation") for a in lab["annotations"])

    os.makedirs(out, exist_ok=True)
    mm = lambda name, dtype, shape: np.lib.format.open_memmap(os.path.join(out, name), "w+", dtype, shape)
    rgb, ids, flags = mm("rgb.npy", np.uint8, (T, H, W, 3)), mm("ids.npy", np.uint8, (T, H, W)), mm("flags.npy", np.uint8, (T, H, W))
    if has_flow:
        flow, uv = mm("flow.npy", np.float16, (T, H, W, 4)), mm("uv.npy", np.uint8, (T, H, W, 3))

    tab = {"present": np.zeros((T, K), bool), "com": np.zeros((T, K, 2), np.float32), "com_vis": np.zeros((T, K), np.uint8),
           "world": np.zeros((T, K, 3), np.float32), "depth": np.zeros((T, K), np.float32),
           "kpt": np.zeros((T, K, len(C.KEYPOINTS), 3), np.float32), "size": np.zeros((T, K), np.float32),
           "bbox": np.zeros((T, K, 4), np.float32), "area": np.zeros((T, K), np.float32),
           "occlusion": np.zeros((T, K), np.float32), "truncated": np.zeros((T, K), bool), "unscored": np.zeros((T, K), bool),
           "length_mm": np.zeros(K, np.float32), "sex": np.zeros(K, np.uint8), "girth": np.ones((K, 2), np.float32),
           "individual": np.full(K, -1, np.int32), "track_ids": np.asarray(track_ids, np.int32)}

    for c in lab["centres_of_mass"]:
        if c["image_id"] not in t_of:
            continue
        t, k = t_of[c["image_id"]], k_of[c["track_id"]]
        tab["com"][t, k], tab["com_vis"][t, k] = c["image"], COM_CODE[c["visibility"]]
        tab["world"][t, k], tab["depth"][t, k] = c["world_m"], c["depth_m"]

    per_frame = [[] for _ in range(T)]
    for a in lab["annotations"]:
        if a["image_id"] in t_of:
            per_frame[t_of[a["image_id"]]].append(a)
    hidden = [[] for _ in range(T)]
    for a in lab.get("hidden", []):
        if a["image_id"] in t_of:
            hidden[t_of[a["image_id"]]].append(a)

    for t, im in enumerate(images):
        bgr = cv2.imread(os.path.join(seq, im["file_name"]), cv2.IMREAD_COLOR)
        assert bgr is not None and bgr.shape == (H, W, 3), im["file_name"]
        rgb[t] = bgr[..., ::-1]
        idm, flg = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
        for a in hidden[t]:
            flg[rle_pixels(a["amodal_segmentation"])] |= C.AMODAL
        for a in per_frame[t]:
            k = k_of[a["track_id"]]
            flg[rle_pixels(a["amodal_segmentation"])] |= C.AMODAL
            flg[rle_pixels(a.get("ignore_segmentation"))] |= C.IGNORE
            y, x = rle_pixels(a["segmentation"])
            idm[y, x] = k + 1
            flg[rle_pixels(a.get("body_segmentation"))] |= C.BODY
            tab["present"][t, k] = True
            tab["kpt"][t, k] = np.asarray(a["keypoints"], np.float32).reshape(-1, 3)
            ab = a["amodal_bbox"]
            tab["size"][t, k], tab["bbox"][t, k], tab["area"][t, k] = float(np.hypot(ab[2], ab[3])), a["bbox"], a["area"]
            tab["occlusion"][t, k], tab["truncated"][t, k], tab["unscored"][t, k] = a["occlusion"], a["truncated"], a["unscored"]
            at = a["attributes"]
            tab["length_mm"][k], tab["sex"][k] = at["standard_length_mm"], at["sex"] == "M"
            tab["girth"][k] = at.get("girth", (1.0, 1.0))             # not written by the earliest label files
            tab["individual"][k] = at.get("individual_id", -1)
        flg[idm > 0] &= ~np.uint8(C.IGNORE)
        if has_flow:
            z = np.load(os.path.join(seq, im["flow_file"]))
            front = z["fish"]
            lut = np.zeros(256, np.uint8)
            for tid, k in k_of.items():
                lut[tid] = k + 1
            mine = (idm > 0) & (lut[front] == idm)            # the seen fish is the one the flow file describes
            f = np.concatenate([z["forward"], z["backward"]], axis=-1).astype(np.float32)
            ok = np.isfinite(f)
            fw, bw = mine & ok[..., 0] & ok[..., 1], mine & ok[..., 2] & ok[..., 3]
            f[~np.repeat(np.stack([fw, bw], -1), 2, axis=-1)] = 0
            flow[t] = f
            uv[t] = np.where(mine[..., None], np.clip(np.rint(z["body"].astype(np.float32) * 255), 0, 255), 0)
            flg[fw] |= C.FWD
            flg[bw] |= C.BWD
            flg[mine] |= C.UV
        ids[t], flags[t] = idm, flg

    for a in (rgb, ids, flags) + ((flow, uv) if has_flow else ()):
        a.flush()
    np.savez(os.path.join(out, "tables.npz"), **tab)
    info = {"name": os.path.basename(os.path.normpath(seq)), "frames": T, "height": H, "width": W, "fps": meta["fps"], "fish": K,
            "has_flow": has_flow, "has_body": has_body, "has_cast": bool((tab["individual"] >= 0).any()),
            "backdrop": meta.get("scene_params", {}).get("backdrop", "scene"), "seed": meta.get("seed"),
            "labels_commit": lab["info"].get("git_commit"), "flow": lab["info"].get("flow"),
            "pack_commit": os.environ.get("GIT_COMMIT", "unknown"), "keypoints": list(C.KEYPOINTS)}
    with open(os.path.join(out, "meta.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    return info


def _one(job):
    seq, out = job
    if os.path.exists(os.path.join(out, "meta.json")):
        return f"have {os.path.basename(out)}"
    info = pack(seq, out)
    return f"packed {info['name']}: {info['frames']} frames, {info['fish']} fish, flow {info['has_flow']}, body {info['has_body']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--frames", type=int)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    if not a.all:
        print(pack(a.src, a.dst, a.frames))
        return
    jobs = []
    for name in sorted(os.listdir(a.src)):
        d = os.path.join(a.src, name)
        if all(os.path.exists(os.path.join(d, f)) for f in ("labels.json", "sequence.json", "frames")):
            jobs.append((d, os.path.join(a.dst, name)))
    with Pool(a.jobs) as pool:
        for line in pool.imap_unordered(_one, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    sys.exit(main())
