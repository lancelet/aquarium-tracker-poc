#!/usr/bin/env python3
"""Turn a rendered synthetic sequence's ground truth into the project's label files, and draw it for checking.

    python labels.py export  SEQ      # SEQ/labels.json (COCO-style, RLE masks), SEQ/mot/gt.txt
    python labels.py overlay SEQ      # SEQ/overlay/00000.jpg ... and SEQ/overlay.mp4
    python labels.py check   SEQ      # numbers on how well masks, key points and pictures agree

SEQ is a folder made by generate.py and rendered by render.py. Needs numpy and
opencv; no pycocotools (the RLE coder here writes the same strings; `check` round-trips them).

labels.json (the project's label file: one COCO-style JSON per clip; see also docs/labelling-rules.md):
  info, categories [{id 1, name "medaka", keypoints [...]}], images [{id, file_name, frame_index, time_s, width, height}],
  annotations [{id, image_id, category_id 1, track_id, bbox [x, y, w, h], segmentation (RLE of the VISIBLE part),
                area, centroid [x, y], score 1.0, source "synthetic", ...}]
with these additions, which a real clip's labels do not have:
  amodal_segmentation / amodal_bbox / amodal_area   the whole fish as it would be seen with nothing in the way
  occlusion      1 - area / amodal_area: the share of the fish hidden by plants, pot, other fish (not by the picture's edge)
  truncated      the whole fish's outline touches the picture's edge
  keypoints      [x, y, v] * K in the category's order; v = 2 seen, 1 hidden behind something, 0 outside the picture
  body_segmentation / body_bbox / body_area   the visible mask without fin membranes (dorsal, anal, caudal, paired fins):
                 `segmentation` includes them. Both are written so that either labelling rule can be used without
                 rendering again. Absent in sequences rendered before the fin flag existed.
  centre_of_mass the point a tracker should follow: {"world_m": [x, y, z] in the tub, "image": [x, y] pixels (seen
                 through the rippled surface, as the key points), "depth_m" below the water surface, "visibility":
                 "visible" | "occluded_scene" (plant, pot, stem ... in front of it) | "occluded_fish" (another fish in
                 front of it) | "out_of_frame", "method": "volume" | "area"}. It is the centroid of the volume enclosed
                 by the BODY mesh as posed in that frame, uniform density; fins are left out (negligible mass).
                 "area" marks a body surface that was not closed, where the surface's area centroid stands in.
Partly see-through cover (the fine plants). The render stores, per pixel, the nearest fish with all cover taken away
and the share of its light that gets through the cover (truth/NNNN.npz: front, visibility; fish_maps() below reads
them per fish). The masks here are derived from it with two thresholds, info.visible_at (0.4) and info.ignore_at (0.1):
  segmentation         pixels of the fish with visibility >= visible_at
  ignore_segmentation  pixels with ignore_at <= visibility < visible_at: leave out of the loss
  visibility_mean      the fish's summed visibility over its amodal area
Other thresholds: export again with SYNTH_VISIBLE_AT / SYNTH_IGNORE_AT set, or work from fish_maps().
For models that see several frames: images are listed in frame order with consecutive frame_index, so any run of them
is a window; track ids are those of the simulated fish and never change, through full occlusion and through leaving
and re-entering the picture. A fish in the picture with no visible pixel has no annotation (as the labelling rules
say) but is listed in the top-level "hidden" with its amodal mask and centre of mass.
Because a fish that is wholly hidden or outside the picture has no annotation, the same record is also given for
EVERY fish in EVERY frame in the top-level list "centres_of_mass" [{image_id, track_id, ...}], and in mot/com.txt:
  frame, id, u, v, X, Y, Z, depth, visible (2 visible, 1 occluded, 0 out of frame)   (MOT's gt.txt has no room for it)
  depth_m        how far under the surface the fish's middle is
  unscored       true if the visible part is smaller than the labelling rules score (16 px at 3840 wide, scaled)
  attributes     {look, sex, standard_length_mm, girth [width, depth factors]; with a cast also individual_id, appearance}
A fish with no visible pixel in a frame has no annotation in it (rule: "a fully hidden animal has no box and no
mask"). The mask is the fish as rendered: body and all fins, including the clear parts of the fins.

Motion and body coordinates (sequences rendered with the canonical pass, truth/NNNN.canon.npz; see render.py):
export also writes SEQ/flow/00000.npz ... , one per frame, named by each image's "flow_file":
  fish      uint8 (h, w): track id of the fish whose surface is first on the sight line (plants taken away), 0 none
  body      float16 (h, w, 3): that surface point's place on the resting fish, each axis 0..1 over info.flow.centre_m
            -+ info.flow.half_m metres of the unscaled model (x from the snout at 0 back to the tail, y across, z up:
            metres = centre_m + (body - 0.5) * 2 * half_m); 0 where fish is 0
  forward   float16 (h, w, 2): [dx, dy] in pixels to where the same point of the same fish is seen in the NEXT frame;
            NaN where there is no fish, or the point is not seen there (hidden, turned away, out of the picture)
  backward  the same toward the PREVIOUS frame. The first frame has no backward, the last no forward (all NaN).
Found by matching body coordinates within each fish between the two frames (flow_between() below); needs scipy.

Frame files: annotations refer to SEQ/frames/00000.jpg ... (made by post.py), frame_index from 0.
"""
import json
import os
import subprocess
import sys
import warnings

import cv2
import numpy as np

MIN_SCORED_PX_AT_3840 = 16


# ------------------------------------------------------------------------------------------------ COCO RLE

# Thresholds on the share of a fish's light that reaches the camera at a pixel (dataset parameters, not baked into
# the renders: set SYNTH_VISIBLE_AT / SYNTH_IGNORE_AT and export again, or use fish_maps() and choose your own).
VEIL_PX_AT_1920 = 5       # the visibility is averaged over this many pixels (at 1920 wide) within a fish before thresholds
VISIBLE_AT = float(os.environ.get("SYNTH_VISIBLE_AT", 0.4))     # at or above: the pixel is that fish, seen
IGNORE_AT = float(os.environ.get("SYNTH_IGNORE_AT", 0.1))       # between this and VISIBLE_AT: ignore in the loss; below: not fish


def fish_maps(seq, frame_index, track_id):
    """The per-pixel ground truth of one fish in one frame, straight from the render:
    amodal (bool: its whole outline as if nothing were in front), visibility (float 0..1: the share of its light that
    reaches the camera; 0 where another fish or something solid is in front), fin (bool: fin membrane, not body)."""
    with open(os.path.join(seq, "sequence.json")) as fh:
        meta = json.load(fh)
    z = np.load(os.path.join(seq, "truth", f"{frame_index + meta['frame_start']:04d}.npz"))
    amodal = (z["amodal"] >> np.uint64(track_id - 1)) & np.uint64(1) > 0
    mine = z["front"] == track_id
    return amodal | mine, np.where(mine, z["visibility"].astype(np.float32) / 255, 0), z["front_fin"] & mine


def com_symbol(img, x, y, size=15.0, opacity=1.0):
    """Draw the centre-of-mass mark at the sub-pixel point (x, y): a circle in four quadrants, two opposite ones dark
    and two light, with a thin dark outline. Drawn four times oversize and averaged down, so it is smooth-edged."""
    r = size / 2
    x0, y0 = int(np.floor(x - r - 2)), int(np.floor(y - r - 2))
    n = int(np.ceil(size)) + 5
    ss = 4
    g = (np.arange(n * ss) + 0.5) / ss
    dx, dy = np.meshgrid(g + x0 - x, g + y0 - y)
    rr = np.hypot(dx, dy)
    inside = rr <= r
    light = (dx * dy) < 0
    col = np.where(light, 245.0, 25.0)
    col = np.where(rr > r - 1.1, 25.0, col)                    # the outline
    cross = (np.abs(dx) < 0.35) | (np.abs(dy) < 0.35)
    col = np.where(cross & inside, 25.0, col)
    al = inside.astype(np.float32).reshape(n, ss, n, ss).mean(axis=(1, 3)) * opacity
    cl = (col * inside).reshape(n, ss, n, ss).sum(axis=(1, 3)) / np.maximum(inside.reshape(n, ss, n, ss).sum(axis=(1, 3)), 1)
    h, w = img.shape[:2]
    ya, yb, xa, xb = max(y0, 0), min(y0 + n, h), max(x0, 0), min(x0 + n, w)
    if ya >= yb or xa >= xb:
        return
    al, cl = al[ya - y0:yb - y0, xa - x0:xb - x0, None], cl[ya - y0:yb - y0, xa - x0:xb - x0, None]
    img[ya:yb, xa:xb] = (img[ya:yb, xa:xb] * (1 - al) + cl * al + 0.5).astype(img.dtype)


def tidy(mask, whole, min_share=0.01, one=False):
    """A mask without specks: holes smaller than min_share of `whole` (the fish's amodal area) are filled and loose
    bits smaller than that are dropped (stray scales, single pixels seen between needles). With `one`, only the
    largest piece is kept and every hole is filled: an amodal outline is one region."""
    m8 = mask.astype(np.uint8)
    if not m8.any():
        return mask
    lim = max(6, min_share * whole)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m8, connectivity=8)
    if n > 2:
        keep = [i for i in range(1, n) if st[i, 4] >= lim] if not one else []
        if not keep:
            keep = [1 + int(np.argmax(st[1:, 4]))]
        m8 = np.isin(lab, keep).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(1 - m8, connectivity=4)
    if n > 2:
        border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
        fill = [i for i in range(1, n) if i not in border and (one or st[i, 4] < lim)]
        if fill:
            m8[np.isin(lab, fill)] = 1
    return m8 > 0


def veil(share, mine, px):
    """The visibility smoothed over about px pixels within the fish: under fine needles the raw value flickers from
    pixel to pixel; what matters for a label is how veiled that part of the fish is."""
    if px <= 1:
        return share
    k = (int(px) | 1, int(px) | 1)
    num = cv2.blur(np.where(mine, share, 0).astype(np.float32), k)
    den = cv2.blur(mine.astype(np.float32), k)
    return np.where(mine, num / np.maximum(den, 1e-6), 0)


def rle_encode(mask):
    """Binary (H, W) mask -> COCO compressed RLE {"size": [h, w], "counts": str}, as pycocotools writes it."""
    h, w = mask.shape
    flat = np.asarray(mask, np.uint8).ravel(order="F")
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    runs = np.diff(np.concatenate([[0], change, [flat.size]]))
    if flat.size and flat[0]:
        runs = np.concatenate([[0], runs])                    # counts always begin with a run of zeros
    out = []
    for i, x in enumerate(runs.tolist()):
        if i > 2:
            x -= int(runs[i - 2])
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = (x != -1) if (c & 0x10) else (x != 0)
            if more:
                c |= 0x20
            out.append(chr(c + 48))
    return {"size": [int(h), int(w)], "counts": "".join(out)}


def rle_decode(seg):
    h, w = seg["size"]
    s = seg["counts"]
    runs, p = [], 0
    while p < len(s):
        x, k, more = 0, 0, True
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(runs) > 2:
            x += runs[-2]
        runs.append(x)
    flat = np.zeros(h * w, np.uint8)
    pos, val = 0, 0
    for r in runs:
        if val:
            flat[pos:pos + r] = 1
        pos += r
        val ^= 1
    return flat.reshape((h, w), order="F").astype(bool)


def describe(mask):
    """(RLE, bbox [x, y, w, h], area, centroid [x, y]) of a binary mask, as pycocotools would give."""
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    return (rle_encode(mask), [float(x0), float(y0), float(x1 - x0 + 1), float(y1 - y0 + 1)], int(xs.size),
            [round(float(xs.mean()) + 0.5, 2), round(float(ys.mean()) + 0.5, 2)])


# ------------------------------------------------------------------------------------------------ export

def load(seq):
    with open(os.path.join(seq, "sequence.json")) as fh:
        meta = json.load(fh)
    files = sorted(f for f in os.listdir(os.path.join(seq, "truth")) if f.endswith(".npz") and not f.endswith((".com.npz", ".canon.npz", ".tmp.npz")) and not f.startswith("."))
    return meta, files


def export(seq):
    meta, files = load(seq)
    names = None
    images, anns = [], []
    mot, coms, com_mot, hidden = [], [], [], []
    # Away from the repository (the render server has only copies of the scripts and no git) the code's version is
    # handed over as SYNTH_GIT_COMMIT, written by whoever copied the scripts there.
    here = os.path.dirname(os.path.abspath(__file__))
    commit, dirty = os.environ.get("SYNTH_GIT_COMMIT", ""), False
    if not commit and os.path.isfile(os.path.join(here, "VERSION")):          # a copy made by batch/push.sh
        commit = open(os.path.join(here, "VERSION")).read().strip()
    if not commit:
        try:
            commit = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "HEAD"],
                                    capture_output=True, text=True).stdout.strip()
            dirty = bool(subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "status", "--porcelain"],
                                        capture_output=True, text=True).stdout.strip())
        except FileNotFoundError:
            commit = "unknown"
    for fi, fn in enumerate(files):
        z = np.load(os.path.join(seq, "truth", fn))
        vis, amo, kp, p3 = z["visible"], z["amodal"], z["keypoints"], z["points3d"]
        finpx = z["visible_fin"] if "visible_fin" in z.files else None
        graded = "visibility" in z.files                    # truth with the continuous visibility (see render.py)
        if graded:
            front, share = z["front"], z["visibility"].astype(np.float32) / 255
            sm = max(1, int(round(VEIL_PX_AT_1920 * front.shape[1] / 1920)))
            for fm in meta["fish"]:                           # per fish: smooth the veil, then threshold
                mine = front == fm["track_id"]
                if mine.any():
                    share = np.where(mine, veil(share, mine, sm), share)
            vis = np.where(share >= VISIBLE_AT, front, 0).astype(np.uint8)
            finpx = z["front_fin"]
        h, w = vis.shape
        names = [str(s) for s in z["keypoint_names"]]
        frame = int(z["frame"])
        index = frame - meta["frame_start"]
        images.append({"id": index + 1, "file_name": f"frames/{index:05d}.jpg", "frame_index": index,
                       "time_s": round(float(z["time"]), 4), "width": int(w), "height": int(h)})
        min_px = MIN_SCORED_PX_AT_3840 * w / 3840
        cmp_ = os.path.join(seq, "truth", fn.replace(".npz", ".com.npz"))
        com_of = {}
        if os.path.exists(cmp_):
            zc = np.load(cmp_)
            for fm in meta["fish"]:
                k = fm["track_id"]
                x, y = (float(v) for v in zc["com_px"][k - 1])
                xi, yi = int(np.floor(x)), int(np.floor(y))
                if not (0 <= xi < w and 0 <= yi < h):
                    state = "out_of_frame"
                else:
                    near = vis[max(yi - 1, 0):yi + 2, max(xi - 1, 0):xi + 2]
                    state = "visible" if (near == k).any() else "occluded_fish" if vis[yi, xi] > 0 else "occluded_scene"
                rec = {"world_m": [round(float(v), 5) for v in zc["com"][k - 1]], "image": [round(x, 2), round(y, 2)],
                       "depth_m": round(-float(zc["com"][k - 1][2]), 5), "visibility": state,
                       "method": "volume" if zc["com_method"][k - 1] else "area"}
                com_of[k] = rec
                coms.append({"image_id": index + 1, "track_id": k, **rec})
                com_mot.append(f"{index + 1},{k},{x:.2f},{y:.2f},{rec['world_m'][0]:.5f},{rec['world_m'][1]:.5f},{rec['world_m'][2]:.5f},"
                               f"{rec['depth_m']:.5f},{2 if state == 'visible' else 0 if state == 'out_of_frame' else 1}")
        for fm in meta["fish"]:
            k = fm["track_id"]
            a = (amo >> np.uint64(k - 1)) & np.uint64(1) > 0
            if graded:
                a = a | (front == k)
            a = tidy(a | (vis == k), 0, one=True) if (a.any() or (vis == k).any()) else a
            m = tidy((vis == k) & a, int(a.sum()))
            if not m.any():
                if a.any():                                   # wholly hidden but in the picture: kept for trackers
                    arle, abbox, aarea, _ = describe(a)
                    hidden.append({"image_id": index + 1, "track_id": k, "category_id": 1, "amodal_segmentation": arle,
                                   "amodal_bbox": abbox, "amodal_area": aarea, "visibility_mean": 0.0,
                                   "centre_of_mass": com_of.get(k)})
                    if graded:
                        hidden[-1]["visibility_mean"] = round(float(share[front == k].sum()) / max(aarea, 1), 4)
                continue
            rle, bbox, area, cen = describe(m)
            arle, abbox, aarea, _ = describe(a)
            kps = []
            for (x, y) in kp[k - 1]:
                xi, yi = int(np.floor(x)), int(np.floor(y))
                inside = 0 <= xi < w and 0 <= yi < h
                v = 0 if not inside else 2 if m[max(yi - 1, 0):yi + 2, max(xi - 1, 0):xi + 2].any() else 1
                kps += [round(float(x), 2), round(float(y), 2), v]
            trunc = bool(a[0].any() or a[-1].any() or a[:, 0].any() or a[:, -1].any())
            anns.append({"id": len(anns) + 1, "image_id": index + 1, "category_id": 1, "track_id": k, "bbox": bbox,
                         "segmentation": rle, "area": area, "centroid": cen, "score": 1.0, "source": "synthetic",
                         "iscrowd": 0, "amodal_segmentation": arle, "amodal_bbox": abbox, "amodal_area": aarea,
                         "occlusion": round(1 - area / max(aarea, 1), 4), "truncated": trunc,
                         "keypoints": kps, "num_keypoints": sum(1 for v in kps[2::3] if v > 0),
                         "depth_m": round(-float(p3[k - 1, names.index("mid"), 2]), 4),
                         "unscored": bool(max(bbox[2], bbox[3]) < min_px),
                         "attributes": {"look": fm["look"], "sex": fm["sex"], "standard_length_mm": round(fm["standard_length_mm"], 2),
                                        "girth": [round(float(g), 4) for g in fm.get("girth", (1.0, 1.0))],
                                        # fish drawn from a cast (generate.py --cast-seed): who it is, in any sequence
                                        # of that cast, and what sets its look apart
                                        **({"individual_id": fm["individual_id"], "appearance": fm["appearance"]}
                                           if "individual_id" in fm else {})}})
            if k in com_of:
                anns[-1]["centre_of_mass"] = com_of[k]
            if graded:
                mine = front == k
                ig = mine & (share >= IGNORE_AT) & (share < VISIBLE_AT)
                anns[-1]["visibility_mean"] = round(float(share[mine].sum()) / max(aarea, 1), 4)
                anns[-1]["ignore_segmentation"] = describe(ig)[0] if ig.any() else None
            if finpx is not None:
                mb = m & ~finpx
                if mb.any():
                    brle, bbb, barea, _ = describe(mb)
                    anns[-1].update(body_segmentation=brle, body_bbox=bbb, body_area=barea)
                else:
                    anns[-1].update(body_segmentation=None, body_bbox=None, body_area=0)
            mot.append(f"{index + 1},{k},{bbox[0]:.0f},{bbox[1]:.0f},{bbox[2]:.0f},{bbox[3]:.0f},1,1,{area / max(aarea, 1):.3f}")
    data = {"info": {"clip": meta["name"], "source": "synthetic (generate.py)", "git_commit": commit + ("-dirty" if dirty else ""),
                     "labels": "rendered ground truth: visible and amodal masks through the refracting surface",
                     "fps": meta["fps"], "seed": meta["seed"], "frames": len(images),
                     "visible_at": VISIBLE_AT, "ignore_at": IGNORE_AT},
            "categories": [{"id": 1, "name": "medaka", "keypoints": names, "skeleton": [[1, 2], [1, 3], [1, 4], [4, 5], [5, 6]]}],
            "images": images, "annotations": anns, "hidden": hidden, "centres_of_mass": coms}
    data["info"]["frame_start"] = meta["frame_start"]
    if os.environ.get("SYNTH_NO_FLOW") != "1":
        flows, half = export_flow(seq, meta, images)
        for im in images:
            if im["id"] in flows:
                im["flow_file"] = flows[im["id"]]
        if flows:
            data["info"]["flow"] = {"frames": len(flows), **half, "keys": ["fish", "body", "forward", "backward"],
                                    "note": "per-pixel motion and body coordinates of the first fish surface; see labels.py"}
    with open(os.path.join(seq, "labels.json"), "w") as fh:
        json.dump(data, fh)
    os.makedirs(os.path.join(seq, "mot"), exist_ok=True)
    with open(os.path.join(seq, "mot", "gt.txt"), "w") as fh:
        fh.write("\n".join(mot) + "\n")
    if com_mot:
        with open(os.path.join(seq, "mot", "com.txt"), "w") as fh:
            fh.write("\n".join(com_mot) + "\n")
    with open(os.path.join(seq, "mot", "seqinfo.ini"), "w") as fh:
        fh.write(f"[Sequence]\nname={meta['name']}\nimDir=frames\nframeRate={meta['fps']}\nseqLength={len(images)}\n"
                 f"imWidth={images[0]['width']}\nimHeight={images[0]['height']}\nimExt=.jpg\n")
    print(f"labels: {len(images)} frames, {len(anns)} annotations, {len({a['track_id'] for a in anns})} tracks"
          f"{', motion for ' + str(data['info']['flow']['frames']) + ' frames' if 'flow' in data['info'] else ''} -> {seq}/labels.json")
    return data


# ------------------------------------------------------------------------------------------------ motion

def flow_between(fish0, body0, fish1, body1, k=4, tol_steps=1.5, half=None):
    """For each fish pixel of frame 0: the pixel offset [dx, dy] to the same body point of the same fish in frame 1.

    Per fish, the body coordinates seen in frame 1 are put in a k-d tree; each frame-0 pixel takes its k nearest
    there and a local linear fit from body coordinate to pixel gives a sub-pixel place. A pixel whose nearest
    neighbour is further than tol_steps of that fish's own pixel spacing (in body coordinates) has no match: NaN."""
    from scipy.spatial import cKDTree
    h, w = fish0.shape
    fl = np.full((h, w, 2), np.nan, np.float32)
    for fid in np.unique(fish0):
        if fid == 0:
            continue
        y0, x0 = np.nonzero(fish0 == fid)
        y1, x1 = np.nonzero(fish1 == fid)
        if len(y1) < max(k, 8):
            continue
        c0, c1 = body0[y0, x0].astype(np.float64), body1[y1, x1].astype(np.float64)
        if half is not None:                                  # match in metres on the fish, not in the axes' own 0..1
            c0, c1 = c0 * (2 * np.asarray(half)), c1 * (2 * np.asarray(half))
        tree = cKDTree(c1)
        step = float(np.median(tree.query(c1, k=2)[0][:, 1]))        # body-coordinate distance of one pixel step
        if not step > 0:
            continue
        d, i = tree.query(c0, k=k)
        p1 = np.stack([x1, y1], -1).astype(np.float64)[i]              # (n, k, 2)
        wgt = 1.0 / (d + 0.05 * step) ** 2
        wgt /= wgt.sum(1, keepdims=True)
        pm, cm = (wgt[..., None] * p1).sum(1), (wgt[..., None] * c1[i]).sum(1)
        dc, dp = c1[i] - cm[:, None], p1 - pm[:, None]
        A = np.einsum("nk,nki,nkj->nij", wgt, dc, dc) + (0.3 * step) ** 2 * np.eye(3)
        B = np.einsum("nk,nki,nkj->nij", wgt, dc, dp)
        est = pm + np.einsum("ni,nij->nj", c0 - cm, np.linalg.solve(A, B))
        est[d[:, 0] >= tol_steps * step] = np.nan
        fl[y0, x0] = est - np.stack([x0, y0], -1)
    return fl


def canon_of(seq, frame):
    """(fish ids, body coordinates as float32) of a frame, or None if it was rendered without the canonical pass."""
    pc = os.path.join(seq, "truth", f"{frame:04d}.canon.npz")
    pt = os.path.join(seq, "truth", f"{frame:04d}.npz")
    if not (os.path.exists(pc) and os.path.exists(pt)):
        return None
    with np.load(pt) as z, np.load(pc) as c:
        can = c["canon"]
        can = can.astype(np.float32) / float(c["canon_max"]) if "canon_max" in c.files else can.astype(np.float32)
        half = np.broadcast_to(np.asarray(c["half"], np.float32), (3,))
        centre = np.asarray(c["centre"], np.float32) if "centre" in c.files else np.zeros(3, np.float32)
        return z["front"], can, {"centre_m": [float(v) for v in centre], "half_m": [float(v) for v in half]}


def export_flow(seq, meta, images):
    """Write SEQ/flow/NNNNN.npz for every frame that has the canonical pass; returns {image id: file name}, half."""
    out, half = {}, None
    f0 = meta["frame_start"]
    cur = canon_of(seq, images[0]["frame_index"] + f0) if images else None
    back = None
    for n, im in enumerate(images):
        nxt = canon_of(seq, images[n + 1]["frame_index"] + f0) if n + 1 < len(images) else None
        if cur is not None:
            fish, body, half = cur
            os.makedirs(os.path.join(seq, "flow"), exist_ok=True)
            nan = np.full(fish.shape + (2,), np.nan, np.float16)
            consecutive = nxt is not None and images[n + 1]["frame_index"] == im["frame_index"] + 1
            fwd = flow_between(fish, body, nxt[0], nxt[1], half=half["half_m"]).astype(np.float16) if consecutive else nan
            name = f"flow/{im['frame_index']:05d}.npz"
            tmp = os.path.join(seq, "flow", f".tmp_{im['frame_index']:05d}.npz")
            np.savez_compressed(tmp, fish=fish, body=body.astype(np.float16), forward=fwd, backward=back if back is not None else nan)
            os.replace(tmp, os.path.join(seq, name))
            out[im["id"]] = name
            back = flow_between(nxt[0], nxt[1], fish, body, half=half["half_m"]).astype(np.float16) if consecutive else None
        else:
            back = None
        cur = nxt
    return out, half


def check_flow(seq, data, every=5):
    """Numbers on the motion labels, from every `every`-th frame pair: do they agree with masks and key points?"""
    res = {"iou": [], "kp": [], "valid": [], "valid_fin": [], "valid_body": [], "outlier": []}
    by = {}
    for a in data["annotations"]:
        by.setdefault(a["image_id"], {})[a["track_id"]] = a
    ims = data["images"]
    for n in range(0, len(ims) - 1, every):
        a_, b_ = ims[n], ims[n + 1]
        if not (a_.get("flow_file") and b_.get("flow_file")):
            continue
        with np.load(os.path.join(seq, a_["flow_file"])) as z0, np.load(os.path.join(seq, b_["flow_file"])) as z1:
            fish0, fl, fish1 = z0["fish"], z0["forward"].astype(np.float32), z1["fish"]
        with np.load(os.path.join(seq, "truth", f"{a_['frame_index'] + data['info'].get('frame_start', 1):04d}.npz")) as zt:
            fin0 = zt["front_fin"] if "front_fin" in zt.files else np.zeros(fish0.shape, bool)
        ok = ~np.isnan(fl[..., 0])
        h, w = fish0.shape
        for fid in np.unique(fish0):
            if fid == 0:
                continue
            m = fish0 == fid
            m1 = fish1 == fid
            if m.sum() < 200 or m1.sum() < 200:
                continue
            res["valid"].append(float(ok[m].mean()))
            if (m & fin0).sum() > 50:
                res["valid_fin"].append(float(ok[m & fin0].mean()))
            if (m & ~fin0).sum() > 50:
                res["valid_body"].append(float(ok[m & ~fin0].mean()))
            edge = m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any() or m1[0].any() or m1[-1].any() or m1[:, 0].any() or m1[:, -1].any()
            ys, xs = np.nonzero(m & ok)
            if len(ys) > 100 and not edge:                    # the mask carried along its motion against the next mask
                x2, y2 = np.rint(xs + fl[ys, xs, 0]).astype(int), np.rint(ys + fl[ys, xs, 1]).astype(int)
                inb = (x2 >= 0) & (x2 < w) & (y2 >= 0) & (y2 < h)
                wm = np.zeros((h, w), np.uint8)
                wm[y2[inb], x2[inb]] = 1
                wm = cv2.morphologyEx(wm, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
                res["iou"].append(float((wm & m1).sum() / max(1, (wm | m1).sum())))
            body = m & ok & ~fin0                               # outliers: body pixels over 1 px from their 5 x 5 median
            if body.sum() > 100:
                x0, x1_, y0, y1_ = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
                sub = np.where(body[y0:y1_, x0:x1_, None], fl[y0:y1_, x0:x1_], np.nan)
                pad = np.pad(sub, ((2, 2), (2, 2), (0, 0)), constant_values=np.nan)
                win = np.stack([pad[dy:dy + sub.shape[0], dx:dx + sub.shape[1]] for dy in range(5) for dx in range(5)], 0)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    med = np.nanmedian(win, axis=0)
                dev = np.linalg.norm(sub - med, axis=-1)
                res["outlier"].append(float((dev[body[y0:y1_, x0:x1_]] > 1.0).mean()))
            a0, a1 = by.get(a_["id"], {}).get(int(fid)), by.get(b_["id"], {}).get(int(fid))
            if a0 and a1:                                     # key points seen in both frames: flow under them against their own move
                k0, k1 = np.array(a0["keypoints"]).reshape(-1, 3), np.array(a1["keypoints"]).reshape(-1, 3)
                for (xa, ya, va), (xb, yb, vb) in zip(k0, k1):
                    xi, yi = int(xa), int(ya)
                    if va == 2 and vb == 2 and 0 <= xi < w and 0 <= yi < h and m[yi, xi] and ok[yi, xi]:
                        res["kp"].append(float(np.hypot(fl[yi, xi, 0] - (xb - xa), fl[yi, xi, 1] - (yb - ya))))
    def stat(v, f=np.median):
        return round(float(f(v)), 4) if len(v) else None
    return {"flow_frame_pairs_tested": len(range(0, len(ims) - 1, every)), "flow_fish_tested": len(res["valid"]),
            "flow_valid_share_of_fish_pixels": stat(res["valid"], np.mean), "flow_valid_share_fin": stat(res["valid_fin"], np.mean),
            "flow_valid_share_body": stat(res["valid_body"], np.mean),
            "flow_warped_mask_iou_median": stat(res["iou"]), "flow_warped_mask_iou_p05": stat(res["iou"], lambda v: np.percentile(v, 5)),
            "flow_vs_keypoint_px_median": stat(res["kp"]), "flow_vs_keypoint_px_p95": stat(res["kp"], lambda v: np.percentile(v, 95)),
            "flow_keypoints_tested": len(res["kp"]),
            "flow_body_outliers_over_1px_share": stat(res["outlier"], np.mean)}


# ------------------------------------------------------------------------------------------------ overlay

def colour(k):
    hsv = np.uint8([[[(k * 47) % 180, 230, 255]]])
    return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def picture(seq, im):
    """The frame a label belongs to: the post-processed frame if it exists, else the plain render."""
    p = os.path.join(seq, im["file_name"])
    if os.path.exists(p):
        return cv2.imread(p)
    meta, _ = load(seq)
    return cv2.imread(os.path.join(seq, "render", f"{im['frame_index'] + meta['frame_start']:04d}.png"))


def overlay(seq, every=1):
    with open(os.path.join(seq, "labels.json")) as fh:
        data = json.load(fh)
    by = {}
    for a in data["annotations"]:
        by.setdefault(a["image_id"], []).append(a)
    out = os.path.join(seq, "overlay")
    os.makedirs(out, exist_ok=True)
    sk = data["categories"][0]["skeleton"]
    for im in data["images"][::every]:
        img = picture(seq, im)
        if img is None:
            continue
        if img.shape[1] != im["width"]:
            img = cv2.resize(img, (im["width"], im["height"]))
        base = img.copy()
        for a in by.get(im["id"], []):
            c = colour(a["track_id"])
            m = rle_decode(a["segmentation"])
            am = rle_decode(a["amodal_segmentation"])
            img[m] = (0.65 * img[m] + 0.35 * np.array(c)).astype(np.uint8)
            cnt, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, cnt, -1, c, 1)
            cnt, _ = cv2.findContours(am.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, cnt, -1, (255, 255, 255), 1)
            x, y, w, h = (int(v) for v in a["bbox"])
            cv2.rectangle(img, (x, y), (x + w, y + h), c, 1)
            kp = np.array(a["keypoints"]).reshape(-1, 3)
            for i, j in sk:
                if kp[i - 1, 2] and kp[j - 1, 2]:
                    cv2.line(img, tuple(int(v) for v in kp[i - 1, :2]), tuple(int(v) for v in kp[j - 1, :2]), c, 1, cv2.LINE_AA)
            for px, py, v in kp:
                if v:
                    cv2.circle(img, (int(px), int(py)), 3, (0, 0, 255) if v == 2 else (160, 160, 160), -1, cv2.LINE_AA)
            if "centre_of_mass" in a:                         # the point to track
                com_symbol(img, a["centre_of_mass"]["image"][0], a["centre_of_mass"]["image"][1])
            cv2.putText(img, f"{a['track_id']} {a['attributes']['look']} occ {a['occlusion']:.2f}", (x, max(y - 4, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(out, f"{im['frame_index']:05d}.jpg"), np.concatenate([base, img], axis=1) if every > 1 else img,
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
    if every == 1:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(data["info"]["fps"]), "-i", os.path.join(out, "%05d.jpg"),
                        "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", os.path.join(seq, "overlay.mp4")])
    print("overlay ->", out)


# ------------------------------------------------------------------------------------------------ check

def check(seq):
    """Do labels sit on the pixels? Three independent tests, printed and saved as SEQ/label_check.json.

    0. Centre of mass: its picture position must lie inside the fish's own visible mask whenever the fish is not
       occluded (under 2% hidden) and not cut by the frame; the share that do is reported.
    1. RLE round trip: decode(encode(mask)) == mask for every mask.
    2. Key points against masks: the analytically bent key points (snout, mid, tail base) must fall inside the
       rendered amodal mask of their own fish (they come from different code paths: bones + the refraction solver
       against the renderer's own bending at the surface mesh).
    3. Masks against the picture: fish are paler than the tub, so the picture's brightness inside the visible
       mask should exceed that in a ring just outside it. Reported as the share of fish for which it does, and
       as the shift (pixels) that best aligns mask edges with picture edges (should be ~0).
    """
    meta, files = load(seq)
    with open(os.path.join(seq, "labels.json")) as fh:
        data = json.load(fh)
    res = {"rle_ok": True, "kp_inside": [], "kp_total": 0, "contrast_ok": [], "shift": [], "com_in": [], "com_in_grace": [], "com_method": []}
    by = {}
    for a in data["annotations"]:
        by.setdefault(a["image_id"], []).append(a)
    names = data["categories"][0]["keypoints"]
    core = [names.index(n) for n in ("snout", "mid", "tail_base")]
    for im in data["images"]:
        z = np.load(os.path.join(seq, "truth", f"{im['frame_index'] + meta['frame_start']:04d}.npz"))
        img = picture(seq, im)
        grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) if img is not None else None
        if grey is not None and grey.shape[1] != im["width"]:
            grey = cv2.resize(grey, (im["width"], im["height"]))
        for a in by.get(im["id"], []):
            k = a["track_id"]
            m = rle_decode(a["segmentation"])
            res["rle_ok"] &= bool((rle_decode(rle_encode(m)) == m).all())
            am = rle_decode(a["amodal_segmentation"])
            kp = np.array(a["keypoints"]).reshape(-1, 3)
            grown = cv2.dilate(am.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0       # 2 px of grace
            for j in core:
                x, y, v = kp[j]
                if v:
                    res["kp_total"] += 1
                    res["kp_inside"].append(bool(grown[min(int(y), grown.shape[0] - 1), min(int(x), grown.shape[1] - 1)]))   # a point on the far edge rounds to the size
            n_c = cv2.connectedComponents(am.astype(np.uint8), connectivity=8)[0] - 1
            cnts, hier = cv2.findContours(am.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            n_h = int(sum(1 for q in range(len(cnts)) if hier[0][q][3] != -1)) if hier is not None else 0
            res.setdefault("amodal_bad", []).append(n_c != 1 or n_h != 0)
            cm = a.get("centre_of_mass")
            if cm:
                res["com_method"].append(cm["method"] == "volume")
                if a["occlusion"] < 0.02 and not a["truncated"] and cm["visibility"] != "out_of_frame":
                    cx_, cy_ = int(np.floor(cm["image"][0])), int(np.floor(cm["image"][1]))
                    res["com_in"].append(bool(m[cy_, cx_]))
                    res["com_in_grace"].append(bool(m[max(cy_ - 2, 0):cy_ + 3, max(cx_ - 2, 0):cx_ + 3].any()))
            if grey is not None and a["area"] > 400 and a["occlusion"] < 0.2:
                ring = (cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & ~(cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
                res["contrast_ok"].append(bool(grey[m].mean() > grey[ring].mean() + 4))
                # best shift: correlate the mask's edge with the picture's gradient magnitude
                x, y, w, h = (int(v) for v in a["bbox"])
                x0, y0, x1, y1 = max(x - 12, 0), max(y - 12, 0), min(x + w + 12, m.shape[1]), min(y + h + 12, m.shape[0])
                g = cv2.GaussianBlur(grey[y0:y1, x0:x1], (0, 0), 1.5)
                mm = cv2.GaussianBlur(m[y0:y1, x0:x1].astype(np.float32), (0, 0), 1.5)
                best, arg = -1e9, (0, 0)
                for dy in range(-4, 5):
                    for dx in range(-4, 5):
                        sh = np.roll(np.roll(mm, dy, 0), dx, 1)
                        sc = float(((g - g.mean()) * (sh - sh.mean())).sum())
                        if sc > best:
                            best, arg = sc, (dx, dy)
                res["shift"].append(arg)
    sh = np.array(res["shift"]) if res["shift"] else np.zeros((0, 2))
    summary = {"frames": len(data["images"]), "annotations": len(data["annotations"]), "rle_round_trip_ok": res["rle_ok"],
               "keypoints_inside_own_amodal_mask": float(np.mean(res["kp_inside"])) if res["kp_inside"] else None,
               "keypoints_tested": res["kp_total"],
               "centre_of_mass_inside_own_visible_mask_when_unoccluded": float(np.mean(res["com_in"])) if res["com_in"] else None,
               "centre_of_mass_within_2px_of_own_mask": float(np.mean(res["com_in_grace"])) if res["com_in_grace"] else None,
               "centre_of_mass_tested": len(res["com_in"]),
               "centre_of_mass_by_volume_share": float(np.mean(res["com_method"])) if res["com_method"] else None,
               "amodal_masks_not_one_region_without_holes": float(np.mean(res["amodal_bad"])) if res.get("amodal_bad") else None,
               "fish_brighter_than_surround": float(np.mean(res["contrast_ok"])) if res["contrast_ok"] else None,
               "mask_to_picture_shift_px_mean": [float(v) for v in sh.mean(0)] if len(sh) else None,
               "mask_to_picture_shift_px_abs_mean": [float(v) for v in np.abs(sh).mean(0)] if len(sh) else None,
               "fish_tested_for_shift": int(len(sh))}
    if any(im.get("flow_file") for im in data["images"]):
        summary.update(check_flow(seq, data))
    with open(os.path.join(seq, "label_check.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    cmd, seq = sys.argv[1], sys.argv[2].rstrip("/")
    if cmd == "export":
        export(seq)
    elif cmd == "overlay":
        overlay(seq, every=int(sys.argv[3]) if len(sys.argv) > 3 else 1)
    elif cmd == "check":
        check(seq)
    else:
        raise SystemExit(__doc__)
