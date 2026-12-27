#!/usr/bin/env python3
"""Hold a fish-free render of the matched tub against the photograph it was built from, and tune it.

    python real/match.py diff SEQ [--frame N]     # difference picture, SSIM, colour and local-contrast numbers
    python real/match.py gain SEQ [--frame N]     # update gain.hdr and calib.json in the matched folder

SEQ is a sequence made with `--backdrop matched --no-fish --still`. Both commands read SEQ/render/NNNN.png (the
render before the post step) and the photograph named in the matched folder's fit.json.

gain: the scene's own light falls on colours that already hold the photograph's light. What that does at large scale
is measured here and taken out: per colour channel, (photograph - its veil) / (render - its veil), smoothed over
about a fortieth of the picture's width, is multiplied into gain.hdr, which the materials multiply their colours by.
The veil (sky mirrored by the water) is compared separately, and the strength of the mirrored sky is corrected
(calib.json: sky_gain). Run generate -> render -> gain two or three times; `diff` says when it has settled.

diff: writes SEQ/match_diff.jpg (photograph | render | difference x4 about mid grey) and SEQ/match.json:
SSIM (luma, 11 px Gaussian window at 1920), mean and percentiles of the absolute difference, CIELAB means, and the
statistics that say whether the picture is washed out the same way: per 32 px block, the darkest 3% (raised
blacks), the standard deviation (local contrast) and the spread between its 5th and 95th percentile.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_plate as F  # noqa: E402


def load(seq, frame):
    with open(os.path.join(seq, "sequence.json")) as fh:
        meta = json.load(fh)
    d = meta["scene_params"]["matched_dir"]
    with open(os.path.join(d, "fit.json")) as fh:
        fit = json.load(fh)
    names = sorted(os.listdir(os.path.join(seq, "render")))
    name = f"{frame:04d}.png" if frame else names[0]
    r = cv2.imread(os.path.join(seq, "render", name))
    p = cv2.resize(cv2.imread(fit["plate"]), (r.shape[1], r.shape[0]), interpolation=cv2.INTER_AREA)
    return meta, d, p, r


def veil_small(lin):
    """fit_plate.veil works at the photograph's size; bring any picture to that size first."""
    big = cv2.resize(lin, (3840, 2160), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(F.veil(big), (lin.shape[1], lin.shape[0]), interpolation=cv2.INTER_AREA)


def ssim(a, b):
    a, b = a.astype(np.float32), b.astype(np.float32)
    g = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)      # noqa: E731
    ma, mb = g(a), g(b)
    va, vb, cab = g(a * a) - ma * ma, g(b * b) - mb * mb, g(a * b) - ma * mb
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    s = ((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
    return float(s.mean()), s


def blocks(gray, b=32):
    h, w = gray.shape
    x = gray[:h // b * b, :w // b * b].reshape(h // b, b, w // b, b).transpose(0, 2, 1, 3).reshape(h // b, w // b, -1).astype(np.float32)
    return {"dark3": np.percentile(x, 3, axis=2), "std": x.std(axis=2), "spread": np.percentile(x, 95, axis=2) - np.percentile(x, 5, axis=2)}


def pct(a):
    return [round(float(np.percentile(a, q)), 2) for q in (10, 50, 90)]


def diff_cmd(seq, frame):
    meta, d, p, r = load(seq, frame)
    gp, gr = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY), cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)
    s, smap = ssim(gp, gr)
    # the same with fine detail set aside (the photograph is a median over time and a little soft; the render is not)
    s4, _ = ssim(cv2.resize(gp, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), cv2.resize(gr, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA))
    ad = np.abs(p.astype(np.float32) - r.astype(np.float32))
    lp, lr = cv2.cvtColor(p, cv2.COLOR_BGR2LAB).astype(np.float32), cv2.cvtColor(r, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab = lambda x: [round(float(x[..., 0].mean() * 100 / 255), 2), round(float(x[..., 1].mean() - 128), 2), round(float(x[..., 2].mean() - 128), 2)]      # noqa: E731
    bp, br = blocks(gp), blocks(gr)
    res = {"ssim": round(s, 4), "ssim_quarter_size": round(s4, 4),
           "abs_diff_8bit": {"mean": round(float(ad.mean()), 2), "p50": round(float(np.percentile(ad, 50)), 2), "p95": round(float(np.percentile(ad, 95)), 2)},
           "lab_mean": {"photograph": lab(lp), "render": lab(lr)},
           "delta_e_mean": round(float(np.sqrt((((lp - lr) * [100 / 255, 1, 1]) ** 2).sum(axis=2)).mean()), 2),
           "blocks_32px_p10_p50_p90": {k: {"photograph": pct(bp[k]), "render": pct(br[k]),
                                           "correlation": round(float(np.corrcoef(bp[k].ravel(), br[k].ravel())[0, 1]), 3)} for k in bp}}
    with open(os.path.join(seq, "match.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))
    dv = np.clip((r.astype(np.float32) - p.astype(np.float32)) * 4 + 128, 0, 255).astype(np.uint8)
    half = lambda x: cv2.resize(x, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)      # noqa: E731
    row = np.hstack([half(p), half(r), half(dv)])
    for k, t in enumerate(("photograph (fish-free median)", "matched 3D scene, rendered", "render - photograph, x4")):
        cv2.putText(row, t, (k * row.shape[1] // 3 + 12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(seq, "match_diff.jpg"), row, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(os.path.join(seq, "match_render.jpg"), r, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(os.path.join(seq, "match_diff.jpg"))


def gain_cmd(seq, frame):
    meta, d, p, r = load(seq, frame)
    lp, lr = F.to_lin(p), F.to_lin(r)
    vp, vr = veil_small(lp), veil_small(lr)
    # the mirrored sky: how much more veil the render has than the photograph
    k = float(np.median(vr.mean(axis=2)[40:-80:8, 40:-40:8] / np.maximum(vp.mean(axis=2)[40:-80:8, 40:-40:8], 1e-3)))
    calib_path = os.path.join(d, "calib.json")
    calib = json.load(open(calib_path)) if os.path.isfile(calib_path) else {"sky_gain": 1.0, "rounds": 0}
    used = meta["scene_params"].get("matched_sky_gain") or calib["sky_gain"]
    calib["sky_gain"] = float(np.clip(used / max(k, 0.05) ** 0.8, 0.05, 5.0))
    sig = lp.shape[1] / 40
    num = cv2.GaussianBlur(np.clip(lp - vp, 0, None), (0, 0), sig) + 0.004
    den = cv2.GaussianBlur(np.clip(lr - vr, 0, None), (0, 0), sig) + 0.004
    g = np.clip(num / den, 0.4, 2.5)
    g = cv2.resize(g, (480, 270), interpolation=cv2.INTER_AREA)
    path = os.path.join(d, meta["scene_params"].get("matched_gain") or "gain.hdr")
    if os.path.isfile(path) and calib["rounds"] > 0:
        g = g * cv2.imread(path, cv2.IMREAD_UNCHANGED)
    g = np.clip(g, 0.15, 4.0).astype(np.float32)
    cv2.imwrite(path, g)
    calib["rounds"] += 1
    calib["gain_mean_bgr"] = [float(v) for v in g.reshape(-1, 3).mean(axis=0)]
    with open(calib_path, "w") as fh:
        json.dump(calib, fh, indent=1)
    print(f"veil render/photograph {k:.2f} -> sky_gain {calib['sky_gain']:.3f}; gain mean (b, g, r) {calib['gain_mean_bgr']}, round {calib['rounds']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("diff", "gain"))
    ap.add_argument("seq")
    ap.add_argument("--frame", type=int, default=0)
    a = ap.parse_args()
    (diff_cmd if a.cmd == "diff" else gain_cmd)(a.seq, a.frame)
