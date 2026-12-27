#!/usr/bin/env python3
"""Read the fish-free photograph of the tub into the pieces the matched 3D scene is built from.

    python real/fit_plate.py [--plate data/study/background_2160.png] [--out data/study/matched]

The photograph (a median over time of the footage, so without fish or drifting specks) is taken apart by colour and
shape; scene/matched.py then puts each part at its own depth under the water and paints it with the
photograph, pixel for pixel, along the bent sight lines of the camera. Written to the output folder:

  albedo.png      the photograph with the milky veil taken out (what the things themselves look like)
  floor.png       the same with stems, pads and the blue edge painted over by their surroundings: what lies beneath
  depth.npy       metres below the water surface of the floor seen at each picture point (half size, float32):
                  tub floor, bowl rim, soil bed, fine relief from brightness
  mound.npy, rocks.png   each rock: its height above the soil as a mound over its own outline, and which rock is where
  cutouts.json    outlines of the things that stand above the floor, each point with its own depth: stems, lily pads,
                  the blue edge above the water
  plants.png      where the feathery plants are, as a density (0-255)
  sky.hdr         the veil turned back into the sky that the water surface must mirror to put it there
  fit.json        the numbers: camera assumed, bowl rim ellipses, counts, depths chosen
  check_*.jpg     pictures of each step for a person to look at

What is measured and what is assumed is said in fit.json under "assumed": a single fixed camera gives no depths, so
those come from the bowl's shape, from how wide the stems look (a stem of one thickness looks wider the nearer it is)
and from the sizes of fish of known length; see DEPTH.
"""
import argparse
import json
import math
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("SIMULATED_MEDAKA_DATA", os.path.join(ROOT, "data"))

# The camera the scene uses (scene/scene.py PARAMS): straight down from 125 mm above the water, 60 degrees wide.
CAM = dict(height=0.125, hfov_deg=60.0)
N_WATER = 1.333
# Depths below the surface, metres. Bowl rim and soil from the earlier fit of the bowl against fish of known length;
# the rest are plausible, not measured.
DEPTH = dict(tub_floor=0.34, rim=0.245, soil=0.273, pad=0.215, stem_deep=0.262, stem_shallow=0.035, edge_above=0.055,
             rock_height_per_width=0.36, relief_mm=1.3)


VEIL_BGR = (1.0, 0.96, 0.92)      # the veil's colour (blue, green, red): sky white, slightly blue


def to_lin(bgr8):
    x = bgr8.astype(np.float32) / 255
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def to_srgb8(lin):
    x = np.clip(lin, 0, 1)
    return (np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055) * 255 + 0.5).astype(np.uint8)


def veil(lin):
    """The light that lies over the whole picture: the sky mirrored in the surface and light scattered in the water.
    In each small block the darkest few percent of every colour channel is what the veil alone amounts to there
    (some crevice in the block is as good as black); blocks with no dark thing in them (pale wall, blue edge) are
    filled in from their neighbours."""
    H, W = lin.shape[:2]
    bw, bh = 96, 24                                         # wide and low: the veil is a band across the picture
    dark = lin.min(axis=2)                                  # the veil is near white: no channel can hold less than it
    blk = dark[:H // bh * bh, :W // bw * bw].reshape(H // bh, bh, W // bw, bw).transpose(0, 2, 1, 3).reshape(H // bh, W // bw, -1)
    p = np.percentile(blk, 3, axis=2).astype(np.float32)
    ok = p < min(3.0 * np.median(p), 0.14)
    ok[-int(0.07 * ok.shape[0]):] = False                   # the blue edge
    wgt = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), 2.0)
    v = cv2.GaussianBlur(p * ok, (0, 0), 2.0) / np.maximum(wgt, 1e-3)
    v = np.minimum(v, cv2.GaussianBlur(v, (0, 0), 6.0) * 1.6)
    v = cv2.resize(v, (W, H), interpolation=cv2.INTER_CUBIC)
    v = cv2.GaussianBlur(v, (0, 0), 14.0)
    v = v[..., None] * np.array(VEIL_BGR, np.float32)
    return np.clip(v - 0.004, 0, None)                      # leave a true black level


def rim_ellipses(hsv, centre):
    """The bowl rim's outer and inner outlines: along rays from a first guess of the centre, the long orange run."""
    orange = cv2.inRange(hsv, np.array([9, 170, 135]), np.array([17, 255, 255]))
    orange = cv2.morphologyEx(orange, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    H, W = orange.shape
    inner, outer = [], []
    for ang in np.radians(np.arange(-150, 150, 1.0)):       # not toward picture-left, where plants cover the rim
        dx, dy = math.cos(ang), math.sin(ang)
        r = np.arange(500, 2400)
        x, y = (centre[0] + r * dx).astype(int), (centre[1] + r * dy).astype(int)
        ok = (x >= 0) & (x < W) & (y >= 0) & (y < H - 130)
        if ok.sum() < 300:
            continue
        on = orange[y[ok], x[ok]] > 0
        rr = r[ok]
        # the longest run of orange along the ray
        edges = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(np.int8), [0]])))
        runs = [(edges[i], edges[i + 1]) for i in range(0, len(edges), 2)]
        if not runs:
            continue
        a, b = max(runs, key=lambda q: q[1] - q[0])
        if not (150 < b - a < 520) or b >= len(rr) - 3 or a < 3:      # cut by the frame, or broken up
            continue
        inner.append((centre[0] + rr[a] * dx, centre[1] + rr[a] * dy))
        outer.append((centre[0] + rr[b - 1] * dx, centre[1] + rr[b - 1] * dy))
    return [cv2.fitEllipse(np.float32(p)) for p in (inner, outer)], np.float32(inner), np.float32(outer), orange


def inside(ell, shape, scale=1.0):
    m = np.zeros(shape, np.uint8)
    (cx, cy), (a, b), th = ell
    cv2.ellipse(m, ((cx, cy), (a * scale, b * scale), th), 255, -1)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plate", default=os.path.join(DATA, "study", "background_2160.png"))
    ap.add_argument("--out", default=os.path.join(DATA, "study", "matched"))
    ap.add_argument("--parts", help="a second photograph of the same tub to find the parts on (rim, stems, pads, rocks, plants), "
                                    "brought into register with the first: the colour thresholds were set on the soft "
                                    "median photograph, and the grain of a sharp one breaks the parts up. Colours, veil and "
                                    "fine relief still come from --plate")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    bgr = cv2.imread(a.plate)
    H, W = bgr.shape[:2]
    lin = to_lin(bgr)

    def save(name, img, small=True):
        if small:
            img = cv2.resize(img, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(a.out, name), img, [cv2.IMWRITE_JPEG_QUALITY, 88])

    # --- the veil, and the picture without it
    V = veil(lin)
    alb = np.clip(lin - V, 0, 1)
    alb8 = to_srgb8(alb)
    cv2.imwrite(os.path.join(a.out, "albedo.png"), alb8)
    save("check_veil.jpg", to_srgb8(V * 3))
    parts_shift = None
    if a.parts:
        other = cv2.imread(a.parts)
        g = lambda im: cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (W // 2, H // 2), interpolation=cv2.INTER_AREA).astype(np.float32)
        warp = np.eye(2, 3, dtype=np.float32)
        _, warp = cv2.findTransformECC(g(bgr), g(other), warp, cv2.MOTION_AFFINE,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 9)
        warp[:, 2] *= 2
        parts_shift = [float(warp[0, 2]), float(warp[1, 2])]
        other = cv2.warpAffine(other, warp, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        lin_o = to_lin(other)
        alb = np.clip(lin_o - veil(lin_o), 0, 1)
    hsv = cv2.cvtColor(to_srgb8(alb), cv2.COLOR_BGR2HSV)

    # --- the blue edge above the water along the bottom
    blue = cv2.inRange(hsv, np.array([100, 50, 50]), np.array([135, 255, 255]))
    blue[: int(0.88 * H)] = 0
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
    top = np.where(blue.any(axis=0), blue.argmax(axis=0), H).astype(np.float32)
    top = cv2.medianBlur(np.minimum(top, H).astype(np.uint16)[None].repeat(3, 0), 5)[1].astype(np.float32)
    k = 301
    padded = np.pad(top, k // 2, mode="edge")
    top = np.median(np.lib.stride_tricks.sliding_window_view(padded, k), axis=1).astype(np.float32)
    top = cv2.GaussianBlur(top[None], (0, 0), 25)[0]
    edge = np.arange(H)[:, None] >= top[None] - 14          # with its soft upper border

    # --- the bowl
    (ell_in, ell_out), pin, pout, orange = rim_ellipses(hsv, (2250, 900))
    m_in, m_out = inside(ell_in, (H, W)), inside(ell_out, (H, W))
    chk = alb8.copy()
    cv2.ellipse(chk, ell_in, (255, 255, 0), 4)
    cv2.ellipse(chk, ell_out, (0, 255, 255), 4)
    for p in pin[::6]:
        cv2.circle(chk, (int(p[0]), int(p[1])), 6, (255, 0, 0), -1)
    for p in pout[::6]:
        cv2.circle(chk, (int(p[0]), int(p[1])), 6, (0, 0, 255), -1)

    # --- stems: yellow to brown, long and thin
    # (how much more yellow-and-bright than the surroundings within a stem's width: stems cross rocks of nearly their hue)
    yv = np.clip(alb[..., 2] + alb[..., 1] - 2.2 * alb[..., 0], 0, None)
    yv = cv2.GaussianBlur(yv, (0, 0), 2.0)
    hat = cv2.morphologyEx(yv, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (75, 75)))
    hue_ok = cv2.inRange(hsv, np.array([12, 70, 60]), np.array([36, 255, 255])) > 0
    thin = ((hat > 0.10) & hue_ok & ~edge).astype(np.uint8) * 255
    thin = cv2.morphologyEx(thin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    thin = cv2.morphologyEx(thin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    cs, _ = cv2.findContours(thin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    stems = np.zeros((H, W), np.uint8)
    for c in cs:
        area, per = cv2.contourArea(c), cv2.arcLength(c, True)
        hull = cv2.arcLength(cv2.convexHull(c), True)
        if per < 700 or area < 3000:
            continue
        mk = np.zeros((H, W), np.uint8)
        cv2.drawContours(mk, [c], -1, 255, -1)
        if np.median(hsv[..., 0][mk > 0]) < 16:               # orange: a highlight on the rim, not a stem
            continue
        if per / hull < 1.33 and area / (per / 2) < 70:        # long, smooth-edged, narrow
            cv2.drawContours(stems, [c], -1, 255, -1)
    # --- lily pads: big smooth green patches inside the bowl
    grn = cv2.inRange(hsv, np.array([30, 60, 60]), np.array([62, 255, 255]))
    core = cv2.morphologyEx(cv2.bitwise_and(grn, m_in), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(core)
    pads = np.zeros((H, W), np.uint8)
    for i in range(1, n):
        if st[i][4] > 30000:
            pads[lab == i] = 255
    pads = cv2.morphologyEx(pads, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)))
    cs, _ = cv2.findContours(pads, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(pads, cs, -1, 255, -1)                   # no holes
    pads = cv2.dilate(pads, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    # --- rocks: olive-yellow lumps on the soil (and the one orange shard)
    lump = cv2.inRange(hsv, np.array([17, 105, 88]), np.array([30, 255, 255]))
    lump |= cv2.inRange(hsv, np.array([11, 120, 212]), np.array([17, 190, 255]))            # the shard
    lump = cv2.bitwise_and(lump, inside(ell_in, (H, W), 0.97))
    lump[(cv2.dilate(stems, np.ones((9, 9), np.uint8)) > 0) | (pads > 0)] = 0
    lump = cv2.morphologyEx(lump, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    lump = cv2.morphologyEx(lump, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(lump)
    rocks = np.zeros((H, W), np.uint8)
    n_rocks = 0
    for i in range(1, n):
        if 7000 < st[i][4] < 400000:
            rocks[lab == i] = 255
            n_rocks += 1

    # --- feathery plants: green that is neither pad nor stem, as a density
    g2 = cv2.inRange(hsv, np.array([30, 45, 35]), np.array([78, 255, 255]))
    g2[(pads > 0) | edge] = 0
    plants = cv2.GaussianBlur(g2.astype(np.float32), (0, 0), 22)
    plants[m_in > 0] = 0            # none over the soil: a strand there would carry the soil's colours across a fish under it
    plants[plants < 60] = 0
    cv2.imwrite(os.path.join(a.out, "plants.png"), cv2.resize(np.clip(plants, 0, 255).astype(np.uint8), (W // 4, H // 4), interpolation=cv2.INTER_AREA))

    # --- what lies beneath stems, pads and the blue edge: painted in from around them
    hole = cv2.dilate(cv2.bitwise_or(stems, pads), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    hole[edge] = 255
    small = cv2.resize(alb8, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    hs = cv2.resize(hole, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
    filled = cv2.inpaint(small, hs, 7, cv2.INPAINT_TELEA)
    # the fill is smooth; give it the grain of the soil next to it so it does not read as a smear
    grain = small.astype(np.float32) - cv2.GaussianBlur(small.astype(np.float32), (0, 0), 6)
    src = np.roll(grain, (137, 211), axis=(0, 1))
    filled = np.clip(filled.astype(np.float32) + src * (hs[..., None] > 0) * 0.8, 0, 255).astype(np.uint8)
    filled = cv2.resize(filled, (W, H), interpolation=cv2.INTER_CUBIC)
    soft = cv2.GaussianBlur(hole.astype(np.float32) / 255, (0, 0), 4)[..., None]
    floor8 = (alb8 * (1 - soft) + filled * soft + 0.5).astype(np.uint8)
    cv2.imwrite(os.path.join(a.out, "floor.png"), floor8)

    # --- depth of the floor at each picture point (half size)
    w2, h2 = W // 2, H // 2
    f_px = (W / 2) / math.tan(math.radians(CAM["hfov_deg"]) / 2)
    mm_per_px = (CAM["height"] + DEPTH["soil"] / N_WATER) / f_px * 1000        # at the soil, full-size pixels
    D = np.full((H, W), DEPTH["tub_floor"], np.float32)
    D[m_out > 0] = DEPTH["rim"]
    # the rim is a rounded lip: a little lower toward both its edges
    d_rim = cv2.distanceTransform(cv2.bitwise_and(m_out, cv2.bitwise_not(m_in)), cv2.DIST_L2, 5)
    D += np.where((m_out > 0) & (m_in == 0), 0.006 * (1 - np.clip(d_rim / 90, 0, 1)) ** 2, 0).astype(np.float32)
    # inside: the wall slopes down from the rim's inner edge to the soil
    d_in = cv2.distanceTransform(m_in, cv2.DIST_L2, 5)
    slope = np.clip(d_in / 110, 0, 1)
    D[m_in > 0] = (DEPTH["rim"] + 0.006 + (DEPTH["soil"] - DEPTH["rim"] - 0.006) * slope ** 0.7)[m_in > 0]
    # rocks: a mound over each outline
    dr = cv2.distanceTransform(rocks, cv2.DIST_L2, 5)
    n, lab = cv2.connectedComponents(rocks)
    mound = np.zeros((H, W), np.float32)
    for i in range(1, n):
        sel = lab == i
        half = dr[sel].max()                                   # half the rock's width, pixels
        t = np.clip(dr[sel] / half, 0, 1)
        mound[sel] = np.sqrt(1 - (1 - t) ** 2) * (2 * half * mm_per_px * 1e-3) * DEPTH["rock_height_per_width"]
    mound = cv2.GaussianBlur(mound, (0, 0), 3)               # kept apart from the floor: each rock is its own mesh
    np.save(os.path.join(a.out, "mound.npy"), cv2.resize(mound, (W // 2, H // 2), interpolation=cv2.INTER_AREA))
    cv2.imwrite(os.path.join(a.out, "rocks.png"), cv2.resize(cv2.dilate(lab.astype(np.uint8), np.ones((9, 9), np.uint8)), (W // 2, H // 2), interpolation=cv2.INTER_NEAREST))
    # fine relief: what is brighter than its surroundings stands higher (grain tops catch the light, gaps are dark)
    lum = cv2.cvtColor(floor8, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hp = cv2.GaussianBlur(lum, (0, 0), 2.0) - cv2.GaussianBlur(lum, (0, 0), 14)
    hp = np.clip(hp / (cv2.GaussianBlur(np.abs(hp), (0, 0), 60) * 2 + 4), -1.5, 1.5)
    keep = cv2.GaussianBlur(((m_in > 0) & (hole == 0)).astype(np.float32), (0, 0), 6)
    D -= hp * keep * DEPTH["relief_mm"] * 1e-3
    D2 = cv2.resize(D, (w2, h2), interpolation=cv2.INTER_AREA)
    np.save(os.path.join(a.out, "depth.npy"), D2)
    dv = cv2.applyColorMap(np.clip((D2 - 0.22) / 0.13 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    cv2.imwrite(os.path.join(a.out, "check_depth.jpg"), dv)

    # --- stems' depths from how wide they look
    dt = cv2.distanceTransform(stems, cv2.DIST_L2, 5)
    ridge = (dt >= cv2.dilate(dt, np.ones((5, 5), np.uint8)) - 0.01) & (stems > 0)
    width = np.where(ridge, 2 * dt, 0).astype(np.float32)
    wsum = cv2.GaussianBlur(width, (0, 0), 70)
    wcnt = cv2.GaussianBlur(ridge.astype(np.float32), (0, 0), 70)
    wloc = wsum / np.maximum(wcnt, 1e-4)                       # local stem width, pixels
    w_deep = float(np.percentile(width[ridge], 12))            # the thinnest stretches are the deepest: at the crown
    stem_mm = w_deep * (CAM["height"] + DEPTH["stem_deep"] / N_WATER) / f_px * 1000
    app = stem_mm * 1e-3 * f_px / np.maximum(wloc, 1.0)        # apparent distance of each stretch
    stem_depth = np.clip((app - CAM["height"]) * N_WATER, DEPTH["stem_shallow"], DEPTH["stem_deep"]).astype(np.float32)

    def outlines(mask, depth_of, kind, air=False, eps=1.2, min_area=600):
        res = []
        cs, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is None:
            return res
        for i, c in enumerate(cs):
            if hier[0][i][3] != -1 or cv2.contourArea(c) < min_area:
                continue
            loops = [c]
            k = hier[0][i][2]
            while k != -1:
                if cv2.contourArea(cs[k]) > 150:
                    loops.append(cs[k])
                k = hier[0][k][0]
            out = []
            for lp in loops:
                lp = cv2.approxPolyDP(lp, eps, True)[:, 0].astype(float)
                if len(lp) < 3:
                    continue
                xi, yi = np.clip(lp[:, 0].astype(int), 0, W - 1), np.clip(lp[:, 1].astype(int), 0, H - 1)
                dep = depth_of(xi, yi)
                out.append([[float(x), float(y), float(d)] for (x, y), d in zip(lp, dep)])
            if out:
                res.append({"kind": kind, "air": air, "loops": out})
        return res

    cut = []
    cut += outlines(stems, lambda x, y: stem_depth[y, x], "stem")
    cut += outlines(pads, lambda x, y: np.full(len(x), DEPTH["pad"]), "pad")
    em = (edge * 255).astype(np.uint8)
    em = np.pad(em, ((0, 0), (0, 0)))
    cut += outlines(em, lambda x, y: np.full(len(x), -DEPTH["edge_above"]), "edge", air=True, eps=2.0)
    with open(os.path.join(a.out, "cutouts.json"), "w") as fh:
        json.dump(cut, fh)

    # --- the sky the surface must mirror to put the veil back: veil / mirror strength of water at that angle
    vs = cv2.resize(V, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
    yy, xx = np.mgrid[0:H // 8, 0:W // 8]
    tan = np.hypot((xx + 0.5) * 8 - W / 2, (yy + 0.5) * 8 - H / 2) / f_px
    ci = 1 / np.sqrt(1 + tan ** 2)
    st_ = np.sqrt(1 - ci ** 2) / N_WATER
    ct = np.sqrt(1 - st_ ** 2)
    fres = 0.5 * (((ci - N_WATER * ct) / (ci + N_WATER * ct)) ** 2 + ((ct - N_WATER * ci) / (ct + N_WATER * ci)) ** 2)
    sky = (vs / fres[..., None]).astype(np.float32)
    cv2.imwrite(os.path.join(a.out, "sky.hdr"), sky)

    # --- pictures to look at
    for p in cut:
        col = {"stem": (0, 255, 255), "pad": (0, 255, 0), "edge": (255, 0, 0)}[p["kind"]]
        for lp in p["loops"]:
            cv2.polylines(chk, [np.int32([[q[0], q[1]] for q in lp])], True, col, 3)
    cs, _ = cv2.findContours(rocks, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(chk, cs, -1, (255, 0, 255), 3)
    save("check_parts.jpg", chk)
    save("check_floor.jpg", floor8)
    save("check_albedo.jpg", alb8)
    sd = cv2.applyColorMap(np.clip(stem_depth / 0.28 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    sd[stems == 0] = 0
    save("check_stem_depth.jpg", sd)

    fit = {"parts_from": os.path.abspath(a.parts) if a.parts else None, "parts_shift_px": parts_shift, "plate": os.path.abspath(a.plate), "size": [W, H], "camera": CAM, "f_px": f_px, "depth": DEPTH,
           "rim_inner": ell_in, "rim_outer": ell_out, "rocks": n_rocks,
           "cutouts": {k: sum(1 for p in cut if p["kind"] == k) for k in ("stem", "pad", "edge")},
           "stem_mm": stem_mm, "mm_per_px_at_soil": mm_per_px,
           "veil_linear_mean_bgr": [float(v) for v in V.reshape(-1, 3).mean(axis=0)],
           "veil_linear_p5_p95": [float(np.percentile(V.mean(axis=2), q)) for q in (5, 95)],
           "assumed": "camera height and field of view; all depths (see DEPTH): rim and soil from the earlier bowl fit, "
                      "stems from apparent width, pads, tub floor and rock heights chosen as plausible"}
    with open(os.path.join(a.out, "fit.json"), "w") as fh:
        json.dump(fit, fh, indent=1)
    print(json.dumps({k: fit[k] for k in ("rim_inner", "rim_outer", "rocks", "cutouts", "stem_mm", "mm_per_px_at_soil", "veil_linear_mean_bgr", "veil_linear_p5_p95")}, indent=1))


if __name__ == "__main__":
    main()
