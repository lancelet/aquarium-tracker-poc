"""First attempt on a real photograph (exploratory): fit the light and the small skin port to the reference photo
of this individual, inside its segmentation mask.

    data/diffrender/venv/bin/python -I diffrender/fit_photo.py [--iters 300] [--spp 16] [--block 8] [--starts 2]

(-I because the photo and mask are files from the web: they are only ever read as pixels by Pillow.)

Steps
  1. The photo (data/renders/shading/match/male_gold_frame.png, taken as sRGB and decoded to linear) and its mask
     (male_gold_seg_whole.png) are brought into the render's frame by a similarity transform (scale, rotation,
     shift) that best lays the mask over the model's rendered outline (blurred masks, Nelder-Mead).
  2. Light (direction, irradiance, ambient; width fixed) and the port's parameters (body colour, fin colour,
     pigment, silver on the flank and on the gill cover, spacing, tilt spread) are fitted by Adam through the prb
     integrator. The loss compares block means (--block pixels square) of render and photo over pixels that are
     fish in both, so that it sees low frequencies only: the geometry does not match the photo pixel for pixel.
  3. Stage 2 goes on from the better stage-1 fit with two maps over the body free as well: a tint of the matte
     colour and extra silver coverage (48 x 16 texels in the fish's own s, theta coordinates; see fishmi.py), a
     finer loss (blocks half the size) and a weak pull of both maps toward "no change".
  4. The fitted scene is written as a spec (data/diffrender/photo/scene_fit.json) that cycles_scene.py can render,
     to check that what was fitted carries over to Cycles.

Writes to data/diffrender/photo/: sheet.png (photo, both fits, their differences, registration), fit.json,
maps_fit.npz, scene_fit.json, curves.png. The photo's exposure, white balance and tone curve are unknown: the light is held
white, so the colours found are "colour under white light at this exposure", not reflectances.
"""

import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from PIL import Image
from scipy import ndimage, optimize

import fishmi
from agree_mitsuba import label

mi, dr = fishmi.mi, fishmi.dr
K = "body__0.bsdf."
MATCH = os.path.join(os.path.dirname(fishmi.DATA), "renders", "shading", "match")

SPACE = {   # name: (start, low, high)
    "az": (0.0, -90.0, 90.0), "el": (30.0, -30.0, 89.0), "irradiance": (1.0, 0.05, 6.0), "ambient": (0.2, 0.0, 1.5),
    "flesh_r": (0.6, 0.02, 1.0), "flesh_g": (0.5, 0.02, 1.0), "flesh_b": (0.4, 0.02, 1.0),
    "fin_r": (0.6, 0.02, 1.0), "fin_g": (0.5, 0.02, 1.0), "fin_b": (0.4, 0.02, 1.0),
    "melanin": (0.5, 0.0, 2.5), "silver_flank": (0.3, 0.0, 1.0), "silver_cover": (0.5, 0.0, 1.2),
    "spacing": (160.0, 70.0, 250.0), "tilt": (12.0, 1.0, 30.0),
}
SECOND = dict(az=40.0, el=60.0, irradiance=2.5, ambient=0.05, flesh_r=0.3, flesh_g=0.3, flesh_b=0.3, fin_r=0.9, fin_g=0.9,
              fin_b=0.9, melanin=1.5, silver_flank=0.8, silver_cover=0.1, spacing=110.0, tilt=5.0)
FIXED = {"sigma": 25.0, "layers": 40.0, "disorder": 0.25}


def arg(name, default, kind=float):
    return kind(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def to_value(name, z):
    _, lo, hi = SPACE[name]
    return lo + (hi - lo) / (1.0 + dr.exp(-z))


def to_latent(name, value):
    _, lo, hi = SPACE[name]
    f = min(max((value - lo) / (hi - lo), 1e-3), 1 - 1e-3)
    return math.log(f / (1 - f))


def apply(params, v):
    params[K + "flesh"] = mi.Color3f(v["flesh_r"], v["flesh_g"], v["flesh_b"])
    params[K + "fin_colour"] = mi.Color3f(v["fin_r"], v["fin_g"], v["fin_b"])
    for k in ("melanin", "silver_flank", "silver_cover", "spacing", "tilt"):
        params[K + k] = mi.Float(v[k])
    params[K + "layers"], params[K + "disorder"] = mi.Float(FIXED["layers"]), mi.Float(FIXED["disorder"])
    params["env.data"] = fishmi.lobe_data(v["az"], v["el"], v["irradiance"], FIXED["sigma"], v["ambient"])
    params.update()


def picture(scene, params, v, spp, seed=0):
    apply(params, {k: mi.Float(x) for k, x in v.items()})
    passes = max(1, spp // 256)
    return np.mean([fishmi.to_np(mi.render(scene, params, spp=spp // passes, seed=seed + 7919 * k)) for k in range(passes)], axis=0)


def warp(img, q, shape, order=1):
    """The photo-frame picture `img` seen in the render's frame: render pixel p looks at photo pixel s R p + t."""
    ls, phi, ty, tx = q
    s = math.exp(ls)
    A = s * np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
    c = np.array(shape, float) / 2
    off = c + np.array([ty, tx]) - A @ c
    if img.ndim == 2:
        return ndimage.affine_transform(img, A, offset=off, output_shape=shape, order=order, mode="constant")
    return np.stack([ndimage.affine_transform(img[..., k], A, offset=off, output_shape=shape, order=order, mode="constant")
                     for k in range(img.shape[2])], -1)


def register(photo_mask, model_mask):
    soft_model = ndimage.gaussian_filter(model_mask.astype(float), 3.0)
    soft_photo = ndimage.gaussian_filter(photo_mask.astype(float), 3.0)
    cost = lambda q: float(((warp(soft_photo, q, model_mask.shape) - soft_model) ** 2).sum())
    cm, cp = np.array(ndimage.center_of_mass(model_mask)), np.array(ndimage.center_of_mass(photo_mask))
    q0 = np.array([0.5 * math.log(photo_mask.sum() / model_mask.sum()), 0.0, *(cp - cm)])
    best = min((optimize.minimize(cost, q0 + np.array([0, r, 0, 0]), method="Nelder-Mead",
                                  options=dict(xatol=1e-3, fatol=1e-3, maxiter=600)) for r in (-0.08, 0.0, 0.08)), key=lambda r: r.fun)
    got = warp(photo_mask.astype(float), best.x, model_mask.shape) > 0.5
    return best.x, got, float((got & model_mask).sum() / (got | model_mask).sum())


def main():
    iters, spp, block, n_starts = arg("--iters", 300, int), arg("--spp", 16, int), arg("--block", 8, int), arg("--starts", 2, int)
    out = os.path.join(fishmi.DATA, "photo")
    os.makedirs(out, exist_ok=True)
    spec = json.load(open(os.path.join(fishmi.DATA, "agree", "scene_lobe.json")))
    W, H = spec["camera"]["width"], spec["camera"]["height"]
    scene = fishmi.build(spec, "skin", integrator={"type": "prb", "max_depth": spec["bounces"] + 2, "rr_depth": 1000})
    params = mi.traverse(scene)
    start = {k: v[0] for k, v in SPACE.items()}

    first = picture(scene, params, start, 256)
    model_mask = np.abs(first - first[0, 0]).max(axis=2) > 1e-3
    photo = np.asarray(Image.open(os.path.join(MATCH, "male_gold_frame.png")).convert("RGB").resize((W, H), Image.LANCZOS), np.float32) / 255
    seg = np.asarray(Image.open(os.path.join(MATCH, "male_gold_seg_whole.png")).convert("L").resize((W, H), Image.BILINEAR), np.float32) > 127
    linear = np.where(photo <= 0.04045, photo / 12.92, ((photo + 0.055) / 1.055) ** 2.4).astype(np.float32)
    q, photo_mask, iou = register(seg, model_mask)
    target = warp(linear, q, (H, W)).astype(np.float32)
    iou_before = float((seg & model_mask).sum() / (seg | model_mask).sum())
    print(f"registration: scale {math.exp(q[0]):.4f}, rotation {math.degrees(q[1]):.2f} deg, shift {q[2]:.1f}, {q[3]:.1f} px; "
          f"outline overlap (IoU) {iou_before:.3f} -> {iou:.3f}")
    both = photo_mask & model_mask
    both = ndimage.binary_erosion(both, iterations=2)

    def pooling(block):
        """A loss on block means over the pixels that are fish in both: (loss function, number of blocks used)."""
        by, bx = np.mgrid[0:H, 0:W]
        index = ((by // block) * math.ceil(W / block) + bx // block).ravel()
        n_blocks = math.ceil(H / block) * math.ceil(W / block)
        count = np.bincount(index, both.ravel().astype(float), n_blocks)
        weight = (count >= 0.5 * block * block).astype(np.float32)
        idx3 = mi.UInt32(np.repeat(index * 3, 3) + np.tile(np.arange(3), index.size))
        m3 = mi.Float(np.repeat(both.ravel().astype(np.float32), 3))
        inv = mi.Float(np.repeat(np.where(count > 0, 1 / np.maximum(count, 1), 0).astype(np.float32), 3))
        w3 = mi.Float(np.repeat(weight, 3))
        norm = float(weight.sum() * 3)

        def pooled(img):
            sums = dr.zeros(mi.Float, n_blocks * 3)
            dr.scatter_add(sums, dr.ravel(img) * m3, idx3)
            return sums * inv

        ref_pooled = pooled(mi.TensorXf(target))
        return lambda img: dr.sum(dr.square(pooled(img) - ref_pooled) * w3) / norm

    loss_of = pooling(block)

    runs = []
    for si, st in enumerate([start, SECOND][:n_starts]):
        opt = mi.ad.Adam(lr=0.05)
        for k in SPACE:
            opt[k] = mi.Float(to_latent(k, st[k]))
        curve, t0 = [], time.time()
        for it in range(iters):
            opt.set_learning_rate(0.05 if it < 0.5 * iters else (0.02 if it < 0.8 * iters else 0.008))
            apply(params, {k: to_value(k, opt[k]) for k in SPACE})
            loss = loss_of(mi.render(scene, params, spp=spp, seed=1000 + it))
            dr.backward(loss)
            opt.step()
            curve.append(float(np.array(loss).ravel()[0]))
            if it % 50 == 0 or it == iters - 1:
                print(f"  start {si} step {it:4d} loss {curve[-1]:.3e} ({time.time() - t0:.0f} s)", flush=True)
        got = {k: float(np.array(to_value(k, opt[k])).ravel()[0]) for k in SPACE}
        fit = picture(scene, params, got, 2048, seed=77)
        final = float(np.array(loss_of(mi.TensorXf(fit))).ravel()[0])
        runs.append(dict(start=st, fitted=got, loss_curve=curve, seconds=time.time() - t0, final_block_loss=final,
                         block_rms=math.sqrt(final), pixel_mean_abs=float(np.abs(fit - target)[both].mean()),
                         pixel_p95_abs=float(np.percentile(np.abs(fit - target)[both], 95)), picture=fit))
        print(f"  start {si}: block rms {math.sqrt(final):.4f}, pixel mean abs {runs[-1]['pixel_mean_abs']:.4f} "
              f"(photo mean level in mask {float(target[both].mean()):.3f})")
        for k in SPACE:
            print(f"    {k:13s} start {st[k]:8.3f}  fitted {got[k]:8.3f}")

    best = min(runs, key=lambda r: r["final_block_loss"])
    global_fit = best["picture"]

    # Stage 2: the same, with a tint map and a silver map over the body free as well (see fishmi.py), and a finer loss
    fine = pooling(max(2, block // 2))
    opt = mi.ad.Adam(lr=0.03)
    for k in SPACE:
        opt[k] = mi.Float(to_latent(k, best["fitted"][k]))
    opt["tint"] = mi.TensorXf(dr.zeros(mi.Float, fishmi.MAP_H * fishmi.MAP_W * 3), (fishmi.MAP_H, fishmi.MAP_W, 3))
    opt["silver"] = mi.TensorXf(dr.zeros(mi.Float, fishmi.MAP_H * fishmi.MAP_W), (fishmi.MAP_H, fishmi.MAP_W, 1))
    curve2, t0 = [], time.time()

    def apply_maps():
        params[K + "tint_map"], params[K + "silver_map"] = opt["tint"], opt["silver"]

    for it in range(iters):
        opt.set_learning_rate(0.03 if it < 0.6 * iters else 0.01)
        apply_maps()
        apply(params, {k: to_value(k, opt[k]) for k in SPACE})
        data = fine(mi.render(scene, params, spp=spp, seed=5000 + it))
        loss = data + 1e-3 * dr.mean(dr.square(opt["tint"].array)) + 1e-3 * dr.mean(dr.square(opt["silver"].array))
        dr.backward(loss)
        opt.step()
        curve2.append(float(np.array(data).ravel()[0]))
        if it % 50 == 0 or it == iters - 1:
            print(f"  maps step {it:4d} loss {curve2[-1]:.3e} ({time.time() - t0:.0f} s)", flush=True)
    got2 = {k: float(np.array(to_value(k, opt[k])).ravel()[0]) for k in SPACE}
    apply_maps()
    fit = picture(scene, params, got2, 2048, seed=78)
    tint_np, silver_np = np.exp(np.array(opt["tint"])), np.array(opt["silver"])
    np.savez(os.path.join(out, "maps_fit.npz"), tint=tint_np, silver=silver_np)
    maps_run = dict(fitted=got2, loss_curve=curve2, seconds=time.time() - t0,
                    block_rms_at_stage1_block=math.sqrt(float(np.array(loss_of(mi.TensorXf(fit))).ravel()[0])),
                    pixel_mean_abs=float(np.abs(fit - target)[both].mean()), pixel_p95_abs=float(np.percentile(np.abs(fit - target)[both], 95)),
                    tint_range=[float(tint_np.min()), float(tint_np.max())], silver_map_range=[float(silver_np.min()), float(silver_np.max())])
    print(f"  with maps: block rms {maps_run['block_rms_at_stage1_block']:.4f} (global only {best['block_rms']:.4f}), "
          f"pixel mean abs {maps_run['pixel_mean_abs']:.4f}")
    for k in SPACE:
        print(f"    {k:13s} global {best['fitted'][k]:8.3f}  with maps {got2[k]:8.3f}")
    shown = np.where(both[..., None], target, 0.25 * target)
    d = np.where(both[..., None], np.abs(fit - target), 0.0)
    over = np.zeros((H, W, 3), np.float32)
    over[..., 0], over[..., 2] = photo_mask, model_mask
    over[..., 1] = photo_mask & model_mask
    d1 = np.where(both[..., None], np.abs(global_fit - target), 0.0)
    tiles = [label(shown, "photo in the render's frame (dimmed outside the pixels compared)"),
             label(global_fit, f"stage 1: light + {len(SPACE) - 4} global shader numbers"),
             label(fit, f"stage 2: plus tint and silver maps ({fishmi.MAP_W}x{fishmi.MAP_H})"),
             label(over * 0.8, f"outlines: photo red, model blue, both white; IoU {iou:.3f}"),
             label(d1 * 3, "stage 1 |render - photo| x3 (linear)"), label(d * 3, "stage 2 |render - photo| x3 (linear)")]
    Image.fromarray(np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])).save(os.path.join(out, "sheet.png"))
    for r in runs:
        r.pop("picture")
    result = dict(variant=fishmi.VARIANT, registration=dict(scale=math.exp(q[0]), rotation_deg=math.degrees(q[1]), shift_px=[q[2], q[3]],
                                                             iou_before=iou_before, iou_after=iou),
                  block=block, spp=spp, iterations=iters, fixed=FIXED, photo_mean_level=float(target[both].mean()),
                  compared_pixels=int(both.sum()), runs=runs, best=runs.index(best), with_maps=maps_run)
    json.dump(result, open(os.path.join(out, "fit.json"), "w"), indent=1)
    g = got2
    fitted_spec = dict(spec, env=g["ambient"], skin_maps=os.path.join(out, "maps_fit.npz"),
                       light={"type": "lobe", "az": g["az"], "el": g["el"], "irradiance": g["irradiance"], "sigma": FIXED["sigma"]},
                       skin=dict(spec["skin"], flesh=[g["flesh_r"], g["flesh_g"], g["flesh_b"]], fin_colour=[g["fin_r"], g["fin_g"], g["fin_b"]],
                                 melanin=g["melanin"], silver_flank=g["silver_flank"], silver_cover=g["silver_cover"],
                                 spacing=g["spacing"], tilt=g["tilt"], layers=FIXED["layers"], disorder=FIXED["disorder"]))
    json.dump(fitted_spec, open(os.path.join(out, "scene_fit.json"), "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=150)
    for r, c, n in zip(runs, ["#257de0", "#f47230"], ["first start", "second start"]):
        ax.plot(r["loss_curve"], color=c, lw=2, label=n)
    ax.plot(np.arange(len(curve2)) + iters, curve2, color="#00b894", lw=2, label=f"stage 2: with maps (blocks of {max(2, block // 2)} px)")
    ax.axvline(iters, color="#bbbbbb", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("step", color="#191919")
    ax.set_ylabel("loss: mean squared difference of block means (linear RGB)", fontsize=8, color="#191919")
    ax.set_title("Fit to the photograph", fontsize=9, loc="left", color="#191919")
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors="#666666", labelsize=8)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "curves.png"))


if __name__ == "__main__":
    main()
