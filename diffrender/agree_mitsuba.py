"""Agreement test: render the shared scene in Mitsuba and compare with the Cycles EXR of the same scene.

    data/diffrender/venv/bin/python diffrender/agree_mitsuba.py MODE [CYCLES_MODE] [--spp 1024] [--tag NAME]
                                                               [--set key=value ...] [--spec OTHER.json]

MODE is diffuse or skin (what Mitsuba renders); CYCLES_MODE names the Cycles picture to compare with, default the
same (data/diffrender/agree/cycles_<CYCLES_MODE>.exr, made by cycles_scene.py; use skin_multi to compare the port
with the project's multiscatter mirror). --set must repeat whatever cycles_scene.py was given.

Writes to data/diffrender/agree/: mitsuba_<tag>.exr, sheet_<tag>.png (Cycles, Mitsuba, absolute difference x8,
signed difference), numbers_<tag>.json. All numbers are in linear Rec.709 radiance, the pictures sRGB-encoded.
"""

import json
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

import fishmi

mi, dr = fishmi.mi, fishmi.dr


def stats(a, b, mask=None):
    d = np.abs(a - b)
    if mask is not None:
        d = d[mask]
    return dict(mean_abs=float(d.mean()), p95_abs=float(np.percentile(d, 95)), max_abs=float(d.max()))


def label(img, text):
    im = Image.fromarray((fishmi.srgb(img) * 255).astype(np.uint8))
    ImageDraw.Draw(im).text((6, 4), text, fill=(255, 255, 255))
    return np.asarray(im)


def sheet(path, cycles, mitsuba, title_c="Cycles", title_m="Mitsuba", gain=8):
    diff = np.abs(cycles - mitsuba)
    lum = (mitsuba - cycles).mean(axis=2)
    signed = np.stack([np.clip(lum, 0, None), np.zeros_like(lum), np.clip(-lum, 0, None)], axis=2) * gain
    tiles = [label(cycles, title_c), label(mitsuba, title_m),
             label(diff * gain, f"|difference| x{gain} (linear)"),
             label(signed, f"signed x{gain}: red {title_m} brighter, blue {title_c} brighter")]
    Image.fromarray(np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])).save(path)


def main():
    args = sys.argv[1:]
    mode = args[0]
    cmode = args[1] if len(args) > 1 and not args[1].startswith("--") else mode
    spp, tag, sets = 1024, None, []
    for i, a in enumerate(args):
        if a == "--spp":
            spp = int(args[i + 1])
        if a == "--tag":
            tag = args[i + 1]
        if a == "--set":
            sets.append(args[i + 1])
    tag = tag or cmode
    out = os.path.join(fishmi.DATA, "agree")
    spec = json.load(open(os.path.join(out, "scene.json")))
    if "--spec" in args:
        spec = json.load(open(args[args.index("--spec") + 1]))
    for kv in sets:
        key, value = kv.split("=")
        at = spec
        for k in key.split(".")[:-1]:
            at = at[k]
        at[key.split(".")[-1]] = json.loads(value)
    scene = fishmi.build(spec, mode)
    t = time.time()
    passes = max(1, spp // 256)
    imgs = [fishmi.to_np(mi.render(scene, spp=spp // passes, seed=k)) for k in range(passes)]
    took = time.time() - t
    m = np.mean(imgs, axis=0)
    half = [np.mean(imgs[0::2], axis=0), np.mean(imgs[1::2], axis=0)] if passes > 1 else None
    mi.Bitmap(m).write(os.path.join(out, f"mitsuba_{tag}.exr"))
    c = np.array(mi.Bitmap(os.path.join(out, f"cycles_{cmode}.exr")).convert(mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.Float32, False))

    # the fish: where either picture differs from the even background
    ground = np.median(c.reshape(-1, 3), axis=0)           # (with a lobe light the ground is a little over spec["env"])
    spec["env"] = float(ground[0])
    fish = (np.abs(m - spec["env"]).max(axis=2) > 1e-3) | (np.abs(c - spec["env"]).max(axis=2) > 1e-3)
    inner = fish.copy()                                    # the fish less a 2-pixel rim, where outlines decide
    for _ in range(2):
        inner[1:-1, 1:-1] &= inner[:-2, 1:-1] & inner[2:, 1:-1] & inner[1:-1, :-2] & inner[1:-1, 2:]
    inner[0], inner[-1], inner[:, 0], inner[:, -1] = False, False, False, False
    lamp = np.clip(m[inner] - spec["env"], 1e-6, None), np.clip(c[inner] - spec["env"], 1e-6, None)
    numbers = dict(mode=mode, cycles_mode=cmode, variant=fishmi.VARIANT, spp=spp, mitsuba_seconds=took, overrides=sets,
                   whole_picture=stats(c, m), fish=stats(c, m, fish), fish_inside=stats(c, m, inner),
                   fish_mean_level=dict(cycles=float(c[fish].mean()), mitsuba=float(m[fish].mean())),
                   ratio_mitsuba_over_cycles=dict(mean=float(m[inner].mean() / c[inner].mean()),
                                                  per_channel=[float(m[inner][:, k].mean() / c[inner][:, k].mean()) for k in range(3)]),
                   outline_pixels_differing=int((np.abs(m - spec["env"]).max(axis=2) > 1e-3).sum()
                                                - (np.abs(c - spec["env"]).max(axis=2) > 1e-3).sum()),
                   fish_pixels=int(fish.sum()))
    if half:
        numbers["mitsuba_noise_floor"] = stats(half[0], half[1], fish)      # two halves of Mitsuba's own samples
    json.dump(numbers, open(os.path.join(out, f"numbers_{tag}.json"), "w"), indent=1)
    sheet(os.path.join(out, f"sheet_{tag}.png"), c, m)
    print(json.dumps(numbers, indent=1))


if __name__ == "__main__":
    main()
