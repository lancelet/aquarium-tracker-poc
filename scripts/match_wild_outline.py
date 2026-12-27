# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pillow"]
# ///
"""The outline of the fish in a reference photograph and of ours in its render, laid in the same frame.

    uv run python -I scripts/match_wild_outline.py [--photo-only] [names ...]

Both pictures are resampled into the fish's own frame: u along the line from snout to tail tip (0 to 1), v across
it in body lengths (down the picture positive), 1000 pixels to the body length. In that frame a mask of the fish is
cut from its ground (the ground is fitted as a smooth surface to the pixels far from the fish, and whatever differs
from it enough is fish), and from the mask the upper and lower edge at each u.

Writes to data/renders/shading/match:
    <name>_outline.json    u, and top and bottom (v) of photograph and of ours; what share of each mask the other covers
    <name>_outline.png     the photograph and ours in the fish's frame, each with its mask's edge drawn, and both
                           outlines over one another (photograph white, ours orange)
and prints where the outlines differ most. Fins count as fish: clear fins on a pale ground are partly lost, and
the mask of the photograph should be looked at before its numbers are believed.
"""

import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("AQUARIUM_DATA_DIR", os.path.join(ROOT, "data"))
MATCH = os.path.join(DATA, "renders", "shading", "match")
PHOTOS = os.path.join(DATA, "refs", "medaka-photos")
PER, U0, U1, V = 1000, -0.06, 1.06, 0.32          # pixels to the body length; the frame's extent


def lab(rgb):
    c = np.asarray(rgb, float) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = c @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def framed(img, snout, tail):
    """The picture resampled into the fish's frame."""
    p, q = complex(*snout), complex(*tail)
    step = (q - p) / PER                                                  # one pixel of the frame, in the picture
    origin = p + U0 * PER * step - V * PER * step * 1j
    size = (int((U1 - U0) * PER), int(2 * V * PER))
    return img.transform(size, Image.AFFINE, (step.real, -step.imag, origin.real, step.imag, step.real, origin.imag), Image.BICUBIC)


def mask_of(pic, margin):
    """Fish against ground: differing from a smooth fit of the ground by more than `margin` (dE)."""
    a = lab(np.asarray(pic.filter(ImageFilter.GaussianBlur(2)), float))
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    u, v = xx / PER + U0, yy / PER - V
    far = (np.abs(v) > 0.24) | (u < -0.03) | (u > 1.04)
    basis = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], axis=-1)
    coef = np.linalg.lstsq(basis[far], a[far], rcond=None)[0]
    off = np.linalg.norm(a - basis @ coef, axis=-1)
    m = Image.fromarray(((off > margin) * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(9))
    m = np.asarray(m) > 127
    # keep what is joined to the body's middle line
    keep = np.zeros_like(m)
    stack = [(h // 2, x) for x in range(int((0.1 - U0) * PER), int((0.8 - U0) * PER), 5) if m[h // 2, x]]
    for y, x in stack:
        keep[y, x] = True
    while stack:
        y, x = stack.pop()
        for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
            if 0 <= ny < h and 0 <= nx < w and m[ny, nx] and not keep[ny, nx]:
                keep[ny, nx] = True
                stack.append((ny, nx))
    return keep


def edges(m):
    h = m.shape[0]
    any_ = m.any(axis=0)
    top = np.where(any_, m.argmax(axis=0), h // 2) / PER - V
    bottom = np.where(any_, h - 1 - m[::-1].argmax(axis=0), h // 2) / PER - V
    return top, bottom


def ends_of_ours(img):
    a = np.asarray(img.convert("RGB"), float)
    ground = np.median(a[:8].reshape(-1, 3), axis=0)
    fish = np.abs(a - ground).max(axis=2) > 22
    cols = np.where(fish.sum(axis=0) > 2)[0]
    left, right = cols[0], cols[-1]
    return (float(left), float(np.where(fish[:, left:left + 6].any(axis=1))[0].mean())), (float(right), float(np.where(fish[:, right - 6:right].any(axis=1))[0].mean()))


def drawn(pic, m, colour):
    out = pic.copy()
    edge = m ^ (np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(5))) > 127)
    a = np.asarray(out).copy()
    a[edge] = colour
    return Image.fromarray(a)


def outline(name, spec, photo_only=False):
    # the whole photograph, not the crop: the frame reaches past the crop, and what lies there must be ground
    w, h, x, y = spec["crop"]
    photo = Image.open(os.path.join(PHOTOS, spec["photo"])).convert("RGB")
    if spec["flop"]:
        photo, x = photo.transpose(Image.FLIP_LEFT_RIGHT), photo.size[0] - (x + w)
    real = framed(photo, (spec["snout"][0] + x, spec["snout"][1] + y), (spec["tail"][0] + x, spec["tail"][1] + y))
    real_mask = mask_of(real, spec.get("mask_margin", 9.0))
    rows = [drawn(real, real_mask, (255, 255, 255))]
    got = dict(u=[round(float(c), 4) for c in np.arange(real.size[0]) / PER + U0][::10])
    rt, rb = edges(real_mask)
    got["photo_top"], got["photo_bottom"] = [round(float(c), 4) for c in rt[::10]], [round(float(c), 4) for c in rb[::10]]
    ours_at = os.path.join(MATCH, name + "_ours.png")
    if not photo_only and os.path.exists(ours_at):
        ours_img = Image.open(ours_at).convert("RGB")
        ours = framed(ours_img, *ends_of_ours(ours_img))
        flat = np.asarray(ours, float)
        ours_mask = np.abs(flat - np.median(flat[:8].reshape(-1, 3), axis=0)).max(axis=2) > 22       # ours stands on a flat ground
        ot, ob = edges(ours_mask)
        got["ours_top"], got["ours_bottom"] = [round(float(c), 4) for c in ot[::10]], [round(float(c), 4) for c in ob[::10]]
        both = (real_mask & ours_mask).sum()
        got["overlap"] = round(float(both / max((real_mask | ours_mask).sum(), 1)), 3)
        rows.append(drawn(ours, ours_mask, (255, 150, 40)))
        over = Image.blend(real, ours, 0.5)
        rows.append(drawn(drawn(over, real_mask, (255, 255, 255)), ours_mask, (255, 150, 40)))
        print(f"\n{name}: outlines overlap {got['overlap']:.2f} (1 = identical)")
        u = np.arange(real.size[0]) / PER + U0
        for lo, hi, part in ((0.0, 0.25, "head"), (0.25, 0.50, "trunk, front"), (0.50, 0.75, "trunk, rear and fins"), (0.75, 1.0, "tail")):
            sel = (u >= lo) & (u < hi)
            print(f"  {part:22s} top: ours {'higher' if (ot[sel] - rt[sel]).mean() < 0 else 'lower '} by {abs((ot[sel] - rt[sel]).mean()) * 100:4.1f}% of length"
                  f"   bottom: ours {'lower ' if (ob[sel] - rb[sel]).mean() > 0 else 'higher'} by {abs((ob[sel] - rb[sel]).mean()) * 100:4.1f}%")
    sheet = Image.new("RGB", (rows[0].size[0], sum(r.size[1] for r in rows)))
    at = 0
    for r in rows:
        sheet.paste(r, (0, at))
        at += r.size[1]
    sheet.save(os.path.join(MATCH, name + "_outline.png"))
    with open(os.path.join(MATCH, name + "_outline.json"), "w") as f:
        json.dump(got, f)


def main():
    specs = json.load(open(os.path.join(ROOT, "refs", "match_wild.json")))
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    for n in args or specs:
        outline(n, specs[n], "--photo-only" in sys.argv)


if __name__ == "__main__":
    main()
