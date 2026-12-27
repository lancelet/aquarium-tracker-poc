# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pillow"]
# ///
"""Lay each render of blender/match_wild.py against its photograph, and measure how far apart they are.

    uv run python -I scripts/match_wild_compare.py [--real] [names ...]

--real: write <name>_real.json, the photograph's own colour at each spot and of its ground, which the fitting in
blender/match_wild.py aims at. It needs no render: the spots are placed by the photograph's own snout and tail tip.

(-I: the photographs came from the web.) For each name, from data/renders/shading/match/<name>.json and
<name>_ours.png, writes there:
    <name>_pair.png      the photograph, turned and scaled so its snout and tail tip lie where ours do, above ours;
                         the measured spots are ringed on both
    <name>_blend.png     the two laid over one another, half and half: do the outlines agree?
and prints, spot by spot, the colour of each (CIE Lab) and the difference (dE76). Also all.json.

The spots are placed along the line from snout to tail tip (u: 0 to 1) and off it (v, in body lengths, down the
picture positive). They are rough: fish differ in proportion, and a spot may miss on one of them. Read the
pictures before the numbers.
"""

import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("AQUARIUM_DATA_DIR", os.path.join(ROOT, "data"))
MATCH = os.path.join(DATA, "renders", "shading", "match")
PHOTOS = os.path.join(DATA, "refs", "medaka-photos")
SPOTS = {"eye rim": (0.080, -0.016), "gill cover": (0.165, 0.012), "back": (0.42, -0.050), "flank above line": (0.50, -0.018),
         "flank below line": (0.55, 0.028), "belly": (0.32, 0.070), "tail stalk": (0.72, 0.004), "tail fin": (0.90, 0.0)}
RADIUS = 0.011          # of a spot, in body lengths


def lab(rgb):
    c = np.asarray(rgb, float) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = c @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def ends_of_ours(img):
    """Snout and tail tip of our fish: the ends of whatever differs from the ground, on the row where each lies."""
    a = np.asarray(img.convert("RGB"), float)
    ground = np.median(a[:8].reshape(-1, 3), axis=0)
    fish = np.abs(a - ground).max(axis=2) > 22
    cols = np.where(fish.sum(axis=0) > 2)[0]
    left, right = cols[0], cols[-1]
    return (float(left), float(np.where(fish[:, left:left + 6].any(axis=1))[0].mean())), (float(right), float(np.where(fish[:, right - 6:right].any(axis=1))[0].mean()))


def dark_share(grey, inside):
    """Share of a spot's pixels at least 18% darker than the spot's median: its covering of black cells."""
    v = grey[inside]
    return round(float((v < 0.82 * np.median(v)).mean()), 3)


def the_photo(spec):
    w, h, x, y = spec["crop"]
    photo = Image.open(os.path.join(PHOTOS, spec["photo"])).convert("RGB").crop((x, y, x + w, y + h))
    return photo.transpose(Image.FLIP_LEFT_RIGHT) if spec["flop"] else photo


def real(name, spec):
    photo = np.asarray(the_photo(spec), float)
    p, q = complex(*spec["snout"]), complex(*spec["tail"])
    along, length = q - p, abs(q - p)
    yy, xx = np.mgrid[0:photo.shape[0], 0:photo.shape[1]]
    spots, speckle = {}, {}
    for spot, (u, v) in SPOTS.items():
        z = p + u * along + v * length * (along / length) * 1j
        inside = (xx - z.real) ** 2 + (yy - z.imag) ** 2 < (RADIUS * length) ** 2
        spots[spot] = [float(c) for c in lab(photo[inside].mean(axis=0))]
        speckle[spot] = dark_share(photo.mean(axis=2), inside)
    off = np.abs(((xx - p.real) * along.imag - (yy - p.imag) * along.real) / length) / length       # distance from the fish's line
    far = off > 0.17
    far = far if far.sum() > 500 else (off > 0.9 * off.max())
    ground = [float(c) / 255 for c in np.median(photo[far], axis=0)]
    # black speckle: the share of each spot darker than its surroundings by a clear margin (cells against skin)
    grey = photo.mean(axis=2)
    os.makedirs(MATCH, exist_ok=True)
    with open(os.path.join(MATCH, name + "_real.json"), "w") as f:
        json.dump(dict(spots=spots, ground=ground, speckle=speckle), f, indent=1)
    print(name, "ground", [round(c, 2) for c in ground])


def compare(name, spec):
    ours = Image.open(os.path.join(MATCH, name + "_ours.png")).convert("RGB")
    photo = the_photo(spec)
    (ax, ay), (bx, by) = ends_of_ours(ours)
    (px, py), (qx, qy) = spec["snout"], spec["tail"]
    # the similarity that carries the photograph's snout and tail tip onto ours: z -> m z + t, as complex numbers
    m = complex(bx - ax, by - ay) / complex(qx - px, qy - py)
    t = complex(ax, ay) - m * complex(px, py)
    inv, back = 1 / m, -t / m                                              # PIL wants the map from output to input
    fill = tuple(int(v) for v in np.asarray(photo).reshape(-1, 3).mean(axis=0))
    placed = photo.transform(ours.size, Image.AFFINE, (inv.real, -inv.imag, back.real, inv.imag, inv.real, back.imag), Image.BICUBIC, fillcolor=fill)
    along, length = complex(bx - ax, by - ay), abs(complex(bx - ax, by - ay))
    unit = along / length
    rows, marked = [], [placed.copy(), ours.copy()]
    yy, xx = np.mgrid[0:ours.size[1], 0:ours.size[0]]
    for spot, (u, v) in SPOTS.items():
        z = complex(ax, ay) + u * along + v * length * unit * 1j
        inside = (xx - z.real) ** 2 + (yy - z.imag) ** 2 < (RADIUS * length) ** 2
        real, mine = (lab(np.asarray(im)[inside].mean(axis=0)) for im in (placed, ours))
        rows.append(dict(spot=spot, real=[round(float(c), 1) for c in real], ours=[round(float(c), 1) for c in mine], dE=round(float(np.linalg.norm(real - mine)), 1),
                         speckle=[dark_share(np.asarray(im, float).mean(axis=2), inside) for im in (placed, ours)]))
        for im in marked:
            r = RADIUS * length
            ImageDraw.Draw(im).ellipse((z.real - r, z.imag - r, z.real + r, z.imag + r), outline=(255, 255, 255))
    top, bottom = int(min(ay, by) - 0.22 * length), int(max(ay, by) + 0.22 * length)
    cut = (0, max(top, 0), ours.size[0], min(bottom, ours.size[1]))
    pair = Image.new("RGB", (ours.size[0], 2 * (cut[3] - cut[1])))
    pair.paste(marked[0].crop(cut), (0, 0))
    pair.paste(marked[1].crop(cut), (0, cut[3] - cut[1]))
    pair.save(os.path.join(MATCH, name + "_pair.png"))
    Image.blend(placed, ours, 0.5).crop(cut).save(os.path.join(MATCH, name + "_blend.png"))
    mean = float(np.mean([r["dE"] for r in rows]))
    print(f"\n{name}: mean dE {mean:.1f}   (L, a, b: real | ours)")
    for r in rows:
        print(f"  {r['spot']:18s} {str(r['real']):22s} | {str(r['ours']):22s} dE {r['dE']:5.1f}   speckle {r['speckle'][0]:.2f} | {r['speckle'][1]:.2f}")
    return dict(name=name, mean_dE=round(mean, 1), spots=rows)


def main():
    specs = json.load(open(os.path.join(ROOT, "refs", "match_wild.json")))
    args = [a for a in sys.argv[1:] if a != "--real"]
    if "--real" in sys.argv:
        for n in args or specs:
            real(n, specs[n])
        return
    names = args or [n for n in specs if os.path.exists(os.path.join(MATCH, n + "_ours.png"))]
    got = [compare(n, specs[n]) for n in names]
    with open(os.path.join(MATCH, "all.json"), "w") as f:
        json.dump(got, f, indent=1)
    print("\noverall mean dE", round(float(np.mean([g["mean_dE"] for g in got])), 1))


if __name__ == "__main__":
    main()
