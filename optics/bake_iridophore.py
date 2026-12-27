# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Bake the colour of guanine reflectors against viewing angle, for the iridophore shader.

    uv run optics/bake_iridophore.py [--out DIR] [--stacks 600] [--lights D65,LED-B1,...]

For each reflector of multilayer.REFLECTORS (and a thin herring stack, to show what few crystals give) this finds
the mean reflection spectrum at each angle, turns it into a surface colour for each light (colour.surface_rgb), and
measures how wrong the daylight colour would be under each other light (colour.shortcut_error).

Written to --out (default simulated-medaka/assets/iridophore):
    tables.json   angles; per reflector and light: rgb [angle][3] for unpolarised light, and for s and p alone;
                  per reflector and light: the error of using the D65 table (delta E: largest, mean, and its angle)
    spectra.npz   the spectra themselves, <reflector>_s and <reflector>_p [angle, wavelength]
    colours.png   spectra, colour against angle, and a strip of the colour as a screen shows it
    lights.png    the daylight-table error for each reflector under each light, with true and shortcut colours
Angles are in water (or cytoplasm, which bends light the same), from the reflector's normal.
"""

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import colour as co  # noqa: E402
import multilayer as ml  # noqa: E402

WANTED = {"herring": {}, "herring, 8 crystals": dict(name="herring", crystals=8), "herring, type 1 only": dict(name="herring", type1_share=1.0),
          "ribbonfish": {}, "carp": {}, "whiptail": {}}
LIGHTS = "D65,A,LED-B1,LED-B3,LED-B5,LED-RGB1,FL11,aquarium-blue"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default=os.path.join(HERE, "..", "simulated-medaka", "assets", "iridophore"))
    p.add_argument("--stacks", type=int, default=600)
    p.add_argument("--lights", default=LIGHTS)
    p.add_argument("--seed", type=int, default=2014)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    angles = np.arange(0.0, 90.0, 2.0)
    lights = a.lights.split(",")
    lam = co.WAVELENGTHS

    spectra, tables, errors = {}, {}, {}
    for label, how in WANTED.items():
        how = dict(how)
        rs, rp = ml.reflector(rng, how.pop("name", label), lam, angles, a.stacks, **how)
        spectra[label] = (rs, rp)
        both = (rs + rp) / 2
        tables[label] = {light: {"rgb": co.surface_rgb(both, light).tolist(), "rgb_s": co.surface_rgb(rs, light).tolist(),
                                 "rgb_p": co.surface_rgb(rp, light).tolist()} for light in lights}
        errors[label] = {}
        for light in lights:
            true, made, diff = co.shortcut_error(both, light)
            worst = int(diff.argmax())
            errors[label][light] = {"largest": float(diff.max()), "mean": float(diff.mean()), "at_deg": float(angles[worst]),
                                    "true_rgb": true[worst].tolist(), "shortcut_rgb": made[worst].tolist()}
        print(f"{label:22s} daylight colour at 0, 30, 60, 80 deg:",
              " ".join("(%.2f %.2f %.2f)" % tuple(tables[label]["D65"]["rgb"][int(d // 2)]) for d in (0, 30, 60, 80)), flush=True)

    with open(os.path.join(a.out, "tables.json"), "w") as f:
        json.dump({"angles_deg": angles.tolist(), "wavelengths_nm": [float(lam[0]), float(lam[-1]), 5.0], "stacks": a.stacks,
                   "space": "linear Rec.709", "reflectors": tables, "daylight_table_error": errors}, f)
    np.savez_compressed(os.path.join(a.out, "spectra.npz"), angles=angles, wavelengths=lam,
                        **{f"{k}_{pol}": v[i] for k, v in spectra.items() for i, pol in enumerate("sp")})

    # what the reflectors look like
    fig, axes = plt.subplots(len(WANTED), 3, figsize=(13, 2.5 * len(WANTED)), gridspec_kw=dict(width_ratios=(1.2, 1.2, 1.0)))
    for row, label in zip(axes, WANTED):
        rs, rp = spectra[label]
        both = (rs + rp) / 2
        for deg, shade in ((0, "0.0"), (30, "0.35"), (60, "0.55"), (80, "0.75")):
            row[0].plot(lam, both[int(deg // 2)], color=shade, lw=1.2, label=f"{deg} deg")
        row[0].set(xlim=(380, 780), ylim=(0, 1), ylabel="reflectivity")
        row[0].set_title(label, loc="left", fontsize=9)
        rgb = np.array(tables[label]["D65"]["rgb"])
        for i, c in enumerate(("red", "green", "blue")):
            row[1].plot(angles, rgb[:, i], color=c, lw=1.2)
        row[1].plot(angles, co.surface_rgb(rp, "D65") @ [0.2126, 0.7152, 0.0722], "k:", lw=0.9, label="p alone (brightness)")
        row[1].plot(angles, co.surface_rgb(rs, "D65") @ [0.2126, 0.7152, 0.0722], "k--", lw=0.9, label="s alone")
        row[1].set(xlim=(0, 90), ylim=(0, 1.02), ylabel="surface colour, linear")
        strip = np.stack([co.encode(rgb), co.encode(co.surface_rgb(rs, "D65")), co.encode(co.surface_rgb(rp, "D65"))])
        row[2].imshow(strip, extent=(0, 90, 0, 3), aspect="auto", interpolation="nearest")
        row[2].set_yticks([2.5, 1.5, 0.5], ["unpolarised", "s", "p"], fontsize=8)
    axes[0, 0].legend(fontsize=7, ncol=4, loc="lower center")
    axes[0, 1].legend(fontsize=7, loc="lower left")
    axes[-1, 0].set_xlabel("wavelength (nm)")
    axes[-1, 1].set_xlabel("angle from the normal, in water (deg)")
    axes[-1, 2].set_xlabel("angle (deg): colour in daylight, as shown on a screen")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "colours.png"), dpi=130)

    # what the daylight table costs under other lights
    others = [l for l in lights if l != "D65"]
    fig, ax = plt.subplots(figsize=(1.6 * len(others) + 2.4, 0.9 * len(WANTED) + 1.3))
    ax.set(xlim=(0, len(others)), ylim=(len(WANTED), 0))
    for r, label in enumerate(WANTED):
        for c, light in enumerate(others):
            e = errors[label][light]
            ax.add_patch(plt.Rectangle((c + 0.04, r + 0.08), 0.46, 0.84, color=co.encode(np.array(e["true_rgb"]))))
            ax.add_patch(plt.Rectangle((c + 0.50, r + 0.08), 0.46, 0.84, color=co.encode(np.array(e["shortcut_rgb"]))))
            dark = np.mean(e["true_rgb"]) < 0.35
            ax.text(c + 0.5, r + 0.5, f"{e['largest']:.1f}\nat {e['at_deg']:.0f} deg", ha="center", va="center", fontsize=8,
                    color="white" if dark else "black")
    ax.set_xticks(np.arange(len(others)) + 0.5, others, fontsize=8)
    ax.set_yticks(np.arange(len(WANTED)) + 0.5, list(WANTED), fontsize=8)
    ax.xaxis.tick_top()
    ax.set_title("largest colour difference (delta E) from using the daylight table under another light\n"
                 "left half: true colour of the reflected light; right half: lamp colour x daylight table", fontsize=9, pad=28)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "lights.png"), dpi=130)

    print("\nlargest delta E from using the daylight table (mean in brackets):")
    print(" " * 22 + "".join(f"{l:>15s}" for l in others))
    for label in WANTED:
        print(f"{label:22s}" + "".join(f"{errors[label][l]['largest']:8.2f} ({errors[label][l]['mean']:4.2f})" for l in others))
    print(os.path.abspath(a.out))


if __name__ == "__main__":
    main()
