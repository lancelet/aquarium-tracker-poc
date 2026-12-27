# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Bake a family of guanine reflectors for the iridophore shader: colour against spacing, layers, disorder and angle.

    uv run optics/bake_family.py [--crystal 25] [--type1-share 0.75] [--stacks 200] [--jobs 8] [--out DIR]

A family has one crystal thickness and one mixture of crystal types. Within it the shader may vary, from place
to place on the fish:
    spacing    mean gap between crystals, nm            sets the hue
    layers     number of crystals, 1 to 64              sets the brightness
    disorder   relative s.d. of gap and of crystal thickness (spread evenly, as in jordan2014 section 4)
                                                        low: a colour that moves with angle; high: silver
The colour is for unpolarised light, in linear Rec.709, made exact for each light in turn (see colour.py).

Written to --out (default simulated-medaka/assets/iridophore): family_c<crystal>_m<share>.npz with
    rgb        [light, disorder, spacing, layers, angle, 3], float32
    lights, disorder, spacing, layers, angles      the axes (angles in degrees from the normal, in water)
    crystal, type1_share, stacks
"""

import argparse
import multiprocessing
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import colour as co  # noqa: E402
import multilayer as ml  # noqa: E402

SPACING = np.arange(70.0, 251.0, 10.0)             # 20 nm steps blend badly between entries where the colour is narrow
DISORDER = np.array([0.05, 0.15, 0.25, 0.35, 0.45])
LAYERS = 64
ANGLES = np.arange(0.0, 91.0, 3.0)
LIGHTS = ("D65", "A", "LED-B1", "LED-B3", "LED-B5", "LED-RGB1", "FL11", "aquarium-blue")


def spectra(crystal, gap, disorder, type1_share, stacks, seed, layers=LAYERS, angles=ANGLES):
    """Mean reflectivity for unpolarised light, [layers, angle, wavelength]: entry n-1 is a stack of n crystals."""
    rng = np.random.default_rng(seed)
    lam = co.WAVELENGTHS
    dg = ml.scattered(rng, crystal, disorder, (stacks, layers))
    dc = ml.scattered(rng, gap, disorder, (stacks, layers - 1))
    mix = ml.mixture(rng, dg.shape, type1_share)
    out = np.empty((layers, len(angles), lam.size))
    for i, angle in enumerate(angles):
        angle = min(angle, 89.5)
        if type1_share >= 1.0:
            got = ml.response(dg, dc, lam, angle, "type1")
        else:
            got = ml.response(dg, dc, lam, angle, "mixed", *mix)
        out[:, i] = (got["Rs"].mean(axis=1) + got["Rp"].mean(axis=1)) / 2
    return out


def one(job):
    d, s, crystal, share, stacks = job
    r = spectra(crystal, SPACING[s], DISORDER[d], share, stacks, seed=1000 * d + s)
    return d, s, np.stack([co.surface_rgb(r, light) for light in LIGHTS]).astype(np.float32)


def name(crystal, share):
    return f"family_c{crystal:g}_m{share:g}.npz"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--crystal", type=float, default=25.0)
    p.add_argument("--type1-share", type=float, default=0.75)
    p.add_argument("--stacks", type=int, default=200)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--out", default=os.path.join(HERE, "..", "simulated-medaka", "assets", "iridophore"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rgb = np.empty((len(LIGHTS), len(DISORDER), len(SPACING), LAYERS, len(ANGLES), 3), np.float32)
    jobs = [(d, s, a.crystal, a.type1_share, a.stacks) for d in range(len(DISORDER)) for s in range(len(SPACING))]
    t0 = time.time()
    with multiprocessing.Pool(a.jobs) as pool:
        for done, (d, s, part) in enumerate(pool.imap_unordered(one, jobs), 1):
            rgb[:, d, s] = part
            print(f"{done}/{len(jobs)}  disorder {DISORDER[d]:.2f} spacing {SPACING[s]:.0f}  {time.time() - t0:.0f} s", flush=True)
    path = os.path.join(a.out, name(a.crystal, a.type1_share))
    np.savez_compressed(path, rgb=rgb, lights=np.array(LIGHTS), disorder=DISORDER, spacing=SPACING, layers=np.arange(1, LAYERS + 1),
                        angles=ANGLES, crystal=a.crystal, type1_share=a.type1_share, stacks=a.stacks)
    print(os.path.abspath(path))


if __name__ == "__main__":
    main()
