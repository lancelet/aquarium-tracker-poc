"""Write the fish asset file: the female and male medaka and what they depend on, out of a saved Blender session.

    blender -b SESSION.blend -P fish/make_asset.py -- --out data/assets/medaka.blend

The session file holds much else (the scans, a first model, photo-matching copies, a shading stage). Only the two
collections the generator appends are written, with every datablock they reach: meshes, skeletons, drivers,
materials, node groups, images. Run once, on 2026-12-27, on the session saved as looks_gummy_v7/tub.blend (see
README.md, "The fish"); kept as the record of how medaka.blend was made.
"""
import argparse
import sys

import bpy

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--collections", default="medaka,medaka_male")
a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
blocks = {bpy.data.collections[name] for name in a.collections.split(",")}
bpy.data.libraries.write(a.out, blocks, fake_user=True, compress=True)
print("ASSET wrote", a.out, sorted(b.name for b in blocks))
