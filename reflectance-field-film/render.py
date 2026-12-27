"""Render frames of one shot of the film file, without a window.

    /Applications/Blender.app/Contents/MacOS/Blender -b -y reflectance-field-film/data/fingerprint.blend -P reflectance-field-film/render.py -- \\
        --scene s2_light --frames 1,180,360 --out reflectance-field-film/data/preview [--samples 48 --percent 100 --device gpu]

--frames takes single frames and ranges with a step ("1,90,180" or "1-360:4"). Existing files are skipped.
Files are written as <out>/<scene>_<frame>.png. One of these at a time on the Mac: the fish is heavy.
"""

import argparse
import os
import sys
import time

import bpy

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--frames", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--samples", type=int, default=48)
ap.add_argument("--percent", type=int, default=100)
ap.add_argument("--device", default="gpu")
ap.add_argument("--tag", default="")
a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])

frames = []
for part in a.frames.split(","):
    if "-" in part:
        rng, _, step = part.partition(":")
        lo, hi = (int(v) for v in rng.split("-"))
        frames += list(range(lo, hi + 1, int(step or 1)))
    else:
        frames.append(int(part))

sc = bpy.data.scenes[a.scene]
bpy.context.window.scene = sc
sc.cycles.samples = a.samples
sc.render.resolution_percentage = a.percent
sc.render.image_settings.file_format = "PNG"
sc.render.use_persistent_data = True
if a.device == "gpu":
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "METAL"
    sc.cycles.device = "GPU"
else:
    sc.cycles.device = "CPU"
os.makedirs(a.out, exist_ok=True)
for f in frames:
    path = os.path.join(a.out, f"{a.scene}{a.tag}_{f:04d}.png")
    if os.path.exists(path):
        continue
    t = time.time()
    sc.frame_set(f)
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True, scene=sc.name)
    print(f"FILM {a.scene} frame {f}: {time.time() - t:.1f}s", flush=True)
print("FILM render finished", flush=True)
