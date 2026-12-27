"""Render the staged animation frame by frame, without a window, and say how it is going.

    /Applications/Blender.app/Contents/MacOS/Blender -b data/assets/medaka.blend -P blender/render_movie.py -- \\
        --out data/renders/movie/frames [--start 1 --end 288 --step 1 --samples 128]

The .blend must already hold the built, animated, shaded fish and the stage (camera, lights, backdrop). Frames
that already exist are skipped, so a stopped run can be started again and carries on; two runs given different
ranges can share the work. Progress goes to <out>/progress.txt. Make the movie afterwards with
scripts/encode_movie.sh.
"""

import argparse
import os
import sys
import time

import bpy

args = argparse.ArgumentParser()
args.add_argument("--out", required=True)
args.add_argument("--start", type=int)
args.add_argument("--end", type=int)
args.add_argument("--step", type=int, default=1)
args.add_argument("--samples", type=int)
args.add_argument("--percent", type=int, help="size, as a percentage of the scene's resolution")
a = args.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])

sc = bpy.context.scene
os.makedirs(a.out, exist_ok=True)
start, end = a.start or sc.frame_start, a.end or sc.frame_end
if a.samples:
    sc.cycles.samples = a.samples
if a.percent:
    sc.render.resolution_percentage = a.percent
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_depth = "16"

# render on the graphics card if there is one
prefs = bpy.context.preferences.addons["cycles"].preferences
for kind in ("OPTIX", "CUDA", "METAL"):
    try:
        prefs.compute_device_type = kind
        prefs.get_devices()
        if any(d.type == kind for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == kind
            sc.cycles.device = "GPU"
            break
    except TypeError:
        continue

frames = [f for f in range(start, end + 1, a.step)]
todo = [f for f in frames if not os.path.exists(os.path.join(a.out, f"frame_{f:04d}.png"))]
done, t0 = 0, time.time()
for f in todo:
    path = os.path.join(a.out, f"frame_{f:04d}.png")
    if os.path.exists(path):                                 # another run got there first
        continue
    sc.frame_set(f)
    for ob in sc.objects:                                    # the scales read the posed skin: make sure it is current
        ob.update_tag()
    bpy.context.view_layer.update()
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    done += 1
    each = (time.time() - t0) / done
    left = sum(1 for g in frames if not os.path.exists(os.path.join(a.out, f"frame_{g:04d}.png")))
    with open(os.path.join(a.out, "progress.txt"), "w") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  frame {f} done; {len(frames) - left}/{len(frames)} frames exist; "
                 f"{each:.0f} s a frame here; about {left * each / 3600:.1f} h left at this rate\n")
print("render_movie: finished")
