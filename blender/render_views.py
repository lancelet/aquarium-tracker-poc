"""Render a fixed set of comparison views of the staged fish, without a window.

    blender -b scene.blend -P blender/render_views.py -- --out DIR [--frame 150] [--samples 128] [--views side,top]

Each view is a camera placed relative to the stage's dolly (which travels and turns with the fish) and aimed at
the stage's aim point. The scene file is only read: nothing is saved back.
"""
import argparse
import sys
import time

import bpy
from mathutils import Vector

# name: (offset from the dolly in its own axes (m): along the fish, to its left, up; lens mm; width; height)
VIEWS = {
    "side": ((0.0, 0.16, 0.004), 85, 3840, 1400),            # strict side view, to crop head and tail from
    "threequarter": ((0.10, 0.11, 0.07), 85, 2560, 1440),    # from ahead and above
    "top": ((0.0, 0.004, 0.17), 85, 2560, 1100),             # from straight above
    "low": ((0.05, 0.14, -0.05), 85, 2560, 1440),            # from a little below, toward the surface
    "film": (None, None, 1920, 1080),                        # the stage's own film camera
}


def use_gpu():
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA", "METAL"):
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue
        prefs.get_devices()
        found = [d for d in prefs.devices if d.type == kind]
        if found:
            for d in prefs.devices:
                d.use = d.type == kind
            bpy.context.scene.cycles.device = "GPU"
            return kind
    return "CPU"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--frame", type=int, default=150)
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--views", default=",".join(VIEWS))
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
    sc = bpy.context.scene
    print("VIEWS device", use_gpu(), flush=True)
    sc.frame_set(args.frame)
    sc.cycles.samples = args.samples
    sc.render.use_border = False
    sc.render.resolution_percentage = 100
    sc.render.use_motion_blur = False
    sc.render.image_settings.file_format = "PNG"
    dolly, aim, film = (bpy.data.objects[n] for n in ("stage_dolly", "stage_aim", "stage_camera"))
    data = bpy.data.cameras.new("view")
    data.clip_start, data.clip_end = film.data.clip_start, film.data.clip_end
    cam = bpy.data.objects.new("view", data)
    sc.collection.objects.link(cam)
    track = cam.constraints.new("TRACK_TO")
    track.target, track.track_axis, track.up_axis = aim, "TRACK_NEGATIVE_Z", "UP_Y"
    for name in args.views.split(","):
        offset, lens, w, h = VIEWS[name]
        if offset is None:
            sc.camera = film
        else:
            bpy.context.view_layer.update()
            cam.location = dolly.matrix_world @ Vector(offset)
            data.lens = lens
            sc.camera = cam
        catch = bpy.data.objects.get("stage_catch")           # the lamp beside the lens goes with whichever camera is in use
        if catch:
            catch.parent = sc.camera
        sc.render.resolution_x, sc.render.resolution_y = w, h
        sc.render.filepath = f"{args.out}/{name}.png"
        t = time.time()
        bpy.ops.render.render(write_still=True)
        print(f"VIEWS {name} {time.time() - t:.1f}s", flush=True)


main()
