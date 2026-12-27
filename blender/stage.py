"""A standard stage for judging a fish's shading as it moves: three lights and a following camera, in Cycles.

Run inside Blender after build_medaka.py has built and animated a fish:

    stage = runpy.run_path(".../blender/stage.py")
    stage["setup"]("medaka_rig")

Everything it makes lives in the collection "stage" and is rebuilt from scratch each time.

The camera is a long lens held close, off the fish's front quarter and a little above it. It does not copy the
fish's every wriggle: the fish's path and heading are smoothed over about a second and the camera rides that
smoothed path, while its aim follows the fish itself more closely. The lights ride the same smoothed path without
turning, so the fish is lit the same way throughout and the light direction stays fixed in the world.
"""

import math

import bpy
import numpy as np
from mathutils import Vector

# Camera: where it sits relative to the smoothed fish (m), in the fish's own heading: ahead, to its left, above
CAMERA_OFFSET = (0.058, 0.112, 0.036)
LENS_MM = 85.0
FILM_FSTOP = 36.0        # for film=True: gentler, so depth shows
FSTOP = 64.0            # at this magnification anything wider leaves only the eye in focus
# Lights: offset from the smoothed fish in world axes (m), size (m), power (W), colour
LIGHTS = {
    "key": ((0.07, 0.05, 0.22), 0.07, 1.4, (1.0, 0.96, 0.90)),      # from above and ahead, as daylight into a tank
    "fill": ((0.08, 0.22, -0.03), 0.30, 0.03, (0.75, 0.88, 1.0)),   # low from the camera's side, to open the belly
    "rim": ((-0.09, -0.17, 0.07), 0.08, 0.9, (0.92, 1.0, 1.0)),     # from behind, to show fins and edges through
}
CATCH = ((0.020, 0.055, 0.0), 0.030, 0.22)        # beside the lens: offset in the camera's own axes (m), size (m), power (W)
# The backdrop is a planted tank far out of focus: soft patches of colour all round, which also light the fish and
# show in whatever on it is a mirror.
BACKDROP = {"surface": (1.30, 1.45, 1.60), "ripple": (2.4, 2.5, 2.5),      # the lit water surface overhead, and its bright patches
            "water": (0.30, 0.42, 0.56), "deep": (0.14, 0.21, 0.30),         # open water at the fish's level, darker with depth
            "plant": (0.10, 0.20, 0.06), "leaf": (0.32, 0.42, 0.14),         # plants, through the middle and low
            "substrate": (0.20, 0.14, 0.09), "gravel": (0.40, 0.30, 0.20)}   # the bed below, and its paler stones


def _smooth(a, half):
    """Moving average with a Hann window of +-half samples, edges held."""
    a = np.asarray(a, float)
    w = np.hanning(2 * half + 3)[1:-1]
    w /= w.sum()
    pad = np.concatenate([np.repeat(a[:1], half, axis=0), a, np.repeat(a[-1:], half, axis=0)])
    return np.stack([np.convolve(pad[:, c], w, mode="valid") for c in range(a.shape[1])], axis=1)


def setup(rig_name="medaka_rig", head_bone="head", samples=96, resolution=(1920, 1080), offset=None, film=False, eye_bone="eye_L"):
    """offset: where the camera sits (ahead, to the left, above; m) if not CAMERA_OFFSET, e.g. (0, 0.16, 0) for a side view."""
    sc = bpy.context.scene
    rig = bpy.data.objects[rig_name]
    coll = bpy.data.collections.get("stage")
    if coll:
        for ob in list(coll.objects):
            bpy.data.objects.remove(ob, do_unlink=True)
    else:
        coll = bpy.data.collections.new("stage")
        sc.collection.children.link(coll)

    # where the fish is and which way it faces, frame by frame (meshes switched off meanwhile: only the bones matter)
    frames = list(range(sc.frame_start, sc.frame_end + 1))
    tail_bone = sorted(b.name for b in rig.data.bones if b.name.startswith("spine_"))[-1]
    meshes = [ob for ob in bpy.data.objects if ob.type == "MESH" and not ob.hide_viewport]
    for ob in meshes:
        ob.hide_viewport = True
    at, facing = [], []
    try:
        for f in frames:
            sc.frame_set(f)
            head = rig.pose.bones[head_bone]
            at.append(rig.matrix_world @ ((head.tail + rig.pose.bones[tail_bone].tail) / 2))   # midway, nose to tail base
            d = rig.matrix_world.to_3x3() @ (head.tail - head.head)
            facing.append(math.atan2(d.y, d.x))
    finally:
        for ob in meshes:
            ob.hide_viewport = False
    fps = sc.render.fps
    at = np.array([p[:] for p in at])
    path = _smooth(at, fps)                                  # about a second either way
    aim = _smooth(at, fps // 4)
    turn = _smooth(np.unwrap(facing)[:, None], int(1.5 * fps))[:, 0]

    def empty(name):
        ob = bpy.data.objects.new(name, None)
        ob.empty_display_size = 0.005
        coll.objects.link(ob)
        return ob

    dolly, look = empty("stage_dolly"), empty("stage_aim")
    cam_d = bpy.data.cameras.new("stage_camera")
    cam_d.lens, cam_d.sensor_width = LENS_MM, 36.0
    cam_d.clip_start, cam_d.clip_end = 0.01, 20.0
    cam_d.dof.use_dof, cam_d.dof.focus_object, cam_d.dof.aperture_fstop = True, look, FSTOP
    cam = bpy.data.objects.new("stage_camera", cam_d)
    coll.objects.link(cam)
    follow = cam.constraints.new("TRACK_TO")
    follow.target, follow.track_axis, follow.up_axis = look, "TRACK_NEGATIVE_Z", "UP_Y"
    ahead, left, up = offset or CAMERA_OFFSET
    for i, f in enumerate(frames):
        c, s = math.cos(turn[i]), math.sin(turn[i])
        dolly.location = path[i]
        look.location = aim[i]
        cam.location = Vector(path[i]) + Vector((c * ahead - s * left, s * ahead + c * left, up))
        for ob in (dolly, look, cam):
            ob.keyframe_insert("location", frame=f)

    for name, (offset, size, power, colour) in LIGHTS.items():
        ld = bpy.data.lights.new("stage_" + name, "AREA")
        ld.shape, ld.size, ld.energy, ld.color = "DISK", size, power, colour
        ob = bpy.data.objects.new("stage_" + name, ld)
        coll.objects.link(ob)
        ob.parent = dolly                                   # rides with the fish, never turns
        ob.location = offset
        ob.rotation_euler = (-Vector(offset)).to_track_quat("-Z", "Y").to_euler()

    # a small lamp beside the lens, as a photographer's flash or the window behind them: it is what the fish's
    # mirrors (iris, gill cover, scales) throw back at the camera, and it puts the point of light in the eye
    ld = bpy.data.lights.new("stage_catch", "AREA")
    ld.shape, ld.size, ld.energy, ld.color = "DISK", CATCH[1], CATCH[2], (1.0, 0.98, 0.95)
    catch = bpy.data.objects.new("stage_catch", ld)
    coll.objects.link(catch)
    catch.parent = cam
    catch.location = CATCH[0]

    world = bpy.data.worlds.get("stage_world") or bpy.data.worlds.new("stage_world")
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    look = nt.nodes.new("ShaderNodeTexCoord")                # "Generated" is the direction looked along
    split = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(look.outputs["Generated"], split.inputs[0])

    def cloud(scale, offset, lo, hi):
        """Soft blobs: where a smooth noise rises from lo to hi."""
        shift = nt.nodes.new("ShaderNodeVectorMath")
        shift.inputs[1].default_value = (offset, offset * 0.7, offset * 1.3)
        nt.links.new(look.outputs["Generated"], shift.inputs[0])
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value, noise.inputs["Detail"].default_value = scale, 0.0
        nt.links.new(shift.outputs[0], noise.inputs["Vector"])
        ramp = nt.nodes.new("ShaderNodeMapRange")
        ramp.interpolation_type = "SMOOTHSTEP"
        ramp.inputs[1].default_value, ramp.inputs[2].default_value = lo, hi
        nt.links.new(noise.outputs[0], ramp.inputs[0])
        return ramp.outputs[0]

    def blend(factor, a, b):
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        for value, socket in ((factor, mix.inputs[0]), (a, mix.inputs[6]), (b, mix.inputs[7])):
            if isinstance(value, bpy.types.NodeSocket):
                nt.links.new(value, socket)
            elif isinstance(value, tuple):
                socket.default_value = (*value, 1.0)
            else:
                socket.default_value = value
        return mix.outputs[2]

    height = nt.nodes.new("ShaderNodeMapRange")
    height.inputs[1].default_value, height.inputs[2].default_value = -0.7, 0.9
    nt.links.new(split.outputs[2], height.inputs[0])
    low = nt.nodes.new("ShaderNodeMapRange")
    low.inputs[1].default_value, low.inputs[2].default_value = 0.10, -0.25
    nt.links.new(split.outputs[2], low.inputs[0])
    def times(x, y):
        n = nt.nodes.new("ShaderNodeMath")
        n.operation = "MULTIPLY"
        nt.links.new(x, n.inputs[0])
        nt.links.new(y, n.inputs[1])
        return n.outputs[0]

    def zone(lo, hi):
        """0 looking along directions lower than lo (by height, -1 down to 1 up), 1 above hi."""
        n = nt.nodes.new("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP"
        a_, b_ = (lo, hi) if lo < hi else (hi, lo)
        n.inputs[1].default_value, n.inputs[2].default_value = a_, b_
        if lo > hi:
            n.inputs[3].default_value, n.inputs[4].default_value = 1.0, 0.0
        nt.links.new(split.outputs[2], n.inputs[0])
        return n.outputs[0]

    colour = blend(height.outputs[0], BACKDROP["deep"], BACKDROP["water"])
    mid = times(zone(-0.75, -0.45), zone(0.40, 0.10))                         # the band the plants stand in
    colour = blend(times(cloud(4.5, 0.0, 0.38, 0.66), mid), colour, BACKDROP["plant"])
    colour = blend(times(cloud(7.0, 5.0, 0.48, 0.72), mid), colour, BACKDROP["leaf"])
    bed = zone(-0.50, -0.72)
    colour = blend(bed, colour, BACKDROP["substrate"])
    colour = blend(times(cloud(9.0, 9.0, 0.45, 0.70), bed), colour, BACKDROP["gravel"])
    top = zone(0.30, 0.62)
    colour = blend(top, colour, BACKDROP["surface"])
    colour = blend(times(cloud(5.0, 13.0, 0.52, 0.72), top), colour, BACKDROP["ripple"])
    bg = nt.nodes.new("ShaderNodeBackground")
    end = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(colour, bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], end.inputs["Surface"])
    sc.world = world

    sc.camera = cam
    sc.render.engine = "CYCLES"
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = resolution
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "AgX"
    if film:
        # as a wildlife unit's long macro lens would see it: the eye held sharp and the tail just starting to
        # soften, and each frame exposed for half its duration so quick fins and turns smear a little
        focus = empty("stage_focus")
        hold = focus.constraints.new("COPY_LOCATION")
        hold.target, hold.subtarget = rig, eye_bone
        cam_d.dof.focus_object, cam_d.dof.aperture_fstop = focus, FILM_FSTOP
        cam_d.dof.aperture_blades, cam_d.dof.aperture_ratio = 9, 1.0
        sc.render.use_motion_blur = True
        sc.render.motion_blur_shutter = 0.5
    else:
        sc.render.use_motion_blur = False
    sc.frame_set(sc.frame_start)
    return {"collection": coll, "camera": cam, "dolly": dolly, "aim": look}
