"""Render the agreement test's scene in Cycles (run inside headless Blender) and save linear EXR.

    Blender -b --factory-startup -P diffrender/cycles_scene.py -- SPEC.json MODE OUT.exr [--samples 512]
            [--set key=value ...] [--lamp-watts-per-radiance X]

MODE  diffuse      every mesh a matte grey (spec["grey"])
      skin         the small port of the skin described in fishmi.py, built here as nodes around the project's own
                   iridophore node group (simulated-medaka/fish/iridophore.py, run unmodified), its mirror set to plain GGX
      skin_multi   the same with the group's mirror as the project has it (multiscatter GGX)
--set overrides a value of the spec, e.g. --set skin.tilt=6 --set light.radiance=20 --set env=0.3

The fish is the library's collection, appended, with its cages evaluated by Blender. Light transport is set to
match Mitsuba's path integrator: no clamping, no glossy filter, no light threshold, no adaptive sampling, a box
pixel filter, `bounces` scattering events after the first. Output is scene-linear Rec.709, no view transform.
The lamp: a Cycles area light of power P "watts" and area A has radiance P / (pi A) in render units (measured
here against Mitsuba with the world black: the ratio came out 1.0000 with this constant, 0.2500 with 4 pi).
--lamp-watts-per-radiance tries another constant in place of pi.
"""

import json
import math
import os
import runpy
import sys

import bpy
from mathutils import Matrix, Vector

args = sys.argv[sys.argv.index("--") + 1:]
spec_path, mode, out = args[:3]
spec = json.load(open(spec_path))
samples, watts = 512, None
i = 3
while i < len(args):
    if args[i] == "--samples":
        samples = int(args[i + 1])
    elif args[i] == "--lamp-watts-per-radiance":
        watts = float(args[i + 1])
    elif args[i] == "--set":
        key, value = args[i + 1].split("=")
        at = spec
        for k in key.split(".")[:-1]:
            at = at[k]
        at[key.split(".")[-1]] = json.loads(value)
    i += 2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(os.environ.get("AQUARIUM_DATA_DIR", os.path.join(ROOT, "data")), "diffrender")
meta = json.load(open(os.path.join(DATA, "input", "model_male_gold.json")))

for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)
with bpy.data.libraries.load(os.path.join(DATA, "input", "model_male_gold.blend"), link=False) as (src, dst):
    dst.collections = [c for c in src.collections if c == meta["collection"]]
col = dst.collections[0]
scene = bpy.context.scene
scene.collection.children.link(col)
col.hide_viewport = False

# camera
cam = spec["camera"]
target, d = Vector(cam["target"]), Vector(cam["direction"]).normalized()
data = bpy.data.cameras.new("side")
data.type, data.ortho_scale, data.clip_start, data.clip_end = "ORTHO", cam["span"], 0.001, 10.0
camera = bpy.data.objects.new("side", data)
scene.collection.objects.link(camera)
camera.location = target + d * cam["distance"]
camera.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()        # looks along -d; world Z up for a side view
scene.camera = camera
scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = cam["width"], cam["height"], 100

lt = spec["light"]
world = bpy.data.worlds.new("even")
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (1, 1, 1, 1)
scene.world = world
lamp_data = None
if lt.get("type", "lamp") == "lobe":
    # the soft light of fishmi.lobe_data, as world nodes: strength = peak * exp(k (dir . d - 1)) + ambient
    az, el = math.radians(lt["az"]), math.radians(lt["el"])
    ld = (math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el))
    k = 1.0 / math.radians(lt["sigma"]) ** 2
    peak = lt["irradiance"] * k / (2.0 * math.pi * (1.0 - math.exp(-2.0 * k)))
    nt = world.node_tree
    geo = nt.nodes.new("ShaderNodeNewGeometry")                 # for the world, Incoming is minus the ray's direction
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    nt.links.new(geo.outputs["Incoming"], dot.inputs[0])
    dot.inputs[1].default_value = tuple(-c for c in ld)
    arg = nt.nodes.new("ShaderNodeMath")
    arg.operation = "MULTIPLY_ADD"
    nt.links.new(dot.outputs["Value"], arg.inputs[0])
    arg.inputs[1].default_value, arg.inputs[2].default_value = k, -k
    ex = nt.nodes.new("ShaderNodeMath")
    ex.operation = "EXPONENT"
    nt.links.new(arg.outputs[0], ex.inputs[0])
    out_ = nt.nodes.new("ShaderNodeMath")
    out_.operation = "MULTIPLY_ADD"
    nt.links.new(ex.outputs[0], out_.inputs[0])
    out_.inputs[1].default_value, out_.inputs[2].default_value = peak, spec["env"]
    nt.links.new(out_.outputs[0], bg.inputs["Strength"])
    world.cycles.sampling_method = "MANUAL"
    world.cycles.sample_map_resolution = 2048
else:
    # lamp: a square facing the target
    ld = Vector(lt["direction"]).normalized()
    lamp_data = bpy.data.lights.new("lamp", "AREA")
    lamp_data.shape, lamp_data.size = "SQUARE", lt["size"]
    area = lt["size"] ** 2
    lamp_data.energy = lt["radiance"] * (watts if watts is not None else math.pi) * area
    lamp_data.color = (1, 1, 1)
    lamp = bpy.data.objects.new("lamp", lamp_data)
    scene.collection.objects.link(lamp)
    lamp.location = target + ld * lt["distance"]
    lamp.rotation_euler = (-ld).to_track_quat("-Z", "Y").to_euler()
    lamp.visible_camera = False
    bg.inputs["Strength"].default_value = spec["env"]


def matte(name, colour):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    n = nt.nodes.new("ShaderNodeBsdfDiffuse")
    n.inputs["Color"].default_value = (*colour, 1.0)
    n.inputs["Roughness"].default_value = 0.0
    nt.links.new(n.outputs[0], nt.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    return mat


def clear(name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    nt.links.new(nt.nodes.new("ShaderNodeBsdfTransparent").outputs[0], nt.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    return mat


def skin(name, p, multi):
    """The port of fishmi.FishSkin, as nodes. Uses shade_medaka's Nodes helper only through iridophore's _Net."""
    iri = runpy.run_path(os.path.join(ROOT, "simulated-medaka", "fish", "iridophore.py"))
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    g = iri["_Net"](nt)

    def attr(a):
        return g.new("ShaderNodeAttribute", attribute_name=a).outputs["Fac"]

    def smooth(x, lo, hi):
        if lo > hi:
            return g.m("SUBTRACT", 1.0, smooth(x, hi, lo))
        n = g.new("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        g.put(x, n.inputs[0])
        n.inputs[1].default_value, n.inputs[2].default_value = lo, hi
        return n.outputs[0]

    mul = lambda a, b: g.m("MULTIPLY", a, b)
    add = lambda a, b: g.m("ADD", a, b)
    inv = lambda a: g.m("SUBTRACT", 1.0, a)
    top = lambda a, b: g.m("MAXIMUM", a, b)
    band = lambda x, lo, hi, soft: mul(smooth(x, lo - soft, lo + soft), smooth(x, hi + soft, hi - soft))
    s, theta, fin, level = attr("s"), attr("theta"), attr("fin"), attr("fin_level")
    flesh = tuple(p["flesh"])
    mel, mel1 = p["melanin"], min(p["melanin"], 1.0)
    back = smooth(theta, -0.15, 0.95)
    ridge = mul(smooth(theta, 1.05, 1.42), smooth(s, 0.16, 0.30))
    crown = mul(smooth(s, 0.40, 0.12), smooth(theta, 0.22, 0.62))
    field = add(add(add(mul(back, 0.33), mul(inv(back), 0.07)), mul(ridge, 0.85)), crown)
    black = g.clamp(mul(field, mel), 0.0, 1.0)
    brown = tuple(c * k for c, k in zip(flesh, (0.60, 0.56, 0.36)))
    pale = tuple(0.5 * (c + k) for c, k in zip(flesh, (0.82, 0.77, 0.72)))
    base = g.mix(mul(smooth(theta, -0.05, 0.55), mel1), flesh, brown)
    base = g.mix(mul(smooth(theta, -0.55, -1.30), 0.40), base, pale)
    colour = g.mix(black, base, (0.012, 0.010, 0.009))
    more = 0.0
    if spec.get("skin_maps"):
        # the fitted maps of fishmi.FishSkin: pictures over (s / 1.21, theta / pi + 1/2), read bilinearly
        import numpy as np
        with np.load(spec["skin_maps"]) as f:
            tint_px, silver_px = f["tint"].astype(np.float32), f["silver"].astype(np.float32)
        h, w = tint_px.shape[:2]
        uv = g.new("ShaderNodeCombineXYZ")
        g.put(g.m("DIVIDE", s, 1.21), uv.inputs["X"])
        g.put(add(g.m("DIVIDE", theta, math.pi), 0.5), uv.inputs["Y"])

        def picture(name, px):
            img = bpy.data.images.new(name, w, h, alpha=False, float_buffer=True, is_data=True)
            img.colorspace_settings.name = "Non-Color"
            rgba = np.ones((h, w, 4), np.float32)
            rgba[..., :3] = px.reshape(h, w, -1)
            img.pixels.foreach_set(rgba.ravel())
            img.update()
            img.pack()
            tex = g.new("ShaderNodeTexImage", image=img, interpolation="Linear", extension="EXTEND")
            g.put(uv.outputs[0], tex.inputs["Vector"])
            return tex.outputs["Color"]

        colour = g.colour("MULTIPLY", colour, picture("tint map", tint_px))
        cap = g.new("ShaderNodeMix", data_type="RGBA", blend_type="DARKEN")
        cap.inputs[0].default_value = 1.0
        g.put(colour, cap.inputs[6])
        cap.inputs[7].default_value = (0.98, 0.98, 0.98, 1.0)
        colour = cap.outputs[2]
        grey = g.new("ShaderNodeSeparateColor")
        g.put(picture("silver map", silver_px), grey.inputs[0])
        more = grey.outputs[0]
    cover = mul(mul(band(s, 0.165, 0.245, 0.040), band(theta, -0.85, 0.25, 0.28)), 0.85)
    throat = mul(mul(band(s, 0.05, 0.25, 0.03), smooth(theta, -0.15, -0.75)), 0.675)
    cheek = mul(mul(band(s, 0.035, 0.18, 0.03), band(theta, -0.80, 0.22, 0.18)), 0.55)
    silver = add(add(mul(top(top(cover, throat), cheek), p["silver_cover"]), p["silver_flank"]), more)
    silver = mul(g.clamp(silver, 0.0, 1.0), inv(mul(black, 0.85)))
    on_fin = mul(smooth(fin, 0.5, 0.6), smooth(level, 0.02, 0.22))
    colour = g.mix(on_fin, colour, tuple(p["fin_colour"]))
    silver = mul(silver, inv(on_fin))

    group = iri["group"](25)
    if not multi:
        for n in group.nodes:
            if n.bl_idname == "ShaderNodeBsdfAnisotropic":
                n.distribution = "GGX"
    ref = g.new("ShaderNodeGroup", node_tree=group)
    for key, value in (("Spacing", p["spacing"]), ("Layers", p["layers"]), ("Disorder", p["disorder"]), ("Tilt Spread", p["tilt"]),
                       ("Transmit", 0.0)):
        ref.inputs[key].default_value = value
    ref.inputs["Filter"].default_value = (1, 1, 1, 1)
    g.put(colour, ref.inputs["Backing"])
    ground = g.new("ShaderNodeBsdfDiffuse")
    ground.inputs["Roughness"].default_value = 0.0
    g.put(colour, ground.inputs["Color"])
    both = g.new("ShaderNodeMixShader")
    g.put(silver, both.inputs[0])
    nt.links.new(ground.outputs[0], both.inputs[1])
    nt.links.new(ref.outputs["BSDF"], both.inputs[2])
    nt.links.new(both.outputs[0], g.new("ShaderNodeOutputMaterial").inputs["Surface"])
    return mat


parts = {v: k.replace("match_male_gold_", "") for k, v in meta["parts"].items()}
skin_mat = skin("skin port", spec["skin"], mode == "skin_multi") if mode != "diffuse" else None
for ob in [o for o in col.all_objects if o.type == "MESH"]:
    ob.hide_viewport = False
    ob.shadow_terminator_geometry_offset = 0.0
    ob.shadow_terminator_shading_offset = 0.0
    key = parts[ob.name]
    slots = ob.data.materials
    for j in range(len(slots)):
        stem = key + (f"__{j}" if len(slots) > 1 else "")
        if mode == "diffuse":
            slots[j] = matte("grey", [spec["grey"]] * 3)
        elif stem == "body__0":
            slots[j] = skin_mat
        elif stem == "body__1":
            slots[j] = clear("clear")
        else:
            slots[j] = matte(stem, spec["other"].get(stem, spec["other"]["rest"]))

scene.render.engine = "CYCLES"
c = scene.cycles
c.device = "CPU"
c.samples = samples
c.use_adaptive_sampling = False
c.use_denoising = False
c.max_bounces = c.diffuse_bounces = c.glossy_bounces = c.transmission_bounces = spec["bounces"]
c.transparent_max_bounces = 64
c.min_light_bounces = c.min_transparent_bounces = 0
c.sample_clamp_direct = c.sample_clamp_indirect = 0.0
c.blur_glossy = 0.0
c.caustics_reflective = c.caustics_refractive = True
c.light_sampling_threshold = 0.0
c.pixel_filter_type = "BOX"
c.use_light_tree = False
scene.render.film_transparent = False
scene.render.threads_mode = "FIXED"
scene.render.threads = 6
scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "None"
scene.view_settings.exposure, scene.view_settings.gamma = 0.0, 1.0
im = scene.render.image_settings
im.file_format, im.color_mode, im.color_depth, im.exr_codec = "OPEN_EXR", "RGB", "32", "ZIP"
scene.render.filepath = out
scene.render.use_file_extension = False
os.makedirs(os.path.dirname(out), exist_ok=True)
bpy.ops.render.render(write_still=True)
print("cycles wrote", out, "lamp watts", lamp_data.energy if lamp_data else None, "exr colourspace", im.linear_colorspace_settings.name,
      "working space", getattr(bpy.data, "colorspace", None) or "default")
