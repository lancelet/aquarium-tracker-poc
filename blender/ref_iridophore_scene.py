"""Build the reference file for the iridophore node group, and test the group in it.

    blender -b --factory-startup -P blender/ref_iridophore_scene.py -- [--out DIR] [--light D65] [--samples 64]
                                                                       [--crystals 25,80] [--skip-sheets] [--skip-physics]

Needs the tables of optics/bake_family.py. Writes, under --out (default data/assets/ref_iridophore):
    ref_iridophore.blend   scenes "measure", "controls ..." and "layers", holding the node groups
    measure.json           the tests' results; measure/*.exr their pictures
    controls_c<N>.png      what each input does, for the family of crystal thickness N
    layers.png             the presets over black, white and flesh, and under yellow pigment

Scene "measure": the tests (see measure()). A perfectly smooth ball of a reflector, alone in an evenly white
world, seen from far away (a camera without perspective). Each point of the ball is then seen at a known angle to
its surface, from 0 at the middle to 90 degrees at the rim, and what it shows is white light times the reflector's
colour at that angle. So the picture, read along a radius, must be the table. Further tests of the same kind
check each input and output of the group. If any fails the script stops and writes no file.

The sheets are balls in light like that under water, bright above and dim below, with one small lamp. They do
not mirror each other. To be judged by eye.
"""

import argparse
import json
import math
import os
import runpy
import sys

import bpy
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
iri = runpy.run_path(os.path.join(HERE, "..", "simulated-medaka", "fish", "iridophore.py"))
SIZE = 400


def ball(name, at, mat, radius=1.0, fine=1):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=256 * fine, ring_count=128 * fine, radius=radius, location=at)
    ob = bpy.context.object
    ob.name = name
    bpy.ops.object.shade_smooth()
    ob.data.materials.append(mat)
    return ob


def fresh_scene(name):
    scene = bpy.data.scenes.new(name)
    bpy.context.window.scene = scene
    scene.render.engine = "CYCLES"
    scene.world = bpy.data.worlds.new(name)
    scene.world.use_nodes = True                                            # not needed from Blender 6
    return scene


def shot(scene, path):
    """Render the scene to an EXR and give its pixels back, [row, column, rgb], linear."""
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True, scene=scene.name)
    img = bpy.data.images.load(path)
    px = np.empty(SIZE * SIZE * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(SIZE, SIZE, 4)[..., :3]


def measure(a, out):
    """The tests. Each is a line of the report: what was measured, the most it may be, pass or fail."""
    scene = fresh_scene("measure")
    back = scene.world.node_tree.nodes["Background"]
    back.inputs["Color"].default_value, back.inputs["Strength"].default_value = (1, 1, 1, 1), 1.0
    cam = bpy.data.objects.new("measure_camera", bpy.data.cameras.new("measure_camera"))
    cam.data.type, cam.data.ortho_scale, cam.location = "ORTHO", 2.0, (0, 0, 10)
    scene.collection.objects.link(cam)
    scene.camera = cam
    r = scene.render
    r.resolution_x = r.resolution_y = SIZE
    r.resolution_percentage = 100
    r.image_settings.file_format, r.image_settings.color_depth = "OPEN_EXR", "32"
    c = scene.cycles
    c.samples, c.use_denoising, c.filter_width = 32, False, 0.01
    c.max_bounces = c.glossy_bounces = c.transparent_max_bounces = c.transmission_bounces = c.diffuse_bounces = 128
    c.sample_clamp_direct = c.sample_clamp_indirect = 0.0
    c.caustics_reflective = c.caustics_refractive = True
    c.blur_glossy = 0.0
    shots = os.path.join(out, "measure")
    os.makedirs(shots, exist_ok=True)
    ys, xs = np.mgrid[0:SIZE, 0:SIZE]
    rad = np.hypot((xs + 0.5) / SIZE * 2 - 1, (ys + 0.5) / SIZE * 2 - 1)
    seen_at = np.degrees(np.arcsin(np.minimum(rad, 1.0)))
    inner = rad < np.sin(np.radians(85.0))
    report, count = [], [0]

    # one ball for every test: facets of 0.35 degrees (at the rim a coarser ball shows its facets' normals, not a sphere's)
    the_ball = ball("measure ball", (0, 0, 0), bpy.data.materials.new("none"), fine=4)
    bpy.ops.mesh.primitive_plane_add(size=4, location=(0, 0, 0))
    flat = bpy.context.object
    flat.name = "measure square"
    bpy.ops.mesh.primitive_plane_add(size=40, location=(0, 0, -3))
    sheet = bpy.context.object
    sheet.name = "bright sheet"
    glow = bpy.data.materials.new("bright sheet")
    glow.use_nodes = True
    glow.node_tree.nodes["Principled BSDF"].inputs["Emission Color"].default_value = (1, 1, 1, 1)
    glow.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 50.0
    sheet.data.materials.append(glow)

    def see(ob, mat, sheet_on=False, world=1.0):
        the_ball.hide_render, flat.hide_render, sheet.hide_render = ob is not the_ball, ob is not flat, not sheet_on
        back.inputs["Strength"].default_value = world
        ob.data.materials.clear()
        ob.data.materials.append(mat)
        count[0] += 1
        return shot(scene, os.path.join(shots, f"{count[0]:02d}.exr"))

    def note(test, what, value, limit, detail=""):
        ok = bool(value <= limit)
        report.append({"test": test, "of": what, "measured": float(value), "limit": limit, "pass": ok, "detail": detail, "picture": f"{count[0]:02d}.exr"})
        print(f"{test:8s} {what:52s} {value:8.4f}  (limit {limit})  {'pass' if ok else 'FAIL'}  {detail}", flush=True)

    def made(tag, **how):
        how = dict(dict(tilt=0.0, light=a.light), **how)
        return iri["material"](f"measure {tag} {count[0]}", **how)

    def said(how):
        return ", ".join(f"{k} {v:g}" if isinstance(v, (int, float)) else f"{k} {v}" for k, v in how.items())

    def table(how, degrees):
        angles, rgb = iri["reflectance"](how["spacing"], how["layers"], how["disorder"], how.get("crystal", 25), light=how.get("light", a.light))
        return np.stack([np.interp(degrees, angles, rgb[:, ch]) for ch in range(3)], axis=-1)

    first = a.crystals[0]
    silver = dict(crystal=first, spacing=190, layers=40, disorder=0.45)
    blue = dict(crystal=first, spacing=90, layers=12, disorder=0.05)

    # 1. table: the smooth ball in a white world is the table, at settings that are entries of the table...
    settings = [silver, blue, dict(crystal=first, spacing=150, layers=20, disorder=0.25), dict(crystal=first, spacing=230, layers=4, disorder=0.35),
                dict(blue, light="LED-B1")] + [dict(silver, crystal=k) for k in a.crystals[1:]]
    # ...and at settings between entries, where the nodes must blend the entries around as reflectance() does
    between = [dict(crystal=first, spacing=137, layers=17.4, disorder=0.21), dict(crystal=first, spacing=203, layers=2.5, disorder=0.41),
               dict(crystal=first, spacing=40, layers=90, disorder=0.9)]         # the last is outside the table: it must hold at the edge
    for how in settings + between:
        px = see(the_ball, made("table", **how))
        diff = np.abs(px[inner] - table(how, seen_at[inner])).max(axis=1)
        note("table" if how in settings else "between", said(how), diff.max(), 0.01, f"worst at {seen_at[inner][diff.argmax()]:.1f} deg, mean {diff.mean():.5f}")

    # 2. physics: between entries, how far is the blend from the optics worked afresh? This tests the table's
    #    fineness, not the wiring, and is slow: the optics are run here.
    if not a.skip_physics:
        sys.path.insert(0, os.path.join(ROOT, "optics"))
        import bake_family
        import colour as co
        for how in between[:2]:
            spectra = bake_family.spectra(how["crystal"], how["spacing"], how["disorder"], 0.75, 300, seed=7, layers=int(math.ceil(how["layers"])))
            lo, f = int(math.floor(how["layers"])) - 1, how["layers"] % 1.0
            fresh = co.surface_rgb(spectra[lo] * (1 - f) + spectra[min(lo + 1, len(spectra) - 1)] * f, a.light)
            _, blend = iri["reflectance"](how["spacing"], how["layers"], how["disorder"], how["crystal"], light=a.light)
            diff = np.abs(blend - fresh).max(axis=1)
            note("physics", said(how), diff.max(), 0.04, f"table blend against optics; worst at {bake_family.ANGLES[diff.argmax()]:.0f} deg, mean {diff.mean():.4f}")

    # 3. nothing lost. In a white world, with nothing absorbing, the ball must vanish (1.0 everywhere, in the mean:
    #    single pixels are noisy, since light inside a good mirror rattles about before it leaves):
    #    with Transmit 1, reflected + passed on = 1; with a white Backing, reflected + returned by the backing = 1.
    for tag, how in (("Transmit 1", dict(transmit=1.0)), ("Backing white", dict(backing=(1, 1, 1)))):
        for which, base in (("silver", silver), ("blue", blue)):
            px = see(the_ball, made("lost", **base, **how))
            note("lost", f"{which}, {tag}", np.abs(px[inner].mean(axis=0) - 1.0).max(), 0.005,
                 f"mean less 1; median pixel {np.median(px[inner]):.4f}, 99th centile {np.percentile(px[inner], 99):.3f}")

    # 4. backing: over grey (0.5) the ball must show R + (1-R)^2 B / (1 - R B) at each angle
    px = see(the_ball, made("backing", **blue, backing=(0.5, 0.5, 0.5)))
    rr = table(blue, seen_at[inner])
    diff = px[inner] - (rr + (1 - rr) ** 2 * 0.5 / (1 - rr * 0.5))
    # the matte part is noisy pixel by pixel, so the test is of bias: the mean error, in rings of 10 degrees
    rings = [np.abs(diff[(seen_at[inner] >= lo) & (seen_at[inner] < lo + 10)].mean(axis=0)).max() for lo in range(0, 80, 10)]
    note("backing", "blue over grey 0.5", max(rings), 0.003, f"largest mean error of a 10 deg ring; median pixel off by {np.median(np.abs(diff)):.4f}")

    # 5. filter: under a filter of (0.9, 0.6, 0.3), over black, the ball must show filter^2 x table
    px = see(the_ball, made("filter", **silver, filter=(0.9, 0.6, 0.3)))
    diff = np.abs(px[inner] - np.array([0.9, 0.6, 0.3]) ** 2 * table(silver, seen_at[inner])).max(axis=1)
    note("filter", "silver under (0.9, 0.6, 0.3)", diff.max(), 0.01, f"worst at {seen_at[inner][diff.argmax()]:.1f} deg")

    # 6. nothing leaks: with Transmit 0 and a black Backing, a bright sheet behind the ball in a black world must
    #    not show through. Read where the mirror looks up and away from the sheet (within 40 deg of the middle).
    for which, base in (("silver", silver), ("blue", blue)):
        px = see(the_ball, made("leak", **base), sheet_on=True, world=0.0)
        note("leak", which, px[rad < np.sin(np.radians(40.0))].max(), 0.001, "light of a sheet 50 bright behind")

    # 7. normal: a flat square told that its normal leans 30 deg must show the table at 30 deg all over
    for which, base in (("silver", silver), ("blue", blue)):
        mat = made("lean", **base)
        lean = mat.node_tree.nodes.new("ShaderNodeCombineXYZ")
        lean.inputs["Y"].default_value, lean.inputs["Z"].default_value = math.sin(math.radians(30.0)), math.cos(math.radians(30.0))
        mat.node_tree.links.new(lean.outputs[0], mat.node_tree.nodes["Group"].inputs["Normal"])
        off = np.abs(see(flat, mat) - table(base, np.array([30.0]))).max(axis=-1)
        note("normal", which, np.median(off), 0.002, f"median pixel against the table at 30 deg; 99th centile {np.percentile(off, 99):.4f}")
        apart = np.abs(table(base, np.array([30.0])) - table(base, np.array([0.0]))).max()
        note("normal", f"{which}: 30 deg differs from 0", -apart, -0.01, "or the test above could not tell a lean from none")

    # 8. tilt spread: blurring the mirror moves light about but must not make or lose it. In a white world a blurred
    #    ball shows at each point a blend of table values near that angle, so its mean must stay near the smooth one's.
    within = rad < np.sin(np.radians(60.0))
    for which, base in (("silver", silver), ("blue", blue)):
        before = see(the_ball, made("smooth", **base))[within].mean()
        after = see(the_ball, made("blurred", **base, tilt=7.0))[within].mean()
        note("tilt", which, abs(after - before) / before, 0.03, f"mean within 60 deg: smooth {before:.4f}, tilt spread 7 deg {after:.4f}")

    # 9. patches: a mosaic of leaning cells must, like the blur, keep the amount of light
    mat = made("patches", **silver)
    mosaic = mat.node_tree.nodes.new("ShaderNodeGroup")
    mosaic.node_tree = iri["patches"]()
    where = mat.node_tree.nodes.new("ShaderNodeTexCoord")
    mat.node_tree.links.new(where.outputs["Object"], mosaic.inputs["Vector"])
    mosaic.inputs["Scale"].default_value, mosaic.inputs["Tilt"].default_value = 12.0, 10.0
    mat.node_tree.links.new(mosaic.outputs["Normal"], mat.node_tree.nodes["Group"].inputs["Normal"])
    before = see(the_ball, made("smooth", **silver))[within].mean()
    px = see(the_ball, mat)
    note("patches", "silver, cells leaning to 10 deg", abs(px[within].mean() - before) / before, 0.03,
         f"mean within 60 deg: plain {before:.4f}, mosaic {px[within].mean():.4f}")
    note("patches", "the mosaic shows", -px[within].std(), -0.005, "the cells must differ from one another, or there is no mosaic")

    the_ball.hide_render = flat.hide_render = sheet.hide_render = False
    flat.location.x, sheet.location.x = 3.0, 30.0
    back.inputs["Strength"].default_value = 1.0
    with open(os.path.join(out, "measure.json"), "w") as f:
        json.dump({"light": a.light, "tests": report}, f, indent=1)
    return report


def sheet_scene(name, rows, a, out, picture, width=2400):
    """A scene of balls: rows is a list of (title, [(label, material), ...])."""
    scene = fresh_scene(name)
    nt = scene.world.node_tree
    coord, split, to01, ramp = (nt.nodes.new(k) for k in ("ShaderNodeTexCoord", "ShaderNodeSeparateXYZ", "ShaderNodeMapRange", "ShaderNodeValToRGB"))
    nt.links.new(coord.outputs["Generated"], split.inputs[0])
    nt.links.new(split.outputs["Z"], to01.inputs["Value"])
    to01.inputs["From Min"].default_value = -1.0
    nt.links.new(to01.outputs[0], ramp.inputs["Fac"])
    stops = ((0.0, (0.010, 0.030, 0.035)), (0.50, (0.05, 0.11, 0.12)), (0.72, (0.30, 0.48, 0.52)), (1.0, (1.0, 1.0, 1.0)))
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[0].color = stops[0][0], (*stops[0][1], 1)
    ramp.color_ramp.elements[1].position, ramp.color_ramp.elements[1].color = stops[-1][0], (*stops[-1][1], 1)
    for pos, col in stops[1:-1]:
        ramp.color_ramp.elements.new(pos).color = (*col, 1)
    nt.links.new(ramp.outputs["Color"], nt.nodes["Background"].inputs["Color"])
    nt.nodes["Background"].inputs["Strength"].default_value = 1.6
    words = bpy.data.materials.get("label") or bpy.data.materials.new("label")
    words.use_nodes = True
    words.node_tree.nodes["Principled BSDF"].inputs["Emission Color"].default_value = (1, 1, 1, 1)
    words.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 1.0
    words.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0, 0, 0, 1)

    def quiet(ob):                                                          # seen by the camera only: balls do not mirror their neighbours
        ob.visible_glossy = ob.visible_diffuse = ob.visible_transmission = ob.visible_shadow = False

    def label(text, at, size, align="CENTER"):
        bpy.ops.object.text_add(location=at, rotation=(math.radians(90), 0, 0))
        ob = bpy.context.object
        ob.data.body, ob.data.size, ob.data.align_x = text, size, align
        ob.data.materials.append(words)
        quiet(ob)

    gap, drop = 2.5, 3.1
    most = max(len(r[1]) for r in rows)
    left = -gap * (most - 1) / 2
    for j, (title, balls) in enumerate(rows):
        z = -drop * (j - (len(rows) - 1) / 2)
        label(title, (left - 1.0, -0.2, z + 1.16), 0.24, "LEFT")
        for i, (text, mat) in enumerate(balls):
            quiet(ball(f"{name} {j} {i}", (left + gap * i, 0, z), mat))
            label(text, (left + gap * i, -0.2, z - 1.38), 0.21)
    sun = bpy.data.objects.new(f"{name} lamp", bpy.data.lights.new(f"{name} lamp", "SUN"))
    sun.data.energy, sun.data.angle = 4.0, math.radians(3.0)
    sun.rotation_euler = (math.radians(38), math.radians(-18), 0)
    scene.collection.objects.link(sun)
    cam = bpy.data.objects.new(f"{name} camera", bpy.data.cameras.new(f"{name} camera"))
    wide, tall = gap * most + 1.2, drop * len(rows) + 0.6
    cam.data.type, cam.data.ortho_scale, cam.location = "ORTHO", wide, (0, -30, 0)
    cam.rotation_euler = (Vector((0, 0, 0)) - Vector(cam.location)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(cam)
    scene.camera = cam
    r = scene.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = width, int(width * tall / wide), 100
    r.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "Standard"
    scene.cycles.samples, scene.cycles.use_denoising = a.samples, True
    r.filepath = os.path.join(out, picture)
    if not a.skip_sheets:
        bpy.ops.render.render(write_still=True, scene=scene.name)
        print("sheet", r.filepath, flush=True)


def sheets(a, out):
    n = [0]

    def mat(**how):
        n[0] += 1
        return iri["material"](f"sheet {n[0]}", **dict(dict(light=a.light), **how))

    for crystal in a.crystals:
        fam = iri["family"](crystal)
        rows = [(f"spacing (nm), disorder {d}: 24 layers, tilt spread 5 deg, over black",
                 [(f"{s:g}", mat(crystal=crystal, spacing=float(s), layers=24, disorder=d)) for s in fam["spacing"]]) for d in (0.05, 0.25, 0.45)]
        rows.append(("layers: spacing 190, disorder 0.45 (silver)",
                     [(f"{l}", mat(crystal=crystal, spacing=190, layers=l, disorder=0.45)) for l in (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)]))
        rows.append(("layers: spacing 90, disorder 0.05 (blue)",
                     [(f"{l}", mat(crystal=crystal, spacing=90, layers=l, disorder=0.05)) for l in (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)]))
        rows.append(("tilt spread (deg): silver, 40 layers",
                     [(f"{t:g}", mat(crystal=crystal, spacing=190, layers=40, disorder=0.45, tilt=t)) for t in (0, 0.5, 1, 2, 3, 5, 7, 10, 15, 25)]))
        sheet_scene(f"controls c{crystal:g}", rows, a, out, f"controls_c{crystal:g}.png")

    under = (("over black pigment", dict(backing=(0.015, 0.012, 0.010))), ("over white cells", dict(backing=(0.82, 0.82, 0.79))),
             ("over flesh", dict(backing=(0.64, 0.52, 0.41))), ("under yellow pigment, over black", dict(filter=(1.0, 0.80, 0.32), backing=(0.015, 0.012, 0.010))),
             ("under yellow pigment, over white", dict(filter=(1.0, 0.80, 0.32), backing=(0.82, 0.82, 0.79))))
    pearl = bpy.data.materials.new("pearl of shade_gummy")
    pearl.use_nodes = True
    bsdf = pearl.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.80, 0.82, 0.84, 1)
    bsdf.inputs["Metallic"].default_value, bsdf.inputs["Roughness"].default_value = 0.85, 0.45
    rows = [(title, [(k, mat(**iri["PRESETS"][k], **how)) for k in iri["PRESETS"]] + ([("pearl (now)", pearl)] if not i else []))
            for i, (title, how) in enumerate(under)]
    sheet_scene("layers", rows, a, out, "layers.png", width=2000)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(os.environ.get("AQUARIUM_DATA_DIR", os.path.join(ROOT, "data")), "assets", "ref_iridophore"))
    p.add_argument("--light", default="D65")
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--crystals", default="25,80")
    p.add_argument("--skip-sheets", action="store_true")
    p.add_argument("--skip-physics", action="store_true")
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    a.crystals = [float(k) for k in a.crystals.split(",")]
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        bpy.context.preferences.addons["cycles"].preferences.compute_device_type = "METAL"
        bpy.context.preferences.addons["cycles"].preferences.get_devices()
        gpu = True
    except Exception:
        gpu = False
    report = measure(a, out)
    sheets(a, out)
    keep = [s for s in bpy.data.scenes if s.name == "measure" or s.name.startswith(("controls", "layers"))]
    for scene in list(bpy.data.scenes):
        if scene not in keep:
            bpy.data.scenes.remove(scene)
        elif gpu:
            scene.cycles.device = "GPU"
    failed = [t for t in report if not t["pass"]]
    if failed:                                                              # a file that fails its tests is not kept
        print(f"{len(failed)} of {len(report)} tests FAILED; ref_iridophore.blend not written")
        sys.exit(1)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, "ref_iridophore.blend"))
    print(f"all {len(report)} tests pass", out)


if __name__ == "__main__":
    main()
