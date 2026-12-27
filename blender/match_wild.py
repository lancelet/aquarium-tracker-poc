"""Fit our medaka to each reference photograph in turn: its own shape, pose, light and shading.

Run inside the Blender session that holds the model (driver namespace: closeup, gummy):

    match = runpy.run_path(".../blender/match_wild.py")
    match["build"]("male_blue")           # a fish of that shape, in its own collection "match male_blue" (minutes)
    match["fit"]("male_blue", rounds=4)   # render small, measure against the photograph, adjust; repeat
    match["render"]("male_blue")          # -> data/renders/shading/match/male_blue_ours.png

refs/match_wild.json holds, for each photograph: the crop and the snout and tail tip in it; the fish's sex and
shape (parameters of build_medaka); its pose (controls of the skeleton); a first guess at the light (what is behind
the fish, the stage's lamps scaled, a lamp beside the camera) and at the shading (changes to shade_gummy.WILD).
fit() starts from those and writes what it arrives at to data/renders/shading/match/<name>_fit.json, which render()
then uses. It needs <name>_real.json, the photograph's colour at each spot: scripts/match_wild_compare.py --real.

What fit() adjusts, from the colour (CIE Lab) at spots on the body in photograph and render:
    light     lamps and sky together, until the body is as light as in the photograph
    ground    colour behind the fish, until it shows as it does in the photograph
    xanthin   until the body is as yellow (b); red until as red (a)
    melanin   until the back is as much darker than the flank
Shape and pose are not fitted here: set them in the json from the overlay (<name>_blend.png) and build again.
"""

import json
import os
import runpy

import bmesh
import bpy
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(os.environ.get("AQUARIUM_DATA_DIR", os.path.join(ROOT, "data")), "renders", "shading", "match")
SPOTS = {"eye rim": (0.080, -0.016), "gill cover": (0.165, 0.012), "back": (0.42, -0.050), "flank above line": (0.50, -0.018),
         "flank below line": (0.55, 0.028), "belly": (0.32, 0.070), "tail stalk": (0.72, 0.004), "tail fin": (0.90, 0.0)}
RADIUS = 0.011
BODY = ("back", "flank above line", "flank below line", "tail stalk")


def refs():
    return json.load(open(os.path.join(ROOT, "refs", "match_wild.json")))


def fishes():
    return bpy.app.driver_namespace.setdefault("match_fish", {})


def build(name):
    """Build this photograph's fish (again): its sex and shape, in collection "match <name>"."""
    ref, ns = refs()[name], bpy.app.driver_namespace
    coll = bpy.data.collections.get("match " + name)
    if coll:
        for ob in list(coll.all_objects):
            bpy.data.objects.remove(ob)
        bpy.data.collections.remove(coll)
    maker = ns.get("build_medaka") or runpy.run_path(os.path.join(HERE, "build_medaka.py"))
    ns["build_medaka"] = maker
    fish = maker["build"](sex=ref["sex"], coll_name="match " + name, prefix="match_" + name, **ref["shape"])
    fish["coll"].hide_viewport = True
    fishes()[name] = fish
    return fish


def lab(rgb):
    c = np.asarray(rgb, float)
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = c @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def measure(path):
    """Our render's colour at each spot, and of the ground: as scripts/match_wild_compare.py measures them."""
    img = bpy.data.images.load(path)
    img.colorspace_settings.name = "Non-Color"
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    a = px.reshape(h, w, 4)[::-1, :, :3].astype(float)
    ground = np.median(a[:8].reshape(-1, 3), axis=0)
    fish = np.abs(a - ground).max(axis=2) > 22 / 255
    cols = np.where(fish.sum(axis=0) > 2)[0]
    left, right = cols[0], cols[-1]
    p = complex(left, np.where(fish[:, left:left + 6].any(axis=1))[0].mean())
    q = complex(right, np.where(fish[:, right - 6:right].any(axis=1))[0].mean())
    along, length = q - p, abs(q - p)
    yy, xx = np.mgrid[0:h, 0:w]
    got = {}
    for spot, (u, v) in SPOTS.items():
        z = p + u * along + v * length * (along / length) * 1j
        inside = (xx - z.real) ** 2 + (yy - z.imag) ** 2 < (RADIUS * length) ** 2
        got[spot] = lab(a[inside].mean(axis=0))
    return got, ground


def render(name, size=1200, samples=64, state=None, tag="ours"):
    ns = bpy.app.driver_namespace
    ref, scene, gummy = refs()[name], bpy.context.scene, ns["gummy"]
    fit_at = os.path.join(OUT, name + "_fit.json")
    if state is None:
        state = json.load(open(fit_at)) if os.path.exists(fit_at) else dict(light=dict(ref["light"]), look=dict(ref["look"]))
    light, fish = state["light"], fishes()[name]
    os.makedirs(OUT, exist_ok=True)
    gummy["shade"](fish, **dict(gummy["LOOKS"]["wild"], iridophore=1.0, **state["look"]))
    rig = fish["rig"]
    for k, v in ref["pose"].items():
        rig[k] = float(v)
    rig.update_tag()
    others = [c for c in bpy.data.collections if c.name in ("medaka", "medaka_male") or c.name.startswith("match ")]
    hidden = {c.name: c.hide_render for c in others}
    lamps = [o for o in scene.objects if o.type == "LIGHT"]
    power = {o.name: o.data.energy for o in lamps}
    sky = [n for n in scene.world.node_tree.nodes if n.bl_idname == "ShaderNodeBackground"][0].inputs["Strength"]
    sky_was = sky.default_value
    made = []
    try:
        for c in others:
            c.hide_render = c is not fish["coll"]
        for o in lamps:
            o.data.energy *= light["front"]
        sky.default_value = sky_was * light["front"]
        bpy.context.view_layer.update()
        frame = rig.matrix_world @ rig.pose.bones["head"].matrix @ rig.data.bones["head"].matrix_local.inverted()
        turn = frame.to_3x3()
        mid = frame @ Vector((-0.021, 0, 0))
        toward, up = (turn @ Vector((0, 1, 0))).normalized(), (turn @ Vector((0, 0, 1))).normalized()
        mesh = bpy.data.meshes.new("match_ground")
        bm = bmesh.new()
        bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=0.15)
        bm.to_mesh(mesh)
        bm.free()
        ground = bpy.data.objects.new("match_ground", mesh)
        scene.collection.objects.link(ground)
        made.append(ground)
        ground.location = mid - toward * 0.04
        ground.rotation_euler = toward.to_track_quat("Z", "Y").to_euler()
        mat = bpy.data.materials.new("match_ground")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out, glow = nt.nodes.new("ShaderNodeOutputMaterial"), nt.nodes.new("ShaderNodeEmission")
        glow.inputs["Color"].default_value = (*light["ground"], 1)
        glow.inputs["Strength"].default_value = light["ground_strength"]
        nt.links.new(glow.outputs[0], out.inputs[0])
        mesh.materials.append(mat)
        if light["flash"]:
            lamp = bpy.data.objects.new("match_flash", bpy.data.lights.new("match_flash", "AREA"))
            lamp.data.size, lamp.data.energy = 0.06, light["flash"]
            scene.collection.objects.link(lamp)
            made.append(lamp)
            lamp.location = mid + toward * 0.20 + up * 0.12
            lamp.rotation_euler = (mid - lamp.location).to_track_quat("-Z", "Y").to_euler()
        shot = f"match_{name}"
        ns["closeup"](shot, mid, toward, span=0.050, samples=samples, size=size)
        path = os.path.join(OUT, f"{name}_{tag}.png")
        os.replace(os.path.join(os.path.dirname(OUT), "dbg", shot + ".png"), path)
    finally:
        for ob in made:
            bpy.data.objects.remove(ob)
        for o in lamps:
            o.data.energy = power[o.name]
        sky.default_value = sky_was
        for c in others:
            c.hide_render = hidden[c.name]
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump(dict(ref, name=name, size=size, state=state), f, indent=1)
    return path


def fit(name, rounds=4, size=560, samples=24):
    """Adjust light, ground and pigment until the render's spots are the photograph's. Returns the rounds' record."""
    ref = refs()[name]
    real = json.load(open(os.path.join(OUT, name + "_real.json")))
    want = {k: np.array(v) for k, v in real["spots"].items()}
    want_ground = np.array(real["ground"])
    state = dict(light=dict(ref["light"]), look=dict(dict(xanthin=0.7, red=0.15, melanin=1.0), **ref["look"]))
    state["light"]["ground"] = list(state["light"]["ground"])
    record = []

    def luminance(L):
        return ((L + 16) / 116) ** 3

    for r in range(rounds + 1):
        got, ground = measure(render(name, size=size, samples=samples, state=state, tag="try"))
        dE = {k: float(np.linalg.norm(want[k] - got[k])) for k in SPOTS}
        body = float(np.mean([dE[k] for k in BODY]))
        record.append(dict(round=r, body_dE=round(body, 1), all_dE=round(float(np.mean(list(dE.values()))), 1),
                           light=json.loads(json.dumps(state["light"])), look={k: round(v, 3) for k, v in state["look"].items()}))
        if r == rounds:
            break
        mean = lambda i: (float(np.mean([want[k][i] for k in BODY])), float(np.mean([got[k][i] for k in BODY])))
        (Lr, Lo), (ar, ao), (br, bo) = mean(0), mean(1), mean(2)
        gain = float(np.clip((luminance(Lr) / max(luminance(Lo), 1e-4)) ** 0.6, 0.7, 1.4))
        state["light"]["front"] *= gain
        state["light"]["flash"] *= gain
        lin = lambda c: np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        ratio = np.clip((lin(want_ground) + 0.004) / (lin(ground) + 0.004), 0.5, 2.0) ** 0.5
        colour = np.array(state["light"]["ground"]) * state["light"]["ground_strength"] * ratio
        state["light"]["ground_strength"] = float(max(colour.max(), 1e-3))
        state["light"]["ground"] = [float(c) for c in colour / max(colour.max(), 1e-3)]
        look = state["look"]
        look["xanthin"] = float(np.clip(look["xanthin"] + 0.015 * (br - bo), 0.0, 1.5))
        look["red"] = float(np.clip(look["red"] + 0.015 * (ar - ao), 0.0, 1.0))
        contrast_real = want["back"][0] - want["flank below line"][0]
        contrast_ours = got["back"][0] - got["flank below line"][0]
        look["melanin"] = float(np.clip(look["melanin"] + 0.006 * (contrast_ours - contrast_real), 0.3, 1.0))      # past 1 the fish is a black variety
    best = min(record, key=lambda r: r["all_dE"])
    state = dict(light=best["light"], look=best["look"])
    with open(os.path.join(OUT, name + "_fit.json"), "w") as f:
        json.dump(state, f, indent=1)
    with open(os.path.join(OUT, name + "_rounds.json"), "w") as f:
        json.dump(record, f, indent=1)
    return record


# ---------------------------------------------------------------- shape and pose, from the outline
# The photograph's fish is cut out by scripts/match_wild_segment.py (<name>_seg_whole.png). Ours is rendered as a
# flat shape. Both are laid in one frame by their own ends (leftmost and rightmost point), and the measure of fit is
# how much of the two shapes is shared (intersection over union: 1 is the same outline).

FRAME = (560, 300, 480.0, 40.0)        # width, height, pixels to the fish's length, margin at the snout
POSE = {"dorsal_fold": (0.25, -0.6, 1.0), "anal_fold": (0.25, -0.6, 1.0), "caudal_spread": (0.4, -1.0, 1.0),
        "pelvic_spread_deg": (15.0, -25.0, 50.0), "head_lift_deg": (3.0, -8.0, 12.0)}        # first step, least, most
SHAPE = {"depth": (0.06, 0.8, 1.25), "belly_mm": (0.3, -0.4, 2.0), "tail_stalk_depth": (0.08, 0.75, 1.3),
         "dorsal": (0.2, 0.6, 2.2), "anal": (0.2, 0.6, 2.2), "caudal": (0.15, 0.7, 1.8), "pelvic": (0.2, 0.6, 1.8),
         "anal_start": (0.02, 0.54, 0.68)}


def frame_of(mask):
    """Where the common frame lies in a picture, from a shape's own two ends: (snout, one frame pixel) as complex."""
    cols = np.where(mask.sum(axis=0) > 1)[0]
    left, right = cols[0], cols[-1]
    p = complex(left, np.where(mask[:, left:left + 4].any(axis=1))[0].mean())
    q = complex(right, np.where(mask[:, max(right - 4, 0):right + 1].any(axis=1))[0].mean())
    return p, (q - p) / FRAME[2]


def laid(values, p, step):
    """A picture resampled (nearest) into the common frame."""
    W, H, per, pad = FRAME
    yy, xx = np.mgrid[0:H, 0:W]
    z = p + ((xx - pad) + (yy - H / 2) * 1j) * step
    xi, yi = np.rint(z.real).astype(int), np.rint(z.imag).astype(int)
    ok = (xi >= 0) & (xi < values.shape[1]) & (yi >= 0) & (yi < values.shape[0])
    out = np.zeros((H, W), values.dtype)
    out[ok] = values[yi[ok], xi[ok]]
    return out


def in_frame(mask):
    """A shape laid in the common frame by its own two ends."""
    return laid(mask, *frame_of(mask))


def pixels_of(path, channel):
    img = bpy.data.images.load(path)
    img.colorspace_settings.name = "Non-Color"
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(h, w, 4)[::-1, :, channel]


def target(name):
    return in_frame(pixels_of(os.path.join(OUT, name + "_seg_whole.png"), 0) > 0.5)


def silhouette(name, pose, size=420):
    """Our fish as a flat shape, in the common frame."""
    ns, scene = bpy.app.driver_namespace, bpy.context.scene
    fish = fishes()[name]
    rig = fish["rig"]
    for k, v in pose.items():
        rig[k] = float(v)
    rig.update_tag()
    flat = bpy.data.materials.get("match_flat")
    if flat is None:
        flat = bpy.data.materials.new("match_flat")
        flat.use_nodes = True
        nt = flat.node_tree
        nt.nodes.clear()
        out, glow = nt.nodes.new("ShaderNodeOutputMaterial"), nt.nodes.new("ShaderNodeEmission")
        nt.links.new(glow.outputs[0], out.inputs[0])
    others = [c for c in bpy.data.collections if c.name in ("medaka", "medaka_male") or c.name.startswith("match ")]
    hidden = {c.name: c.hide_render for c in others}
    layer, r = bpy.context.view_layer, scene.render
    was = (layer.material_override, r.film_transparent, r.image_settings.color_mode)
    try:
        for c in others:
            c.hide_render = c is not fish["coll"]
        layer.material_override, r.film_transparent, r.image_settings.color_mode = flat, True, "RGBA"
        layer.update()
        frame = rig.matrix_world @ rig.pose.bones["head"].matrix @ rig.data.bones["head"].matrix_local.inverted()
        turn = frame.to_3x3()
        ns["closeup"]("match_flat", frame @ Vector((-0.021, 0, 0)), (turn @ Vector((0, 1, 0))).normalized(), span=0.056, samples=2, size=size)
    finally:
        layer.material_override, r.film_transparent, r.image_settings.color_mode = was
        for c in others:
            c.hide_render = hidden[c.name]
    return in_frame(pixels_of(os.path.join(os.path.dirname(OUT), "dbg", "match_flat.png"), 3) > 0.5)


RAY_FINS = ("dorsal", "anal", "caudal")
FIN_NAMES = {1: "caudal", 2: "dorsal", 3: "anal", 4: "pectoral", 5: "pectoral", 6: "pelvic", 7: "pelvic"}


def shot(name, pose, rays=None, size=420, quick=True):
    """Our fish as a flat shape, as rendered (not yet in the common frame): (shape, which part each pixel is: 0 body,
    then build_medaka's FIN_ID). The camera hangs on the head, so the picture does not shift as fins change.
    rays: {fin: {"deg": [...], "bend": [...], "len": [...]}} for the skeleton's own-ray controls.
    quick: body alone at one level of subdivision, without its relief; the outline is the same to a pixel."""
    ns, scene = bpy.app.driver_namespace, bpy.context.scene
    fish = fishes()[name]
    rig, body = fish["rig"], fish["body"]
    for k, v in pose.items():
        rig[k] = float(v)
    for fin, values in (rays or {}).items():
        for key, prop in (("deg", "_ray_deg"), ("bend", "_ray_bend_deg"), ("len", "_ray_len")):
            rig[fin + prop] = [float(x) for x in values[key]]
    rig.update_tag()
    flat = bpy.data.materials.get("match_parts")
    if flat is None:
        flat = bpy.data.materials.new("match_parts")
        flat.use_nodes = True
        nt = flat.node_tree
        nt.nodes.clear()
        out, glow = nt.nodes.new("ShaderNodeOutputMaterial"), nt.nodes.new("ShaderNodeEmission")
        fin, eighth, colour = nt.nodes.new("ShaderNodeAttribute"), nt.nodes.new("ShaderNodeMath"), nt.nodes.new("ShaderNodeCombineColor")
        fin.attribute_type, fin.attribute_name, eighth.operation = "GEOMETRY", "fin", "MULTIPLY"
        eighth.inputs[1].default_value, colour.inputs[2].default_value = 0.125, 1.0
        nt.links.new(fin.outputs["Fac"], eighth.inputs[0])
        nt.links.new(eighth.outputs[0], colour.inputs[0])
        nt.links.new(colour.outputs[0], glow.inputs["Color"])
        nt.links.new(glow.outputs[0], out.inputs[0])
    others = [c for c in bpy.data.collections if c.name in ("medaka", "medaka_male") or c.name.startswith("match ")]
    hidden = {c.name: c.hide_render for c in others}
    rest = [(o, o.hide_render) for o in fish["coll"].all_objects if o.type == "MESH" and o is not body]
    relief, sub = body.modifiers.get("Surface detail"), body.modifiers.get("Subdivision")
    detail = (relief.show_render if relief else None, sub.render_levels if sub else None)
    layer, r, view = bpy.context.view_layer, scene.render, scene.view_settings
    was = (layer.material_override, r.film_transparent, r.image_settings.color_mode, view.view_transform, view.look)
    try:
        for c in others:
            c.hide_render = c is not fish["coll"]
        if quick:
            for o, _ in rest:
                o.hide_render = True
            if relief:
                relief.show_render = False
            if sub:
                sub.render_levels = 1
        layer.material_override, r.film_transparent, r.image_settings.color_mode = flat, True, "RGBA"
        view.view_transform, view.look = "Raw", "None"
        layer.update()
        frame = rig.matrix_world @ rig.pose.bones["head"].matrix @ rig.data.bones["head"].matrix_local.inverted()
        turn = frame.to_3x3()
        ns["closeup"]("match_flat", frame @ Vector((-0.021, 0, 0)), (turn @ Vector((0, 1, 0))).normalized(), span=0.056, samples=1, size=size)
    finally:
        layer.material_override, r.film_transparent, r.image_settings.color_mode, view.view_transform, view.look = was
        for c in others:
            c.hide_render = hidden[c.name]
        for o, h in rest:
            o.hide_render = h
        if relief:
            relief.show_render = detail[0]
        if sub:
            sub.render_levels = detail[1]
    at = os.path.join(os.path.dirname(OUT), "dbg", "match_flat.png")
    mask = pixels_of(at, 3) > 0.5
    return mask, np.where(mask, np.rint(pixels_of(at, 0) * 8), 0).astype(np.int8)


def shared(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def moved(mask, turn_deg, grow, dx, dy):
    """A shape turned about the frame's middle, grown, and shifted (pixels)."""
    H, W = mask.shape
    yy, xx = np.mgrid[0:H, 0:W]
    z = ((xx - W / 2 - dx) + (yy - H / 2 - dy) * 1j) * np.exp(-1j * np.radians(turn_deg)) / grow
    xi, yi = np.rint(z.real + W / 2).astype(int), np.rint(z.imag + H / 2).astype(int)
    ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
    out = np.zeros_like(mask)
    out[ok] = mask[yi[ok], xi[ok]]
    return out


def registered(want, ours, start=(0.0, 1.0, 0.0, 0.0)):
    """Ours laid on the photograph's shape by the turn, size and shift that share most. The two ends alone are a
    poor guide: the tip of a tail fin is wherever the fin happens to be. Returns (share, placing, ours placed)."""
    at = list(start)
    best = shared(want, moved(ours, *at))
    for steps in ((2.0, 0.03, 6.0, 6.0), (1.0, 0.015, 3.0, 3.0), (0.5, 0.007, 1.5, 1.5), (0.25, 0.004, 1.0, 1.0)):
        improved = True
        while improved:
            improved = False
            for i, step in enumerate(steps):
                for way in (1, -1):
                    trial = list(at)
                    trial[i] += way * step
                    got = shared(want, moved(ours, *trial))
                    if got > best + 1e-5:
                        best, at, improved = got, trial, True
                        break
    return best, tuple(at), moved(ours, *at)


def fit_outline(name, passes=2, shape=True, say=print):
    """Search pose, then shape and pose in turn, for the outline that shares most with the photograph's. One value
    at a time: try a step each way, keep what helps, halve the step each pass. Writes <name>_outline_fit.json and
    <name>_outline_fit.png (photograph's shape red, ours green, shared yellow)."""
    all_refs = refs()
    ref, want = all_refs[name], target(name)
    pose = dict({k: 0.0 for k in POSE}, **ref["pose"])
    form = dict({k: None for k in SHAPE}, **ref["shape"])
    maker = bpy.app.driver_namespace.get("build_medaka") or runpy.run_path(os.path.join(HERE, "build_medaka.py"))
    bpy.app.driver_namespace["build_medaka"] = maker
    form = {k: (maker["DEFAULTS"].get(k, 1.0) if v is None and k in SHAPE else v) for k, v in form.items()}

    def rebuilt():
        coll = bpy.data.collections.get("match " + name)
        if coll:
            for ob in list(coll.all_objects):
                bpy.data.objects.remove(ob)
            bpy.data.collections.remove(coll)
        fish = maker["build"](sex=ref["sex"], coll_name="match " + name, prefix="match_" + name, **form)
        fish["coll"].hide_viewport = True
        fishes()[name] = fish

    built = [None if name not in fishes() else dict(form)]
    placing = [(0.0, 1.0, 0.0, 0.0)]

    def score():
        if built[0] != form:
            rebuilt()
            built[0] = dict(form)
        got, placing[0], _ = registered(want, silhouette(name, pose), placing[0])
        return got

    best = score()
    record = [dict(step="start", shared=round(best, 4))]
    say(f"{name}: start {best:.3f}")
    for n in range(passes):
        for group, values, table in (("pose", pose, POSE),) + ((("shape", form, SHAPE),) if shape else ()):
            for key, (first, lo, hi) in table.items():
                step = first / 2 ** n
                for way in (1, -1):
                    old = values[key]
                    new = float(np.clip(old + way * step, lo, hi))
                    if new == old:
                        continue
                    values[key] = new
                    got = score()
                    if got > best + 0.0015:
                        best = got
                        record.append(dict(step=f"{key} {old:.3f} -> {new:.3f}", shared=round(best, 4)))
                        say(f"  {key} {old:.3f} -> {new:.3f}: {best:.3f}")
                        break
                    values[key] = old
    best = score()                                  # also leaves the fish built and posed as fitted
    ours = registered(want, silhouette(name, pose), placing[0])[2]
    picture = np.zeros((*want.shape, 4), np.float32)
    picture[..., 0], picture[..., 1], picture[..., 3] = want, ours, 1.0
    img = bpy.data.images.new("match_outline_fit", want.shape[1], want.shape[0], alpha=True)
    img.pixels.foreach_set(picture[::-1].ravel())
    img.filepath_raw, img.file_format = os.path.join(OUT, name + "_outline_fit.png"), "PNG"
    img.save()
    bpy.data.images.remove(img)
    all_refs[name]["pose"], all_refs[name]["shape"] = pose, {k: v for k, v in form.items() if v is not None}
    with open(os.path.join(OUT, name + "_outline_fit.json"), "w") as f:
        json.dump(dict(pose=pose, shape=all_refs[name]["shape"], shared=best, placing=placing[0], record=record), f, indent=1)
    return dict(shared=best, pose=pose, shape=all_refs[name]["shape"], record=record)


# ---------------------------------------------------------------- the fins, ray by ray

RAY_STEPS = {"deg": (6.0, -30.0, 30.0), "len": (0.12, 0.45, 1.7), "bend": (6.0, -30.0, 30.0)}     # first step, least, most


def fit_fins(name, passes=2, say=print):
    """After fit_outline: each ray of the dorsal, anal and tail fins turned, bent and lengthened alone until the
    outline shares most with the photograph's. The fish stays where fit_outline laid it. Writes <name>_fins.json
    and <name>_fins_fit.png (photograph's shape red, ours green, shared yellow)."""
    fitted = json.load(open(os.path.join(OUT, name + "_outline_fit.json")))
    pose, want = fitted["pose"], target(name)
    rig = fishes()[name]["rig"]
    rays = {fin: dict(deg=[0.0] * len(rig[fin + "_ray_deg"]), bend=[0.0] * len(rig[fin + "_ray_deg"]), len=[1.0] * len(rig[fin + "_ray_deg"]))
            for fin in RAY_FINS}
    frame = frame_of(shot(name, pose, rays)[0])
    ours = lambda: laid(shot(name, pose, rays)[0], *frame)
    best, placing, _ = registered(want, ours(), tuple(fitted["placing"]))
    start = best
    say(f"{name}: start {best:.4f}")
    for n in range(passes):
        for fin in RAY_FINS:
            for j in range(len(rays[fin]["deg"])):
                for key in ("len", "deg", "bend"):
                    first, lo, hi = RAY_STEPS[key]
                    for way in (1, -1):
                        old = rays[fin][key][j]
                        new = float(np.clip(old + way * first / 2 ** n, lo, hi))
                        if new == old:
                            continue
                        rays[fin][key][j] = new
                        got = shared(want, moved(ours(), *placing))
                        if got > best + 0.0004:
                            best = got
                            break
                        rays[fin][key][j] = old
            say(f"  pass {n + 1} {fin}: {best:.4f}")
    mine = moved(ours(), *placing)
    picture = np.zeros((*want.shape, 4), np.float32)
    picture[..., 0], picture[..., 1], picture[..., 3] = want, mine, 1.0
    img = bpy.data.images.new("match_fins_fit", want.shape[1], want.shape[0], alpha=True)
    img.pixels.foreach_set(picture[::-1].ravel())
    img.filepath_raw, img.file_format = os.path.join(OUT, name + "_fins_fit.png"), "PNG"
    img.save()
    bpy.data.images.remove(img)
    with open(os.path.join(OUT, name + "_fins.json"), "w") as f:
        json.dump(dict(rays=rays, shared=best, start=start, placing=placing), f, indent=1)
    return dict(shared=best, start=start, rays=rays)
