"""Build the file for the film on the fish's "optical fingerprint": a show medaka and the first shots.

    /Applications/Blender.app/Contents/MacOS/Blender -b -y --factory-startup -P blender/film_fingerprint.py -- \\
        [--assets data/assets/looks_gummy_v7/tub.blend] [--out data/film/fingerprint/fingerprint.blend]

The fish is the male of the assets file, appended and shaded again with the look SHOW below (shade_gummy.py with
the crystal optics of iridophore.py). It is held still at the world's origin in a display pose: in every shot it
is the camera and the lights that move, so the fish's own rig carries no animation and one fish serves all scenes.

One Blender scene per shot, 24 frames a second, all sharing the collection "show_fish":

    s1_body     a soft lamp and the camera go round the fish together (the fish seems to turn) while the camera's
                aim travels from head to tail; four labels come on in turn
    s2_light    camera and fish fixed; a small hard lamp travels an arc over the fish. The arc, the lamp's marker and
                the line from lamp to one point of the flank ("incident direction") are real, glowing geometry
    s3_viewer   lamp fixed; the camera goes round the fish from a little below level on its side to just past overhead
    s3_diagram  the same moment seen from a fixed camera further off: a model camera on its arc and the line from
                the flank point to it ("viewing direction"). (From the moving camera itself that line is seen end
                on, as a dot, so it cannot be shown in s3_viewer; this scene is meant as an inset.)
    s4_backlit  the lamp travels from the camera's side round behind the fish
    s5_dome     a hemisphere over the flank point with the lamp's arc; the bright patch on it is a PLACEHOLDER
                (a glowing spot placed at the mirror direction), not the shader's own lobe

Graphics glow by emission and are hidden from every ray but the camera's, so they light nothing and do not show in
the fish's mirrors. Render with blender/film_render.py.
"""

import argparse
import math
import os
import runpy
import sys

import bpy
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MM = 0.001
FPS = 24

# Which show fish is built (also --look):
#   "kohaku"    amber medaka (琥珀): a golden-amber fish with a net of black cells along the scales' edges, silver
#               gill cover and belly, orange-edged tail. Fitted by eye to the photographs listed in
#               data/film/fingerprint/refs/urls.txt. Nothing is added to the shading but KOHAKU below.
#   "sapphire"  the first try: dark-bodied with blue lame and a band of silver along the back. Rejected as not
#               looking like a medaka; kept so the file can be rebuilt (sharpen() and show_look() belong to it).
LOOK = "kohaku"
SHOWS = {
    "kohaku": dict(melanin=0.85, xanthin=1.12, red=0.50, leucin=0.35, window=0.22, body_light=0.0, glitter=0.06, glitter_hue=0.13,
                   eye_blue=0.75, fin_white=0.0, fin_hide=0.42, fin_solid=0.40, silver_cover=1.0, silver_belly=1.0, iridophore=1.0),
    # The black cells matter here: crystals show their colour only over a dark ground; over white skin any reflector
    # is only white, and under one small lamp a pale fish changes little as the lamp moves.
    "sapphire": dict(melanin=1.35, xanthin=0.0, leucin=0.35, window=0.15, body_light=1.0, glitter=0.85, glitter_hue=0.58,
                     eye_blue=1.0, fin_white=0.0, fin_hide=0.15, fin_solid=0.15, silver_cover=1.0, silver_belly=1.0, iridophore=1.0),
}
# see kohaku_look(): the sheen of the flank (the silver layer under the skin of the lower side), the stray of the
# gill cover's crystals, and how strongly the scales glint
KOHAKU = dict(sheen=0.68, sheen_theta=(0.60, -0.15), sheen_roughness=0.26, sheen_colour=(0.82, 0.87, 1.0), cover_tilt=28.0, eye_tilt=24.0,
              glint=(0.10, 0.30), glint_colour=(1.0, 0.93, 0.80))
# lamps, watts: the small hard lamp, the weak soft lamp by the lens, and the room's own light (times the shot's);
# and how high the fixed lamp of shot 3 stands (lower for the kohaku: its flank's silver is what the level camera should catch)
LIGHTS = {"kohaku": dict(lamp=0.060, fill=0.030, room=1.2, viewer_lamp_deg=50.0),
          "sapphire": dict(lamp=0.10, fill=0.012, room=1.0, viewer_lamp_deg=75.0)}
# The pose it is held in (controls on the skeleton; see build_medaka.CONTROLS)
POSE = dict(swim_bend_deg=0.0, fin_wave_deg=0.0, pec_beat_deg=0.0, breath_depth=0.0, turn_deg=7.0, dorsal_fold=-0.35,
            anal_fold=-0.30, caudal_spread=0.45, pec_sweep_L_deg=24.0, pec_sweep_R_deg=24.0, pec_spread=0.4,
            pelvic_spread_deg=18.0)
# see sharpen(): stray of the crystals (degrees), whether the skin's flakes keep their own leans, and what the
# scales' crystals lie on and are seen through
MIRROR = dict(skin_tilt=3.5, skin_own_lean=False, scale_tilt=2.5, scale_backing=(0.012, 0.018, 0.035), scale_filter=(0.72, 0.86, 1.0),
              skin_backing=(0.020, 0.026, 0.040))
# see show_look(): the mirror band of the back, and what the pale grounds of skin and fins are multiplied by
BAND = dict(theta=(1.07, 1.13), s=(0.285, 0.925), roughness=0.50, anisotropy=0.80, flat=0.95, colour=(0.84, 0.92, 1.0),
            scales_clear=(0.82, 0.86))
TINT = dict(skin=(0.20, 0.27, 0.42), fin=(0.42, 0.52, 0.72), wall=(0.30, 0.36, 0.55), fin_base=(0.012, 0.016, 0.028),
            soak=(0.66, 0.62, 0.60))
LABEL = (0.85, 0.93, 1.0)
LINE_I = (1.0, 0.80, 0.30)        # incident direction
LINE_O = (0.35, 0.85, 1.0)        # viewing direction
SIZE = (1280, 720)


def get_fish(assets, look):
    with bpy.data.libraries.load(assets) as (src, dst):
        dst.collections = ["medaka_male"]
    coll = bpy.data.collections["medaka_male"]
    coll.name = "show_fish"
    coll.hide_render = False
    obs = list(coll.all_objects)
    rig = next(o for o in obs if o.type == "ARMATURE")
    if rig.animation_data:
        rig.animation_data.action = None                    # the drivers stay; the sample swim goes
    rig.location, rig.rotation_euler, rig.scale = (0, 0, 0), (0, 0, 0), (1, 1, 1)
    for k, v in POSE.items():
        assert k in rig.keys(), k
        rig[k] = v
    for o in obs:
        o.hide_render = False
    fish = {"prefix": "medaka_male", "coll": coll, "rig": rig,
            "body": next(o for o in obs if o.name.endswith("_body")),
            "scales": next(o for o in obs if o.name.endswith("_scales")),
            "eyes": [(o, None) for o in obs if "_eye_" in o.name],
            "inner": [o for o in obs if "_in_" in o.name]}
    gummy = runpy.run_path(os.path.join(HERE, "..", "simulated-medaka", "fish", "shade_gummy.py"))
    gummy["prepare"] = lambda fish: None                    # the meshes carry their attributes already
    gummy["shade"].__globals__["prepare"] = gummy["prepare"]
    gummy["shade"](fish, **SHOWS[look])
    if look == "sapphire":
        sharpen(fish)
        show_look(fish)
    else:
        kohaku_look(fish)
    return fish


def kohaku_look(fish, k=KOHAKU):
    """Three things on the finished materials, all of them things a medaka has and the look's settings do not reach.

    The flank's sheen. Under the skin of the lower side lies a layer of crystals (the silver-grey of the lower
    flank in the photographs): a soft mirror on the skin's own normal, mixed in below the middle of the side.
    The gill cover's crystals stray less than as shaded, so that the plate brightens and dims as a whole.
    The iris's crystals stray more too. The scales' own highlight is a little stronger and warm. No normals are bent and nothing is painted on."""
    nt = fish["body"].data.materials[0].node_tree
    refl = next(n for n in nt.nodes if n.type == "GROUP" and n.node_tree and n.node_tree.name.startswith("iridophore c"))
    sock = refl.inputs["Tilt Spread"]
    for l in list(sock.links):
        nt.links.remove(l)
    sock.default_value = k["cover_tilt"]
    front = next(l.to_node for l in refl.outputs[0].links if l.to_node.type == "MIX_SHADER")
    after = [l.to_socket for l in list(front.outputs[0].links)]
    a = nt.nodes.new("ShaderNodeAttribute")
    a.attribute_name = "theta"
    s = nt.nodes.new("ShaderNodeAttribute")
    s.attribute_name = "s"

    def step(value, lo, hi):
        n = nt.nodes.new("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP"
        nt.links.new(value, n.inputs[0])
        n.inputs[1].default_value, n.inputs[2].default_value = lo, hi
        return n.outputs[0]

    def times(x, y):
        n = nt.nodes.new("ShaderNodeMath")
        n.operation = "MULTIPLY"
        if isinstance(y, float):
            n.inputs[1].default_value = y
        else:
            nt.links.new(y, n.inputs[1])
        nt.links.new(x, n.inputs[0])
        return n.outputs[0]

    where = times(times(step(a.outputs[2], *k["sheen_theta"]), times(step(s.outputs[2], 0.26, 0.34), step(s.outputs[2], 0.95, 0.80))), k["sheen"])
    sheen = nt.nodes.new("ShaderNodeBsdfAnisotropic")
    sheen.name = "film_flank_sheen"
    sheen.inputs["Color"].default_value = (*k["sheen_colour"], 1.0)
    sheen.inputs["Roughness"].default_value = k["sheen_roughness"]
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(where, mix.inputs[0])
    nt.links.new(front.outputs[0], mix.inputs[1])
    nt.links.new(sheen.outputs[0], mix.inputs[2])
    for t in after:
        nt.links.new(mix.outputs[0], t)

    # the iris: its mirrors stray more, so that it is lit from most sides (as shaded it shows the lamp or nothing)
    for eye, _ in fish["eyes"]:
        for m in eye.data.materials:
            for n in (m.node_tree.nodes if m and m.node_tree else ()):
                if n.type == "GROUP" and n.node_tree and n.node_tree.name.startswith("iridophore c"):
                    sock = n.inputs["Tilt Spread"]
                    for l in list(sock.links):
                        m.node_tree.links.remove(l)
                    sock.default_value = max(sock.default_value, k["eye_tilt"])

    # the scales' glint: the glossy node that is mixed over a clear plate by "so much, and more when faced"
    nt = fish["scales"].data.materials[0].node_tree
    for n in nt.nodes:
        if n.type == "BSDF_GLOSSY" and abs(n.inputs["Roughness"].default_value - 0.16) < 1e-4:
            n.inputs["Color"].default_value = (*k["glint_colour"], 1.0)
            mixer = n.outputs[0].links[0].to_node
            chain = mixer.inputs[0].links[0].from_node                  # ... times on_body
            add = chain.inputs[0].links[0].from_node                    # base + facing ** 3 * more
            assert add.type == "MATH" and add.operation == "ADD", add.type
            base = next(i for i in add.inputs[:2] if not i.is_linked)
            base.default_value = k["glint"][0]
            more = next(i for i in add.inputs[:2] if i.is_linked).links[0].from_node
            next(i for i in more.inputs[:2] if not i.is_linked).default_value = k["glint"][1]


def sharpen(fish, skin_tilt=MIRROR["skin_tilt"], skin_own_lean=MIRROR["skin_own_lean"], scale_tilt=MIRROR["scale_tilt"],
            scale_backing=MIRROR["scale_backing"], scale_filter=MIRROR["scale_filter"], skin_backing=MIRROR["skin_backing"]):
    """Make the fish's mirrors hang together, for a film about how they answer to one small lamp.

    As shaded, each flake of silver leans its own way and the crystals within it stray by up to 13 degrees: right
    for a fish in daylight, where it reads as a soft sheen, but under a point of light it averages to a steady
    grey. Here the silver of the skin (the band along the back, the gill cover) takes the skin's own normal and a
    small stray, so it is one mirror that the lamp's reflection runs along; the scales keep their separate leans
    (they should sparkle one by one) with a small stray each. The scales' crystals are also laid on blue-black and
    under a pale blue filter: as shaded they lie on flesh colour, which shows as cream dots from every side."""
    def reflectors(mat):
        return [n for n in mat.node_tree.nodes if n.type == "GROUP" and n.node_tree and n.node_tree.name.startswith("iridophore c")]

    def fix(node, name, value):
        sock = node.inputs[name]
        for l in list(sock.links):
            node.id_data.links.remove(l)
        sock.default_value = (*value, 1.0) if isinstance(value, tuple) else value

    for n in reflectors(fish["body"].data.materials[0]):
        fix(n, "Tilt Spread", skin_tilt)
        if skin_backing is not None:                         # (as shaded, the gill cover's silver lies on skin colour: a tan patch)
            fix(n, "Backing", skin_backing)
        if not skin_own_lean:
            for l in list(n.inputs["Normal"].links):
                n.id_data.links.remove(l)
    for n in reflectors(fish["scales"].data.materials[0]):
        fix(n, "Tilt Spread", scale_tilt)
        if scale_backing is not None:
            fix(n, "Backing", scale_backing)
        if scale_filter is not None:
            fix(n, "Filter", scale_filter)


def show_look(fish, band=BAND, tint=TINT):
    """Two things the look's own settings cannot give, done on the finished materials.

    The mirror band of the back. As shaded it is flakes of silver under scales that are a third black: a sheen. Here
    a strip of the skin along the ridge is one mirror, and the scales over it are cleared away. Two liberties make
    it switch on and off as a whole under a lamp that is only a body's length away: its normal is leant most of
    the way to straight up, so the strip is nearly flat across; and it is rough along the body and smooth across
    it (the body's axis is taken as world X: the fish is held at the origin, unturned), so the lamp's reflection
    is drawn out along the strip's length. This is a look for the film, not a measured property.

    The pale grounds. Where there are few black cells (gill cover, fin bases, snout, between the scales) the skin
    shows flesh colour, tan under a white lamp, and the fins are tan films. Skin and fin colours are multiplied by
    a slate blue, and so is the flesh seen from inside.

    Light through the body. Light soaks into the skin furthest in red, so with the lamp behind the fish the skin
    between the scales glows orange whatever its colour: wanted in the back-lit shot, a blemish in the others. The
    scene's own property "film_warm" chooses: 0 (even distances, tinted flesh: a faint grey glow) or 1 (as shaded)."""
    def blend_colours(nt, f, a, b):
        n = nt.nodes.new("ShaderNodeMix")
        n.data_type = "RGBA"
        nt.links.new(f, n.inputs[0])
        n.inputs[6].default_value, n.inputs[7].default_value = (*a, 1.0), (*b, 1.0)
        return n.outputs[2]

    def mult(nt, sockets, colour):
        """Put a multiply by colour (a colour or a socket) before each of these input sockets (they share one source)."""
        src = sockets[0].links[0].from_socket
        n = nt.nodes.new("ShaderNodeMix")
        n.data_type, n.blend_type = "RGBA", "MULTIPLY"
        n.inputs[0].default_value = 1.0
        if isinstance(colour, tuple):
            n.inputs[7].default_value = (*colour, 1.0)
        else:
            nt.links.new(colour, n.inputs[7])
        nt.links.new(src, n.inputs[6])
        for s in sockets:
            nt.links.new(n.outputs[2], s)

    def step(nt, value, lo, hi):
        n = nt.nodes.new("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP"
        nt.links.new(value, n.inputs[0])
        n.inputs[1].default_value, n.inputs[2].default_value = lo, hi
        return n.outputs[0]

    def times(nt, a, b):
        n = nt.nodes.new("ShaderNodeMath")
        n.operation = "MULTIPLY"
        nt.links.new(a, n.inputs[0])
        nt.links.new(b, n.inputs[1])
        return n.outputs[0]

    def attr(nt, name):
        n = nt.nodes.new("ShaderNodeAttribute")
        n.attribute_name = name
        return n.outputs[2]

    def along(nt, s):
        return times(nt, step(nt, s, band["s"][0] - 0.025, band["s"][0] + 0.025), step(nt, s, band["s"][1] + 0.025, band["s"][1] - 0.025))

    # ---- skin
    nt = fish["body"].data.materials[0].node_tree
    P = [n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"]
    gummy = next(n for n in P if n.inputs["Subsurface Weight"].is_linked)
    mult(nt, [gummy.inputs["Base Color"]], tint["skin"])
    w = nt.nodes.new("ShaderNodeAttribute")
    w.attribute_type, w.attribute_name = "VIEW_LAYER", "film_warm"
    warm = w.outputs["Fac"]
    nt.links.new(blend_colours(nt, warm, tint["soak"], tuple(gummy.inputs["Subsurface Radius"].default_value)), gummy.inputs["Subsurface Radius"])
    fin = next(n for n in P if abs(n.inputs["Specular IOR Level"].default_value - 0.12) < 1e-4 and n.inputs["Base Color"].is_linked)
    fin_src = fin.inputs["Base Color"].links[0].from_socket
    mult(nt, [l.to_socket for l in list(fin_src.links)], tint["fin"])
    wall = next(n for n in nt.nodes if n.type == "BSDF_TRANSLUCENT" and any(l.to_node.type == "BSDF_DIFFUSE" for l in n.inputs["Color"].links[0].from_socket.links))
    mult(nt, [l.to_socket for l in list(wall.inputs["Color"].links[0].from_socket.links)], blend_colours(nt, warm, tint["wall"], (1.0, 1.0, 1.0)))

    refl = next(n for n in nt.nodes if n.type == "GROUP" and n.node_tree and n.node_tree.name.startswith("iridophore c"))
    front = next(l.to_node for l in refl.outputs[0].links if l.to_node.type == "MIX_SHADER")       # skin and its silver
    after = [l.to_socket for l in list(front.outputs[0].links)]
    on = times(nt, step(nt, attr(nt, "theta"), *band["theta"]), along(nt, attr(nt, "s")))
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    lean = nt.nodes.new("ShaderNodeVectorMath")
    lean.operation = "SCALE"
    nt.links.new(geo.outputs["Normal"], lean.inputs[0])
    lean.inputs["Scale"].default_value = 1.0 - band["flat"]
    up = nt.nodes.new("ShaderNodeVectorMath")
    up.operation = "ADD"
    nt.links.new(lean.outputs[0], up.inputs[0])
    up.inputs[1].default_value = (0.0, 0.0, band["flat"])
    unit = nt.nodes.new("ShaderNodeVectorMath")
    unit.operation = "NORMALIZE"
    nt.links.new(up.outputs[0], unit.inputs[0])
    axis = nt.nodes.new("ShaderNodeCombineXYZ")
    axis.inputs[0].default_value = 1.0
    mirror = nt.nodes.new("ShaderNodeBsdfAnisotropic")
    mirror.name = "film_band_mirror"
    mirror.inputs["Color"].default_value = (*band["colour"], 1.0)
    mirror.inputs["Roughness"].default_value = band["roughness"]
    mirror.inputs["Anisotropy"].default_value = band["anisotropy"]
    mirror.inputs["Rotation"].default_value = 0.25           # (found by trial: without the quarter turn the stretch lies across the strip)
    nt.links.new(unit.outputs[0], mirror.inputs["Normal"])
    nt.links.new(axis.outputs[0], mirror.inputs["Tangent"])
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.name = "film_band"
    nt.links.new(on, mix.inputs[0])
    nt.links.new(front.outputs[0], mix.inputs[1])
    nt.links.new(mirror.outputs[0], mix.inputs[2])
    for s in after:
        nt.links.new(mix.outputs[0], s)

    # the webs where fins join the body are thin and pale: lit from behind they glow cream. A dark ground there,
    # and on the end of the tail stalk behind the last scales
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    last = out.inputs["Surface"].links[0].from_node                       # surface or, for shadow rays, what light passes
    surface = last.inputs[1].links[0].from_socket
    web = times(nt, step(nt, attr(nt, "fin"), 0.5, 0.6), step(nt, attr(nt, "fin_level"), 0.34, 0.12))
    stalk_end = times(nt, step(nt, attr(nt, "fin"), 0.6, 0.5), step(nt, attr(nt, "s"), 0.905, 0.935))
    both = nt.nodes.new("ShaderNodeMath")
    both.operation = "MAXIMUM"
    nt.links.new(web, both.inputs[0])
    nt.links.new(stalk_end, both.inputs[1])
    web = both.outputs[0]
    dark = nt.nodes.new("ShaderNodeBsdfPrincipled")
    dark.inputs["Base Color"].default_value = (*tint["fin_base"], 1.0)
    dark.inputs["Roughness"].default_value = 0.45
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.name = "film_fin_base"
    nt.links.new(web, mix.inputs[0])
    nt.links.new(surface, mix.inputs[1])
    nt.links.new(dark.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], last.inputs[1])

    # ---- scales: none over the band
    nt = fish["scales"].data.materials[0].node_tree
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    surface = out.inputs["Surface"].links[0].from_socket
    off = times(nt, step(nt, attr(nt, "scale_up"), *band["scales_clear"]), along(nt, attr(nt, "scale_s")))
    clear = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.name = "film_band_clear"
    nt.links.new(off, mix.inputs[0])
    nt.links.new(surface, mix.inputs[1])
    nt.links.new(clear.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])


def glow(name, colour, strength=3.0):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Color"].default_value = (*colour, 1)
    e.inputs["Strength"].default_value = strength
    nt.links.new(e.outputs[0], nt.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    return m


def camera_only(ob):
    for ray in ("diffuse", "glossy", "transmission", "volume_scatter", "shadow"):
        setattr(ob, "visible_" + ray, False)
    return ob


class Shot:
    """A scene of its own with the fish in it, and helpers that put things into the scene's own collection."""

    def __init__(self, name, seconds, fish, world_strength=1.0):
        world_strength *= LIGHTS[LOOK]["room"]
        self.sc = sc = bpy.data.scenes.new(name)
        sc.collection.children.link(fish["coll"])
        self.coll = bpy.data.collections.new(name + "_things")
        sc.collection.children.link(self.coll)
        sc.frame_start, sc.frame_end = 1, int(seconds * FPS)
        sc.render.fps = FPS
        sc.render.engine = "CYCLES"
        sc.render.resolution_x, sc.render.resolution_y = SIZE
        sc.render.film_transparent = False
        sc.view_settings.view_transform = "AgX"
        c = sc.cycles
        c.samples, c.use_adaptive_sampling, c.use_denoising = 64, True, True
        c.denoiser = "OPENIMAGEDENOISE"
        c.transparent_max_bounces, c.max_bounces, c.volume_bounces = 64, 16, 3
        w = bpy.data.worlds.new(name + "_world")
        w.use_nodes = True
        bg = w.node_tree.nodes["Background"]
        bg.inputs["Color"].default_value = (0.010, 0.016, 0.026, 1)       # a dark room: the water only just seen
        bg.inputs["Strength"].default_value = world_strength
        sc.world = w
        sc["film_warm"] = 0.0                                # see show_look()
        self.last = sc.frame_end

    def add(self, ob, parent=None):
        self.coll.objects.link(ob)
        if parent is not None:
            ob.parent = parent
        return ob

    def empty(self, name, at=(0, 0, 0), parent=None):
        ob = bpy.data.objects.new(f"{self.sc.name}_{name}", None)
        ob.empty_display_size = 0.003
        ob.location = at
        return self.add(ob, parent)

    def camera(self, name, lens, at, aim, parent=None, fstop=None):
        d = bpy.data.cameras.new(f"{self.sc.name}_{name}")
        d.lens, d.sensor_width, d.clip_start, d.clip_end = lens, 36.0, 0.005, 10.0
        ob = bpy.data.objects.new(d.name, d)
        ob.location = at
        self.add(ob, parent)
        t = ob.constraints.new("TRACK_TO")
        t.target, t.track_axis, t.up_axis = aim, "TRACK_NEGATIVE_Z", "UP_Y"
        if fstop:
            d.dof.use_dof, d.dof.focus_object, d.dof.aperture_fstop = True, aim, fstop
        return ob

    def lamp(self, name, kind, power, at, parent=None, size=0.0015, colour=(1, 1, 1), aim=None):
        d = bpy.data.lights.new(f"{self.sc.name}_{name}", kind)
        d.energy, d.color = power, colour
        if kind == "AREA":
            d.shape, d.size = "DISK", size
        else:
            d.shadow_soft_size = size
        ob = bpy.data.objects.new(d.name, d)
        ob.location = at
        self.add(ob, parent)
        if aim is not None:
            t = ob.constraints.new("TRACK_TO")
            t.target, t.track_axis, t.up_axis = aim, "TRACK_NEGATIVE_Z", "UP_Y"
        return ob

    def ball(self, name, radius, mat, at=(0, 0, 0), parent=None):
        import bmesh
        me = bpy.data.meshes.new(f"{self.sc.name}_{name}")
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=radius)
        bm.to_mesh(me)
        bm.free()
        for p in me.polygons:
            p.use_smooth = True
        me.materials.append(mat)
        ob = bpy.data.objects.new(me.name, me)
        ob.location = at
        return camera_only(self.add(ob, parent))

    def curve(self, name, points, mat, thick=0.00012, parent=None):
        cu = bpy.data.curves.new(f"{self.sc.name}_{name}", "CURVE")
        cu.dimensions, cu.bevel_depth, cu.bevel_resolution = "3D", thick, 3
        sp = cu.splines.new("POLY")
        sp.points.add(len(points) - 1)
        for p, q in zip(sp.points, points):
            p.co = (*q, 1)
        cu.materials.append(mat)
        return camera_only(self.add(bpy.data.objects.new(cu.name, cu), parent))

    def line(self, name, a, b, mat, thick=0.00010):
        """A straight rod from object a to object b, whatever they do."""
        import bmesh
        me = bpy.data.meshes.new(f"{self.sc.name}_{name}")
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, segments=10, radius1=thick, radius2=thick, depth=1.0,
                              matrix=Matrix.Translation((0, 0.5, 0)) @ Matrix.Rotation(math.pi / 2, 4, "X"))
        bm.to_mesh(me)
        bm.free()
        me.materials.append(mat)
        ob = camera_only(self.add(bpy.data.objects.new(me.name, me)))
        c = ob.constraints.new("COPY_LOCATION")
        c.target = a
        s = ob.constraints.new("STRETCH_TO")
        s.target, s.rest_length, s.volume = b, 1.0, "NO_VOLUME"
        return ob

    def text(self, name, body, size, mat, at=(0, 0, 0), parent=None, face=None, beside=None, align="CENTER"):
        cu = bpy.data.curves.new(f"{self.sc.name}_{name}", "FONT")
        cu.body, cu.size, cu.align_x, cu.align_y = body, size, align, "CENTER"
        cu.materials.append(mat)
        ob = camera_only(self.add(bpy.data.objects.new(cu.name, cu), parent))
        ob.location = at
        if beside:
            # ride beside the line from a to b: so far along it from a, and so far off it to one side as the
            # camera sees it (a carrier at a whose Y lies along the line and whose Z faces the camera)
            a, b, cam, far, aside = beside
            car = self.empty(name + "_carrier")
            c = car.constraints.new("COPY_LOCATION")
            c.target = a
            c = car.constraints.new("DAMPED_TRACK")
            c.target, c.track_axis = b, "TRACK_Y"
            c = car.constraints.new("LOCKED_TRACK")
            c.target, c.track_axis, c.lock_axis = cam, "TRACK_Z", "LOCK_Y"
            ob.parent = car
            ob.location = (aside, far, 0.0)
        if face is not None:
            r = ob.constraints.new("COPY_ROTATION")
            r.target = face
        return ob

    def show_between(self, ob, first, last):
        """Seen only from frame first to frame last."""
        for f, hide in ((1, True), (first, False), (last + 1, True)):
            if f == 1 and first <= 1:
                continue
            ob.hide_render = ob.hide_viewport = hide
            ob.keyframe_insert("hide_render", frame=f)
            ob.keyframe_insert("hide_viewport", frame=f)

    def key(self, ob, path, values, index=-1, ease=True):
        """values: {frame: value}."""
        for f, v in values.items():
            if index >= 0:
                cur = list(getattr(ob, path))
                cur[index] = v
                setattr(ob, path, cur)
            else:
                setattr(ob, path, v)
            ob.keyframe_insert(path, index=index, frame=f)
        if not ease:
            try:
                for fc in ob.animation_data.action.fcurves:
                    for k in fc.keyframe_points:
                        k.interpolation = "LINEAR"
            except AttributeError:                           # layered actions keep their curves elsewhere
                for layer in ob.animation_data.action.layers:
                    for strip in layer.strips:
                        for bag in strip.channelbags:
                            for fc in bag.fcurves:
                                for k in fc.keyframe_points:
                                    k.interpolation = "LINEAR"


def arc(radius, a0, a1, n=96):
    """Points of an arc in the local XZ plane, angle from +X toward +Z."""
    return [(radius * math.cos(a), 0.0, radius * math.sin(a)) for a in (a0 + (a1 - a0) * i / (n - 1) for i in range(n))]


def build(assets, out, look=LOOK):
    global LOOK
    LOOK = look
    for sc in list(bpy.data.scenes):
        for ob in list(sc.objects):
            bpy.data.objects.remove(ob, do_unlink=True)
    first = bpy.data.scenes[0]
    fish = get_fish(assets, look)
    first.collection.children.link(fish["coll"])
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    body = fish["body"].evaluated_get(dg)
    box = [body.matrix_world @ Vector(c) for c in body.bound_box]
    lo = Vector(min(p[i] for p in box) for i in range(3))
    hi = Vector(max(p[i] for p in box) for i in range(3))
    C = (lo + hi) / 2
    L = hi.x - lo.x
    # the flank point: where a line from the camera's side meets the skin, a little above the middle of the side
    side = -1.0                                             # the camera's side of the fish: -Y
    hit, P, N, *_ = first.ray_cast(dg, C + Vector((0.02 * L, side * 0.05, 0.004)), Vector((0, -side, -0.035)).normalized())
    assert hit, "no skin found for the flank point"
    P, N = Vector(P), Vector(N).normalized()
    print("FILM fish box mm", [round(v / MM, 1) for v in lo], [round(v / MM, 1) for v in hi], "flank point", [round(v / MM, 1) for v in P],
          "normal", [round(v, 2) for v in N], flush=True)
    first["film_flank_point"], first["film_flank_normal"], first["film_centre"] = P[:], N[:], C[:]

    label_m = glow("film_label", LABEL, 2.2)
    faint_m = glow("film_faint", (0.55, 0.62, 0.72), 0.9)
    inc_m = glow("film_incident", LINE_I, 4.0)
    out_m = glow("film_viewing", LINE_O, 4.0)
    lamp_m = glow("film_lamp", (1.0, 0.95, 0.85), 30.0)
    dot_m = glow("film_point", (1.0, 1.0, 1.0), 6.0)
    LAMP_W, FILL_W = LIGHTS[look]["lamp"], LIGHTS[look]["fill"]

    # ---------------------------------------------------------------- 1: appearance varies over the body
    s = Shot("s1_body", 15, fish)
    pivot = s.empty("turn", C)
    s.key(pivot, "rotation_euler", {1: math.radians(-25), s.last: math.radians(55)}, index=2)
    aim = s.empty("aim", C)
    s.key(aim, "location", {1: C.x + 0.22 * L, s.last: C.x - 0.22 * L}, index=0)
    cam = s.camera("camera", 135, (0.02, side * 0.165, 0.060), aim, parent=pivot)
    s.sc.camera = cam
    s.lamp("key", "AREA", 0.20, (0.05, side * 0.09, 0.16), parent=pivot, size=0.10, colour=(1.0, 0.97, 0.92), aim=aim)
    s.lamp("rim", "AREA", 0.10, (-0.08, -side * 0.12, 0.05), parent=pivot, size=0.05, colour=(0.85, 0.95, 1.0), aim=aim)
    for i, (word, at, when) in enumerate((("dorsal stripe", (C.x + 0.12 * L, C.y, C.z + 0.0085), (40, 130)),
                                          ("flank", (C.x + 0.02 * L, C.y + side * 0.006, C.z - 0.0005), (120, 215)),
                                          ("belly", (C.x + 0.14 * L, C.y + side * 0.004, C.z - 0.0085), (150, 245)),
                                          ("fins", (C.x - 0.36 * L, C.y, C.z + 0.0100), (255, 345)))):
        t = s.text(f"label{i}", word, 0.0016, label_m, at=at, face=cam)
        s.show_between(t, *when)

    # ---------------------------------------------------------------- 2: it depends on the light
    # The body is close to a cylinder along x, so its normals have next to no x. A mirror on it shows the lamp only
    # where the normal halves the angle between lamp and camera: the lamp must lean as far toward the tail as the
    # camera leans toward the head. So the camera looks from the head's quarter and the lamp goes round a circle
    # across the body, set back toward the tail by the same lean: at every position some line along the body is
    # lit, and it climbs from the flank over the back as the lamp goes over.
    LEAN = math.radians(30)                                  # of camera and lamp, from square-on to the body's axis
    D_CAM, R_LAMP = 0.26, 0.028
    ring_at = Vector((C.x - R_LAMP * math.sin(LEAN), C.y, C.z))
    r_ring = R_LAMP * math.cos(LEAN)

    def around(angle, radius, x):
        """Round the body's axis: 0 level on the camera's side, 90 degrees straight above."""
        return Vector((x, C.y + side * radius * math.cos(angle), C.z + radius * math.sin(angle)))

    def lamp_ring(s, a0, a1, thick=0.00012):
        plane = s.empty("ring_plane", ring_at)
        plane.rotation_euler = (0, 0, math.radians(90) * side)          # local X: level, toward the camera's side
        s.curve("arc", arc(r_ring, a0, a1), faint_m, thick=thick, parent=plane)
        return plane

    s = Shot("s2_light", 15, fish, world_strength=0.6)
    aim = s.empty("aim", C + Vector((-0.010, 0, 0.007)))
    cam_el = math.radians(46)                                # high enough to see the back's band as a band
    cam = s.camera("camera", 100, around(cam_el, D_CAM * math.cos(LEAN), C.x + D_CAM * math.sin(LEAN)), aim)
    s.sc.camera = cam
    a0, a1 = math.radians(-12), math.radians(168)          # to 168: the band of the back mirrors the lamp at about 134
    plane = lamp_ring(s, a0 - math.radians(6), a1 + math.radians(6))
    arm = s.empty("ring_arm", (0, 0, 0), parent=plane)
    s.key(arm, "rotation_euler", {1: -a0, s.last: -a1}, index=1, ease=False)      # about local Y: +X toward +Z is a negative turn
    lamp = s.lamp("lamp", "POINT", LAMP_W, (r_ring, 0, 0), parent=arm, size=0.0012, colour=(1.0, 0.98, 0.96))
    s.ball("lamp_marker", 0.0009, lamp_m, parent=lamp)
    s.lamp("fill", "AREA", FILL_W, Vector((0.03, side * 0.03, 0.01)), parent=cam, size=0.12, colour=(0.80, 0.90, 1.0))
    point = s.empty("flank_point", P + N * 0.0002)
    s.ball("flank_dot", 0.00035, dot_m, parent=point)
    s.line("incident", lamp, point, inc_m)
    # the label keeps outside the arc, by the lamp: out from it the way the arm points as the camera sees it,
    # further when that is level (the words are wide) than when it is upright. (A frame at the lamp whose X is
    # the picture's left and Z its up, squashed in Z; in it an empty turns as the arm does)
    fwd = (Vector(aim.location) - Vector(cam.location)).normalized()
    right = fwd.cross(Vector((0, 0, 1))).normalized()
    up = right.cross(fwd)
    frame = s.empty("label_frame")
    frame.rotation_euler = Matrix((-right, up.cross(-right), up)).transposed().to_euler()
    frame.scale = (1.0, 1.0, 0.30)
    frame.constraints.new("COPY_LOCATION").target = lamp
    turn = s.empty("label_turn", parent=frame)
    c = turn.constraints.new("COPY_ROTATION")
    c.target, c.target_space, c.owner_space = arm, "LOCAL", "LOCAL"
    label_at = s.empty("label_at", (0.0110, 0, 0), parent=turn)
    t = s.text("incident_label", "incident direction", 0.0017, inc_m, face=cam)
    t.constraints.new("COPY_LOCATION").target = label_at

    # ---------------------------------------------------------------- 3: it depends on the viewer
    # the mirror image of shot 2: the lamp stays on the head's quarter, the camera goes round the body on the tail's
    lamp_at = around(math.radians(LIGHTS[look]["viewer_lamp_deg"]), R_LAMP * math.cos(LEAN), C.x + R_LAMP * math.sin(LEAN))
    for name in ("s3_viewer", "s3_diagram"):
        s = Shot(name, 15, fish, world_strength=0.6)
        aim = s.empty("aim", C)
        orbit = s.empty("orbit", C)
        e0, e1 = math.radians(-25), math.radians(108)      # the flank's glitter early, the band of the back from about 95
        s.key(orbit, "rotation_euler", {1: -side * e0 * -1.0, s.last: -side * e1 * -1.0}, index=0)
        cam = s.camera("camera", 135, (-D_CAM * math.sin(LEAN), side * D_CAM * math.cos(LEAN), 0.0), aim, parent=orbit)
        # no tracking: the camera is fixed in the turning frame, looking at the fish with the frame's own "up", so
        # the fish keeps its place and attitude in the picture and only what it reflects changes
        cam.constraints.clear()
        look = (-Vector(cam.location)).normalized()
        cam.rotation_euler = look.to_track_quat("-Z", "Y").to_euler() if False else Matrix((look.cross(Vector((0, 0, 1))).normalized(),
                              look.cross(Vector((0, 0, 1))).normalized().cross(look), -look)).transposed().to_euler()
        lamp = s.lamp("lamp", "POINT", LAMP_W, lamp_at, size=0.0012, colour=(1.0, 0.96, 0.90))
        s.lamp("fill", "AREA", FILL_W, Vector((0.03, side * 0.03, 0.01)), parent=cam, size=0.12, colour=(0.80, 0.90, 1.0))
        if name == "s3_viewer":
            s.sc.camera = cam
            continue
        K = 0.30                                             # the model camera rides this share of the way out, to fit the picture
        s.ball("lamp_marker", 0.0012, lamp_m, parent=lamp)
        far_aim = s.empty("overview_aim", C + Vector((-0.030, side * 0.030, 0.030)))
        far = s.camera("overview", 66, C + Vector((0.22, side * 0.30, 0.22)), far_aim)
        s.sc.camera = far
        point = s.empty("flank_point", P + N * 0.0002)
        s.ball("flank_dot", 0.0006, dot_m, parent=point)
        proxy = s.empty("camera_model", (-D_CAM * K * math.sin(LEAN), side * D_CAM * K * math.cos(LEAN), 0.0), parent=orbit)
        t = proxy.constraints.new("TRACK_TO")
        t.target, t.track_axis, t.up_axis = aim, "TRACK_NEGATIVE_Z", "UP_Y"
        import bmesh
        me = bpy.data.meshes.new("s3_camera_model")
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0, 0, 0.004)) @ Matrix.Diagonal((0.006, 0.0045, 0.007, 1)))
        bmesh.ops.create_cone(bm, cap_ends=True, segments=20, radius1=0.0028, radius2=0.0018, depth=0.004, matrix=Matrix.Translation((0, 0, -0.0015)))
        bm.to_mesh(me)
        bm.free()
        me.materials.append(glow("film_camera_model", (0.55, 0.60, 0.68), 0.5))
        camera_only(s.add(bpy.data.objects.new(me.name, me), parent=proxy))
        ring = s.empty("orbit_ring", Vector((C.x - D_CAM * K * math.sin(LEAN), C.y, C.z)))
        ring.rotation_euler = (0, 0, math.radians(90) * side)
        s.curve("camera_arc", arc(D_CAM * K * math.cos(LEAN), e0 - 0.1, e1 + 0.1), faint_m, thick=0.00025, parent=ring)
        s.line("viewing", point, proxy, out_m, thick=0.00022)
        s.line("incident", lamp, point, inc_m, thick=0.00022)
        s.text("viewing_label", "viewing direction", 0.0034, out_m, face=far, beside=(point, proxy, far, 0.040, 0.014))

    # ---------------------------------------------------------------- 4: it depends on what is inside (back light)
    s = Shot("s4_backlit", 10, fish, world_strength=0.5)
    s.sc["film_warm"] = 1.0
    aim = s.empty("aim", C)
    cam = s.camera("camera", 135, C + Vector((0.01, side * 0.30, 0.02)), aim)
    s.sc.camera = cam
    swing = s.empty("swing", C)
    s.key(swing, "rotation_euler", {1: math.radians(20), s.last: math.radians(175)}, index=2)
    s.lamp("lamp", "AREA", 0.12, (0.0, side * 0.09, 0.02), parent=swing, size=0.02, colour=(1.0, 0.97, 0.92), aim=aim)

    # ---------------------------------------------------------------- 5: the quantity we want (hemisphere; lobe is a placeholder)
    s = Shot("s5_dome", 15, fish, world_strength=0.6)
    aim = s.empty("aim", P + N * 0.004)
    cam = s.camera("camera", 100, C + Vector((0.030, side * 0.210, 0.105)), aim)
    s.sc.camera = cam
    frame = s.empty("dome_frame", P)
    frame.rotation_euler = N.to_track_quat("Z", "X").to_euler()
    R_DOME = 0.008
    import bmesh
    me = bpy.data.meshes.new("s5_dome")
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=R_DOME)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z < -1e-6], context="VERTS")
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    glass = bpy.data.materials.new("film_dome")
    glass.use_nodes = True
    nt = glass.node_tree
    nt.nodes.clear()
    tr, em, mx, lw = (nt.nodes.new(k) for k in ("ShaderNodeBsdfTransparent", "ShaderNodeEmission", "ShaderNodeMixShader", "ShaderNodeLayerWeight"))
    em.inputs["Color"].default_value, em.inputs["Strength"].default_value = (0.6, 0.8, 1.0, 1), 1.2
    lw.inputs["Blend"].default_value = 0.12
    nt.links.new(lw.outputs["Facing"], mx.inputs[0])
    nt.links.new(tr.outputs[0], mx.inputs[1])
    nt.links.new(em.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], nt.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    me.materials.append(glass)
    dome = camera_only(s.add(bpy.data.objects.new(me.name, me), parent=frame))
    arm = s.empty("lamp_arm", (0, 0, 0), parent=frame)
    s.key(arm, "rotation_euler", {1: math.radians(-55), s.last: math.radians(55)}, index=1, ease=False)
    lamp = s.lamp("lamp", "POINT", 0.012, (0, 0, R_DOME * 2.2), parent=arm, size=0.0008, colour=(1.0, 0.96, 0.90))
    s.ball("lamp_marker", 0.0005, lamp_m, parent=lamp)
    point = s.empty("flank_point", (0, 0, 0.0002), parent=frame)
    s.line("incident", lamp, point, inc_m, thick=0.00006)
    mirror = s.empty("mirror_arm", (0, 0, 0), parent=frame)                  # PLACEHOLDER lobe: a spot at the mirror direction
    s.key(mirror, "rotation_euler", {1: math.radians(55), s.last: math.radians(-55)}, index=1, ease=False)
    spot = s.ball("lobe_placeholder", 0.0011, glow("film_lobe", (0.55, 0.85, 1.0), 14.0), at=(0, 0, R_DOME), parent=mirror)
    s.line("outgoing", point, spot, out_m, thick=0.00006)
    s.text("formula", "f (x, \u03c9i, \u03c9o)", 0.0022, label_m, at=tuple(P + Vector((0.0, 0, 0.016))), face=cam)

    bpy.data.scenes.remove(first)
    for sc in bpy.data.scenes:
        sc["film_flank_point"], sc["film_flank_normal"], sc["film_centre"] = P[:], N[:], C[:]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
    print("FILM saved", out, [sc.name for sc in bpy.data.scenes], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default=os.path.join(ROOT, "data", "assets", "looks_gummy_v7", "tub.blend"))
    ap.add_argument("--look", default=LOOK, choices=sorted(SHOWS))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "film", "fingerprint", "fingerprint.blend"))
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    build(os.path.abspath(a.assets), os.path.abspath(a.out), a.look)
