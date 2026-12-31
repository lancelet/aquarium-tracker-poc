"""A second shading of the medaka, begun again from the advice in Pixar's notes on shading fish ("Shading Fish
Guts", SIGGRAPH 2003 course 9, ch. 7) and what the biology says of where a medaka's pigment and silver lie.

The first shading (shade_medaka.py) cut holes in the skin and filled the body with fog. This one follows the notes:

    the body is a soft, lit solid ("gummy"): its colour comes from light scattering under the surface, not paint
    you see INTO the fish but never through it: part of the skin is a frosted window on real organs inside,
        which blurs them more the deeper they lie; the far wall, seen from inside, is closed flesh that glows
        when lit from behind; the spine and gut block that glow, so they read as a dark core
    silver is its own layer of small tilted mirrors, only where the fish has them: gill cover, belly lining, iris
        (a wild medaka's flank has none: ohshima2013, kimura2017), and for bred kinds the back or single scales
    fins are a different material: a clear thin sheet with rays; none of the body's glow

With iridophore=1 the silver is no longer painted: every mirror above is the node group of iridophore.py, whose
colour at each angle comes from the optics of stacked guanine crystals (jordan2014), set by the spacing, number
and disorder of the crystals and by what lies under them. iridophore=0 keeps the painted mirrors, to compare.

Materials are made under their own names (<prefix>_g_...), so the first shading stays as it was:

    gummy = runpy.run_path(".../fish/shade_gummy.py")
    gummy["shade"](fish, **gummy["LOOKS"]["yokihi"])
    gummy["restore"](fish)            # back to the first shading's materials
"""

import os
import runpy

import bpy

_here = os.path.dirname(os.path.abspath(__file__))
_first = runpy.run_path(os.path.join(_here, "shade_medaka.py"))
_iri = runpy.run_path(os.path.join(_here, "iridophore.py"))
Nodes, material, prepare, render_settings = _first["Nodes"], _first["material"], _first["prepare"], _first["render_settings"]

WILD = {
    "melanin": 1.0,        # black cells: 0 none, 1 wild, 2 a black fish
    "xanthin": 0.7,        # yellow cells: 0.7 the wild wash, 1.3 a solid orange coat
    "red": 0.15,           # their hue: 0 lemon, 1 orange-red
    "leucin": 0.35,        # white cells: 0.35 wild, 1 a solid white coat
    "window": 0.35,        # how much of the flank is a window on the inside
    "silver_cover": 1.0,   # mirrors of the gill cover and throat
    "silver_belly": 1.0,   # ... of the belly's lining
    "silver_eye": 1.0,     # ... of the iris
    "body_light": 0.0,     # ... a band along the back (miyuki): 0 none, 1 tail to head
    "glitter": 0.0,        # share of single scales that are mirrors (lame)
    "glitter_hue": 0.58,   # their colour round the wheel: 0.11 gold, 0.58 blue
    "eye_blue": 0.0,       # the iris: 0 silver and gold, 1 sky blue
    "fin_white": 0.0,      # white cells in the fins: 0 clear, 1 opaque white
    "fin_hide": 1.0,       # how much the whole fin hides of what is behind it, against the default: below 1 is a clearer film
    "fin_solid": 0.55,     # share of the fin's own light that comes off it as a surface; the rest glows through it
    "fin_rim": 0.0,        # a pale line round each fin's free edge and along the tail's outer rays: 0 none, 1 solid
    "fin_rays": 0.0,       # how much more the rays hide than the film between them, whatever fin_hide says: 0 no more, 1 pale streaks
    "albino": 0.0,
    "seed": 0.0,
    "iridophore": 0.0,     # 1: silver from the optics of guanine crystals (iridophore.py); 0: painted mirrors
    "light": "D65",        # the kind of light the crystals' colours are worked out for (iridophore only)
}
LOOKS = {
    "wild": {},
    "yokihi": {"melanin": 0.02, "xanthin": 1.3, "red": 1.0, "window": 0.22, "eye_blue": 0.4},
    "white": {"melanin": 0.02, "xanthin": 0.05, "leucin": 1.0, "window": 0.30, "eye_blue": 0.5},
    "miyuki": {"melanin": 0.10, "xanthin": 0.03, "leucin": 0.9, "window": 0.30, "body_light": 0.9, "eye_blue": 0.9},
    "lame": {"melanin": 0.30, "xanthin": 0.05, "leucin": 0.8, "window": 0.30, "glitter": 0.5, "eye_blue": 0.8},
    "lame_gold": {"melanin": 0.5, "xanthin": 1.0, "red": 0.4, "window": 0.25, "glitter": 0.5, "glitter_hue": 0.11},
    "black": {"melanin": 2.0, "xanthin": 0.3, "window": 0.0, "silver_cover": 0.10, "silver_belly": 0.3},
    "see_through": {"melanin": 0.02, "xanthin": 0.10, "leucin": 0.05, "window": 0.92, "silver_cover": 0.05, "silver_belly": 0.0,
                    "eye_blue": 1.0},
    # the fish of the tub footage, seen from above: pearl white, a bright band the whole length of the back
    # as fitted against the tub footage on 2026-12-26: white body with no yellow, fins as faint clear veils
    "tub": {"melanin": 0.04, "xanthin": 0.0, "leucin": 1.0, "window": 0.60, "body_light": 1.0, "fin_white": 0.60, "fin_hide": 0.3,
            "fin_solid": 0.15, "eye_blue": 0.9},
    # the same fish as compared with the footage on 2026-12-30: the middle of generate.CAST_SPREAD["tub2"]
    "tub2": {"melanin": 0.25, "xanthin": 0.05, "leucin": 0.95, "window": 0.44, "body_light": 0.48, "fin_white": 0.55, "fin_hide": 0.44,
             "fin_solid": 0.24, "eye_blue": 0.65},
    # as seen in close-ups of the footage's tails on 2026-12-31 (fishnet-results/d/fins): the film between the rays is
    # nearly clear, and what shows is a pale rim and the rays; the middle of generate.CAST_SPREAD["tub3"]
    "tub3": {"melanin": 0.25, "xanthin": 0.05, "leucin": 0.95, "window": 0.44, "body_light": 0.48, "fin_white": 0.45, "fin_hide": 0.22,
             "fin_solid": 0.24, "fin_rim": 0.6, "fin_rays": 0.5, "eye_blue": 0.65},
    "albino": {"albino": 1.0, "xanthin": 0.9, "leucin": 0.4, "window": 0.40, "eye_blue": 0.6},
}

BLACK = (0.012, 0.010, 0.009)
DEEP = (0.07, 0.06, 0.07)           # muscle and scattered black cells, as a ground under crystals: it gives little light back
FLESH = (0.64, 0.52, 0.41)          # skin and muscle with no pigment cells in it
WHITE = (0.82, 0.82, 0.79)          # a coat of white cells
WALL = (0.52, 0.23, 0.19)           # flesh seen from inside
# The soft body: how far red, green and blue travel under the skin before coming out (red furthest), and the
# distance that stands for (m). Pushed far: it is this, not paint, that should colour the fish.
SOAK = dict(radius=(1.0, 0.55, 0.38), scale=0.0014)
# The window: frosting (0 clear glass, 1 ground glass) and how hard it bends light. The bend is there to spread
# the frosting, so things blur more the deeper they lie; it is not the skin's real index.
FROST = dict(roughness=0.42, ior=1.40)
THROUGH = 2.0                              # the far wall, seen from inside, is this many times as open as the near one
BELLY = 0.80                               # how much of the skin over the belly is window
SHINE = dict(ior=1.10, roughness=0.32)     # the wet surface, under water: a weak, fairly tight highlight


def blend(a, b, f):
    return tuple(x + (y - x) * f for x, y in zip(a, b))


def warm(look):
    r = look["red"]
    return (0.93, 0.60 - 0.36 * r, 0.14 - 0.12 * r)


def body_colour(look):
    x = look["xanthin"]
    coat = min(1.0, 0.35 * x + 1.1 * max(0.0, x - 0.7))                    # 0.25 wild, 1 an orange fish
    white = min(1.0, max(0.0, look["leucin"] - 0.35) / 0.65)
    return blend(blend(FLESH, warm(look), coat), WHITE, white * (1 - 0.6 * coat)), coat, white


def ground(mel):
    """What a band of crystals lies on: dark where the fish has black cells to put under it, paler where it has
    next to none (the band is then paler and less blue)."""
    return blend((0.30, 0.30, 0.33), DEEP, min(1.0, mel * 10.0))


def reflector(g, look, preset, whole=False, **inputs):
    """The crystals of iridophore.py, set as a preset of its and then as `inputs` say (Spacing, Layers, Disorder,
    Tilt_Spread, Filter, Backing, Transmit, Normal: values or sockets)."""
    how = dict(_iri["PRESETS"][preset])
    n = g.new("ShaderNodeGroup", node_tree=_iri["group"](how.pop("crystal"), light=look["light"]))
    for key, value in (("Spacing", how["spacing"]), ("Layers", how["layers"]), ("Disorder", how["disorder"]), ("Tilt Spread", how["tilt"])):
        n.inputs[key].default_value = value
    for key, value in inputs.items():
        g.put(value, n.inputs[key.replace("_", " ")])
    return n.outputs if whole else n.outputs["BSDF"]


def bsdf(g, kind, **inputs):
    n = g.new("ShaderNodeBsdf" + kind)
    for k, v in inputs.items():
        g.put(v, n.inputs[k.replace("_", " ")])
    return n.outputs[0]


def skin_material(fish, look):
    mat, g = material(fish["prefix"] + "_g_skin")
    s, theta = g.attr("s"), g.attr("theta")
    fin, level, ray_u, part = g.attr("fin"), g.attr("fin_level"), g.attr("ray_u"), g.attr("part")
    mel = min(look["melanin"], 2.5) * (1 - look["albino"])
    excess = min(1.0, max(0.0, mel - 1.0))
    seed = look["seed"] * 37.0
    shift = g.new("ShaderNodeVectorMath", operation="ADD")
    g.t.links.new(g.attr("rest", vector=True), shift.inputs[0])
    shift.inputs[1].default_value = (seed, seed * 0.37, seed * 0.61)
    at = shift.outputs[0]                                                  # where on the fish at rest, mm
    flesh, coat, white = body_colour(look)

    back = g.step(theta, -0.15, 0.95)
    ridge = g.step(theta, 1.05, 1.42)
    head = g.step(s, 0.27, 0.20)
    head_top = g.step(theta, 0.22, 0.62)
    crown = g.mul(g.step(s, 0.40, 0.12), head_top)
    patchy = g.mul(g.cloud(at, 0.9, 3.0, dims="3D"), g.add(0.4, g.mul(g.cloud(at, 0.22, 2.0, dims="3D"), 1.2)))

    # black cells: thick on the back, thin on the side; a stripe along the ridge, a line along the side, another
    # along the base of the anal fin, a patch at the vent, a crescent where the tail stalk ends
    side_line = g.mul(g.band(theta, -0.03, 0.08, 0.030), g.step(s, 0.30, 0.42))
    keel_line = g.mul(g.step(theta, -1.30, -1.48), g.step(s, 0.60, 0.66))
    field = g.add(g.mul(back, g.add(0.18, g.mul(patchy, 0.30))), g.mul(g.inv(back), g.add(0.03, g.mul(patchy, 0.08))))
    field = g.add(field, g.mul(g.mul(ridge, g.step(s, 0.16, 0.30)), 0.85))
    field = g.add(field, crown)
    field = g.add(field, g.mul(g.top(side_line, keel_line), 0.60))
    field = g.add(field, g.mul(g.band(s, 0.580, 0.614, 0.006), g.step(theta, -1.02, -1.22)))
    field = g.add(field, g.mul(g.band(s, 0.955, 0.995, 0.012), 0.75))
    field = g.clamp(g.mul(g.mul(field, g.add(0.55, g.mul(g.cloud(at, 3.0, 2.0, dims="3D"), 0.9))), mel))
    black = g.dots(at, 18.0, field, dims="3D")
    cover_at = g.vec(g.add(g.mul(s, 35.6), seed + 5.7), g.mul(theta, 3.2))
    cover_zone = g.mul(g.band(s, 0.172, 0.244, 0.022), g.band(theta, -0.95, 0.30, 0.22))
    black = g.top(black, g.dots(cover_at, 7.0, g.mul(cover_zone, 0.18 * min(mel, 1.5)), grow=0.0))     # the gill cover's few large cells
    black = g.clamp(g.add(g.add(black, g.mul(g.top(side_line, g.mul(keel_line, 0.6)), 0.8 * min(mel, 1.0))), 1.0 * excess))

    # the ground between them: flesh, washed yellow, whitened; browner on the back where black cells lie deep
    deep_brown = tuple(c * k for c, k in zip(flesh, (0.60, 0.56, 0.36)))
    base = g.mix(g.mul(g.step(theta, -0.05, 0.55), min(mel, 1.0)), flesh, deep_brown)
    base = g.mix(g.mul(g.step(s, 0.31, 0.21), 0.85 * min(mel, 1.0)), base, g.mix(head_top, (0.30, 0.22, 0.13), (0.07, 0.05, 0.03)))
    blood = g.mul(g.mul(g.band(s, 0.15, 0.275, 0.03), g.step(theta, 0.45, -0.2)), (0.22 + 0.7 * (1 - look["silver_cover"])) * (1 - excess))
    base = g.mix(blood, base, (0.70, 0.20, 0.18))                           # gills and heart redden cheek and throat
    chin = g.mul(g.band(s, 0.045, 0.15, 0.03), g.step(theta, -0.02, -0.40))
    base = g.mix(g.mul(chin, 0.7), base, blend((0.74, 0.72, 0.68), flesh, coat))
    base = g.mix(g.mul(g.cloud(at, 2.5, 3.0, dims="3D"), 0.30), base, tuple(c * 0.74 for c in flesh))   # never one flat colour
    base = g.mix(g.mul(g.cloud(at, 9.0, 3.0, dims="3D"), 0.22), base, tuple(c * k for c, k in zip(flesh, (0.90, 0.80, 0.78))))   # a finer, pinker mottle
    base = g.mix(g.mul(g.step(theta, -0.55, -1.30), 0.40 * (1 - excess)), base, blend((0.82, 0.77, 0.72), flesh, 0.5 * coat))   # paler underneath

    # the muscle is in blocks, one to each vertebra, bent into chevrons that point forward along the side line. The
    # sheets of tendon between them are whiter and closer than the muscle: seen through the skin, faint ribs
    wander = g.mul(g.sub(g.cloud(at, 0.7, 2.0, dims="3D"), 0.5), 0.5)
    phase = g.add(g.sub(g.mul(s, 41.0), g.mul(g.m("ABSOLUTE", g.sub(theta, 0.05)), 1.5)), wander)
    off_sheet = g.m("ABSOLUTE", g.sub(g.m("FRACT", phase), 0.5))
    blocks = g.mul(g.mul(g.step(s, 0.29, 0.36), g.step(s, 0.97, 0.90)), g.band(theta, -1.15, 1.10, 0.20))
    tendon = g.mul(g.step(off_sheet, 0.42, 0.50), blocks)
    belly_of_block = g.mul(g.step(off_sheet, 0.40, 0.10), blocks)
    base = g.mix(g.mul(tendon, 0.16), base, (0.80, 0.76, 0.72))
    colour = g.mix(black, base, BLACK)

    # silver in the skin: flakes on the gill cover, a scatter on cheek and throat; for miyuki a band along the back
    flake_d, flake_c = g.cell_colours(at, 14.0, dims="3D")
    flake_r = g.grey(flake_c)
    plate = g.mul(g.band(s, 0.165, 0.245, 0.040), g.band(theta, -0.85, 0.25, 0.28))
    if look["iridophore"]:
        # the gill cover is a plate of silver, whole but for gaps; cheek and throat are well covered too
        cover = g.mul(plate, g.add(0.72, g.mul(g.step(flake_r, 0.25, 0.45), 0.26)))
        throat = g.mul(g.mul(g.band(s, 0.05, 0.25, 0.03), g.step(theta, -0.15, -0.75)), g.add(0.45, g.mul(g.step(flake_r, 0.35, 0.55), 0.45)))
        cheek = g.mul(g.mul(g.band(s, 0.035, 0.18, 0.03), g.band(theta, -0.80, 0.22, 0.18)), g.add(0.30, g.mul(g.step(flake_r, 0.40, 0.60), 0.50)))
    else:
        cover = g.mul(g.mul(plate, g.step(flake_r, 0.45, 0.65)), 0.85)
        throat = g.mul(g.mul(g.band(s, 0.05, 0.25, 0.03), g.step(theta, -0.15, -0.75)), g.step(flake_r, 0.55, 0.75))
        cheek = g.mul(g.mul(g.band(s, 0.035, 0.18, 0.03), g.band(theta, -0.80, 0.22, 0.18)), g.mul(g.step(flake_r, 0.60, 0.80), 0.6))
    silver = g.mul(g.top(g.top(cover, throat), cheek), look["silver_cover"])
    band_from = 0.95 - 0.75 * look["body_light"]
    light = g.mul(g.mul(g.step(theta, 1.15 - 0.45 * look["body_light"], 1.32), g.step(s, band_from - 0.04, band_from + 0.04)),
                  1.0 if look["body_light"] > 0 else 0.0)
    brow = g.mul(g.mul(g.band(s, 0.075, 0.175, 0.025), g.band(theta, 0.50, 1.10, 0.14)), min(1.0, 1.5 * look["body_light"]))   # blue over each eye
    light = g.clamp(g.add(light, g.mul(brow, g.step(flake_r, 0.25, 0.45))))
    silver = g.mul(g.clamp(g.add(silver, light)), g.inv(g.mul(black, 0.85)))
    flake_n = g.tilt((flake_c, 0.30))                                       # each flake lies at its own angle
    tint = g.shimmer(flake_r, 1.2, hue=0.57, drift=-0.30, spread=0.30, facing=g.facing(flake_n))
    silver_colour = g.mix(g.clamp(light), g.mix(0.70, tint, (0.95, 0.95, 0.97)), g.mix(brow, g.hsv(g.m("FRACT", g.add(0.56, g.mul(flake_r, 0.30))), 0.34, 1.0), (0.35, 0.70, 1.0)))
    mirror = g.principled(Base_Color=silver_colour, Metallic=1.0, Roughness=0.26, Normal=flake_n)
    if look["iridophore"]:
        # gill cover: thick disordered stacks, silver. Band of the back: a few ordered crystals, each patch of its
        # own spacing, so of its own pale colour. Over the eye: closer spacing, bluer. All lie on the skin's colour.
        banded = g.clamp(light)
        # (the band's crystals lie on muscle with black cells beneath, shiode2016, not on the white of the skin:
        # over white any reflector is only white)
        mirror = reflector(g, look, "gill cover", Normal=flake_n, Backing=g.mix(banded, colour, ground(mel)),
                           Spacing=g.lerp(banded, g.add(135.0, g.mul(flake_r, 90.0)), g.lerp(brow, g.add(100.0, g.mul(flake_r, 45.0)), 100.0)),
                           Layers=g.lerp(banded, g.add(34.0, g.mul(flake_r, 30.0)), g.add(40.0, g.mul(flake_r, 24.0))),
                           Disorder=g.lerp(banded, 0.32, 0.25), Tilt_Spread=g.lerp(banded, 7.0, 13.0))

    # the eyeballs show dark through the thin roof of the head, either side, seen from above
    eye_shadow = g.mul(g.mul(g.step(g.attr("orbit"), 1.95, 1.45), g.band(theta, 0.22, 0.75, 0.10)), 0.85 * (1 - look["albino"]))
    colour = g.mix(eye_shadow, colour, (0.02, 0.03, 0.05))
    silver = g.mul(silver, g.inv(eye_shadow))

    # how much of the skin is window
    pig = max(min(mel, 1.0), coat, white)
    region = g.lerp(g.step(theta, 0.0, 0.70), 1.0, 0.25 + 0.75 * (1 - pig))   # the back is closed only by the pigment in it
    region = g.lerp(head, region, g.lerp(head_top, 0.55, 0.40))
    over_sac = g.mul(g.band(s, 0.30, 0.54, 0.055), g.step(theta, 0.85, 0.20))          # the body wall is thinnest over the belly
    region = g.mul(region, g.add(1.0, g.mul(over_sac, 0.9)))
    region = g.mul(region, g.add(g.sub(1.0, g.mul(tendon, 0.45)), g.mul(belly_of_block, 0.30)))
    stalk = g.mul(g.step(s, 0.52, 0.80), g.band(theta, -0.55, 0.75, 0.25))                 # the body thins toward the tail: spine and vessels show
    region = g.mul(region, g.add(1.0, g.mul(stalk, 0.8)))
    win = g.mul(g.clamp(g.mul(region, look["window"] * (1 - 0.75 * white) * (1 - 0.3 * coat))), g.inv(black))
    # ... and the belly shows through it in every kind but a black fish, whatever coat the skin carries
    win = g.top(win, g.mul(g.mul(over_sac, BELLY * (1 - 0.95 * excess) * (1 - 0.25 * white) * (1 - 0.45 * coat)), g.inv(black)))
    win = g.mul(win, g.inv(silver))
    socket = g.step(g.attr("orbit"), 1.75, 1.35)
    win = g.mul(win, g.inv(g.top(socket, g.mul(g.step(s, 0.075, 0.045), 0.7))))   # thick skin round the eye; bone in the snout

    # mouth and lips
    inside = g.mul(g.band(part, 1.5, 2.5, 0.2), g.step(s, 0.30, 0.25))
    colour = g.mix(inside, colour, (0.34, 0.17, 0.15))
    lip = g.mul(g.band(part, 0.5, 1.5, 0.2), g.step(s, 0.30, 0.25))
    muzzle = g.top(lip, g.mul(g.step(s, 0.045, 0.022), 1.0 if excess > 0 else 0.0))
    colour = g.mix(g.mul(muzzle, 0.85 * excess), colour, (0.06, 0.048, 0.04))
    win = g.mul(win, g.inv(g.top(inside, lip)))

    # the wet surface is not evenly wet: slime lies in patches, so the highlight breaks up
    wet = g.mul(SHINE["roughness"], g.add(g.add(0.55, g.mul(g.cloud(at, 1.3, 3.0, dims="3D"), 0.80)), g.mul(g.cloud(at, 11.0, 2.0, dims="3D"), 0.45)))
    gummy = g.principled(Base_Color=colour, Roughness=wet, IOR=SHINE["ior"],
                         Subsurface_Weight=g.inv(g.mul(black, 0.9)), Subsurface_Radius=SOAK["radius"], Subsurface_Scale=SOAK["scale"] * (1 - 0.6 * white))    # white cells turn light back at the surface: chalk, not wax
    frosted = bsdf(g, "Refraction", Color=(1.0, 0.96, 0.93), Roughness=FROST["roughness"], IOR=FROST["ior"])
    gloss = bsdf(g, "Glossy", Roughness=wet)                 # the window is wet skin too: it keeps the highlight
    frosted = g.shader_mix(g.add(0.01, g.mul(g.m("POWER", g.facing(), 4.0), 0.10)), frosted, gloss)
    front = g.shader_mix(silver, g.shader_mix(win, gummy, frosted), mirror)
    # seen from inside: closed flesh, lit from within and glowing with whatever falls on its outside
    wall_colour = g.mix(g.mul(black, 0.9), g.mix(0.7, base, WALL), BLACK)
    wall = g.shader_mix(0.70, bsdf(g, "Translucent", Color=wall_colour), bsdf(g, "Diffuse", Color=wall_colour))
    # ... yet a fish this small is seen THROUGH against a bright ground (the notes' fish were larger): where the
    # skin is window from outside, the far wall is window from inside, tinted by the flesh crossed. What then stops
    # the light is what stops it in the fish: black cells, bone, gut, and the belly's lining
    through = g.clamp(g.mul(win, THROUGH))
    wall = g.shader_mix(through, wall, bsdf(g, "Transparent", Color=(1.0, 0.90, 0.80)))
    if look["iridophore"]:
        # ... and to light a mirror inside has thrown back, the window is a window from within as well: the belly's
        # silver must show the world outside, not the flesh it is shut in
        mirrored = g.mul(g.new("ShaderNodeLightPath").outputs["Is Reflection Ray"], g.mul(g.top(win, g.mul(over_sac, 0.92)), g.inv(black)))
        wall = g.shader_mix(mirrored, wall, bsdf(g, "Transparent", Color=(1.0, 0.96, 0.93)))
    body = g.shader_mix(g.new("ShaderNodeNewGeometry").outputs["Backfacing"], front, wall)

    # fins: a clear sheet, rays that hide a little more, pigment cells strung along the rays, warm outer edges on the tail
    is_fin = g.step(fin, 0.5, 0.6)
    off_ray = g.m("ABSOLUTE", g.sub(g.m("FRACT", g.add(ray_u, 0.5)), 0.5))
    ray = g.mul(g.mul(g.step(off_ray, 0.12, 0.03), g.step(level, 0.97, 0.86)), g.add(0.08, g.mul(g.step(level, 0.04, 0.22), 0.92)))
    joints = g.step(g.m("SINE", g.mul(level, 95.0)), -0.2, 0.9)
    fin_black = g.dots(g.vec(g.add(g.mul(ray_u, 0.55), seed), g.mul(level, 9.0)), 13.0, g.mul(g.add(0.03, g.mul(ray, 0.22)), min(mel, 1.5)))
    is_tail = g.step(fin, 1.5, 1.2)
    outer = g.step(g.m("ABSOLUTE", g.sub(g.attr("fin_across"), 0.5)), 0.24, 0.44)
    edge = g.mul(g.mul(g.mul(outer, g.band(level, 0.03, 0.80, 0.12)), is_tail), 0.85 * min(1.0, look["xanthin"] * 1.6))
    fin_colour = g.mix(ray, flesh, blend((0.62, 0.58, 0.50), flesh, 0.5 * coat))
    yellow = max(0.0, min(1.0, (look["xanthin"] - 0.8) / 0.5))                  # a fish yellow all over has yellow fins
    fin_colour = g.mix(0.75 * yellow, fin_colour, (0.80, 0.62, 0.10))
    # the tail's orange edges: orange on a fish with red in its yellow, plain yellow on one without
    fin_colour = g.mix(edge, fin_colour, blend((0.85, 0.60, 0.05), (0.90, 0.20 - 0.10 * look["red"], 0.015), min(1.0, 0.35 + 4.0 * look["red"]) if yellow < 0.5 else min(1.0, 4.0 * look["red"])))
    fin_colour = g.mix(g.top(fin_black, 0.95 * excess), fin_colour, (0.030, 0.026, 0.024))
    fin_hide = g.add(0.03 + 0.10 * coat + 0.10 * white + 0.45 * look["fin_white"], g.mul(ray, g.add(0.22, g.mul(joints, 0.20))))
    fin_hide = g.clamp(g.mul(g.add(g.add(g.add(g.add(fin_hide, 0.30 * yellow), g.mul(fin_black, 0.8)), g.mul(edge, 0.9)), 0.75 * excess), look["fin_hide"]))
    if look["fin_rim"] or look["fin_rays"]:
        # the free edge and the tail's two outer rays are thicker than the film and show as a pale line; so do the rays
        rim = g.top(g.step(level, 0.89, 0.96), g.mul(is_tail, g.step(g.m("ABSOLUTE", g.sub(g.attr("fin_across"), 0.5)), 0.43, 0.48)))
        pale = g.clamp(g.add(g.mul(rim, 0.85 * look["fin_rim"]), g.mul(ray, 0.45 * look["fin_rays"])))
        fin_colour = g.mix(pale, fin_colour, WHITE)
        fin_hide = g.clamp(g.add(fin_hide, pale))
    # (a fin is a soft film in water: it has next to no highlight of its own. Given one, fins seen from above
    # read as sheets of foil)
    sheet = g.shader_mix(look["fin_solid"], g.principled(Base_Color=fin_colour, Roughness=0.65, IOR=SHINE["ior"], Specular_IOR_Level=0.12), bsdf(g, "Translucent", Color=fin_colour))
    clear = bsdf(g, "Transparent")
    on_fin = g.mul(is_fin, g.step(level, 0.02, 0.22))
    surface = g.shader_mix(on_fin, body, g.shader_mix(fin_hide, clear, sheet))

    # light reaches the inside, thinned and warmed by the skin it crosses (lamps do not see through frosted glass
    # unaided)
    passes = g.add(0.10, g.mul(win, 0.60))
    if look["iridophore"]:
        # the belly's silver is lit only by what the body wall lets in, and the wall there is thin and clear
        passes = g.top(passes, g.mul(g.mul(over_sac, 0.92), g.inv(silver)))
    lets = g.lerp(on_fin, g.mul(passes, g.inv(g.mul(black, 0.8))), g.inv(fin_hide))
    shadow = bsdf(g, "Transparent", Color=g.mix(lets, (0, 0, 0), (1.0, 0.92, 0.86)))
    g.out(g.shader_mix(g.new("ShaderNodeLightPath").outputs["Is Shadow Ray"], surface, shadow))
    return mat


def scale_material(fish, look):
    """Scales: clear plates. Black cells at each one's rear point draw the net; a faint highlight of its own tilt
    lets the relief show; in bred kinds some or all carry silver under them."""
    mat, g = material(fish["prefix"] + "_g_scale")
    u, w, sid = g.attr("scale_u"), g.attr("scale_w"), g.attr("scale_id")
    up, along = g.attr("scale_up"), g.attr("scale_s")
    mel = min(look["melanin"], 2.5) * (1 - look["albino"])
    rnd = g.new("ShaderNodeTexWhiteNoise", noise_dimensions="1D")
    g.put(g.add(sid, look["seed"] * 13.0 + 0.5), rnd.inputs["W"])
    pick = g.new("ShaderNodeSeparateColor")
    g.t.links.new(rnd.outputs["Color"], pick.inputs[0])
    r1, r2, r3 = pick.outputs[0], pick.outputs[1], pick.outputs[2]
    aw = g.m("ABSOLUTE", w)
    on_body = g.lerp(g.step(along, 0.215, 0.275), 0.12, 1.0)                # the head's few scales are bare

    # black cells line the scale's rounded rear edge, so that scale after scale they draw a net of arcs (a filled
    # wedge at the tip instead reads as rows of triangles)
    du, dw = g.m("DIVIDE", g.top(g.sub(u, 0.50), 0.0), 0.50), g.m("DIVIDE", aw, 0.80)
    round_ = g.m("SQRT", g.add(g.mul(du, du), g.mul(dw, dw)))
    rim = g.mul(g.mul(g.step(round_, 0.42, 0.97), g.step(round_, 1.10, 1.0)), g.step(u, 0.40, 0.62))    # a crescent: dense at the edge, thinning inward
    at = g.vec(g.add(g.mul(u, 1.42), g.mul(r1, 90.0)), g.add(g.mul(w, 0.62), g.mul(r2, 90.0)))      # mm
    upper = g.step(up, -0.20, 0.30)
    field = g.mul(rim, g.add(0.03, g.mul(upper, 0.97)))
    field = g.add(field, g.mul(g.mul(g.step(u, 0.45, 0.7), g.add(0.01, g.mul(g.step(up, -0.62, 0.05), 0.04))), g.add(0.5, r3)))
    field = g.clamp(g.mul(g.mul(field, g.add(0.92, g.mul(r2, 0.16))), mel))
    field = g.mul(field, g.mul(on_body, 0.80))                              # short of full: the cells stay apart, a speckle and not a blot
    black = g.dots(at, 12.0, field, grow=0.16)
    black = g.clamp(g.add(g.add(black, g.mul(g.mul(rim, upper), 0.22 * min(mel, 1.0))), 0.975 * min(1.0, max(0.0, mel - 1.0))))

    lone = g.step(r1, look["glitter"] + 0.001, look["glitter"] - 0.001) if look["glitter"] > 0 else 0.0
    band_from = 0.95 - 0.75 * look["body_light"]
    banded = g.mul(g.mul(g.step(up, 0.75 - 0.5 * look["body_light"], 0.9), g.step(along, band_from - 0.04, band_from + 0.04)),
                   1.0 if look["body_light"] > 0 else 0.0)
    # lame is not whole silver scales: flakes of guanine within a scale, each lying its own way
    flake_d, flake_c = g.cell_colours(at, 4.0)
    flakes = g.mul(g.step(g.grey(flake_c, 1), 0.38, 0.50), g.step(flake_d, 0.50, 0.36))
    banded = g.mul(banded, g.step(r1, 0.22, 0.32))                          # most scales of the band, not every one
    solid = g.mul(g.mul(g.clamp(g.add(g.mul(lone, flakes), banded)), g.step(u, 0.22, 0.5)), on_body)

    _, spark_c = g.cell_colours(at, 5.0)
    lean = g.tilt((rnd.outputs["Color"], 0.12), (spark_c, 0.05), (flake_c, 0.30 if look["glitter"] > 0 else (0.16 if look["body_light"] > 0 else 0.0)))
    tint = g.shimmer(r3, 1.5, hue=look["glitter_hue"], drift=0.10, spread=0.16, facing=g.facing(lean))
    mirror_colour = g.mix(g.clamp(banded), g.mix(0.45, tint, (0.95, 0.97, 1.0)), g.hsv(g.m("FRACT", g.add(0.56, g.mul(r3, 0.30))), g.add(0.18, g.mul(r2, 0.30)), 1.0))
    mirror = g.shader_mix(g.lerp(g.clamp(banded), 0.40, 0.60), g.principled(Base_Color=mirror_colour, Metallic=1.0, Roughness=0.08, Normal=lean),
                          g.principled(Base_Color=mirror_colour, Metallic=0.85, Roughness=0.45))     # a glint over a pearl
    if look["iridophore"]:
        # a scale's silver lies under it, on the skin. To be bright a stack must be thick and somewhat uneven: a
        # few even crystals give a pure colour but a dim one, lost over a pale body. So the band's scales carry
        # thick, partly disordered stacks, each scale of its own spacing (blue-white to pink-white); lame's flakes
        # the same, more even, each lying its own way: blue-white near 130 nm, white-gold near 210 nm and under
        # yellow pigment
        under = g.mix(g.clamp(banded), blend(body_colour(look)[0], DEEP, 0.55), ground(mel))     # what the crystals lie on: see skin_material
        gold = max(0.0, min(1.0, (0.40 - look["glitter_hue"]) / 0.29))       # 0 blue ... 1 gold
        is_band = g.clamp(banded)
        mirror = reflector(g, look, "lame", Normal=lean, Backing=under, Filter=blend((1, 1, 1), (1.0, 0.82, 0.40), gold),
                           Spacing=g.lerp(is_band, g.add(115.0 + 95.0 * gold, g.mul(g.sub(r3, 0.5), 36.0)), g.add(98.0, g.mul(r3, 50.0))),
                           Layers=g.lerp(is_band, g.add(44.0, g.mul(r2, 20.0)), g.add(40.0, g.mul(r2, 24.0))),
                           Disorder=g.lerp(is_band, 0.18, 0.25), Tilt_Spread=g.lerp(is_band, 2.5, 13.0))
    jet = min(1.0, max(0.0, mel - 1.0))
    glint = bsdf(g, "Glossy", Color=blend((1, 1, 1), (0.50, 0.70, 1.0), jet), Roughness=0.16, Normal=lean)
    plate = g.shader_mix(g.mul(g.add(0.04 + 0.10 * jet, g.mul(g.m("POWER", g.facing(lean), 3.0), 0.16)), on_body), bsdf(g, "Transparent"), glint)
    edge_line = g.mul(g.step(u, 0.90, 0.98), g.mul(on_body, 0.10))             # each scale's rear edge, just seen on a pale fish
    plate = g.shader_mix(g.top(g.mul(black, 0.95), edge_line), plate, g.principled(Base_Color=BLACK, Roughness=0.5, IOR=SHINE["ior"]))
    g.out(g.shader_mix(solid, plate, mirror))
    return mat


def eye_material(fish, look):
    """The iris: a sheet of small mirrors over black (gur2018). Silver with gold round the pupil and above; sky
    blue in bred kinds; dark pigment over the top of the eye; dark where the sheet ends at the rim."""
    mat, g = material(fish["prefix"] + "_g_eyeball")
    r, up, fore = g.attr("eye_r"), g.attr("eye_up"), g.attr("eye_fore")
    pupil = fish.get("pupil_t", 0.54)
    high = g.m("DIVIDE", up, g.top(g.m("SQRT", g.add(g.mul(up, up), g.mul(fore, fore))), 1e-4))
    blotch = g.cloud(g.vec(g.mul(fore, 4.0), g.mul(up, 4.0)), 1.0, 3.0)
    lid = g.add(high, g.mul(g.sub(blotch, 0.5), 0.5))
    halo = g.step(r, pupil + 0.20, pupil + 0.03)
    cap = g.mul(g.mul(g.step(lid, 0.15, 0.80), 0.6), g.inv(g.step(r, pupil + 0.05, pupil)))
    cap = g.mul(cap, 1 - look["albino"])
    _, patch_c = g.cell_colours(g.vec(g.mul(fore, 2.6), g.mul(up, 2.6)), 1.0)
    _, fleck_c = g.cell_colours(g.vec(g.mul(fore, 26.0), g.mul(up, 26.0)), 1.0)
    lean = g.tilt((patch_c, 0.22), (fleck_c, 0.30 if look["iridophore"] else 0.08))       # each fleck of the iris its own mirror
    blue = look["eye_blue"]
    plain = blend((0.62, 0.66, 0.68), (0.38, 0.64, 0.90), blue)
    gold = g.mul(g.clamp(g.top(g.step(lid, 0.30, 0.85), g.mul(halo, 0.85))), 1 - 0.8 * blue)
    silver = g.mix(gold, plain, (0.62, 0.44, 0.10))
    silver = g.mix(g.mul(g.mul(g.add(0.55, g.mul(g.grey(fleck_c), 0.45)), g.add(0.6, g.mul(g.grey(patch_c), 0.4))), 0.95), BLACK, silver)                # the mirrors are not equally bright
    silver = g.mix(g.mul(g.step(r, 0.90, 1.0), 0.8), silver, (0.012, 0.018, 0.028))                              # the rim
    on = look["silver_eye"]
    colour = g.mix(cap, silver if on > 0 else BLACK, (0.015, 0.028, 0.050))
    shine = g.mul(g.inv(cap), on)
    painted = g.principled(Base_Color=colour, Metallic=g.mul(shine, 0.85), Roughness=0.32, Normal=lean, Specular_IOR_Level=g.lerp(shine, 0.1, 0.5))
    if look["iridophore"] and on > 0:
        # stacks over black (gur2018). Wild: disordered, so silver; gold where yellow pigment lies over them, round
        # the pupil and above. Bred blue eyes: even stacks, closely spaced. Patches of more and of fewer crystals;
        # none at the rim
        rim = g.mul(g.step(r, 0.90, 1.0), 0.8)
        iris = reflector(g, look, "iris", Normal=lean, Backing=(0.012, 0.018, 0.028), Filter=g.mix(gold, (1, 1, 1), (1.0, 0.74, 0.30)),
                         Spacing=g.add(g.add(175.0 - 75.0 * blue, g.mul(g.sub(g.grey(patch_c), 0.5), 30.0)), g.mul(g.sub(g.grey(fleck_c, 1), 0.5), 90.0)),
                         Disorder=0.26 - 0.14 * blue, Tilt_Spread=6.0,
                         Layers=g.mul(g.mul(g.add(14.0, g.mul(g.grey(fleck_c), 44.0)), g.inv(rim)), on))
        g.out(g.shader_mix(cap, iris, g.principled(Base_Color=(0.015, 0.028, 0.050), Roughness=0.4)))
    else:
        g.out(painted)
    return mat


def lining_material(fish, look, box):
    """The belly's lining: silver below and at the sides, black over the top; in a fish bred without that silver,
    a faint clear bag."""
    mat, g = material(fish["prefix"] + "_g_cavity_lining")
    on = look["silver_belly"]
    coords = g.new("ShaderNodeTexCoord").outputs["Object"]
    split = g.new("ShaderNodeSeparateXYZ")
    g.t.links.new(coords, split.inputs[0])
    lo, hi = box
    tall, long_ = hi[2] - lo[2], hi[0] - lo[0]
    roof = g.step(split.outputs[2], lo[2] + 0.44 * tall, lo[2] + 0.70 * tall)   # black over the upper third
    fade = g.mul(g.step(split.outputs[0], lo[0], lo[0] + 0.12 * long_), g.step(split.outputs[0], hi[0], hi[0] - 0.15 * long_))
    _, flake_c = g.cell_colours(coords, 9000.0, dims="3D")
    lean = g.tilt((flake_c, 0.22))
    tint = g.shimmer(g.grey(flake_c), 0.9, hue=0.56, drift=-0.2, spread=0.25, facing=g.facing(lean))
    dark = max(0.0, min(1.0, look["melanin"])) * (1 - look["albino"])
    # (a true mirror shut inside the body has only flesh to reflect and vanishes into it: fish silver is a pearl,
    # bright from any side, with a share of glint)
    metal = g.shader_mix(0.30, g.principled(Base_Color=(0.62, 0.80, 1.0), Roughness=0.5, Emission_Color=(0.42, 0.68, 1.0), Emission_Strength=0.55),
                         g.principled(Base_Color=g.mix(0.75, tint, (0.90, 0.93, 0.96)), Metallic=1.0, Roughness=0.30, Normal=lean))
    if look["iridophore"]:
        # thick disordered stacks on black: silver. The lining is a crumpled sheet seen through flesh, so its
        # crystals face every way: a wide tilt spread, and a mosaic of cells besides
        # ... wider than a mirror's blur can stand for: the share lying any way at all throws light evenly, in
        # the crystals' colour (and a mirror alone, shut in the body, would show only flesh). Spaced a little
        # closer than plain silver: bluish, as the belly is.
        outs = reflector(g, look, "belly silver", whole=True, Normal=lean, Spacing=150.0,
                         Backing=blend((0.30, 0.18, 0.15), (0.02, 0.025, 0.04), dark), Tilt_Spread=14.0)
        metal = g.shader_mix(0.45, outs["BSDF"], bsdf(g, "Diffuse", Color=outs["Reflectance"]))
    pigment = g.principled(Base_Color=blend((0.45, 0.25, 0.20), (0.02, 0.025, 0.04), dark), Roughness=0.6)
    sac = g.shader_mix(g.lerp(roof, 1 - on, 1.0), metal, pigment)
    bag = g.shader_mix(g.mul(fade, 0.12 + 0.88 * max(on, 0.9 * dark * (1 - on) if on > 0 else 0.0)), bsdf(g, "Transparent"), sac)
    shadow = bsdf(g, "Transparent", Color=(0.5, 0.5, 0.5) if on < 0.05 else (0.03, 0.03, 0.03))
    g.out(g.shader_mix(g.new("ShaderNodeLightPath").outputs["Is Shadow Ray"], bag, shadow))
    return mat


def plain(name, colour, **inputs):
    mat, g = material(name)
    g.out(g.principled(Base_Color=colour, **inputs))
    return mat


INNER = {"bone": dict(colour=(0.10, 0.075, 0.06), Roughness=0.6),
         "nerve": dict(colour=(0.38, 0.27, 0.24), Roughness=0.5),
         "swim_bladder": dict(colour=(0.88, 0.91, 0.94), Roughness=0.35, Metallic=0.25),
         "liver": dict(colour=(0.42, 0.13, 0.08), Roughness=0.4),
         "gut": dict(colour=(0.60, 0.44, 0.26), Roughness=0.5),
         "heart": dict(colour=(0.55, 0.05, 0.05), Roughness=0.35)}


def shade(fish, **changes):
    look = dict(WILD)
    unknown = set(changes) - set(look)
    assert not unknown, f"not a shading parameter: {sorted(unknown)}"
    look.update(changes)
    prepare(fish)
    px = fish["prefix"] + "_g"
    fish["body"].data.materials[0] = skin_material(fish, look)
    fish["scales"].data.materials[0] = scale_material(fish, look)
    eye = eye_material(fish, look)
    pupil = plain(px + "_pupil", (0.30, 0.02, 0.02) if look["albino"] else (0.001, 0.001, 0.001), Roughness=0.7, Specular_IOR_Level=0.0)
    for ob, _ in fish["eyes"]:
        if "_eye_" in ob.name:
            ob.data.materials[0], ob.data.materials[1], ob.data.materials[2] = eye, eye, pupil
    for ob in fish["inner"]:
        kind = ob.name.split("_in_")[1].split(".")[0]
        if kind == "cavity_lining":
            co = [v.co for v in ob.data.vertices]
            box = (tuple(min(c[i] for c in co) for i in range(3)), tuple(max(c[i] for c in co) for i in range(3)))
            ob.data.materials[0] = lining_material(fish, look, box)
        else:
            spec = dict(INNER[kind])
            ob.data.materials[0] = plain(f"{px}_{kind}", spec.pop("colour"), **spec)
    return look


def restore(fish):
    """Put the first shading's materials back (they must exist: shade_medaka.shade has been run on this fish)."""
    px = fish["prefix"]
    get = bpy.data.materials.get
    fish["body"].data.materials[0] = get(px + "_skin")
    fish["scales"].data.materials[0] = get(px + "_scale")
    for ob, _ in fish["eyes"]:
        if "_eye_" in ob.name:
            ob.data.materials[0] = ob.data.materials[1] = get(px + "_eyeball")
            ob.data.materials[2] = get(px + "_pupil")
    for ob in fish["inner"]:
        ob.data.materials[0] = get(px + "_" + ob.name.split("_in_")[1].split(".")[0])
