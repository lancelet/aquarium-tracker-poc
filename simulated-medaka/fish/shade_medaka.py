"""Shading for the medaka built by build_medaka.py: one set of materials driven by a small table of numbers.

A medaka's colour is four kinds of pigment cell in the skin over partly clear flesh:

    melanophores   black       the net along scale edges, the stripe down the back, the line along the side
    xanthophores   yellow-red  the warm cast of the body and fins
    leucophores    matt white  cream along the back and in the fins
    iridophores    mirrors     the silver gill cover and belly, the eye's ring, glitter on scales

Bred varieties mostly remove, add or move one of those, so a variety is a LOOK: the same numbers, set differently.

    shade = runpy.run_path(".../fish/shade_medaka.py")
    shade["shade"](fish)                          # the wild type
    shade["shade"](fish, **shade["LOOKS"]["yokihi"])

`fish` is what build_medaka.build() returned. Materials are made per fish (named after its prefix).
"""

import math

import bpy
import numpy as np

WILD = {
    "melanin": 1.0,          # black cells: 0 none (orange, white, albino fish), 1 wild, 2 a black fish
    "melanin_net": 1.0,      # how strongly they gather along scale edges
    "xanthin": 0.70,         # yellow cells
    "xanthin_red": 0.15,     # their hue: 0 lemon, 1 orange-red
    "leucin": 0.35,          # white cells
    "mirror_eye": 1.0,       # iridophores of the iris
    "mirror_cover": 1.0,     # ... of the gill cover
    "mirror_belly": 1.0,     # ... of the body cavity lining
    "mirror_scales": 0.06,   # ... the share of every scale that is mirror (wild: a faint sheen; miyuki, lame: a third)
    "mirror_vary": 0.7,      # ... how unequal that is from scale to scale (0 all alike, 1 some blaze and some are bare)
    "mirror_tilt": 0.10,     # ... how unequally the scales lie: more, and fewer of them catch a light at once
    "mirror_pearl": 0.30,    # ... how much of it is a broad pearly glow (lit from anywhere) and not a sharp glint
    "mirror_hue": 0.095,     # ... its colour seen square on, round the colour wheel (0.1 gold, 0.33 green, 0.58 blue)
    "mirror_tint": 0.50,     # ... how strong that colour is against plain silver
    "mirror_rainbow": 0.05,  # ... how far the colour wanders from one scale to the next
    "mirror_back": 0.0,      # ... a solid band along the back (0 none, 1 from tail to head)
    "glitter": 0.0,          # share of single scales that are whole mirrors
    "eye_blue": 0.0,         # the iris: 0 the wild fish's silver with gold-green, 1 the sky blue of the bred kinds
    "clarity": 0.5,          # how clear the flesh is
    "albino": 0.0,           # 1: no melanin anywhere, the eye included
    "seed": 0.0,
}
# Each bred variety is close to one layer taken away or turned up, so each is a test of that layer alone.
LOOKS = {
    "wild": {},
    "yokihi": {"melanin": 0.03, "xanthin": 1.0, "xanthin_red": 1.0, "mirror_scales": 0.06, "eye_blue": 0.45},          # black gone: orange alone
    "white": {"melanin": 0.02, "xanthin": 0.05, "leucin": 1.0, "mirror_scales": 0.20, "mirror_pearl": 0.7, "eye_blue": 0.5},                                                      # black and orange gone
    "miyuki": {"melanin": 0.08, "xanthin": 0.02, "leucin": 1.0, "eye_blue": 0.9, "mirror_back": 0.9, "mirror_scales": 0.35,           # the mirror carried along the back
               "mirror_hue": 0.58, "mirror_tint": 0.25, "mirror_pearl": 0.60, "mirror_vary": 0.4},
    "lame": {"melanin": 0.25, "xanthin": 0.05, "leucin": 0.9, "eye_blue": 0.8, "glitter": 0.55, "mirror_scales": 0.30,                # scattered whole-mirror scales
             "mirror_hue": 0.58, "mirror_tint": 0.15, "mirror_rainbow": 0.12, "mirror_vary": 1.0, "mirror_pearl": 0.35, "mirror_tilt": 0.16},
    "lame_gold": {"melanin": 0.5, "xanthin": 0.9, "xanthin_red": 0.4, "glitter": 0.5, "mirror_scales": 0.25,
                  "mirror_hue": 0.11, "mirror_tint": 0.8, "mirror_rainbow": 0.10, "mirror_vary": 1.0},
    "black": {"melanin": 2.0, "xanthin": 0.3, "mirror_cover": 0.3, "mirror_belly": 0.3, "mirror_scales": 0.05,
              "mirror_hue": 0.60, "mirror_tint": 0.30, "mirror_vary": 1.0, "mirror_tilt": 0.14, "mirror_pearl": 0.25},      # black turned right up
    "see_through": {"melanin": 0.03, "xanthin": 0.15, "leucin": 0.1, "mirror_cover": 0.10, "mirror_scales": 0.0, "eye_blue": 1.0,     # the skin's mirror gone
                    "clarity": 1.0},
    "albino": {"albino": 1.0, "eye_blue": 0.6, "xanthin": 0.9, "xanthin_red": 0.15, "leucin": 0.4},                                    # no melanin, the eye included
}


class Nodes:
    """Just enough of a node-graph builder to write shading as arithmetic."""

    def __init__(self, tree):
        self.t = tree
        tree.nodes.clear()

    def new(self, kind, **props):
        n = self.t.nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def put(self, value, socket):
        if isinstance(value, bpy.types.NodeSocket):
            self.t.links.new(value, socket)
        elif isinstance(value, (tuple, list)):
            socket.default_value = tuple(value) if len(socket.default_value) == len(value) else (*value, 1.0)[:len(socket.default_value)]
        else:
            socket.default_value = value

    def m(self, op, a, b=0.0, c=0.0):
        n = self.new("ShaderNodeMath", operation=op)
        for value, socket in zip((a, b, c), n.inputs):
            self.put(value, socket)
        return n.outputs[0]

    def add(self, a, b): return self.m("ADD", a, b)
    def sub(self, a, b): return self.m("SUBTRACT", a, b)
    def mul(self, a, b): return self.m("MULTIPLY", a, b)
    def top(self, a, b): return self.m("MAXIMUM", a, b)
    def low(self, a, b): return self.m("MINIMUM", a, b)
    def clamp(self, a): return self.low(self.top(a, 0.0), 1.0)
    def inv(self, a): return self.sub(1.0, a)

    def step(self, x, lo, hi):
        """0 at lo, 1 at hi, smooth between; lo may be above hi."""
        if lo > hi:
            return self.inv(self.step(x, hi, lo))
        n = self.new("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        self.put(x, n.inputs[0])
        n.inputs[1].default_value, n.inputs[2].default_value = lo, hi
        return n.outputs[0]

    def band(self, x, lo, hi, soft):
        return self.mul(self.step(x, lo - soft, lo + soft), self.step(x, hi + soft, hi - soft))

    def mix(self, f, a, b):
        n = self.new("ShaderNodeMix", data_type="RGBA")
        self.put(f, n.inputs[0])
        self.put(a, n.inputs[6])
        self.put(b, n.inputs[7])
        return n.outputs[2]

    def lerp(self, f, a, b):
        n = self.new("ShaderNodeMix", data_type="FLOAT")
        self.put(f, n.inputs[0])
        self.put(a, n.inputs[2])
        self.put(b, n.inputs[3])
        return n.outputs[0]

    def attr(self, name, vector=False):
        n = self.new("ShaderNodeAttribute", attribute_name=name)
        return n.outputs["Vector"] if vector else n.outputs[2]

    def vec(self, x, y, z=0.0):
        n = self.new("ShaderNodeCombineXYZ")
        for value, socket in zip((x, y, z), n.inputs):
            self.put(value, socket)
        return n.outputs[0]

    def cells(self, at, scale, randomness=1.0, both=False, dims="2D"):
        """Scattered cells: distance to the nearest centre (in cell widths, about 0 to 0.7) and a random value per cell."""
        n = self.new("ShaderNodeTexVoronoi", feature="F1", voronoi_dimensions=dims)
        self.put(at, n.inputs["Vector"])
        n.inputs["Scale"].default_value = scale
        n.inputs["Randomness"].default_value = randomness
        grey = self.new("ShaderNodeSeparateColor")
        self.t.links.new(n.outputs["Color"], grey.inputs[0])
        return (n.outputs["Distance"], grey.outputs[0], grey.outputs[1]) if both else (n.outputs["Distance"], grey.outputs[0])

    def cloud(self, at, scale, detail=2.0, dims="2D"):
        n = self.new("ShaderNodeTexNoise", noise_dimensions=dims)
        self.put(at, n.inputs["Vector"])
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        return n.outputs[0]

    def dots(self, at, per_mm, crowd, grow=0.0, dims="2D"):
        """Pigment cells as separate dots, at most `per_mm` to the millimetre. crowd (0-1) is the share of places
        that hold a cell; past about 0.7 the cells also spread until they touch."""
        dist, size, lot = self.cells(at, per_mm, both=True, dims=dims)
        here = self.step(self.sub(lot, self.mul(crowd, 1.25)), 0.02, -0.02)
        reach = self.add(self.add(0.20 + grow, self.mul(size, 0.11)), self.mul(self.step(crowd, 0.95, 1.0), 0.30))
        if dims == "3D":
            # the surface cuts through cells scattered in space, most of them off to one side of it: for dots to
            # cover as much as they do when scattered on a sheet, each must reach (3/4 r^2)^(1/3)
            reach = self.m("POWER", self.mul(self.mul(reach, reach), 0.75), 1 / 3)
        return self.mul(self.step(self.sub(dist, reach), 0.04, -0.04), here)

    def hsv(self, h, s, v):
        n = self.new("ShaderNodeCombineColor", mode="HSV")
        for value, socket in zip((h, s, v), n.inputs):
            self.put(value, socket)
        return n.outputs[0]

    def shimmer(self, each, strength=1.0, hue=0.50, drift=0.42, spread=0.30, facing=None):
        """The colour of a mirror flake: `hue` seen square on (0.5 blue-green, 0.33 green, 0.62 blue), sliding
        round the colour wheel by `drift` at a slant, and different for every flake by up to `spread` (`each` is a
        random value per flake). `facing`: how far the flake itself is turned from the eye, if it is tilted."""
        slant = self.facing() if facing is None else facing
        hue = self.m("FRACT", self.add(self.add(hue + 1.0, self.mul(self.sub(each, 0.5), spread)), self.mul(slant, drift)))
        return self.hsv(hue, self.clamp(self.mul(self.add(0.35, self.mul(each, 0.35)), strength)), 1.0)

    def facing(self, normal=None):
        """0 seen square on, 1 seen edge on."""
        n = self.new("ShaderNodeLayerWeight")
        if normal is not None:
            self.t.links.new(normal, n.inputs["Normal"])
        return n.outputs["Facing"]

    def cell_colours(self, at, scale, dims="2D"):
        """Scattered cells: distance to the nearest centre, and a random colour per cell."""
        n = self.new("ShaderNodeTexVoronoi", feature="F1", voronoi_dimensions=dims)
        self.put(at, n.inputs["Vector"])
        n.inputs["Scale"].default_value = scale
        return n.outputs["Distance"], n.outputs["Color"]

    def grey(self, colour, channel=0):
        n = self.new("ShaderNodeSeparateColor")
        self.t.links.new(colour, n.inputs[0])
        return n.outputs[channel]

    def tilt(self, *leans, base=None):
        """The surface's normal, leant over: each lean is (a random colour, how far). Guanine plates lie each at
        its own angle, so each throws the light its own way."""
        at = self.new("ShaderNodeNewGeometry").outputs["Normal"] if base is None else base
        for colour, amount in leans:
            off = self.new("ShaderNodeVectorMath", operation="SUBTRACT")
            self.t.links.new(colour, off.inputs[0])
            off.inputs[1].default_value = (0.5, 0.5, 0.5)
            by = self.new("ShaderNodeVectorMath", operation="SCALE")
            self.t.links.new(off.outputs[0], by.inputs[0])
            self.put(amount, by.inputs["Scale"])
            add = self.new("ShaderNodeVectorMath", operation="ADD")
            self.t.links.new(at, add.inputs[0])
            self.t.links.new(by.outputs[0], add.inputs[1])
            at = add.outputs[0]
        unit = self.new("ShaderNodeVectorMath", operation="NORMALIZE")
        self.t.links.new(at, unit.inputs[0])
        return unit.outputs[0]

    def principled(self, **inputs):
        n = self.new("ShaderNodeBsdfPrincipled")
        for k, v in inputs.items():
            self.put(v, n.inputs[k.replace("_", " ")])
        return n.outputs[0]

    def shader_mix(self, f, a, b):
        n = self.new("ShaderNodeMixShader")
        self.put(f, n.inputs[0])
        self.t.links.new(a, n.inputs[1])
        self.t.links.new(b, n.inputs[2])
        return n.outputs[0]

    def out(self, surface=None, volume=None):
        n = self.new("ShaderNodeOutputMaterial")
        if surface is not None:
            self.t.links.new(surface, n.inputs["Surface"])
        if volume is not None:
            self.t.links.new(volume, n.inputs["Volume"])


def material(name):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    return mat, Nodes(mat.node_tree)


PROBE_EYE = {}    # the same for the iris
# The iris. cap: where the pigmented top begins and is complete (1 straight above the pupil, 0 level with it);
# under: the same below, and how dark; ring: width of the bright inner edge, in iris radii.
# hue: the colour the guanine stack returns seen square on (gold-green); drift: how far round the wheel it has
# slid, toward blue, seen edge on; cast: how much of that colour against plain silver.
EYE = dict(cap=(0.15, 0.80), cap_depth=0.55, under=(0.80, 1.05, 0.25), ring=0.05, ring_gold=0.6, cast=0.85, hue=0.17, drift=0.42, spread=0.10,
           rough=0.40, edge=(1.02, 1.60, 0.0), patch_tilt=0.24, tile_tilt=0.08, dull=0.62, bright=0.80)
# Light soaks a little way into skin and comes back out: how much of the skin's own colour is returned that way
# and not from its surface, how far red, green and blue travel (red furthest, as in any flesh), and the
# distance that stands for, in metres.
SKIN_SOAK = dict(weight=0.85, radius=(1.0, 0.90, 0.78), scale=0.0006)
# The fish is in water. Wet skin bends light hardly more than water does (about 1.45 against 1.33), so its
# surface returns a tenth of the shine the same skin would in air: the broad highlight of a thing in air is
# what makes a model look like plastic. ior: the skin's against its surroundings (1.5 in air, 1.10 in water).
WET = dict(ior=1.10)
PROBE = {}        # values inside the skin material, kept for looking at one at a time
BLACK = (0.012, 0.010, 0.009)
SILVER = (0.82, 0.86, 0.90)


def warm(look):
    """The xanthophores' colour."""
    r = look["xanthin_red"]
    return (0.93, 0.62 - 0.36 * r, 0.16 - 0.14 * r)


def flesh(look):
    w, x = warm(look), min(1.0, look["xanthin"])
    pale = (0.68, 0.53, 0.34)
    white = max(0.0, look["leucin"] - WILD["leucin"]) / (1 - WILD["leucin"])      # white cells beyond the wild share bleach it
    pale = tuple(p + (c - p) * 0.8 * white for p, c in zip(pale, (0.88, 0.87, 0.84)))
    full = max(0.0, x - WILD["xanthin"]) / (1 - WILD["xanthin"])                   # an orange fish: the ground is the cells' own colour
    return tuple(p + (c - p) * (0.55 * x + (1 - 0.55 * x) * full) for p, c in zip(pale, w))


def veil(look):
    """How far yellow and white cells beyond the wild share close the skin over: in a wild fish they are a thin
    wash and the flesh shows between them, in an orange or a white fish they are a solid coat."""
    return min(0.85, 2.7 * max(0.0, look["xanthin"] - WILD["xanthin"]) + 0.9 * max(0.0, look["leucin"] - WILD["leucin"]))


def skin_material(fish, look):
    """Body skin, mouth and fins: one surface, so one material; what part a point is comes from the mesh."""
    mat, g = material(fish["prefix"] + "_skin")
    s, theta = g.attr("s"), g.attr("theta")
    fin, level, ray_u, part = g.attr("fin"), g.attr("fin_level"), g.attr("ray_u"), g.attr("part")
    mel = min(look["melanin"], 2.5) * (1 - look["albino"])
    seed = look["seed"] * 37.0
    # Where a point is, for laying out the pigment cells: its place on the fish at rest, in millimetres. (Laid out
    # by distance along the body and angle round it, the cells were drawn out long wherever the body is slim:
    # all round the mouth, and over the head.)
    shift = g.new("ShaderNodeVectorMath", operation="ADD")
    g.t.links.new(g.attr("rest", vector=True), shift.inputs[0])
    shift.inputs[1].default_value = (seed, seed * 0.37, seed * 0.61)
    at = shift.outputs[0]

    back = g.step(theta, -0.15, 0.95)                                        # 0 on the lower side, 1 on the back
    ridge = g.step(theta, 1.05, 1.42)                                        # the strip along the top
    under = g.step(theta, -0.55, -1.25)
    head = g.step(s, 0.27, 0.20)
    patchy = g.mul(g.cloud(at, 0.9, 3.0, dims="3D"), g.add(0.4, g.mul(g.cloud(at, 0.22, 2.0, dims="3D"), 1.2)))

    # melanophores: thick on the back, thinning down the side, a stripe along the ridge, a line along the side
    # from mid-body to the tail and another along the base of the anal fin
    side_line = g.mul(g.band(theta, -0.03, 0.08, 0.030), g.step(s, 0.30, 0.42))
    keel_line = g.mul(g.step(theta, -1.30, -1.48), g.step(s, 0.60, 0.66))
    head_top = g.step(theta, 0.22, 0.62)                                     # the head is flat above: its top begins just over the eye
    crown = g.mul(g.step(s, 0.40, 0.12), head_top)
    field = g.add(g.mul(back, g.add(0.18, g.mul(patchy, 0.30))), g.mul(g.inv(back), g.add(0.03, g.mul(patchy, 0.08))))
    over_cavity = g.mul(g.band(s, 0.255, 0.585, 0.012), g.step(theta, 0.45, 0.0))    # thick with fine cells over the belly sac
    field = g.add(field, g.mul(over_cavity, 0.42))
    field = g.add(field, g.mul(g.mul(ridge, g.step(s, 0.16, 0.30)), 0.85))
    field = g.add(field, g.mul(crown, 1.0))
    field = g.add(field, g.mul(g.top(side_line, keel_line), 0.60))
    vent = g.mul(g.band(s, 0.580, 0.614, 0.006), g.step(theta, -1.02, -1.22))    # the black patch at the vent
    field = g.add(field, vent)
    field = g.add(field, g.mul(g.band(s, 0.955, 0.995, 0.012), 0.75))             # the crescent where the stalk ends
    field = g.add(field, g.mul(g.mul(g.band(s, 0.172, 0.244, 0.022), g.band(theta, -0.95, 0.30, 0.22)), 0.12))   # the gill cover carries few small cells; its large ones are below
    # on the crown the cells stand in clusters, one to each scale-sized patch of skin, with clearer skin between
    knot_d, _ = g.cells(at, 3.0, dims="3D")
    knots = g.lerp(g.mul(crown, g.step(s, 0.30, 0.22)), 1.0, g.add(0.45, g.mul(g.step(knot_d, 0.55, 0.25), 1.3)))
    field = g.mul(field, knots)
    field = g.clamp(g.mul(g.mul(field, g.add(0.55, g.mul(g.cloud(at, 3.0, 2.0, dims="3D"), 0.9))), mel))
    black = g.dots(at, 18.0, field, dims="3D")
    cover_cells = g.mul(g.mul(g.band(s, 0.172, 0.244, 0.022), g.band(theta, -0.95, 0.30, 0.22)), 0.18 * min(mel, 1.5))
    black = g.top(black, g.dots(g.vec(g.add(g.mul(s, 35.6), seed + 5.7), g.mul(theta, 3.2)), 7.0, cover_cells, grow=0.0))   # the gill cover's cells are large and stand apart
    haze = g.mul(g.top(side_line, g.mul(keel_line, 0.6)), 0.85 * min(mel, 1.0))   # deep pigment, not seen as cells
    excess = min(1.0, max(0.0, mel - 1.0))                                   # a black fish: a dark ground between the cells too
    black = g.clamp(g.add(g.add(black, haze), 0.975 * excess))
    deep = g.mul(g.mul(g.band(s, 0.262, 0.580, 0.018), g.step(theta, 0.16, -0.02)), 0.92 * min(mel, 1.0))   # the belly's black lining, through the side
    deep = g.mul(deep, g.step(theta, -1.20, -0.80))      # ... not underneath: the belly's lower edge and the pelvic fins' bases are pale in every photograph

    # xanthophores and leucophores colour the skin between the black cells
    olive = tuple(c * k for c, k in zip(flesh(look), (0.58, 0.55, 0.30)))
    base = g.mix(g.step(theta, -0.05, 0.45), flesh(look), olive)
    blood = g.mul(g.mul(g.band(s, 0.15, 0.275, 0.03), g.step(theta, 0.45, -0.2)), min(0.85, 0.14 + 0.74 * (1 - look["mirror_cover"])))   # gills and heart colour the cheek and throat: plainly red where no mirror covers them
    base = g.mix(g.mul(g.step(s, 0.31, 0.21), 0.90 * min(mel, 1.0)), base, g.mix(head_top, (0.20, 0.145, 0.080), (0.045, 0.032, 0.016)))   # the head: clear amber at the side, brown above (live head close-up)
    base = g.mix(blood, base, (0.62, 0.34, 0.34))
    blush = g.mul(g.mul(g.band(s, 0.095, 0.215, 0.035), g.band(theta, 0.22, 0.62, 0.14)), 0.16 * min(1.0, look["xanthin"] / WILD["xanthin"]))
    base = g.mix(blush, base, (0.72, 0.26, 0.08))                           # the orange flush behind and over the eye
    cream = g.mul(g.dots(g.vec(g.add(g.mul(s, 35.6), 11.3), g.mul(theta, 3.2)), 6.0, g.mul(g.mul(ridge, g.step(s, 0.27, 0.36)), 0.35 * look["leucin"])), 0.45)
    base = g.mix(cream, base, (0.72, 0.64, 0.46))
    base = g.mix(g.mul(g.mul(g.band(s, 0.045, 0.15, 0.03), g.step(theta, -0.02, -0.40)), 0.8), base, (0.60, 0.59, 0.56))   # the chin and throat: pale, clear
    colour = g.mix(black, g.mix(deep, base, (0.045, 0.060, 0.095)), BLACK)

    # iridophores in the skin itself: the gill cover's bright plate, a faint silver wash low on the side, and for
    # some varieties a band along the back
    flake_d, flake_c = g.cell_colours(at, 16.0, dims="3D")
    flake_r = g.grey(flake_c)
    plate = g.mul(g.band(s, 0.165, 0.245, 0.040), g.band(theta, -0.85, 0.25, 0.28))       # the gill cover: no hard edge to it
    # (live head close-up: a clear pink-lilac skin with the gills' red behind it, and blue-green sparkle only in
    # a patch at its middle; not a silver plate)
    heart_ = g.add(0.12, g.mul(g.mul(g.band(s, 0.185, 0.228, 0.020), g.band(theta, -0.50, -0.02, 0.16)), 0.88))
    cover = g.mul(g.mul(g.mul(plate, g.step(flake_r, 0.66, 0.84)), 0.75), heart_)
    throat = g.mul(g.mul(g.band(s, 0.05, 0.25, 0.03), g.step(theta, -0.15, -0.75)), 0.12)        # cheek, jaw and throat
    cheek = g.mul(g.mul(g.band(s, 0.035, 0.18, 0.03), g.band(theta, -0.80, 0.22, 0.18)), 0.14)   # the side of the head, round and under the eye
    cheek = g.mul(cheek, g.step(flake_r, 0.50, 0.70))                          # scattered there, not a plate
    chin = g.mul(g.band(s, 0.045, 0.15, 0.03), g.step(theta, -0.02, -0.40))           # lower jaw, chin and the floor of the head: silver-white
    cover = g.mul(g.top(g.top(cover, throat), cheek), look["mirror_cover"])
    wash = 0.0
    band_from = 0.95 - 0.75 * look["mirror_back"]
    back_band = g.mul(g.mul(g.step(theta, 1.10 - 0.45 * look["mirror_back"], 1.30), g.step(s, band_from - 0.04, band_from + 0.04)),
                      1.0 if look["mirror_back"] > 0 else 0.0)
    fore_belly = g.mul(g.mul(g.band(s, 0.262, 0.40, 0.03), g.band(theta, -1.25, 0.05, 0.15)), 0.4 * look["mirror_belly"])
    fore_belly = g.mul(fore_belly, g.step(flake_r, 0.62, 0.80))                # only scattered flakes: the dark lining shows between
    mirror = g.clamp(g.add(g.add(g.add(cover, wash), back_band), fore_belly))
    mirror = g.mul(mirror, g.step(flake_r, 0.10, 0.28))                      # in flakes, nearly a whole plate
    mirror = g.mul(mirror, g.inv(g.mul(black, 0.8)))
    flake_n = g.tilt((flake_c, g.mul(mirror, 0.30)))                         # each flake lies at its own angle
    flake_face = g.facing(flake_n)
    # blue and violet seen square on, sliding to green and gold at a slant, each flake its own shade
    vivid = g.mul(g.step(g.grey(flake_c, 1), 0.62, 0.80), g.inv(chin))       # most flakes are near-silver; a share are strongly coloured
    mirror_colour = g.mix(g.lerp(vivid, 0.86, 0.25), g.shimmer(flake_r, 1.6, hue=0.58, drift=-0.34, spread=0.36, facing=flake_face), (0.96, 0.92, 0.97))
    mirror_colour = g.mix(g.clamp(back_band), mirror_colour, (0.70, 0.90, 1.0))
    lilac = g.mul(plate, 0.60 * look["mirror_cover"])
    colour = g.mix(g.mul(lilac, g.inv(black)), colour, (0.62, 0.56, 0.66))
    colour = g.mix(mirror, colour, mirror_colour)

    # how much of what lies behind the skin shows through
    clear = look["clarity"]
    # (a film of lit skin veils everything behind it, so between the pigment cells there is very little of it)
    # (and the back is opaque only for the pigment cells in it: take them all away and it is as clear as the belly)
    cells_ = 0.12 + 0.88 * min(1.0, max(min(mel, 1.0), 0.6 * look["xanthin"] / WILD["xanthin"], 0.5 * look["leucin"] / WILD["leucin"]))
    hide = g.lerp(g.step(theta, -0.02, 0.50), 0.045 - 0.05 * clear, (0.74 - 0.20 * clear) * cells_)
    hide = g.lerp(head, hide, g.lerp(head_top, (0.42 - 0.24 * clear) * cells_, (0.98 - 0.25 * clear) * cells_))
    hide = g.top(hide, veil(look))
    # the sheets between the muscle blocks show as faint pale chevrons along the tail
    chevron = g.m("FRACT", g.add(g.mul(s, 41.5), g.mul(g.m("ABSOLUTE", g.sub(theta, 0.03)), 0.55)))
    sheet = g.mul(g.mul(g.band(chevron, 0.45, 0.55, 0.04), g.step(s, 0.42, 0.55)), g.step(g.m("ABSOLUTE", theta), 1.25, 0.9))
    hide = g.clamp(g.add(g.add(g.add(g.add(hide, g.mul(black, 0.75)), g.mul(mirror, 0.9)), g.mul(sheet, 0.035)), g.top(g.mul(lilac, 0.22), g.mul(deep, 0.9))))

    # fins: clear membrane, rays that hide a little more, pigment cells strung along the rays
    is_fin = g.step(fin, 0.5, 0.6)
    off_ray = g.m("ABSOLUTE", g.sub(g.m("FRACT", g.add(ray_u, 0.5)), 0.5))
    ray = g.mul(g.mul(g.step(off_ray, 0.12, 0.03), g.step(level, 0.97, 0.86)), g.add(0.08, g.mul(g.step(level, 0.04, 0.22), 0.92)))
    joints = g.step(g.m("SINE", g.mul(level, 95.0)), -0.2, 0.9)
    fin_at = g.vec(g.add(g.mul(ray_u, 0.55), seed), g.mul(level, 9.0))
    fin_black = g.dots(fin_at, 13.0, g.mul(g.add(0.03, g.mul(ray, 0.22)), min(mel, 1.5)))
    fin_colour = g.mix(ray, flesh(look), (0.62, 0.58, 0.50))
    outer = g.step(g.m("ABSOLUTE", g.sub(g.attr("fin_across"), 0.5)), 0.24, 0.44)
    edge_tint = g.mul(g.mul(g.mul(outer, g.band(level, 0.03, 0.80, 0.12)), g.step(fin, 1.5, 1.2)), 0.85 * min(1.0, look["xanthin"] * 1.6))
    fin_colour = g.mix(g.mul(g.mul(g.inv(ray), g.inv(edge_tint)), 0.5 * look["leucin"]), fin_colour, (0.72, 0.72, 0.68))
    fin_colour = g.mix(edge_tint, fin_colour, (0.90, 0.20 - 0.10 * look["xanthin_red"], 0.015))   # fins run redder than the body
    fin_colour = g.mix(fin_black, fin_colour, BLACK)
    fin_hide = g.add(0.025 + 0.01 * look["leucin"] + 0.04 * veil(look), g.mul(ray, g.add(0.20, g.mul(joints, 0.20))))
    is_tail = g.step(fin, 1.5, 1.2)
    streak = g.mul(g.mul(g.mul(g.inv(ray), g.inv(outer)), g.band(level, 0.06, 0.58, 0.10)), is_tail)
    streaks = g.dots(g.vec(g.mul(ray_u, 1.0), g.mul(level, 14.0)), 3.0, g.mul(streak, 0.40 * min(mel, 1.5)), grow=0.05)
    fin_colour = g.mix(streaks, fin_colour, BLACK)
    smoke = 0.75 * min(1.0, max(0.0, mel - 1.0))                             # a black fish's fins are smoked glass
    fin_colour = g.mix(smoke, fin_colour, (0.030, 0.026, 0.024))
    fin_hide = g.clamp(g.add(g.add(g.add(g.add(fin_hide, g.mul(fin_black, 0.8)), g.mul(edge_tint, 0.92)), g.mul(streaks, 0.8)), 0.45 * smoke))
    out_on_fin = g.mul(is_fin, g.step(level, 0.02, 0.22))
    colour = g.mix(out_on_fin, colour, fin_colour)
    hide = g.lerp(out_on_fin, hide, fin_hide)
    mirror = g.mul(mirror, g.inv(out_on_fin))

    # lips and the inside of the mouth
    inside = g.mul(g.band(part, 1.5, 2.5, 0.2), g.step(s, 0.30, 0.25))
    colour = g.mix(inside, colour, (0.34, 0.17, 0.15))
    hide = g.lerp(inside, hide, 1.0)
    lip = g.mul(g.band(part, 0.5, 1.5, 0.2), g.step(s, 0.30, 0.25))
    upper_lip = g.mul(lip, g.step(theta, -0.05, 0.10))
    lip = g.top(lip, g.mul(g.step(s, 0.045, 0.022), 1.0 if excess > 0 else 0.0))     # (a black fish: the whole muzzle)
    colour = g.mix(g.mul(lip, 0.85 * excess), colour, g.mix(g.step(theta, -0.05, 0.10), (0.075, 0.060, 0.050), (0.045, 0.036, 0.030)))   # the head's own dark skin, darker above
    hide = g.lerp(lip, hide, min(0.96, 0.28 + 0.68 * excess))            # lips are thick clear rolls; only a black fish's are dark

    # the skin round the socket is thick and opaque: the eyeball must not show through it beside the rim
    socket = g.step(g.attr("orbit"), 1.75, 1.35)
    hide = g.top(hide, socket)
    hide = g.top(hide, g.mul(g.step(s, 0.075, 0.045), 0.70))                 # the snout and jaws are bone: little shows through
    hide = g.top(hide, g.mul(chin, 0.30))

    PROBE.clear()
    PROBE.update(back=back, head=head, black=black, mirror=mirror, on_fin=out_on_fin, inside=inside, hide=hide, field=field)
    # the skin of the head and gill cover is itself a thin bright film: its highlights come back coloured
    filmy = g.mul(g.mul(g.band(s, 0.05, 0.25, 0.03), g.step(theta, 0.30, -0.10)), g.inv(out_on_fin))      # cheek and gill cover, not the crown
    film = g.mul(g.add(330.0, g.mul(g.cloud(at, 0.22, 1.0, dims="3D"), 150.0)), g.mul(filmy, g.inv(black)))   # (no film, no colour: none over the pigment cells)
    surface = g.principled(Base_Color=colour, Metallic=g.mul(mirror, 0.97), Roughness=g.lerp(mirror, g.lerp(filmy, 0.42, 0.30), 0.50), Alpha=hide,
                           Coat_Weight=g.add(0.04, g.mul(mirror, 0.6)), Coat_Roughness=0.12, Normal=flake_n, Subsurface_Weight=g.mul(g.mul(g.inv(mirror), g.mul(g.inv(out_on_fin), g.inv(black))), SKIN_SOAK["weight"]),
                           Subsurface_Radius=SKIN_SOAK["radius"], Subsurface_Scale=SKIN_SOAK["scale"],
                           IOR=WET["ior"], Coat_IOR=WET["ior"],
                           Thin_Film_Thickness=film, Thin_Film_IOR=1.5,
                           Specular_IOR_Level=g.mul(g.lerp(mirror, g.lerp(filmy, 0.2, 0.55), 0.5), g.inv(g.mul(black, 0.9))))

    # the flesh inside: scatters light forward and warms it
    thick = 1.0 - 0.6 * clear                                               # (wild is 0.5; even a see-through fish's flesh is milky, not glass)
    s_col = tuple(0.4 * a + 0.6 * b for a, b in zip((0.55, 0.45, 0.34), flesh(look)))
    bare = max(0.0, clear - 0.5) * 2                                        # no pigment over it: muscle's own pink-white
    s_col = tuple(a + (b - a) * bare for a, b in zip(s_col, (0.86, 0.66, 0.62)))
    blanch = max(max(0.0, look["leucin"] - WILD["leucin"]) / (1 - WILD["leucin"]), bare)   # white cells, or no cells: nothing left to yellow the light
    a_col = tuple(a + (b - a) * blanch for a, b in zip((0.84, 0.68, 0.46), (0.84, 0.80, 0.78)))
    s_den, a_den = 520.0 * thick, 170.0 * thick * (1 - 0.5 * blanch)
    if hasattr(bpy.types, "ShaderNodeVolumeCoefficients"):
        # one volume shader for scattering and absorption both. (As two shaders added together, Cycles counted
        # the material at 76 closures against its limit of 64 and warned on every render.)
        flesh_ = g.new("ShaderNodeVolumeCoefficients")
        flesh_.inputs["Scatter Coefficients"].default_value = tuple(s_den * c for c in s_col)
        flesh_.inputs["Absorption Coefficients"].default_value = tuple(s_den * (1 - c) + a_den * (1 - k) for c, k in zip(s_col, a_col))
        flesh_.inputs["Anisotropy"].default_value = 0.55
        g.out(surface, flesh_.outputs[0])
    else:
        scatter = g.new("ShaderNodeVolumeScatter")
        scatter.inputs["Color"].default_value = s_col + (1,)
        scatter.inputs["Density"].default_value = s_den
        scatter.inputs["Anisotropy"].default_value = 0.55
        absorb = g.new("ShaderNodeVolumeAbsorption")
        absorb.inputs["Color"].default_value = a_col + (1,)
        absorb.inputs["Density"].default_value = a_den
        both = g.new("ShaderNodeAddShader")
        g.t.links.new(scatter.outputs[0], both.inputs[0])
        g.t.links.new(absorb.outputs[0], both.inputs[1])
        g.out(surface, both.outputs[0])
    return mat


def scale_material(fish, look):
    """Scales: clear plates. Black cells crowd the rim each one shows, which draws the net; each carries a sheen."""
    mat, g = material(fish["prefix"] + "_scale")
    u, w, sid = g.attr("scale_u"), g.attr("scale_w"), g.attr("scale_id")
    up, along = g.attr("scale_up"), g.attr("scale_s")
    mel = min(look["melanin"], 2.5) * (1 - look["albino"])
    rnd = g.new("ShaderNodeTexWhiteNoise", noise_dimensions="1D")
    g.put(g.add(sid, look["seed"] * 13.0 + 0.5), rnd.inputs["W"])
    pick = g.new("ShaderNodeSeparateColor")
    g.t.links.new(rnd.outputs["Color"], pick.inputs[0])
    r1, r2, r3 = pick.outputs[0], pick.outputs[1], pick.outputs[2]

    back = g.step(up, -0.62, 0.05)
    aw = g.m("ABSOLUTE", w)
    reach = g.m("SQRT", g.add(g.mul(u, u), g.mul(g.mul(aw, aw), 0.55)))      # distance out from the scale's root
    # On the live fish's flank each scale carries one diamond of fine black cells at its rear point, with clean
    # skin between: the "net" is those diamonds in their rows, not a line drawn along each edge.
    rim = g.step(g.add(g.m("DIVIDE", g.sub(1.0, u), 0.46), g.m("DIVIDE", aw, 0.62)), 1.10, 0.72)
    at = g.vec(g.add(g.mul(u, 1.42), g.mul(r1, 90.0)), g.add(g.mul(w, 0.62), g.mul(r2, 90.0)))   # millimetres: a scale is 1.42 long, 1.25 wide
    upper = g.step(up, -0.20, 0.30)                                         # the diamonds stand on the upper side only; below the mid-line the cells are scattered singly
    field = g.mul(rim, g.mul(g.add(0.03, g.mul(upper, 0.97)), 1.0 * look["melanin_net"]))
    field = g.add(field, g.mul(g.mul(g.step(u, 0.45, 0.7), g.add(0.01, g.mul(back, 0.04))), g.add(0.5, r3)))
    field = g.clamp(g.mul(g.mul(field, g.add(0.92, g.mul(r2, 0.16))), mel))   # some scales carry a little more than others
    field = g.mul(field, g.lerp(g.step(along, 0.215, 0.275), 0.12, 0.80))      # the head's scales carry almost none; cells stay apart
    black = g.dots(at, 12.0, field, grow=0.16)
    black = g.clamp(g.add(black, g.mul(g.mul(rim, upper), 0.22 * min(mel, 1.0))))    # and a smoke of pigment under them
    black = g.clamp(g.add(black, 0.975 * min(1.0, max(0.0, mel - 1.0))))   # a black fish: the whole plate darkens (what is left bare shows as tan under a flash)

    yellow = g.mul(g.dots(g.vec(g.add(g.mul(u, 1.42), g.mul(r2, 70.0)), g.add(g.mul(w, 0.62), g.mul(r3, 70.0))), 9.0,
                          g.mul(g.mul(g.step(u, 0.4, 0.7), back), 0.25 * min(1.0, look["xanthin"]))), 0.5)

    # the sheen: stronger seen at a slant, gold on the back and silver below; and scales that are whole mirrors
    lone = g.step(r1, look["glitter"] + 0.001, look["glitter"] - 0.001) if look["glitter"] > 0 else 0.0
    band_from = 0.95 - 0.75 * look["mirror_back"]
    banded = g.mul(g.mul(g.step(up, 0.75 - 0.5 * look["mirror_back"], 0.9), g.step(along, band_from - 0.04, band_from + 0.04)),
                   1.0 if look["mirror_back"] > 0 else 0.0)
    solid = g.clamp(g.add(lone, banded))
    # (a narrow reflection, weak enough that it shows only where it catches a light)
    vary = look["mirror_vary"]
    per_scale = g.add(1.0 - vary, g.mul(g.m("POWER", r2, 2.0), 3.0 * vary))   # averages 1: most scales carry little, a few a lot
    sheen = g.mul(g.add(0.8, g.mul(g.facing(), 0.4)), g.mul(look["mirror_scales"], per_scale))
    sheen = g.mul(sheen, g.lerp(g.step(up, 0.55, 0.95), 1.0, 0.25))             # little of it along the very top, which faces the light
    sheen = g.mul(g.clamp(g.add(sheen, g.mul(solid, 0.9))), g.step(u, 0.22, 0.5))
    sheen = g.mul(sheen, g.lerp(g.step(along, 0.215, 0.275), 0.12, 1.0))       # the head's few scales are bare skin-clear plates
    sheen_colour = g.mix(back, (0.92, 0.95, 1.0), (0.95, 0.70, 0.30))
    sheen_colour = g.mix(solid, sheen_colour, g.mix(r3, (0.55, 0.85, 1.0), (0.95, 0.98, 1.0)))

    pigment = g.mix(black, warm(look), BLACK)
    paint = g.clamp(g.add(black, yellow))
    hide = g.clamp(g.add(g.mul(black, 0.95), g.mul(yellow, 0.35)))
    # each scale lies at its own slight tilt, and its guanine in patches at theirs: scales flash a few at a
    # time as the fish turns, gold over the back and blue-silver below
    _, spark_c = g.cell_colours(at, 5.0)
    # (a black fish under flash shows it plainly: a few scales blaze while their neighbours stay dark, so scales
    # differ in tilt by more than the width of the reflection)
    lean = g.tilt((rnd.outputs["Color"], look["mirror_tilt"]), (spark_c, 0.04))
    face = g.facing(lean)
    wander = look["mirror_rainbow"]
    gold = g.mix(1.0 - look["mirror_tint"], g.shimmer(r3, 1.6, hue=look["mirror_hue"], drift=0.10, spread=0.05 + wander, facing=face), (1.0, 0.97, 0.92))
    blue = g.mix(0.65, g.shimmer(r3, 1.0, hue=0.57, drift=-0.15, spread=0.15 + wander, facing=face), (0.92, 0.96, 1.0))
    whole = g.mix(1.0 - look["mirror_tint"], g.shimmer(r3, 1.7, hue=look["mirror_hue"], drift=0.08, spread=0.08 + 0.9 * wander, facing=face), (0.95, 0.98, 1.0))
    sheen_colour = g.mix(solid, g.mix(back, blue, gold), whole)
    glossy = g.principled(Base_Color=sheen_colour, Metallic=1.0, Roughness=g.lerp(solid, 0.13, 0.11), Normal=lean)    # tight: wider than the tilt from one scale to the next and they all blur into one
    # ... and under that flash every other scale still carries a faint satin sheen: a second, broad reflection
    # Fish silver is not a looking-glass: its stacks of plates lie in disorder, and it glows like the dull side
    # of kitchen foil whatever stands round it (hatchetfish skin, measured: PMC5454286). Most of it is that
    # broad pearl; the sharp glint is the smaller part.
    pearl = look["mirror_pearl"]
    satin = g.principled(Base_Color=sheen_colour, Metallic=0.8, Roughness=0.50)
    glossy = g.shader_mix(g.lerp(solid, pearl, min(1.0, pearl + 0.25)), glossy, satin)
    matt = g.principled(Base_Color=pigment, Roughness=0.5, IOR=WET["ior"])
    clear = g.new("ShaderNodeBsdfTransparent")
    # the pigment cells lie under the clear plate and its guanine over them: the sheen crosses the dots unbroken
    under = g.shader_mix(hide, clear.outputs[0], matt)
    g.out(g.shader_mix(sheen, under, glossy))
    return mat


def eye_material(fish, look):
    """The iris (and the little of the ball that shows round it). From the anatomy: a sheet of guanine tiles in
    ordered stacks, so a satin mirror with a blue-green cast; dark pigment in place of the mirror over the top
    of the eye; dark at the outer edge where the sheet ends."""
    mat, g = material(fish["prefix"] + "_eyeball")
    r, up, fore = g.attr("eye_r"), g.attr("eye_up"), g.attr("eye_fore")
    high = g.m("DIVIDE", up, g.top(g.m("SQRT", g.add(g.mul(up, up), g.mul(fore, fore))), 1e-4))   # 1 above the pupil, -1 below
    at = g.vec(g.mul(fore, 26.0), g.mul(up, 26.0))
    _, fleck = g.cells(at, 1.0)
    blotch = g.cloud(g.vec(g.mul(fore, 4.0), g.mul(up, 4.0)), 1.0, 3.0)
    lid = g.add(high, g.mul(g.sub(blotch, 0.5), 0.5))
    cap = g.top(g.step(lid, EYE["cap"][0], EYE["cap"][1]), g.mul(g.step(lid, -EYE["under"][0], -EYE["under"][1]), EYE["under"][2]))
    ring = g.step(r, fish.get("pupil_t", 0.54) + EYE["ring"], fish.get("pupil_t", 0.54))
    dark = g.mul(g.mul(cap, EYE["cap_depth"]), g.inv(ring))
    dark = g.mul(dark, 1 - look["albino"])
    PROBE_EYE.clear()
    PROBE_EYE.update(dark=dark, lid=lid, up=up, r=r, blotch=blotch, high=high, cap=cap, ring=ring)
    on = look["mirror_eye"]
    _, patch_c = g.cell_colours(g.vec(g.mul(fore, 2.6), g.mul(up, 2.6)), 1.0)    # broad patches of tiles lying one way
    _, fleck_c = g.cell_colours(at, 1.0)
    patch = g.grey(patch_c)
    lean = g.tilt((patch_c, EYE["patch_tilt"]), (fleck_c, EYE["tile_tilt"]))
    # Read off the live head close-up: the lower two thirds matt silver-cream; the upper third, and a narrow
    # ring round the pupil, grains of gold and green that glitter; the outer edge a little darker, which is what
    # makes the eye look deep and not like a disc laid on the head.
    halo = g.step(r, fish.get("pupil_t", 0.54) + 0.20, fish.get("pupil_t", 0.54) + 0.03)          # a band of it hugs the pupil all round
    gilt = g.clamp(g.top(g.step(g.add(high, g.mul(g.sub(blotch, 0.5), 0.45)), 0.30, 0.85), g.mul(halo, 0.85)))
    grain = g.shimmer(g.grey(fleck_c), 2.4, hue=EYE["hue"] - 0.05, drift=EYE["drift"] * 0.6, spread=0.20, facing=g.facing(lean))
    grain = g.mix(0.45, grain, (0.34, 0.24, 0.03))                                                # deep gold, not lemon
    blue_ = look["eye_blue"]
    plain_ = tuple(a + (b - a) * blue_ for a, b in zip((0.50, 0.53, 0.53), (0.22, 0.58, 0.92)))
    silver = g.mix(g.mul(gilt, g.mul(g.add(0.86, g.mul(fleck, 0.14)), 1 - 0.8 * blue_)), plain_, grain)
    silver = g.mix(g.mul(g.add(EYE["dull"], g.mul(g.m("POWER", fleck, 2.0), 1 - EYE["dull"])), EYE["bright"]), BLACK, silver)   # tiles catch the light unequally
    silver = g.mix(g.mul(g.step(r, 0.80, 0.93), 0.93), silver, (0.012, 0.018, 0.028))            # the broad dark rim round the iris (side view of the live fish)
    # the silver sheet carries on round the ball beyond the iris, a little shaded by the socket. (The iris itself
    # is bright to its edge in every photograph: darkening it from within its edge gave the eye a black surround.)
    silver = g.mix(g.mul(g.step(r, EYE["edge"][0], EYE["edge"][1]), EYE["edge"][2]), silver, (0.02, 0.04, 0.07))
    colour = g.mix(dark, silver if on > 0 else BLACK, (0.015, 0.028, 0.050))
    shine = g.mul(g.inv(dark), on)
    g.out(g.principled(Base_Color=colour, Metallic=g.mul(shine, 0.75), Roughness=g.lerp(shine, 0.5, g.lerp(gilt, 0.34, 0.30)), Normal=lean,
                       Specular_IOR_Level=g.lerp(shine, 0.1, 0.5)))
    return mat


def cornea_material(fish):
    """Clear, but it mirrors a little, more at a slant: this is what puts the point of light in the eye."""
    mat, g = material(fish["prefix"] + "_cornea")
    slant = g.facing()
    mirror = g.add(0.012, g.mul(g.m("POWER", slant, 5.0), 0.07))
    gloss = g.new("ShaderNodeBsdfAnisotropic")
    gloss.inputs["Roughness"].default_value = 0.035
    clear = g.new("ShaderNodeBsdfTransparent")
    g.out(g.shader_mix(mirror, clear.outputs[0], gloss.outputs[0]))
    return mat


def plain(name, colour, **inputs):
    mat, g = material(name)
    g.out(g.principled(Base_Color=colour, **inputs))
    return mat


def prepare(fish):
    """Give the meshes what the materials read: where a point lies on its scale, and on its eyeball."""
    scales = fish["scales"].data
    GA, GB = fish.get("scale_grid", (7, 13))
    n = len(scales.vertices)
    assert n % (GA * GB) == 0, "scale points are no longer stored scale by scale"
    i = np.arange(n) % (GA * GB)
    co = np.zeros(n * 3)
    scales.vertices.foreach_get("co", co)
    nz = np.array([v.normal.z for v in scales.vertices]).reshape(-1, GA * GB).mean(axis=1)
    x = co.reshape(-1, 3)[:, 0].reshape(-1, GA * GB).mean(axis=1)

    def store(mesh, name, values):
        a = mesh.attributes.get(name) or mesh.attributes.new(name, "FLOAT", "POINT")
        a.data.foreach_set("value", np.asarray(values, dtype=np.float32))

    store(scales, "scale_u", (i % GA) / (GA - 1))
    store(scales, "scale_w", (i // GA) / (GB - 1) * 2 - 1)
    store(scales, "scale_up", np.repeat(nz, GA * GB))
    store(scales, "scale_s", np.repeat(-x / (fish["prof"].SL * 0.001), GA * GB))
    centre, axis = fish["feat"]["eyes"]["L"]
    centre, axis = np.array(centre) * 0.001, np.array(axis)
    axis = axis / np.linalg.norm(axis)
    for ob, _ in fish["eyes"]:
        if "_eye_" not in ob.name:
            continue
        me = ob.data
        co = np.zeros(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        d = co.reshape(-1, 3) - centre
        along = d @ axis
        q = d - np.outer(along, axis)                         # each point's offset from the eye's axis
        off = np.linalg.norm(q, axis=1)
        mats = np.zeros(len(me.polygons), int)
        me.polygons.foreach_get("material_index", mats)
        iris = sorted({v for f in me.polygons if mats[f.index] == 1 for v in f.vertices})
        reach = off[iris].max()
        fish["pupil_t"] = float(off[iris].min() / reach)
        store(me, "eye_r", np.where(along < along[iris].min() - 1e-6, 2.0, off / reach))   # 0 centre, 1 the iris's edge
        store(me, "eye_up", q[:, 2] / reach)
        store(me, "eye_fore", q[:, 0] / reach)
        me.update()
    # across each fin, from 0 at its first ray to 1 at its last
    body = fish["body"].data
    fin = np.zeros(len(body.vertices), dtype=np.int32)
    body.attributes["fin"].data.foreach_get("value", fin)
    ray = np.zeros(len(body.vertices), dtype=np.float32)
    body.attributes["ray_u"].data.foreach_get("value", ray)
    across = np.full(len(body.vertices), 0.5, dtype=np.float32)
    for k in np.unique(fin[fin > 0]):
        on = fin == k
        across[on] = (ray[on] - ray[on].min()) / max(1e-6, ray[on].max() - ray[on].min())
    store(body, "fin_across", across)
    at_ = np.zeros(len(body.vertices) * 3)
    body.vertices.foreach_get("co", at_)
    rest = body.attributes.get("rest") or body.attributes.new("rest", "FLOAT_VECTOR", "POINT")
    rest.data.foreach_set("vector", (at_ * 1000.0).astype(np.float32))                # millimetres, as built
    store(body, "orbit", np.linalg.norm(at_.reshape(-1, 3) - centre, axis=1) / (fish["feat"]["eye_radius_mm"] * 0.001))   # in eye radii from the eye's centre
    body.update()
    scales.update()


def shade(fish, **changes):
    look = dict(WILD)
    unknown = set(changes) - set(look)
    assert not unknown, f"not a shading parameter: {sorted(unknown)}"
    look.update(changes)
    prepare(fish)
    px = fish["prefix"]
    mirror = look["mirror_belly"]

    skin = skin_material(fish, look)
    fish["body"].data.materials[0] = skin
    fish["scales"].data.materials[0] = scale_material(fish, look)
    eye = eye_material(fish, look)
    for ob, _ in fish["eyes"]:
        if "_eye_" in ob.name:
            ob.data.materials[0] = eye
            ob.data.materials[1] = eye
            ob.data.materials[2] = plain(px + "_pupil", (0.30, 0.02, 0.02) if look["albino"] else (0.001, 0.001, 0.001), Roughness=0.7, Specular_IOR_Level=0.0)
    inner = {"bone": dict(colour=(0.10, 0.075, 0.055), Roughness=0.6, Alpha=0.8),
             "nerve": dict(colour=(0.16, 0.12, 0.10), Roughness=0.5),
             "swim_bladder": dict(colour=(0.86, 0.90, 0.94), Roughness=0.2, Metallic=0.7),
             # the body cavity's lining is silver (medaka's iridophores lie in the belly skin, the eyes and here:
             # PMC5386883), a blue-silver pearl; a fish with no black in its skin shows it through the body wall
             "cavity_lining": dict(colour=tuple(0.03 + (c - 0.03) * mirror for c in (0.30, 0.60, 0.95)), Roughness=0.6, Metallic=0.45 * mirror),
             "liver": dict(colour=(0.40, 0.16, 0.10), Roughness=0.4),
             "gut": dict(colour=(0.62, 0.48, 0.30), Roughness=0.5),
             "heart": dict(colour=(0.50, 0.05, 0.05), Roughness=0.35)}
    # the cornea and the skin over the eye are clear; the lens is not seen from outside
    fish["body"].data.materials[1] = cornea_material(fish)
    for ob, _ in fish["eyes"]:
        if "_lens_" in ob.name:
            ob.data.materials[0] = plain(px + "_lens", (1, 1, 1), Alpha=0.0)
    for ob in fish["inner"]:
        kind = ob.name.split("_in_")[1].split(".")[0]
        spec = dict(inner[kind])
        ob.data.materials[0] = plain(f"{px}_{kind}", spec.pop("colour"), **spec)
    return look


def render_settings(samples=160):
    """What these materials need of Cycles: enough clear layers in a row, light bouncing inside the flesh."""
    c = bpy.context.scene.cycles
    c.samples = samples
    c.transparent_max_bounces = 64
    c.max_bounces = 16
    c.volume_bounces = 3
    c.use_denoising = True
    c.denoiser = "OPENIMAGEDENOISE"
    c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
