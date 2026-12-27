"""The guanine multilayer reflector as a Cycles node group: the silver, the blues and the glitter of a fish.

How much light a stack of guanine crystals sends back, and of what colour, at each angle is not made up here: it
is read from a table baked by bake_family.py of the repository's optics/ from the model of Jordan, Partridge & Roberts (2014)
[jordan2014]. A table is a family of reflectors: one crystal thickness, one mixture of crystal types, one kind
of light. Within the family the node's inputs choose the reflector, and may differ from place to place.

    import iridophore                                   (or runpy.run_path, as the other scripts here do)
    group = iridophore.group(crystal=25)                the node group, made once in this file and then reused
    mat = iridophore.material("silver", **iridophore.PRESETS["belly silver"])

The group "iridophore c<crystal> m<type 1 share> <light>":
    in   Spacing      mean gap between crystals, nm (70 to 250): the hue
         Layers       number of crystals (1 to 64): the brightness
         Disorder     relative spread of the thicknesses (0.05 to 0.45): low, a colour that moves with the angle
                      of view; high, silver
         Tilt Spread  degrees: how far the crystals' normals stray from the surface's (r.m.s.). 0 is a mirror.
                      The optics do not give this; it is set against photographs.
         Filter       colour of a layer of pigment over the reflector (yellow cells, say); white is none.
                      Light passes it going in and coming out.
         Backing      colour of what lies under the reflector and scatters light back: black pigment, white
                      cells, flesh. What the crystals do not reflect reaches it, and what it returns must pass
                      the crystals again.
         Transmit     0: light that passes the crystals meets the Backing. 1: it goes straight on, to whatever
                      geometry is behind (a see-through fish).
         Normal       leave unlinked for the surface's own; link "iridophore patches" for glitter
    out  BSDF
         Reflectance  colour reflected at this angle (before the Filter)
         Transmittance  colour passed at this angle, one way, after the Filter
         Roughness    the Tilt Spread as a roughness, for a shader that wants to make its own highlight

What is reflected: Filter^2 x R as a glossy lobe. What the backing returns: Filter^2 x (1-R)^2 B / (1 - R B),
diffusely (in, off the backing, out, with the light that goes back and forth between the two summed). What goes
on: Filter x (1-R). With no Filter these three never add to more than the light that came.

The group "iridophore patches" gives each cell of a mosaic its own lean, for reflectors that are aligned within
a patch but not from patch to patch (single scales, lame): link its Normal to the reflector's.

Angles in the tables are in water, which is where the fish is. Polarisation is averaged away: Cycles does not
carry it. The colour is picked by the angle between the view and the surface's normal, not each crystal's own,
which is right for Tilt Spreads of a few degrees.
"""

import math
import os

import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAKED = os.path.join(ROOT, "assets", "iridophore")
_cache = {}

# Settings of the inputs for the reflectors a medaka has. Nobody has measured a medaka's crystals well (see
# docs/references.bib: shiode2016 gives only "10 or more" crystals on the back of miyuki); these are set by eye
# within the ranges measured in zebrafish and koi, and are to be judged against photographs.
PRESETS = {
    "belly silver": dict(crystal=25, spacing=190, layers=48, disorder=0.45, tilt=6.0),
    "gill cover":   dict(crystal=25, spacing=190, layers=40, disorder=0.45, tilt=4.0),
    "iris":         dict(crystal=25, spacing=140, layers=28, disorder=0.15, tilt=4.0),
    "miyuki band":  dict(crystal=25, spacing=130, layers=14, disorder=0.15, tilt=5.0),
    "lame":         dict(crystal=25, spacing=150, layers=32, disorder=0.05, tilt=1.5),
    "tub pastel":   dict(crystal=25, spacing=125, layers=8,  disorder=0.25, tilt=6.0),
}


def family(crystal=25, type1_share=0.75, folder=None):
    """The baked table of a family, as a dict of arrays (see bake_family.py of the repository's optics/)."""
    path = os.path.join(folder or BAKED, f"family_c{crystal:g}_m{type1_share:g}.npz")
    if path not in _cache:
        with np.load(path) as f:
            _cache[path] = {k: f[k] for k in f.files}
    return _cache[path]


def _place(value, axis):
    """Where a value falls on an evenly spaced axis: (index below, index above, share of the one above)."""
    f = min(max((value - axis[0]) / (axis[1] - axis[0]), 0.0), len(axis) - 1.0)
    lo = min(int(f), len(axis) - 2)
    return lo, lo + 1, f - lo


def reflectance(spacing, layers, disorder, crystal=25, type1_share=0.75, light="D65", folder=None):
    """What the node group should give: (angles, rgb [angle, 3]), found from the table the way the nodes do."""
    fam = family(crystal, type1_share, folder)
    rgb = fam["rgb"][list(fam["lights"]).index(light)]                      # [disorder, spacing, layers, angle, 3]
    d0, d1, fd = _place(disorder, fam["disorder"])
    s0, s1, fs = _place(spacing, fam["spacing"])
    l0, l1, fl = _place(layers, fam["layers"])
    at = lambda d, s: rgb[d, s, l0] * (1 - fl) + rgb[d, s, l1] * fl
    return fam["angles"], (at(d0, s0) * (1 - fs) + at(d0, s1) * fs) * (1 - fd) + (at(d1, s0) * (1 - fs) + at(d1, s1) * fs) * fd


def picture(crystal=25, type1_share=0.75, light="D65", folder=None):
    """The table as one picture. Across: a tile for each spacing, and within it the angles. Up: a tile for each
    disorder, and within it the layers."""
    name = f"iridophore c{crystal:g} m{type1_share:g} {light}"
    fam = family(crystal, type1_share, folder)
    rgb = fam["rgb"][list(fam["lights"]).index(light)]
    nd, ns, nl, na, _ = rgb.shape
    flat = np.ones((nd * nl, ns * na, 4), np.float32)
    flat[..., :3] = np.maximum(rgb.transpose(0, 2, 1, 3, 4).reshape(nd * nl, ns * na, 3), 0.0)
    img = bpy.data.images.get(name) or bpy.data.images.new(name, ns * na, nd * nl, alpha=False, float_buffer=True, is_data=True)
    img.colorspace_settings.name = "Non-Color"                              # before the pixels: changing it afterwards blanks them
    img.pixels.foreach_set(flat.ravel())
    img.update()
    img.pack()
    return img


class _Net:
    """A few words for wiring nodes."""

    def __init__(self, tree):
        self.nodes, self.links, self.x = tree.nodes, tree.links, 0

    def new(self, kind, **props):
        n = self.nodes.new(kind)
        n.location = (self.x, -120 * (len(self.nodes) % 6))
        self.x += 60
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def put(self, value, socket):
        if isinstance(value, bpy.types.NodeSocket):
            self.links.new(value, socket)
        elif isinstance(value, (int, float)):
            socket.default_value = value
        else:
            socket.default_value = tuple(value) + (1.0,) * (len(socket.default_value) - len(value))

    def m(self, op, a, b=None, c=None):
        n = self.new("ShaderNodeMath", operation=op)
        for socket, v in zip(n.inputs, (a, b, c)):
            if v is not None:
                self.put(v, socket)
        return n.outputs[0]

    def v(self, op, a, b=None, scale=None, out="Vector"):
        n = self.new("ShaderNodeVectorMath", operation=op)
        self.put(a, n.inputs[0])
        if b is not None:
            self.put(b, n.inputs[1])
        if scale is not None:
            self.put(scale, n.inputs["Scale"])
        return n.outputs[out]

    def mix(self, f, a, b, kind="RGBA"):
        """A Mix node has a Factor, an A, a B and a Result for each kind of data, all of the same names."""
        n = self.new("ShaderNodeMix", data_type=kind)
        first, result = {"RGBA": (6, 2), "VECTOR": (4, 1), "FLOAT": (2, 0)}[kind]
        self.put(f, n.inputs[0])
        self.put(a, n.inputs[first])
        self.put(b, n.inputs[first + 1])
        return n.outputs[result]

    def colour(self, op, a, b):
        n = self.new("ShaderNodeMix", data_type="RGBA", blend_type=op)
        n.inputs[0].default_value = 1.0
        self.put(a, n.inputs[6])
        self.put(b, n.inputs[7])
        return n.outputs[2]

    def clamp(self, a, lo, hi):
        return self.m("MINIMUM", self.m("MAXIMUM", a, lo), hi)


def _socket(tree, name, kind, default=None, lo=None, hi=None, out=False, hide=False):
    s = tree.interface.new_socket(name, in_out="OUTPUT" if out else "INPUT", socket_type=kind)
    if default is not None:
        s.default_value = default
    if lo is not None:
        s.min_value, s.max_value = lo, hi
    s.hide_value = hide
    return s


def _normal(g, inp, geo):
    """The normal given to the group, or the surface's own if none was."""
    given = g.v("LENGTH", inp.outputs["Normal"], out="Value")
    return g.v("NORMALIZE", g.mix(g.m("GREATER_THAN", given, 1e-6), geo.outputs["Normal"], inp.outputs["Normal"], "VECTOR"))


def group(crystal=25, type1_share=0.75, light="D65", folder=None):
    name = f"iridophore c{crystal:g} m{type1_share:g} {light}"
    tree = bpy.data.node_groups.get(name)
    if tree is not None:
        return tree
    fam = family(crystal, type1_share, folder)
    spacing, disorder, layers, angles = (fam[k] for k in ("spacing", "disorder", "layers", "angles"))
    ns, nd, nl, na = len(spacing), len(disorder), len(layers), len(angles)
    tree = bpy.data.node_groups.new(name, "ShaderNodeTree")
    _socket(tree, "Spacing", "NodeSocketFloat", 190.0, float(spacing[0]), float(spacing[-1]))
    _socket(tree, "Layers", "NodeSocketFloat", 32.0, 1.0, float(nl))
    _socket(tree, "Disorder", "NodeSocketFloat", 0.45, float(disorder[0]), float(disorder[-1]))
    _socket(tree, "Tilt Spread", "NodeSocketFloat", 5.0, 0.0, 45.0)
    _socket(tree, "Filter", "NodeSocketColor", (1, 1, 1, 1))
    _socket(tree, "Backing", "NodeSocketColor", (0, 0, 0, 1))
    _socket(tree, "Transmit", "NodeSocketFloat", 0.0, 0.0, 1.0).subtype = "FACTOR"
    _socket(tree, "Normal", "NodeSocketVector", hide=True)
    for out, kind in (("BSDF", "NodeSocketShader"), ("Reflectance", "NodeSocketColor"), ("Transmittance", "NodeSocketColor"),
                      ("Roughness", "NodeSocketFloat")):
        _socket(tree, out, kind, out=True)

    g = _Net(tree)
    inp, out, geo = g.new("NodeGroupInput"), g.new("NodeGroupOutput"), g.new("ShaderNodeNewGeometry")
    n_ = _normal(g, inp, geo)
    # the angle between view and normal, in pixels of a tile
    cos = g.m("MINIMUM", g.m("ABSOLUTE", g.v("DOT_PRODUCT", n_, geo.outputs["Incoming"], out="Value")), 1.0)
    a = g.clamp(g.m("MULTIPLY", g.m("ARCCOSINE", cos), math.degrees(1.0) / float(angles[1] - angles[0])), 0.0, na - 1.0)
    row = g.m("SUBTRACT", g.clamp(inp.outputs["Layers"], 1.0, float(nl)), 1.0)

    def place(value, axis):
        f = g.clamp(g.m("DIVIDE", g.m("SUBTRACT", value, float(axis[0])), float(axis[1] - axis[0])), 0.0, len(axis) - 1.0)
        lo = g.m("FLOOR", g.m("MINIMUM", f, len(axis) - 1.001))
        return lo, g.m("ADD", lo, 1.0), g.m("SUBTRACT", f, lo)

    s0, s1, fs = place(inp.outputs["Spacing"], spacing)
    d0, d1, fd = place(inp.outputs["Disorder"], disorder)
    img = picture(crystal, type1_share, light, folder)

    def read(s, d):
        u = g.m("DIVIDE", g.m("ADD", g.m("MULTIPLY_ADD", s, float(na), a), 0.5), float(ns * na))
        v = g.m("DIVIDE", g.m("ADD", g.m("MULTIPLY_ADD", d, float(nl), row), 0.5), float(nd * nl))
        at = g.new("ShaderNodeCombineXYZ")
        g.put(u, at.inputs["X"])
        g.put(v, at.inputs["Y"])
        tex = g.new("ShaderNodeTexImage", image=img, interpolation="Linear", extension="EXTEND")
        g.put(at.outputs[0], tex.inputs["Vector"])
        return tex.outputs["Color"]

    r = g.mix(fd, g.mix(fs, read(s0, d0), read(s1, d0)), g.mix(fs, read(s0, d1), read(s1, d1)))
    through = g.colour("SUBTRACT", (1, 1, 1), r)
    filt = inp.outputs["Filter"]
    twice = g.colour("MULTIPLY", filt, filt)
    rough = g.m("SQRT", g.m("TANGENT", g.m("RADIANS", g.clamp(inp.outputs["Tilt Spread"], 0.0, 80.0))))
    mirror = g.new("ShaderNodeBsdfAnisotropic", distribution="MULTI_GGX")
    g.put(g.colour("MULTIPLY", twice, r), mirror.inputs["Color"])
    g.put(rough, mirror.inputs["Roughness"])
    g.put(n_, mirror.inputs["Normal"])
    # from the backing: (1-R)^2 B / (1 - R B), less the share that goes straight on
    back = inp.outputs["Backing"]
    returned = g.colour("DIVIDE", g.colour("MULTIPLY", g.colour("MULTIPLY", through, through), back),
                        g.colour("SUBTRACT", (1, 1, 1), g.colour("MULTIPLY", r, back)))
    stays = g.m("SUBTRACT", 1.0, inp.outputs["Transmit"])
    matte = g.new("ShaderNodeBsdfDiffuse")
    g.put(g.mix(stays, (0, 0, 0), g.colour("MULTIPLY", twice, returned)), matte.inputs["Color"])
    g.put(n_, matte.inputs["Normal"])
    passed = g.colour("MULTIPLY", filt, through)
    clear = g.new("ShaderNodeBsdfTransparent")
    g.put(g.mix(inp.outputs["Transmit"], (0, 0, 0), passed), clear.inputs["Color"])
    both = g.new("ShaderNodeAddShader")
    g.links.new(mirror.outputs[0], both.inputs[0])
    g.links.new(matte.outputs[0], both.inputs[1])
    all_ = g.new("ShaderNodeAddShader")
    g.links.new(both.outputs[0], all_.inputs[0])
    g.links.new(clear.outputs[0], all_.inputs[1])
    g.links.new(all_.outputs[0], out.inputs["BSDF"])
    g.put(r, out.inputs["Reflectance"])
    g.put(passed, out.inputs["Transmittance"])
    g.put(rough, out.inputs["Roughness"])
    return tree


def patches():
    """The node group "iridophore patches": a mosaic of cells, each leaning its own way.
        in   Vector   where on the surface (any coordinates that stay with it)
             Scale    cells per unit of Vector
             Tilt     degrees: the most a cell leans
             Normal   leave unlinked for the surface's own
        out  Normal   for the reflector
             Random   a number from 0 to 1 for each cell, to vary its Spacing or Layers by
    """
    name = "iridophore patches"
    tree = bpy.data.node_groups.get(name)
    if tree is not None:
        return tree
    tree = bpy.data.node_groups.new(name, "ShaderNodeTree")
    _socket(tree, "Vector", "NodeSocketVector", hide=True)
    _socket(tree, "Scale", "NodeSocketFloat", 1000.0, 0.0, 1e6)
    _socket(tree, "Tilt", "NodeSocketFloat", 8.0, 0.0, 60.0)
    _socket(tree, "Normal", "NodeSocketVector", hide=True)
    _socket(tree, "Normal", "NodeSocketVector", out=True)
    _socket(tree, "Random", "NodeSocketFloat", out=True)
    g = _Net(tree)
    inp, out, geo = g.new("NodeGroupInput"), g.new("NodeGroupOutput"), g.new("ShaderNodeNewGeometry")
    n_ = _normal(g, inp, geo)
    cells = g.new("ShaderNodeTexVoronoi", voronoi_dimensions="3D", feature="F1")
    g.put(inp.outputs["Vector"], cells.inputs["Vector"])
    g.put(inp.outputs["Scale"], cells.inputs["Scale"])
    way = g.v("SUBTRACT", g.v("SCALE", cells.outputs["Color"], scale=2.0), (1.0, 1.0, 1.0))     # each cell's own direction
    along = g.v("SUBTRACT", way, g.v("SCALE", n_, scale=g.v("DOT_PRODUCT", way, n_, out="Value")))   # the part of it in the surface
    lean = g.v("SCALE", along, scale=g.m("TANGENT", g.m("RADIANS", inp.outputs["Tilt"])))
    g.put(g.v("NORMALIZE", g.v("ADD", n_, lean)), out.inputs["Normal"])
    noise = g.new("ShaderNodeTexWhiteNoise", noise_dimensions="3D")
    g.put(cells.outputs["Color"], noise.inputs["Vector"])
    g.put(noise.outputs["Value"], out.inputs["Random"])
    return tree


def material(name, spacing=190.0, layers=32.0, disorder=0.45, tilt=5.0, filter=(1, 1, 1), backing=(0, 0, 0), transmit=0.0,
             crystal=25, type1_share=0.75, light="D65", folder=None):
    """A material that is the reflector and nothing else."""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    n = nodes.new("ShaderNodeGroup")
    n.node_tree = group(crystal, type1_share, light, folder)
    for key, value in (("Spacing", spacing), ("Layers", layers), ("Disorder", disorder), ("Tilt Spread", tilt), ("Transmit", transmit)):
        n.inputs[key].default_value = value
    n.inputs["Filter"].default_value, n.inputs["Backing"].default_value = (*filter, 1.0), (*backing, 1.0)
    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (220, 0)
    links.new(n.outputs["BSDF"], out.inputs["Surface"])
    return mat
