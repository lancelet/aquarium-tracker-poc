"""The tub of the footage itself, as a 3D scene: backdrop "matched" of scene.build.

Built from what real/fit_plate.py read out of the fish-free photograph (folder PARAMS["matched_dir"]):

  floor     one relief mesh: every picture point's sight line, bent at the flat water surface, is followed down to
            the depth the fit gave that point (tub floor, bowl rim, wall, soil with its grain relief)
  rocks     each rock its own mesh, a mound over its outline standing on the soil (so it can be moved later)
  stems, lily pads, the blue edge above the water: flat cut-outs of their outlines at their own heights; fish pass
            under them and they throw shadows
  plants    fine strands with needle leaves filling the water where the photograph shows the feathery plants

All of it is painted with the photograph by projection from the footage's camera: each vertex carries the picture
point at which that camera sees it through the water. So from the footage's viewpoint the scene shows the photograph,
and from a camera moved a little it shows honest parallax. The geometry is placed with the camera of the fit
(fit.json), not with the camera of the scene: moving the scene's camera does not move the tub.

What the photograph cannot give is filled in or left out, and said here:
  * beneath stems and pads the floor is painted in from its surroundings (floor.png);
  * the far sides of rocks and the bowl's outer wall carry the colours of what is in front of them;
  * the photograph's own light is baked into the colours, so the surfaces are lit softly (the footage shows no hard
    shadows) and partly glow by themselves (matched_glow), and a low-resolution gain map (gain.hdr, made by
    real/match.py from a fish-free render) takes out what the scene's light adds twice;
  * the milky veil was taken out of the colours and is put back by its causes: the sky mirrored in the surface
    (sky.hdr: exactly the sky that mirrors to the measured veil) and, if matched_scatter is set, scattering in the water;
  * blur near the surface is in the photograph already; the render's depth of field adds its own on top.
"""
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import tessellate_polygon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import water  # noqa: E402

N = water.N_WATER


def unproject(fit, px, py, depth, air=False):
    """Picture points of the photograph (pixels) -> world positions at `depth` metres below the surface (flat water).
    With air, `depth` is negative: a height above the water, reached without bending."""
    W, H = fit["size"]
    f, ch = fit["f_px"], fit["camera"]["height"]
    dx, dy = (np.asarray(px, float) - W / 2) / f, (H / 2 - np.asarray(py, float)) / f
    depth = np.broadcast_to(np.asarray(depth, float), dx.shape)
    if air:
        t = ch + depth                                        # = camera height - height above the water
        return np.stack([dx * t, dy * t, -depth], -1)
    r = np.hypot(dx, dy) + 1e-12
    sin_w = r / np.sqrt(1 + r * r) / N
    tan_w = sin_w / np.sqrt(1 - sin_w ** 2)
    k = ch + tan_w * depth / r
    return np.stack([dx * k, dy * k, -depth], -1)


def project(fit, pts):
    """World positions under water -> picture points of the photograph (pixels), through the flat surface."""
    W, H = fit["size"]
    cam = {"pos": [0.0, 0.0, fit["camera"]["height"]], "R": np.eye(3).tolist(), "f_px": fit["f_px"], "cx": W / 2, "cy": H / 2}
    return water.project({"waves": [], "rings": []}, cam, pts, 0.0)


def _bilinear(img, x, y):
    h, w = img.shape[:2]
    x, y = np.clip(x, 0, w - 1.001), np.clip(y, 0, h - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = x - x0, y - y0
    if img.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
            + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)


def _image(path, colourspace=None):
    img = bpy.data.images.load(path, check_existing=True)
    if colourspace:
        img.colorspace_settings.name = colourspace
    if not img.packed_file:
        img.pack()                                            # the .blend travels to the render server without the files
    return img


def _pixels(path):
    """An 8-bit picture file as a numpy array (rows from the top), read with Blender."""
    img = bpy.data.images.load(path)
    w, h, c = img.size[0], img.size[1], img.channels
    a = np.empty(w * h * c, np.float32)
    img.pixels.foreach_get(a)
    bpy.data.images.remove(img)
    return a.reshape(h, w, c)[::-1]


def material(name, image, P, gain=None, translucent=0.0, clear=0.0):
    """Painted with the photograph through the mesh's "plate" coordinates; lit softly and glowing in part.
    With image None the colour is the mesh's own per-vertex "tint"; `clear` is the share of sight lines let through."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "plate"
    if image is None:
        tex = nt.nodes.new("ShaderNodeAttribute")
        tex.attribute_type, tex.attribute_name = "GEOMETRY", "tint"
    else:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image, tex.extension, tex.interpolation = image, "EXTEND", "Cubic"
        nt.links.new(uv.outputs[0], tex.inputs[0])
    col = tex.outputs["Color"]
    if gain is not None:
        g = nt.nodes.new("ShaderNodeTexImage")
        g.image, g.extension = gain, "EXTEND"
        nt.links.new(uv.outputs[0], g.inputs[0])
        mul = nt.nodes.new("ShaderNodeMix")
        mul.data_type, mul.blend_type = "RGBA", "MULTIPLY"
        mul.inputs["Factor"].default_value = 1.0
        nt.links.new(col, mul.inputs["A"])
        nt.links.new(g.outputs["Color"], mul.inputs["B"])
        col = mul.outputs["Result"]
    dif = nt.nodes.new("ShaderNodeBsdfDiffuse")
    nt.links.new(col, dif.inputs["Color"])
    surf = dif.outputs[0]
    if translucent:
        tr = nt.nodes.new("ShaderNodeBsdfTranslucent")
        nt.links.new(col, tr.inputs["Color"])
        mx = nt.nodes.new("ShaderNodeMixShader")
        mx.inputs[0].default_value = translucent
        nt.links.new(surf, mx.inputs[1])
        nt.links.new(tr.outputs[0], mx.inputs[2])
        surf = mx.outputs[0]
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(col, em.inputs["Color"])
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = P["matched_glow"]
    nt.links.new(surf, mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    surf = mix.outputs[0]
    if clear:
        tp = nt.nodes.new("ShaderNodeBsdfTransparent")
        mc = nt.nodes.new("ShaderNodeMixShader")
        mc.inputs[0].default_value = clear
        nt.links.new(surf, mc.inputs[1])
        nt.links.new(tp.outputs[0], mc.inputs[2])
        surf = mc.outputs[0]
    nt.links.new(surf, nt.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    return m


def _set_uv(ob, uv_per_vertex):
    me = ob.data
    layer = me.uv_layers.new(name="plate")
    loops = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", loops)
    layer.data.foreach_set("uv", np.asarray(uv_per_vertex, np.float32)[loops].ravel())


def _grid_faces(nu, nv):
    i, j = np.meshgrid(np.arange(nu - 1), np.arange(nv - 1))
    a = (j * nu + i).ravel()
    return np.stack([a, a + nu, a + nu + 1, a + 1], 1)


def floor_and_rocks(S, coll, P, fit, d, mats):
    W, H = fit["size"]
    depth = np.load(os.path.join(d, "depth.npy"))
    if P.get("matched_relief_smooth", 0) > 0:
        # the fine relief is one depth pixel wide and the mesh samples every second one: unsmoothed, the facets
        # alias into a pixel-wide maze of lit and shaded faces
        sg = float(P["matched_relief_smooth"])
        r = int(3 * sg + 1)
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / sg) ** 2)
        k /= k.sum()
        pad = np.pad(depth, r, mode="edge")
        pad = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 0, pad)
        depth = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 1, pad).astype(depth.dtype)
    mound = np.load(os.path.join(d, "mound.npy"))
    label = np.round(_pixels(os.path.join(d, "rocks.png"))[..., 0] * 255).astype(int)
    step, m = P["matched_grid_px"], 0.05
    xs = np.arange(-m * W, (1 + m) * W + step, step)
    ys = np.arange(-m * H, (1 + m) * H + step, step)
    X, Y = np.meshgrid(xs, ys)
    nv, nu = X.shape
    dep = _bilinear(depth, X / 2, Y / 2)
    verts = unproject(fit, X, Y, dep).reshape(-1, 3)
    uv = np.stack([X.ravel() / W, 1 - Y.ravel() / H], 1)
    ob = S._mesh_object(coll, "synth_floor", verts, _grid_faces(nu, nv))
    _set_uv(ob, uv)
    ob.data.materials.append(mats["floor"])
    out = [ob]
    # rocks: the part of the grid under each outline, raised by its mound
    li = np.clip((Y / 2).astype(int), 0, label.shape[0] - 1)
    lj = np.clip((X / 2).astype(int), 0, label.shape[1] - 1)
    lab = np.where((X >= 0) & (X < W) & (Y >= 0) & (Y < H), label[li, lj], 0)
    md = _bilinear(mound, X / 2, Y / 2)
    faces = _grid_faces(nu, nv)
    flab = lab.ravel()[faces]
    for k in np.unique(lab[lab > 0]):
        sel = faces[(flab == k).all(axis=1)]
        if len(sel) < 20:
            continue
        idx, inv = np.unique(sel, return_inverse=True)
        v = unproject(fit, X.ravel()[idx], Y.ravel()[idx], dep.ravel()[idx] - md.ravel()[idx] - 0.0004)
        rk = S._mesh_object(coll, f"synth_rock_{int(k):02d}", v, inv.reshape(-1, 4))
        _set_uv(rk, uv[idx])
        rk.data.materials.append(mats["albedo"])
        out.append(rk)
    return out


def cutouts(S, coll, P, fit, d, mats):
    W, H = fit["size"]
    with open(os.path.join(d, "cutouts.json")) as fh:
        cuts = json.load(fh)
    out = []
    for n, c in enumerate(cuts):
        loops = [np.array(lp) for lp in c["loops"]]
        tris = tessellate_polygon([[Vector((p[0], p[1], 0.0)) for p in lp] for lp in loops])
        pts = np.concatenate(loops)
        if not tris:
            continue
        v = unproject(fit, pts[:, 0], pts[:, 1], pts[:, 2], air=c["air"])
        ob = S._mesh_object(coll, f"synth_{c['kind']}_{n:02d}", v, np.array(tris, np.int32), smooth=False)
        _set_uv(ob, np.stack([pts[:, 0] / W, 1 - pts[:, 1] / H], 1))
        ob.data.materials.append(mats["pad" if c["kind"] == "pad" else "albedo"])
        if c["air"]:
            ob.visible_shadow = False
            ob.visible_glossy = False                         # its mirror image in the water would be a dark slab
        out.append(ob)
    return out


def plants(S, coll, P, fit, d, mats, rng):
    """Strands with needles where the photograph has feathery plants, from near the surface down to the floor.

    They have their own colours: each strand takes the photograph's colour at its root if that is a plant green, else
    a green borrowed from another strand (painting them by projection would put the floor's colours on a strand in
    front of a fish). They are fine and partly see-through (matched_plant_clear): a fish beneath is veiled, not cut
    up. The labels know: the plants' pass index says what share of the light each strand lets through, and the
    ground truth holds, per pixel, the share of a fish's light that arrives (render.py: visibility)."""
    W, H = fit["size"]
    dens = _pixels(os.path.join(d, "plants.png"))[..., 0].astype(float)
    depth = np.load(os.path.join(d, "depth.npy"))
    ns, n, step = int(P["matched_strands"]), 44, 0.0022
    if ns <= 0:
        return None
    k = max(3, int(dens.shape[1] / 60) | 1)                    # feathered: the growth thins out at its edge, it has no outline
    pad = np.pad(dens, k)
    soft = sum(np.roll(np.roll(pad, i, 0), j, 1) for i in range(-k, k + 1, max(1, k // 3)) for j in range(-k, k + 1, max(1, k // 3)))[k:-k, k:-k]
    soft = soft / soft.max() * dens.max()
    dens = np.where(dens > 0, 0.5 * dens + 0.5 * soft, 0.6 * soft)
    p = dens.ravel() ** 1.5
    pick = rng.choice(p.size, ns, p=p / p.sum())
    py, px = np.divmod(pick, dens.shape[1])
    px = (px + rng.uniform(0, 1, ns)) * W / dens.shape[1]
    py = (py + rng.uniform(0, 1, ns)) * H / dens.shape[0]
    bottom = _bilinear(depth, px / 2, py / 2) - 0.004
    top = P["matched_plant_top"]
    dep = top + (bottom - top) * rng.uniform(0, 1, ns) ** 0.8
    pos = unproject(fit, px, py, dep)
    dirs = rng.normal(size=(ns, 3))
    dirs[:, 2] *= 0.5
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    path = np.empty((ns, n, 3))
    for k in range(n):
        path[:, k] = pos
        dirs += rng.normal(0, 0.26, (ns, 3))
        dirs[:, 2] += 0.02 + 0.3 * (pos[:, 2] < -bottom) - 0.3 * (pos[:, 2] > -top)
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        pos = pos + dirs * step
    path[..., 2] = np.minimum(path[..., 2], -0.004)
    # a strand ends where the photograph shows no growth: it does not wander out over the open bowl
    pix = project(fit, path.reshape(-1, 3))
    ok = dens[np.clip((pix[:, 1] / H * dens.shape[0]).astype(int), 0, dens.shape[0] - 1),
              np.clip((pix[:, 0] / W * dens.shape[1]).astype(int), 0, dens.shape[1] - 1)].reshape(ns, n) > 0.04 * dens.max()
    last = np.maximum.accumulate(np.where(np.logical_and.accumulate(ok, axis=1), np.arange(n)[None], 0), axis=1)
    path = np.take_along_axis(path, last[..., None].repeat(3, axis=2), axis=1)
    # the strand itself: two crossed ribbons
    tang = np.gradient(path, axis=1)
    tang /= np.linalg.norm(tang, axis=2, keepdims=True) + 1e-12
    parts_v, parts_f, base = [], [], 0
    for _r in range(2):
        side = np.cross(tang, rng.normal(size=(ns, 1, 3)))
        side /= np.linalg.norm(side, axis=2, keepdims=True) + 1e-12
        v = np.stack([path - side * 0.00013, path + side * 0.00013], 2).reshape(ns, n * 2, 3)
        k = np.arange(n - 1) * 2
        f = np.stack([k, k + 1, k + 3, k + 2], 1)[None] + (np.arange(ns) * n * 2)[:, None, None] + base
        parts_v.append(v.reshape(-1, 3))
        parts_f.append(f.reshape(-1, 4))
        base += ns * n * 2
    # needles in whorls along it
    per = 6
    at = np.repeat(path.reshape(-1, 3), per, axis=0)
    m = len(at)
    out = rng.normal(size=(m, 3))
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    side = np.cross(out, rng.normal(size=(m, 3)))
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    ln = rng.uniform(0.0016, 0.0036, (m, 1))
    ln[np.repeat((last != np.arange(n)[None]).reshape(-1), per)] = 0.0      # none piled up at a cut end
    tri = np.stack([at - side * 0.00012, at + side * 0.00012, at + out * ln], 1).reshape(-1, 3)
    tri[:, 2] = np.minimum(tri[:, 2], -0.002)
    quads = np.concatenate(parts_f)
    f3 = np.concatenate([quads[:, :3], quads[:, [0, 2, 3]], np.arange(m * 3).reshape(-1, 3) + base])
    verts = np.concatenate(parts_v + [tri])
    alb = _pixels(os.path.join(d, "albedo.png"))[..., :3]
    alb = np.where(alb <= 0.04045, alb / 12.92, ((alb + 0.055) / 1.055) ** 2.4)        # to linear
    c0 = alb[np.clip(py.astype(int), 0, H - 1), np.clip(px.astype(int), 0, W - 1)]
    green = (c0[:, 1] > c0[:, 0] * 1.15) & (c0[:, 1] > c0[:, 2] * 1.6) & (c0[:, 1] > 0.03) & (c0[:, 1] < 0.45)
    if green.any():
        c0[~green] = c0[green][rng.integers(0, green.sum(), (~green).sum())]
    else:
        c0[:] = (0.10, 0.22, 0.04)
    c0 = c0 * rng.uniform(0.75, 1.25, (ns, 1)) * P["matched_plant_gain"]      # they stand in more light than the floor they were read from
    strand_col = np.repeat(c0, n * 2, axis=0)
    cols = np.concatenate([strand_col, strand_col, np.repeat(np.repeat(c0, n, axis=0), per * 3, axis=0) * rng.uniform(0.85, 1.25, (m * 3, 1))])
    ob = S._mesh_object(coll, "synth_plants", verts, f3, smooth=False, colours=cols,
                        index=900 + int(round(100 * P["matched_plant_clear"])))      # 900 + percent let through: see render.py
    pix = project(fit, verts)
    _set_uv(ob, np.stack([pix[:, 0] / W, 1 - pix[:, 1] / H], 1))
    ob.data.materials.append(mats["plant"])
    ob.visible_shadow = False                                 # their shadows are in the photograph already
    return ob


def sky(P, fit, d):
    """The world: a plain sky, and within the patch of it that the water surface mirrors into the picture, the sky
    that the photograph's veil says is there (sky.hdr = veil / mirror strength of water, per picture point)."""
    W, H = fit["size"]
    f = fit["f_px"]
    w = bpy.data.worlds.get("synth_world") or bpy.data.worlds.new("synth_world")
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    geo = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geo.outputs["Generated"], sep.inputs[0])

    def math_(op, a, b=None, clamp=False):
        n = nt.nodes.new("ShaderNodeMath")
        n.operation, n.use_clamp = op, clamp
        for v, s in ((a, n.inputs[0]), (b, n.inputs[1])):
            if v is None:
                continue
            if isinstance(v, bpy.types.NodeSocket):
                nt.links.new(v, s)
            else:
                s.default_value = v
        return n.outputs[0]

    z = math_("MAXIMUM", sep.outputs["Z"], 0.05)
    u = math_("ADD", math_("MULTIPLY", math_("DIVIDE", sep.outputs["X"], z), f / W), 0.5)
    v = math_("ADD", math_("MULTIPLY", math_("DIVIDE", sep.outputs["Y"], z), f / H), 0.5)
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(u, comb.inputs[0])
    nt.links.new(v, comb.inputs[1])
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image, tex.extension = _image(os.path.join(d, "sky.hdr")), "EXTEND"
    nt.links.new(comb.outputs[0], tex.inputs[0])
    far = math_("MAXIMUM", math_("ABSOLUTE", math_("SUBTRACT", u, 0.5)), math_("ABSOLUTE", math_("SUBTRACT", v, 0.5)))
    ramp = nt.nodes.new("ShaderNodeMapRange")
    ramp.interpolation_type = "SMOOTHSTEP"
    ramp.inputs[1].default_value, ramp.inputs[2].default_value = 0.5, 0.75
    ramp.inputs[3].default_value, ramp.inputs[4].default_value = 1.0, 0.0
    nt.links.new(far, ramp.inputs[0])
    inside = math_("MULTIPLY", ramp.outputs[0], math_("GREATER_THAN", sep.outputs["Z"], 0.2))
    mirror = nt.nodes.new("ShaderNodeBackground")
    nt.links.new(tex.outputs["Color"], mirror.inputs["Color"])
    mirror.inputs["Strength"].default_value = P["matched_sky_gain"]
    plain = nt.nodes.new("ShaderNodeBackground")
    plain.inputs["Color"].default_value = (*P["sky_colour"], 1)
    plain.inputs["Strength"].default_value = P["sky_strength"]
    az, c = math.radians(P["sky_side_azim_deg"]), P["sky_side_contrast"]
    if c > 0:                                                  # open sky on one side, something darker (a wall) on the other
        side = math_("ADD", math_("MULTIPLY", sep.outputs["X"], math.cos(az)), math_("MULTIPLY", sep.outputs["Y"], math.sin(az)))
        nt.links.new(math_("MULTIPLY", math_("MAXIMUM", math_("ADD", math_("MULTIPLY", side, c), 1.0), 0.08), P["sky_strength"]),
                     plain.inputs["Strength"])
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(inside, mix.inputs[0])
    nt.links.new(plain.outputs[0], mix.inputs[1])
    nt.links.new(mirror.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], nt.nodes.new("ShaderNodeOutputWorld").inputs["Surface"])
    bpy.context.scene.world = w


def build(S, coll, P, rng):
    """S: the scene module (for its mesh helper). Returns the fit's numbers."""
    d = P["matched_dir"]
    if not d or not os.path.isfile(os.path.join(d, "fit.json")):
        raise ValueError("backdrop 'matched' needs matched_dir with the output of real/fit_plate.py")
    with open(os.path.join(d, "fit.json")) as fh:
        fit = json.load(fh)
    calib = {}
    if os.path.isfile(os.path.join(d, "calib.json")):
        with open(os.path.join(d, "calib.json")) as fh:
            calib = json.load(fh)
    if P["matched_sky_gain"] is None:
        P["matched_sky_gain"] = calib.get("sky_gain", 1.0)
    gain = os.path.join(d, P["matched_gain"]) if P["matched_gain"] and calib.get("rounds", 0) > 0 else ""
    gain = _image(gain, "Non-Color") if gain and os.path.isfile(gain) else None
    alb, flo = _image(os.path.join(d, "albedo.png")), _image(os.path.join(d, "floor.png"))
    mats = {"floor": material("synth_m_floor", flo, P, gain), "albedo": material("synth_m_albedo", alb, P, gain),
            "pad": material("synth_m_pad", alb, P, gain, translucent=0.25),
            "plant": material("synth_m_plant", None, P, gain, translucent=0.3, clear=P["matched_plant_clear"])}
    floor_and_rocks(S, coll, P, fit, d, mats)
    cutouts(S, coll, P, fit, d, mats)
    plants(S, coll, P, fit, d, mats, rng)
    return fit
