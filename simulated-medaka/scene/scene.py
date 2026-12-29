"""The setting of the synthetic footage: a tub seen from straight above through its water surface.

It recreates the scene of the real sample video (footage source medaka-tub-28): a pale plastic tub holding a
planted terracotta bowl (dark soil granules, yellow-green porous rocks, a dwarf water lily with two submerged
pads and long stems), fine feathery water plants down the left side and in the lower right corner, an orange
hoop against the left wall, specks drifting in the water, and a phone held a hand's width above the surface.

    scene = runpy.run_path(".../scene/scene.py")
    made = scene["build"](params)          # params: dict of overrides of PARAMS; returns objects and camera numbers

Everything is procedural and seeded, in metres, z up, water surface at z = 0, camera above looking down with
picture-right = +X and picture-up = +Y. Every number that describes the setting is in PARAMS, so a later pass
can randomise them; the defaults are fitted by eye and by measurement to the sample video.

Objects carry a pass_index that the label passes read (see render.py):
    0 solid things that hide fish (plants, pot, tub ...)      1000 the water surface
    1001 things too small or too close to count as hiding a fish (specks, the blurred foreground)
Fish get 1..24 (body) and 101..124 (their other parts) from generate.py.
"""
import math
import os
import sys
import types

import bmesh
import bpy
import numpy as np
from mathutils import Vector, noise

IDX_WATER, IDX_IGNORE = 1000, 1001

PARAMS = dict(
    seed=1,
    # camera: a phone's main lens filming 16:9, about a hand's width above the water, looking straight down
    resolution=(1920, 1080), fps=30.0,
    cam_height=0.125, cam_xy=(0.0, 0.0), cam_tilt_deg=(0.0, 0.0), cam_roll_deg=0.0,
    hfov_deg=60.0, sensor_mm=7.6, fstop=2.8, focus_apparent=0.27,      # distance as it appears through the water
    shutter=0.12,                                                     # exposure as a fraction of the frame interval: daylight, about 1/250 s (moving fish in the footage are not smeared)
    # tub: inside size, and where its water ends
    tub_size=(0.40, 0.36), tub_depth=0.36, tub_colour=(0.30, 0.31, 0.31), tub_centre=(0.0, 0.0),
    # the bowl standing on the tub floor
    pot_centre=(0.034, 0.011), pot_radius=0.130, pot_rim_width=0.022, pot_rim_z=-0.245, pot_soil_drop=0.028,
    pot_colour=(0.60, 0.17, 0.04), pot_algae=0.25,
    soil_colour=(0.075, 0.055, 0.038), soil_size_mm=(3.0, 6.2), soil_count=4200,
    rock_count=26, rock_size_mm=(16, 34), rock_colour=(0.46, 0.36, 0.085), shard_colour=(0.70, 0.30, 0.12),
    # water lily: crown position in the bowl (relative to its centre), pads, stems
    lily_xy=(-0.046, 0.036), pad_radius_mm=(17, 19), pad_colour=(0.10, 0.19, 0.03),
    stem_count_up=6, stem_count_down=3, stem_colour=(0.45, 0.38, 0.03), stem_radius_mm=1.05,
    # feathery plants: (centre x, centre y, half-size x, half-size y, top z, bottom z, strands)
    moss_patches=((-0.130, 0.0, 0.050, 0.17, -0.04, -0.33, 1800), (0.15, -0.135, 0.05, 0.04, -0.12, -0.33, 500),
                  (-0.05, -0.155, 0.07, 0.025, -0.18, -0.33, 300)),
    moss_colour=(0.055, 0.15, 0.012),
    hoop=dict(centre=(0.062, 0.0), radius=0.245, z=-0.20, thick_mm=2.6, colour=(0.50, 0.14, 0.04)),
    foreground=dict(colour=(0.12, 0.17, 0.50), z=0.055, y_edge=-0.0238),     # the blurred blue edge along the bottom
    specks=dict(count=4000, size_mm=(0.06, 0.24), colour=(1.0, 1.0, 0.95)),
    # water
    water_tint=(0.80, 0.93, 0.78), water_density=1.6,      # colour lost per metre of path, as (tint ** (density * metres))
    surface_cell_mm=2.0,
    # light: sun, sky, and the bright thing the surface mirrors as a pale band across the picture
    sun_elev_deg=58.0, sun_azim_deg=20.0, sun_strength=5.2, sun_colour=(1.0, 0.93, 0.82), sun_angle_deg=4.0,
    sky_colour=(0.70, 0.76, 1.0), sky_strength=1.7, sky_left_gain=1.1,   # the sky is brighter toward picture-left (mirrored as a milky veil there)
    band=dict(strength=3.2, elev_deg=(-3.0, 2.6), colour=(1.0, 1.0, 0.97)),      # in the mirrored picture: where the band lies, degrees up-picture from centre
    exposure=0.0, view_transform="Standard", look="None",
    # backdrop: "scene" builds the tub in 3D (everything above). "plate" instead lays a photograph of the real,
    # fish-free tub (e.g. data/study/background_2160.png, the footage's temporal median) under the water so
    # that through the flat surface it fills the picture exactly; fish swim over it, lit by the same sun and sky.
    # The plate cannot hide a fish (no stems in front) and carries its own blur, mirror band and specks.
    backdrop="scene", plate_image="", plate_depth=0.275, plate_gain=1.0, water_mirror=True,
    plate_light=0.55,      # sun and sky are scaled by this over a plate: no tone curve follows to tame the whites
    # backdrop "matched": the footage's own tub rebuilt in 3D from its fish-free photograph (scene/matched.py)
    matched_dir="", matched_gain="gain.hdr", matched_glow=0.3, matched_grid_px=4, matched_relief_smooth=0.0, matched_strands=1300,
    matched_plant_top=0.03, matched_plant_clear=0.62, sky_side_azim_deg=20.0, sky_side_contrast=0.0,     # matched sky: brighter toward this bearing by this share
    matched_plant_gain=1.0, matched_sky_gain=None,      # None: as calibrated (calib.json in matched_dir), else 1
    # light for the matched tub, used unless given outright: soft, as the footage has no hard shadows
    matched_light=dict(sun_strength=1.6, sun_angle_deg=25.0, sky_strength=1.12, sky_colour=(1.0, 0.90, 0.94), sky_side_contrast=0.85,
                       focus_apparent=0.30, fstop=4.5),      # focus on the soil: the photograph's sharpest part stays sharp
    water_scatter=0.0, water_scatter_colour=(0.85, 0.95, 0.9),      # light scattered by the water, per metre
)


# ----------------------------------------------------------------------------------------------- small helpers

def _coll(name):
    c = bpy.data.collections.get(name)
    if c:
        for ob in list(c.objects):
            bpy.data.objects.remove(ob, do_unlink=True)
    else:
        c = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(c)
    return c


def _mesh_object(coll, name, verts, faces, smooth=True, colours=None, index=0):
    me = bpy.data.meshes.new(name)
    verts = np.asarray(verts, np.float32)
    faces = np.asarray(faces, np.int32)
    k = faces.shape[1]
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.ravel())
    me.loops.add(faces.size)
    me.loops.foreach_set("vertex_index", faces.ravel())
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", np.arange(0, faces.size, k, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(len(faces), k, np.int32))
    me.polygons.foreach_set("use_smooth", np.full(len(faces), smooth))
    me.update(calc_edges=True)
    me.validate()
    if colours is not None:                                   # per-vertex colour, read by the materials as "tint"
        attr = me.color_attributes.new("tint", "FLOAT_COLOR", "POINT")
        c = np.concatenate([np.asarray(colours, np.float32), np.ones((len(verts), 1), np.float32)], axis=1)
        attr.data.foreach_set("color", c.ravel())
    ob = bpy.data.objects.new(name, me)
    ob.pass_index = index
    coll.objects.link(ob)
    return ob


def _ico(sub):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=1.0)
    v = np.array([p.co[:] for p in bm.verts], np.float32)
    f = np.array([[q.index for q in face.verts] for face in bm.faces], np.int32)
    bm.free()
    return v, f


def _rot(rng, n):
    """n random rotation matrices."""
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    a, b, c, d = q.T
    return np.stack([np.stack([a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)], -1),
                     np.stack([2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)], -1),
                     np.stack([2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d], -1)], -2)


def _material(name, colour, rough=0.7, tint=0.0, noise_scale=0.0, noise_colour=None, noise_amount=0.0, bump=0.0,
              spec=0.3, translucent=0.0, emission=0.0, mottle=None):
    """A plain surface: colour (optionally varied by the mesh's per-vertex "tint" and by a noise), roughness, bump."""
    m = bpy.data.materials.get(name)
    if m:
        bpy.data.materials.remove(m)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Specular IOR Level"].default_value = spec
    col = nt.nodes.new("ShaderNodeRGB")
    col.outputs[0].default_value = (*colour, 1)
    sock = col.outputs[0]

    def mix(kind, fac, a, b):
        n = nt.nodes.new("ShaderNodeMix")
        n.data_type, n.blend_type = "RGBA", kind
        n.inputs[0].default_value = 1.0
        if isinstance(fac, float):
            n.inputs[0].default_value = fac
        else:
            nt.links.new(fac, n.inputs[0])
        for v, s in ((a, n.inputs[6]), (b, n.inputs[7])):
            if isinstance(v, bpy.types.NodeSocket):
                nt.links.new(v, s)
            else:
                s.default_value = (*v, 1)
        return n.outputs[2]

    if tint:
        att = nt.nodes.new("ShaderNodeAttribute")
        att.attribute_name = "tint"
        sock = mix("MULTIPLY", float(tint), sock, att.outputs["Color"])
    nz = None
    if noise_scale:
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = noise_scale
        nz.inputs["Detail"].default_value = 5.0
        nz.inputs["Roughness"].default_value = 0.6
        if noise_colour is not None:
            ramp = nt.nodes.new("ShaderNodeMapRange")
            ramp.inputs[1].default_value, ramp.inputs[2].default_value = 0.42, 0.62
            ramp.inputs[3].default_value, ramp.inputs[4].default_value = 0.0, noise_amount
            nt.links.new(nz.outputs[0], ramp.inputs[0])
            sock = mix("MIX", ramp.outputs[0], sock, noise_colour)
        if bump:
            bp = nt.nodes.new("ShaderNodeBump")
            bp.inputs["Strength"].default_value = bump
            bp.inputs["Distance"].default_value = 0.002
            nt.links.new(nz.outputs[0], bp.inputs["Height"])
            nt.links.new(bp.outputs[0], bsdf.inputs["Normal"])
    if mottle:                                                # broad patches of another colour: (scale, colour, amount)
        mz = nt.nodes.new("ShaderNodeTexNoise")
        mz.inputs["Scale"].default_value = mottle[0]
        mz.inputs["Detail"].default_value = 3.0
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs[1].default_value, mr.inputs[2].default_value = 0.40, 0.60
        mr.inputs[3].default_value, mr.inputs[4].default_value = 0.0, mottle[2]
        nt.links.new(mz.outputs[0], mr.inputs[0])
        sock = mix("MIX", mr.outputs[0], sock, mottle[1])
    nt.links.new(sock, bsdf.inputs["Base Color"])
    if translucent:
        bsdf.inputs["Subsurface Weight"].default_value = 0.0
        tr = nt.nodes.new("ShaderNodeBsdfTranslucent")
        nt.links.new(sock, tr.inputs["Color"])
        mx = nt.nodes.new("ShaderNodeMixShader")
        mx.inputs[0].default_value = translucent
        nt.links.new(bsdf.outputs[0], mx.inputs[1])
        nt.links.new(tr.outputs[0], mx.inputs[2])
        nt.links.new(mx.outputs[0], out.inputs["Surface"])
    if emission:
        bsdf.inputs["Emission Color"].default_value = (*colour, 1)
        bsdf.inputs["Emission Strength"].default_value = emission
    return m


def _tube(path, radius, sides=6):
    """Verts and quad faces of a tube along a polyline (n, 3); radius a number or (n,)."""
    path = np.asarray(path, float)
    n = len(path)
    radius = np.broadcast_to(np.asarray(radius, float), (n,))
    t = np.gradient(path, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    ref = np.where(np.abs(t[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
    a = np.cross(t, ref)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(t, a)
    ang = 2 * math.pi * np.arange(sides) / sides
    ring = (np.cos(ang)[None, :, None] * a[:, None] + np.sin(ang)[None, :, None] * b[:, None]) * radius[:, None, None]
    verts = (path[:, None] + ring).reshape(-1, 3)
    i = np.arange(n - 1)[:, None] * sides
    j = np.arange(sides)[None]
    j2 = (j + 1) % sides
    faces = np.stack([i + j, i + j2, i + sides + j2, i + sides + j], axis=-1).reshape(-1, 4)
    return verts, faces


def _join(parts):
    """Concatenate (verts, faces[, colours]) lists into one."""
    vs, fs, cs, off = [], [], [], 0
    mixed = len({p[1].shape[1] for p in parts}) > 1
    for p in parts:
        vs.append(p[0])
        f = p[1]
        if mixed and f.shape[1] == 4:                         # quads and triangles together: all triangles
            f = np.concatenate([f[:, :3], f[:, [0, 2, 3]]])
        fs.append(f + off)
        if len(p) > 2:
            cs.append(np.broadcast_to(p[2], (len(p[0]), 3)))
        off += len(p[0])
    return np.concatenate(vs), np.concatenate(fs), (np.concatenate(cs) if cs else None)


# ----------------------------------------------------------------------------------------------- the pieces

def tub(coll, P):
    """Open box: floor and four slightly sloping walls, corners rounded by subdivision."""
    (sx, sy), d, (cx, cy) = P["tub_size"], P["tub_depth"], P["tub_centre"]
    bm = bmesh.new()
    top = [bm.verts.new((cx + x * sx / 2 * 1.06, cy + y * sy / 2 * 1.06, 0.06)) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    bot = [bm.verts.new((cx + x * sx / 2, cy + y * sy / 2, -d)) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    bm.faces.new(bot[::-1])
    for i in range(4):
        bm.faces.new((top[i], top[(i + 1) % 4], bot[(i + 1) % 4], bot[i])[::-1])
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=3)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    for f in bm.faces:
        f.normal_flip()
    me = bpy.data.meshes.new("synth_tub")
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new("synth_tub", me)
    coll.objects.link(ob)
    sub = ob.modifiers.new("round", "SUBSURF")
    sub.levels = sub.render_levels = 2
    for p in me.polygons:
        p.use_smooth = True
    ob.visible_shadow = False            # its walls would throw a hard-edged shadow across the bowl; the footage is evenly lit
    ob.data.materials.append(_material("synth_tub", P["tub_colour"], rough=0.45, noise_scale=30.0,
                                       noise_colour=(0.06, 0.11, 0.03), noise_amount=0.75, spec=0.4))
    return ob


def pot(coll, P, rng):
    """The bowl as a surface of revolution: outside wall, broad rim, inside wall down to the soil."""
    R, w, zr, (px, py) = P["pot_radius"], P["pot_rim_width"], P["pot_rim_z"], P["pot_centre"]
    zf = -P["tub_depth"]
    zs = zr - P["pot_soil_drop"] - 0.012
    prof = [(R * 0.72, zf), (R * 0.90, zf + 0.5 * (zr - zf)), (R * 0.985, zr - 0.012), (R, zr - 0.004), (R - 0.002, zr),
            (R - w * 0.55, zr + 0.0005), (R - w * 0.9, zr - 0.002), (R - w, zr - 0.008), (R - w - 0.004, zs)]
    n = 96
    ang = 2 * math.pi * np.arange(n) / n
    verts = np.array([[px + r * math.cos(a), py + r * math.sin(a), z] for r, z in prof for a in ang])
    i = np.arange(len(prof) - 1)[:, None] * n
    j = np.arange(n)[None]
    faces = np.stack([i + j, i + (j + 1) % n, i + n + (j + 1) % n, i + n + j], -1).reshape(-1, 4)
    ob = _mesh_object(coll, "synth_pot", verts, faces)
    sub = ob.modifiers.new("smooth", "SUBSURF")
    sub.levels = sub.render_levels = 1
    ob.data.materials.append(_material("synth_pot", P["pot_colour"], rough=0.85, noise_scale=45.0,
                                       noise_colour=(0.16, 0.20, 0.05), noise_amount=P["pot_algae"], bump=0.4, spec=0.15))
    return ob


def soil(coll, P, rng):
    """Soil granules: thousands of lumpy little balls heaped inside the bowl, as one mesh."""
    R = P["pot_radius"] - P["pot_rim_width"] - 0.003
    (px, py), z0 = P["pot_centre"], P["pot_rim_z"] - P["pot_soil_drop"]
    n = P["soil_count"]
    r = R * np.sqrt(rng.uniform(0, 1, n))
    a = rng.uniform(0, 2 * math.pi, n)
    size = rng.uniform(*P["soil_size_mm"], n) * 0.5e-3
    lay = rng.uniform(0, 1, n)
    # the heap is not flat: a gentle unevenness, and it banks up a little against the wall
    lump = np.array([noise.noise((float(x) * 18, float(y) * 18, 3.3)) for x, y in zip(r * np.cos(a), r * np.sin(a))])
    cen = np.stack([px + r * np.cos(a), py + r * np.sin(a), z0 + 0.006 * lump + 0.004 * (r / R) ** 3 - lay * 0.004], 1)
    v0, f0 = _ico(1)
    rot = _rot(rng, n)
    scale = size[:, None, None] * rng.uniform(0.75, 1.25, (n, 1, 3))
    verts = (v0[None] * scale) @ rot.transpose(0, 2, 1) + cen[:, None]
    faces = f0[None] + (np.arange(n) * len(v0))[:, None, None]
    shade = rng.uniform(0.45, 1.7, (n, 1)) * np.array([[1.0, 1.0, 1.0]]) * rng.uniform(0.9, 1.1, (n, 3))
    grey = rng.uniform(0, 1, (n, 1)) < 0.06                      # a few paler, greyer grains
    shade = np.where(grey, shade * np.array([[1.7, 1.75, 1.7]]), shade)
    cols = np.repeat(shade, len(v0), axis=0)
    ob = _mesh_object(coll, "synth_soil", verts.reshape(-1, 3), faces.reshape(-1, 3), colours=cols)
    ob.data.materials.append(_material("synth_soil", P["soil_colour"], rough=0.9, tint=1.0, spec=0.2))
    # the bed under the grains, so no gap shows the tub
    disc_v = np.array([[px, py, z0 - 0.004]] + [[px + (R + 0.01) * math.cos(t), py + (R + 0.01) * math.sin(t), z0 - 0.004]
                                               for t in 2 * math.pi * np.arange(48) / 48])
    disc_f = np.array([[0, 1 + k, 1 + (k + 1) % 48] for k in range(48)])
    bed = _mesh_object(coll, "synth_soil_bed", disc_v, disc_f, smooth=False)
    bed.data.materials.append(_material("synth_soil_bed", tuple(0.6 * c for c in P["soil_colour"]), rough=1.0))
    return ob


def _lump(rng, sub, size, squash, rough, seed):
    v, f = _ico(sub)
    o = Vector((seed * 7.1, seed * 3.3, seed * 1.7))
    d = np.array([1 + rough * (noise.noise(Vector(p) * 1.3 + o) + 0.5 * noise.noise(Vector(p) * 3.1 + o)
                               + 0.22 * noise.noise(Vector(p) * 7.3 + o) + 0.10 * noise.noise(Vector(p) * 17.0 + o)) for p in v])
    v = v * d[:, None] * size * np.array([1, rng.uniform(0.7, 1.0), squash])
    return v @ _rot(rng, 1)[0].T, f


def rocks(coll, P, rng):
    """Porous yellow-green stones lying on the soil, and one shard of the pot's own clay."""
    R = P["pot_radius"] - P["pot_rim_width"] - 0.02
    (px, py), z0 = P["pot_centre"], P["pot_rim_z"] - P["pot_soil_drop"]
    parts = []
    placed = []
    tries = 0
    while len(placed) < P["rock_count"] and tries < 4000:
        tries += 1
        size = rng.uniform(*P["rock_size_mm"]) * 0.5e-3
        r, a = R * math.sqrt(rng.uniform(0, 1)), rng.uniform(0, 2 * math.pi)
        x, y = r * math.cos(a), r * math.sin(a)
        if math.hypot(x - P["lily_xy"][0], y - P["lily_xy"][1]) < 0.030:          # the lily's crown stays clear
            continue
        if any(math.hypot(x - q[0], y - q[1]) < 0.8 * (size + q[2]) for q in placed):
            continue
        placed.append((x, y, size))
        v, f = _lump(rng, 4, size, rng.uniform(0.5, 0.8), 0.42, len(placed))
        shade = rng.uniform(0.7, 1.35) * np.array([rng.uniform(0.9, 1.15), 1.0, rng.uniform(0.6, 1.3)])
        parts.append((v + np.array([px + x, py + y, z0 + size * 0.35]), f, shade))
    if not parts:
        return None
    v, f, c = _join(parts)
    ob = _mesh_object(coll, "synth_rocks", v, f, colours=c)
    ob.data.materials.append(_material("synth_rocks", P["rock_colour"], rough=0.95, tint=1.0, noise_scale=260.0,
                                       noise_colour=(0.10, 0.09, 0.03), noise_amount=0.85, bump=1.0, spec=0.1,
                                       mottle=(55.0, (0.13, 0.11, 0.04), 0.75)))
    v, f = _lump(rng, 2, 0.014, 0.25, 0.10, 99)
    sh = _mesh_object(coll, "synth_shard", v + np.array([px + 0.012, py + 0.022, z0 + 0.004]), f, smooth=False)
    sh.data.materials.append(_material("synth_shard", P["shard_colour"], rough=0.9, noise_scale=120.0,
                                       noise_colour=(0.9, 0.6, 0.4), noise_amount=0.4))
    return ob


def _bezier(p0, p1, p2, p3, n):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def lily(coll, P, rng):
    """A dwarf water lily: a crown on the soil, two young pads held under water, stems arching away to the surface
    (out of the picture), and a tuft of narrow leaves."""
    (px, py), z0 = P["pot_centre"], P["pot_rim_z"] - P["pot_soil_drop"]
    crown = np.array([px + P["lily_xy"][0], py + P["lily_xy"][1], z0 + 0.004])
    stems, cols = [], []
    sc = np.array(P["stem_colour"])

    def stem(end, bow, radius, colour):
        mid = (crown + end) / 2
        side = np.cross(end - crown, [0, 0, 1.0])
        side /= np.linalg.norm(side) + 1e-9
        p1 = crown + (mid - crown) * 0.5 + side * bow + np.array([0, 0, 0.02])
        p2 = mid + (end - mid) * 0.4 + side * bow * 0.6 + np.array([0, 0, 0.03])
        path = _bezier(crown, p1, p2, end, 40)
        rad = radius * np.linspace(1.15, 0.85, 40)
        v, f = _tube(path, rad, 8)
        stems.append((v, f, colour))

    # up-picture: bright yellow stems fanning out, rising gently, leaving past the top edge
    n_up = P["stem_count_up"]
    for k, a in enumerate(np.radians(np.linspace(28, 128, n_up) + rng.uniform(-6, 6, n_up))):
        length = rng.uniform(0.17, 0.24)
        end = crown + np.array([length * math.cos(a), length * math.sin(a), rng.uniform(0.10, 0.19)])
        stem(end, rng.uniform(-0.03, 0.03), P["stem_radius_mm"] * 1e-3 * rng.uniform(0.85, 1.2), sc * rng.uniform(0.8, 1.25))
    # down-picture: stems that climb steeply toward the camera, so they look thicker and softer as they go
    for a in np.radians(np.linspace(238, 275, P["stem_count_down"]) + rng.uniform(-5, 5, P["stem_count_down"])):
        length = rng.uniform(0.13, 0.17)
        end = crown + np.array([length * math.cos(a), length * math.sin(a), rng.uniform(0.20, 0.245)])
        stem(end, rng.uniform(-0.015, 0.015), P["stem_radius_mm"] * 1e-3, sc * np.array([0.55, 0.62, 0.5]))
    # one long thin reddish runner across the upper left, as in the footage
    stem(crown + np.array([-0.13, 0.085, 0.09]), 0.02, 0.0009, np.array([0.45, 0.22, 0.05]))
    v, f, c = _join(stems)
    ob = _mesh_object(coll, "synth_lily_stems", v, f, colours=c)
    ob.data.materials.append(_material("synth_lily_stems", (1, 1, 1), rough=0.45, tint=1.0, translucent=0.25))

    # pads: discs with a notch, slightly cupped, on short stalks
    pads = []
    for k, (dx, dy, dz, turn) in enumerate(((-0.022, -0.008, 0.030, 0.3), (-0.004, -0.045, 0.022, 1.9))):
        r = rng.uniform(*P["pad_radius_mm"]) * 1e-3
        nseg, nring = 40, 5
        gap = 0.38
        ang = turn + np.linspace(gap / 2, 2 * math.pi - gap / 2, nseg)
        rr = np.linspace(0.04, 1, nring)
        pv = np.array([[r * q * math.cos(a), r * q * math.sin(a), 0.10 * r * q * q + 0.03 * r * math.sin(5 * a) * q]
                       for q in rr for a in ang])
        i = np.arange(nring - 1)[:, None] * nseg
        j = np.arange(nseg - 1)[None]
        pf = np.stack([i + j, i + j + 1, i + nseg + j + 1, i + nseg + j], -1).reshape(-1, 4)
        centre = crown + np.array([dx, dy, dz])
        tiltv = np.array([[1, 0, 0], [0, math.cos(0.25), -math.sin(0.25)], [0, math.sin(0.25), math.cos(0.25)]])
        shade = np.array([1.0, 1.0, 1.0]) * (1.0 if k == 0 else 0.62)
        pads.append((pv @ tiltv.T + centre, pf, shade))
        sv, sf = _tube(_bezier(crown, crown + [dx * 0.2, dy * 0.2, dz * 0.7], centre - [dx * 0.2, dy * 0.2, 0.004], centre, 12), 0.0009, 6)
        pads.append((sv, sf, np.array([0.8, 1.0, 0.6])))
    v, f, c = _join(pads)
    pad = _mesh_object(coll, "synth_lily_pads", v, f, colours=c)
    pad.data.materials.append(_material("synth_lily_pads", P["pad_colour"], rough=0.5, tint=1.0, noise_scale=90.0,
                                        noise_colour=(0.30, 0.42, 0.10), noise_amount=0.5, translucent=0.35))
    # narrow leaves round the crown
    blades = []
    for _ in range(12):
        a, length = rng.uniform(0, 2 * math.pi), rng.uniform(0.02, 0.05)
        end = crown + np.array([length * math.cos(a), length * math.sin(a), rng.uniform(0.01, 0.035)])
        bv, bf = _tube(_bezier(crown, crown + (end - crown) * 0.3 + [0, 0, 0.012], end - [0, 0, 0.004], end, 10),
                       0.0006 * np.linspace(1, 0.3, 10), 4)
        blades.append((bv, bf, np.array([0.3, 0.5, 0.15]) * rng.uniform(0.5, 1.2)))
    cv, cf = _lump(rng, 2, 0.010, 0.6, 0.2, 5)
    blades.append((cv + crown, cf, np.array([0.25, 0.3, 0.12])))
    v, f, c = _join(blades)
    tuft = _mesh_object(coll, "synth_lily_tuft", v, f, colours=c)
    tuft.data.materials.append(_material("synth_lily_tuft", (0.35, 0.45, 0.12), rough=0.6, tint=1.0))
    return ob


def moss(coll, P, rng):
    """Feathery water plants: wandering strands, each set with short needle leaves, as one mesh of ribbons."""
    parts = []
    base = np.array(P["moss_colour"])
    for (cx, cy, hx, hy, ztop, zbot, count) in P["moss_patches"]:
        for _ in range(count):
            n = int(rng.integers(25, 70))
            step = 0.0022
            p = np.array([cx + rng.normal(0, hx * 0.6), cy + rng.uniform(-hy, hy), rng.uniform(zbot, ztop)])
            d = rng.normal(size=3)
            d[2] *= 0.5
            d /= np.linalg.norm(d)
            path = []
            for _k in range(n):
                path.append(p.copy())
                d += rng.normal(0, 0.28, 3)
                d[2] += 0.02 + (0.2 if p[2] < zbot else 0) - (0.3 if p[2] > ztop else 0)
                d /= np.linalg.norm(d)
                p = p + d * step
            path = np.array(path)
            shade = base * rng.uniform(0.55, 1.6) * np.array([rng.uniform(0.8, 1.3), 1.0, rng.uniform(0.5, 1.5)])
            v, f = _tube(path, 0.00022, 3)
            parts.append((v, np.concatenate([f[:, :3], f[:, [0, 2, 3]]]), shade))
            # needles: thin triangles standing off the strand in whorls
            m = len(path) * 6
            at = np.repeat(path, 6, axis=0) + rng.normal(0, 0.0002, (m, 3))
            out = rng.normal(size=(m, 3))
            out /= np.linalg.norm(out, axis=1, keepdims=True)
            ln = rng.uniform(0.0015, 0.0034, (m, 1))
            side = np.cross(out, rng.normal(size=(m, 3)))
            side /= np.linalg.norm(side, axis=1, keepdims=True)
            tri = np.stack([at - side * 0.00022, at + side * 0.00022, at + out * ln], axis=1).reshape(-1, 3)
            parts.append((tri, np.arange(m * 3).reshape(-1, 3), shade * rng.uniform(0.8, 1.3)))
    if not parts:                                              # a tub with no feathery plants
        return None
    v, f, c = _join(parts)
    ob = _mesh_object(coll, "synth_moss", v, f, smooth=False, colours=c)
    ob.data.materials.append(_material("synth_moss", (1, 1, 1), rough=0.6, tint=1.0, translucent=0.4))
    return ob


def hoop(coll, P):
    h = P["hoop"]
    ang = np.linspace(0, 2 * math.pi, 200)
    path = np.stack([h["centre"][0] + h["radius"] * np.cos(ang), h["centre"][1] + h["radius"] * np.sin(ang),
                     np.full_like(ang, h["z"]) + 0.012 * np.sin(ang * 2)], 1)
    v, f = _tube(path, h["thick_mm"] * 0.5e-3, 8)
    ob = _mesh_object(coll, "synth_hoop", v, f)
    ob.data.materials.append(_material("synth_hoop", h["colour"], rough=0.5))
    return ob


def foreground(coll, P):
    """Something blue just under the lens along the bottom of the picture, far out of focus."""
    fg = P["foreground"]
    y = fg["y_edge"]
    xs = np.linspace(-0.08, 0.08, 30)
    edge = y + 0.0015 * np.sin(xs * 180) + 0.001 * np.sin(xs * 410 + 1)
    v = np.concatenate([np.stack([xs, edge, np.full_like(xs, fg["z"])], 1), np.stack([xs, edge - 0.05, np.full_like(xs, fg["z"])], 1)])
    f = np.array([[k, k + 1, 30 + k + 1, 30 + k] for k in range(29)])
    ob = _mesh_object(coll, "synth_foreground", v, f)
    ob.visible_shadow = False
    ob.visible_glossy = False            # or its mirror image in the water is a hard-edged dark rectangle
    ob.data.materials.append(_material("synth_foreground", fg["colour"], rough=0.6))
    return ob


def specks(coll, P, rng):
    """Bits drifting in the water: tiny pale grains through the whole depth."""
    s = P["specks"]
    (sx, sy), d = P["tub_size"], P["tub_depth"]
    n = s["count"]
    cen = np.stack([rng.uniform(-sx / 2, sx / 2, n) * 0.9, rng.uniform(-sy / 2, sy / 2, n) * 0.9,
                    -d * rng.uniform(0.0, 0.9, n) ** 1.3 - 0.002], 1)
    size = rng.uniform(*s["size_mm"], n) ** 1.0 * 0.5e-3
    v0, f0 = _ico(1)
    verts = v0[None] * size[:, None, None] + cen[:, None]
    faces = f0[None] + (np.arange(n) * len(v0))[:, None, None]
    ob = _mesh_object(coll, "synth_specks", verts.reshape(-1, 3), faces.reshape(-1, 3), index=IDX_IGNORE)
    ob.data.materials.append(_material("synth_specks", s["colour"], rough=0.5, translucent=0.3))
    ob.visible_shadow = False
    return ob


def water(coll, P):
    """The surface: a fine flat grid at z = 0 over the whole tub. Its heights are set every frame by the renderer
    (render.py, from water.height), so nothing here moves by itself.

    To the camera it is clear water: it mirrors the sky faintly and bends the view of everything below. To the
    lamps it is no obstacle: light passes straight down (no caustics are computed; the footage shows none).
    Colour lost along the path through the water is applied on the way out, from the length of the path below.
    """
    (sx, sy), (cx, cy) = P["tub_size"], P["tub_centre"]
    cell = P["surface_cell_mm"] * 1e-3
    nx, ny = int(sx * 1.08 / cell) + 1, int(sy * 1.08 / cell) + 1
    xs = cx + np.linspace(-sx * 0.54, sx * 0.54, nx)
    ys = cy + np.linspace(-sy * 0.54, sy * 0.54, ny)
    X, Y = np.meshgrid(xs, ys)
    verts = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1)
    i, j = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1))
    a = (j * nx + i).ravel()
    faces = np.stack([a, a + 1, a + nx + 1, a + nx], 1)
    ob = _mesh_object(coll, "synth_water", verts, faces, index=IDX_WATER)
    ob.visible_shadow = False
    m = bpy.data.materials.new("synth_water")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    glass = nt.nodes.new("ShaderNodeBsdfGlass" if P.get("water_mirror", True) else "ShaderNodeBsdfRefraction")
    glass.inputs["IOR"].default_value = 1.333
    glass.inputs["Roughness"].default_value = 0.0
    glass.inputs["Color"].default_value = (1, 1, 1, 1)
    clear = nt.nodes.new("ShaderNodeBsdfTransparent")
    lp = nt.nodes.new("ShaderNodeLightPath")
    mx = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mx.inputs[0])
    nt.links.new(glass.outputs[0], mx.inputs[1])
    nt.links.new(clear.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs["Surface"])
    ob.data.materials.append(m)
    ob["synth_grid"] = [nx, ny]
    return ob


def water_body(coll, P):
    """The water itself, as a box of absorbing medium under the surface: greener and dimmer with depth."""
    (sx, sy), d, (cx, cy) = P["tub_size"], P["tub_depth"], P["tub_centre"]
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((cx + v.co.x * sx * 1.2, cy + v.co.y * sy * 1.2, -0.0005 + (v.co.z - 0.5) * (d + 0.01)))
    me = bpy.data.meshes.new("synth_water_body")
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new("synth_water_body", me)
    ob.pass_index = IDX_IGNORE
    coll.objects.link(ob)
    m = bpy.data.materials.new("synth_water_body")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    ab = nt.nodes.new("ShaderNodeVolumeAbsorption")
    ab.inputs["Color"].default_value = (*P["water_tint"], 1)
    ab.inputs["Density"].default_value = P["water_density"]
    vol = ab.outputs[0]
    if P.get("water_scatter", 0) > 0:
        sc = nt.nodes.new("ShaderNodeVolumeScatter")
        sc.inputs["Color"].default_value = (*P["water_scatter_colour"], 1)
        sc.inputs["Density"].default_value = P["water_scatter"]
        sc.inputs["Anisotropy"].default_value = 0.6
        add = nt.nodes.new("ShaderNodeAddShader")
        nt.links.new(vol, add.inputs[0])
        nt.links.new(sc.outputs[0], add.inputs[1])
        vol = add.outputs[0]
    nt.links.new(vol, out.inputs["Volume"])
    ob.data.materials.append(m)
    ob.visible_shadow = False
    return ob


def plate(coll, P):
    """A photograph of the empty tub, under the water, shaped so that each of its pixels is seen at its own place
    in the picture: the sight line through every picture point is bent at the (flat) surface and followed down to
    the plate's depth, and the photograph's matching point is pinned there."""
    w, h = P["resolution"]
    f = (w / 2) / math.tan(math.radians(P["hfov_deg"]) / 2)
    cx, cy, ch = P["cam_xy"][0], P["cam_xy"][1], P["cam_height"]
    nu, nv = 97, 55
    us, vs = np.linspace(-0.03, 1.03, nu), np.linspace(-0.03, 1.03, nv)
    U, V = np.meshgrid(us, vs)
    d = np.stack([(U - 0.5) * w / f, (0.5 - V) * h / f, -np.ones_like(U)], -1)      # camera looks straight down, picture-up = +Y
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    hit = np.stack([cx + d[..., 0] * ch / -d[..., 2], cy + d[..., 1] * ch / -d[..., 2]], -1)
    sin_t = np.hypot(d[..., 0], d[..., 1]) / 1.333
    tan_t = sin_t / np.sqrt(1 - sin_t ** 2)
    horiz = d[..., :2] / (np.hypot(d[..., 0], d[..., 1])[..., None] + 1e-12)
    xy = hit + horiz * (tan_t * P["plate_depth"])[..., None]
    verts = np.concatenate([xy.reshape(-1, 2), np.full((nu * nv, 1), -P["plate_depth"])], 1)
    i, j = np.meshgrid(np.arange(nu - 1), np.arange(nv - 1))
    a = (j * nu + i).ravel()
    faces = np.stack([a, a + nu, a + nu + 1, a + 1], 1)
    ob = _mesh_object(coll, "synth_plate", verts, faces)
    uv = ob.data.uv_layers.new(name="plate")
    loops = np.empty(len(ob.data.loops), np.int32)
    ob.data.loops.foreach_get("vertex_index", loops)
    uvs = np.stack([U.ravel()[loops], 1 - V.ravel()[loops]], 1)
    uv.data.foreach_set("uv", uvs.ravel().astype(np.float32))
    m = bpy.data.materials.new("synth_plate")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(P["plate_image"])
    tex.image.pack()                                          # the .blend travels to the render server without the file
    tex.extension = "EXTEND"
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = P["plate_gain"]
    nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs[0], nt.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    ob.data.materials.append(m)
    ob.visible_shadow = False
    return ob


def lights(coll, P):
    sun_d = bpy.data.lights.new("synth_sun", "SUN")
    sun_d.energy, sun_d.color, sun_d.angle = P["sun_strength"], P["sun_colour"], math.radians(P["sun_angle_deg"])
    sun = bpy.data.objects.new("synth_sun", sun_d)
    coll.objects.link(sun)
    sun.visible_glossy = False                                # its mirror image in the water would be a white disc; the footage has none
    el, az = math.radians(P["sun_elev_deg"]), math.radians(P["sun_azim_deg"])
    to_sun = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    sun.rotation_euler = to_sun.to_track_quat("Z", "Y").to_euler()

    # the sky: a plain blue-white dome, darker straight overhead where the phone and its holder are, with a bright
    # band placed where the surface will mirror it across the picture
    w = bpy.data.worlds.get("synth_world") or bpy.data.worlds.new("synth_world")
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    geo = nt.nodes.new("ShaderNodeTexCoord")                             # "Generated": the direction looked along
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

    def ramp(x, lo, hi):
        n = nt.nodes.new("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP"
        n.inputs[1].default_value, n.inputs[2].default_value = lo, hi
        nt.links.new(x, n.inputs[0])
        return n.outputs[0]

    up, yy = sep.outputs["Z"], sep.outputs["Y"]
    # how far up-picture of straight overhead a mirrored sight line points, in degrees
    elev = math_("MULTIPLY", math_("ARCTAN2", yy, up), 180 / math.pi)
    lo, hi = P["band"]["elev_deg"]
    mid, half = (lo + hi) / 2, max((hi - lo) / 2, 0.1)
    soft = ramp(math_("SUBTRACT", 1.0, math_("DIVIDE", math_("ABSOLUTE", math_("SUBTRACT", elev, mid)), half), clamp=True), 0.0, 1.0)
    soft = math_("MULTIPLY", soft, ramp(up, 0.5, 0.8))                    # only overhead, not round the horizon
    # the phone overhead: dark within about 12 degrees of straight up
    overhead = ramp(up, 0.955, 0.99)
    sky = nt.nodes.new("ShaderNodeBackground")
    sky.inputs["Color"].default_value = (*P["sky_colour"], 1)
    left = math_("ADD", 1.0, math_("MULTIPLY", ramp(math_("MULTIPLY", sep.outputs["X"], -1.0), 0.0, 0.35), P["sky_left_gain"]))
    nt.links.new(math_("MULTIPLY", math_("MULTIPLY", P["sky_strength"], left), math_("SUBTRACT", 1.0, math_("MULTIPLY", overhead, 0.85))), sky.inputs["Strength"])
    band = nt.nodes.new("ShaderNodeBackground")
    band.inputs["Color"].default_value = (*P["band"]["colour"], 1)
    nt.links.new(math_("MULTIPLY", soft, P["band"]["strength"]), band.inputs["Strength"])
    add = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(sky.outputs[0], add.inputs[0])
    nt.links.new(band.outputs[0], add.inputs[1])
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(add.outputs[0], out.inputs["Surface"])
    bpy.context.scene.world = w
    return sun


def camera(coll, P):
    cd = bpy.data.cameras.new("synth_camera")
    cd.sensor_fit, cd.sensor_width = "HORIZONTAL", P["sensor_mm"]
    cd.lens = P["sensor_mm"] / 2 / math.tan(math.radians(P["hfov_deg"]) / 2)
    cd.clip_start, cd.clip_end = 0.005, 5.0
    cd.dof.use_dof, cd.dof.focus_distance, cd.dof.aperture_fstop = True, P["focus_apparent"], P["fstop"]
    cam = bpy.data.objects.new("synth_camera", cd)
    coll.objects.link(cam)
    cam.location = (P["cam_xy"][0], P["cam_xy"][1], P["cam_height"])
    cam.rotation_mode = "XYZ"
    cam.rotation_euler = (math.radians(P["cam_tilt_deg"][0]), math.radians(P["cam_tilt_deg"][1]), math.radians(P["cam_roll_deg"]))
    bpy.context.scene.camera = cam
    return cam


def camera_numbers(cam, P):
    """What the label writer needs to know about the camera (see water.project)."""
    w, h = P["resolution"]
    R = np.array(cam.matrix_world.to_3x3())
    return {"pos": [float(v) for v in cam.matrix_world.translation], "R": R.tolist(),
            "f_px": float(cam.data.lens / cam.data.sensor_width * w), "cx": w / 2, "cy": h / 2, "width": w, "height": h}


def build(params=None):
    """Make the whole setting in the current scene. Returns the parameters used and the camera's numbers."""
    P = dict(PARAMS)
    P.update(params or {})
    rng = np.random.default_rng(P["seed"])
    sc = bpy.context.scene
    coll = _coll("synth_set")
    if P["backdrop"] == "plate":
        if not P["plate_image"]:
            raise ValueError("backdrop 'plate' needs plate_image")
        P["water_mirror"] = False                             # the photograph already holds the surface's reflections
        P["sun_strength"] *= P["plate_light"]
        P["sky_strength"] *= P["plate_light"]
        P["band"] = dict(P["band"], strength=0.0)
        plate(coll, P)
        surface = water(coll, P)
    elif P["backdrop"] == "matched":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import matched as matched_tub
        for k, v in P["matched_light"].items():
            if k not in (params or {}):
                P[k] = v
        P["band"] = dict(P["band"], strength=0.0)
        matched = matched_tub.build(types.SimpleNamespace(_mesh_object=_mesh_object), coll, P, rng)
        specks(coll, P, rng)
        surface = water(coll, P)
        water_body(coll, P)
    else:
        tub(coll, P)
        pot(coll, P, rng)
        soil(coll, P, rng)
        rocks(coll, P, rng)
        lily(coll, P, rng)
        moss(coll, P, rng)
        hoop(coll, P)
        foreground(coll, P)
        specks(coll, P, rng)
        surface = water(coll, P)
        water_body(coll, P)
    lights(coll, P)
    if P["backdrop"] == "matched":
        matched_tub.sky(P, matched, P["matched_dir"])
    cam = camera(coll, P)
    sc.render.resolution_x, sc.render.resolution_y = P["resolution"]
    sc.render.resolution_percentage = 100
    sc.render.fps, sc.render.fps_base = (30000, 1001.0) if abs(P["fps"] - 29.97) < 0.01 else (int(round(P["fps"])), 1.0)
    sc.unit_settings.scale_length = 1.0
    sc.view_settings.view_transform = P["view_transform"]
    try:
        sc.view_settings.look = P["look"]
    except TypeError:
        pass
    sc.view_settings.exposure = P["exposure"]
    bpy.context.view_layer.update()
    return {"params": P, "camera": camera_numbers(cam, P), "collection": coll, "water": surface, "camera_object": cam}
