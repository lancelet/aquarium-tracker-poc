"""The matching model: one photographed fish, frozen and caged, for fitting appearance.

The parametric fish of build_medaka.py can only be what its sliders allow, and takes a rebuild to change. To lay
ours exactly over one photograph, a fish already built and posed by match_wild.py is frozen here:

    * its skin, eyes, teeth, gills and organs are copied as plain meshes in the pose they hold: no skeleton, no
      modifiers of the build. Every attribute the materials read (s, theta, fin, fin_level, ray_u, ...) is kept.
    * the separate scales object is left out. On this model scales are a layer of the skin's material, so that
      where each lies and how it tilts can be set; see the notes in match_wild.py.
    * each part gets a cage (a Blender lattice): the body one that carries everything, and each fin, each eye and
      each organ one of its own on top. Fins stay joined to the skin: a fin's cage moves only the fin's points,
      fading in over the first part of the fin's height.

Moving a cage's points in the picture's plane moves the picture by the same amount, so cages are solved from the
photograph, not searched for. Depth (across the fish) is not seen in a side view: cages leave it alone.

In Blender, with a fish built by match_wild.build(name):
    model = runpy.run_path("blender/match_model.py")
    model["freeze"]("male_gold")            # -> collection "model male_gold"
"""

import bpy
import numpy as np
from mathutils import Matrix, Vector

# cage of each part: points along the fish, across it (depth: left alone), and up
CAGES = {"body": (16, 2, 7), "caudal": (5, 2, 7), "dorsal": (5, 2, 4), "anal": (7, 2, 4),
         "pectoral_L": (4, 2, 4), "pectoral_R": (4, 2, 4), "pelvic_L": (3, 2, 3), "pelvic_R": (3, 2, 3)}
FIN_ID = {"caudal": 1, "dorsal": 2, "anal": 3, "pectoral_L": 4, "pectoral_R": 5, "pelvic_L": 6, "pelvic_R": 7}
SMALL = (3, 2, 3)                          # cage of an eye or an organ
ROOT_FADE = 0.12                           # a fin's cage takes hold over this share of the fin's height


def models():
    return bpy.app.driver_namespace.setdefault("match_models", {})


def values(mesh, name, kind=float):
    a = mesh.attributes.get(name)
    if a is None:
        return None
    out = np.empty(len(a.data), np.float32 if kind is float else np.int32)
    a.data.foreach_get("value", out)
    return out


def cage(name, coll, lo, hi, points, pad=0.06):
    """A lattice that boxes lo..hi (world), a little larger; its points at rest change nothing."""
    lat = bpy.data.lattices.new(name)
    lat.points_u, lat.points_v, lat.points_w = points
    for axis in ("u", "v", "w"):
        setattr(lat, f"interpolation_type_{axis}", "KEY_BSPLINE")
    ob = bpy.data.objects.new(name, lat)
    coll.objects.link(ob)
    lo, hi = Vector(lo), Vector(hi)
    size = hi - lo
    rest = np.array([p.co for p in lat.points])
    span = np.maximum(rest.max(axis=0) - rest.min(axis=0), 1e-9)          # the lattice's own extent, in its own units
    ob.location = (lo + hi) / 2
    ob.scale = Vector([max(size[i], 1e-5) * (1 + 2 * pad) / span[i] for i in range(3)])
    ob.hide_render = True
    return ob


def held(ob, cage_ob, group=None):
    m = ob.modifiers.new(cage_ob.name, "LATTICE")
    m.object = cage_ob
    if group:
        m.vertex_group = group
    return m


def freeze(name, source=None, relief=True):
    """Freeze the fish match_wild built for `name`, as it is posed now, into collection 'model <name>'."""
    ns = bpy.app.driver_namespace
    fish = source or ns["match_fish"][name]
    old = bpy.data.collections.get("model " + name)
    if old:
        for ob in list(old.all_objects):
            bpy.data.objects.remove(ob)
        bpy.data.collections.remove(old)
    coll = bpy.data.collections.new("model " + name)
    bpy.context.scene.collection.children.link(coll)
    body_src = fish["body"]
    surface = body_src.modifiers.get("Surface detail")
    was = surface.show_viewport if surface else None
    if surface:
        surface.show_viewport = relief
    hidden = fish["coll"].hide_viewport                # a hidden collection is not evaluated: its copies would be the bare cage
    fish["coll"].hide_viewport = False
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    parts, cages = {}, {}
    try:
        for src in fish["coll"].all_objects:
            if src.type != "MESH" or "scale" in src.name.lower():
                continue
            ev = src.evaluated_get(dg)
            mesh = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
            mesh.name = f"model_{name}_{src.name.split('_')[-1] if src is not body_src else 'body'}"
            ob = bpy.data.objects.new(mesh.name, mesh)
            coll.objects.link(ob)
            ob.matrix_world = ev.matrix_world.copy()
            parts["body" if src is body_src else src.name] = ob
    finally:
        if surface:
            surface.show_viewport = was
        fish["coll"].hide_viewport = hidden
    body = parts["body"]
    mesh = body.data
    world = np.array(body.matrix_world)
    co = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
    fin = values(mesh, "fin", int)
    if fin is None:
        fin = np.rint(values(mesh, "fin")).astype(np.int32)
    level = values(mesh, "fin_level")
    # the body's cage carries the whole fish, fins and insides included
    cages["body"] = cage(f"cage_{name}_body", coll, co.min(axis=0), co.max(axis=0), CAGES["body"])
    for fin_name, i in FIN_ID.items():
        sel = np.where(fin == i)[0]
        if not len(sel):
            continue
        group = body.vertex_groups.new(name="cage " + fin_name)
        weight = np.clip(level[sel] / ROOT_FADE, 0.0, 1.0)
        weight = weight * weight * (3 - 2 * weight)
        for w in np.unique(np.round(weight, 2)):
            if w > 0:
                group.add([int(v) for v in sel[np.round(weight, 2) == w]], float(w), "REPLACE")
        cages[fin_name] = cage(f"cage_{name}_{fin_name}", coll, co[sel].min(axis=0), co[sel].max(axis=0), CAGES[fin_name])
        held(body, cages[fin_name], group.name)
    held(body, cages["body"])
    for key, ob in parts.items():
        if ob is body:
            continue
        pts = np.array([ob.matrix_world @ v.co for v in ob.data.vertices]) if len(ob.data.vertices) < 20000 else None
        if pts is None:
            raw = np.empty(len(ob.data.vertices) * 3, np.float32)
            ob.data.vertices.foreach_get("co", raw)
            m = np.array(ob.matrix_world)
            pts = raw.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
        cages[key] = cage(f"cage_{name}_{key.split('_', 2)[-1]}", coll, pts.min(axis=0), pts.max(axis=0), SMALL)
        held(ob, cages[key])
        held(ob, cages["body"])
    rig = fish["rig"]
    head = rig.matrix_world @ rig.pose.bones["head"].matrix @ rig.data.bones["head"].matrix_local.inverted()
    model = dict(name=name, coll=coll, parts=parts, cages=cages, body=body, head=head.copy())
    models()[name] = model
    return model


def view(name):
    """Target, direction and span of the side view, as match_wild's: fixed when the model was frozen."""
    head = models()[name]["head"]
    return head @ Vector((-0.021, 0, 0)), (head.to_3x3() @ Vector((0, 1, 0))).normalized()


def moved(name, part, shifts):
    """Set a cage: shifts[i][k] = (along, up) in metres for the cage's point i along and k up, both layers of depth
    alike. Along is toward the tail in the picture (the fish's own -X), up is +Z."""
    ob = models()[name]["cages"][part]
    lat = ob.data
    nu, nv, nw = lat.points_u, lat.points_v, lat.points_w
    for w in range(nw):
        for v in range(nv):
            for u in range(nu):
                p = lat.points[u + nu * (v + nv * w)]
                dx, dz = shifts[u][w]
                p.co_deform = Vector(p.co) + Vector((-dx / ob.scale.x, 0.0, dz / ob.scale.z))     # p.co: where the point rests
    lat.update_tag()


# ---------------------------------------------------------------- solving cages from the photograph's outline

import json
import os

SHOT = (420, 0.056)                      # picture size and span of the flat renders, as match_wild.shot


def shot(name):
    """The model as a flat shape, with the part each pixel belongs to (0 body, then FIN_ID): as match_wild.shot."""
    ns, scene = bpy.app.driver_namespace, bpy.context.scene
    W, model = ns["match"], models()[name]
    flat = bpy.data.materials["match_parts"]
    colls = [c for c in bpy.data.collections if c.name in ("medaka", "medaka_male") or c.name.startswith(("match ", "model "))]
    hidden = {c.name: c.hide_render for c in colls}
    rest = [(o, o.hide_render) for o in model["coll"].all_objects if o.type == "MESH" and o is not model["body"]]
    layer, r, look = bpy.context.view_layer, scene.render, scene.view_settings
    was = (layer.material_override, r.film_transparent, r.image_settings.color_mode, look.view_transform, look.look)
    try:
        for c in colls:
            c.hide_render = c is not model["coll"]
        for o, _ in rest:
            o.hide_render = True
        layer.material_override, r.film_transparent, r.image_settings.color_mode = flat, True, "RGBA"
        look.view_transform, look.look = "Raw", "None"
        layer.update()
        target, direction = view(name)
        ns["closeup"]("match_flat", target, direction, span=SHOT[1], samples=1, size=SHOT[0])
    finally:
        layer.material_override, r.film_transparent, r.image_settings.color_mode, look.view_transform, look.look = was
        for c in colls:
            c.hide_render = hidden[c.name]
        for o, h in rest:
            o.hide_render = h
    at = os.path.join(os.path.dirname(W["OUT"]), "dbg", "match_flat.png")
    mask = W["pixels_of"](at, 3) > 0.5
    return mask, np.where(mask, np.rint(W["pixels_of"](at, 0) * 8), 0).astype(np.int8)


def grown(mask, n):
    out = mask.copy()
    for _ in range(n):
        out[1:] |= out[:-1].copy(); out[:-1] |= out[1:].copy(); out[:, 1:] |= out[:, :-1].copy(); out[:, :-1] |= out[:, 1:].copy()
    return out


def edges(mask):
    """Top and bottom row of a shape in each column (nan where it has none)."""
    has = mask.any(axis=0)
    top = np.where(has, mask.argmax(axis=0), np.nan)
    bottom = np.where(has, mask.shape[0] - 1 - mask[::-1].argmax(axis=0), np.nan)
    return top, bottom


def solve_body(name, rounds=5, gain=1.0, say=print):
    """The body's cage from the outline: column by column of the cage, how far the photograph's back line and belly
    line lie from ours, and the cage's points moved by that. Columns where a fin covers the line are passed over and
    filled from their neighbours. Starts from where match_wild laid the fish (<name>_fins.json).
    Writes <name>_cage_body.json and <name>_cage_body.png (photograph red, ours green, shared yellow)."""
    ns = bpy.app.driver_namespace
    W, model = ns["match"], models()[name]
    fitted = json.load(open(os.path.join(W["OUT"], name + "_fins.json")))
    placing = tuple(fitted["placing"])
    want = W["target"](name)
    nu, nv, nw = CAGES["body"]
    shifts = np.zeros((nu, nw, 2))
    moved(name, "body", shifts.tolist())                            # the frame is that of the fish at rest
    mask, ids = shot(name)
    frame = W["frame_of"](mask)
    px = SHOT[1] / SHOT[0] * abs(frame[1]) / placing[1]             # metres to one pixel of the common frame
    record = []
    for n in range(rounds + 1):
        moved(name, "body", shifts.tolist())
        mask, ids = shot(name)
        ours = W["moved"](W["laid"](mask, *frame), *placing)
        part = W["moved"](W["laid"](ids, *frame), *placing)
        share = W["shared"](want, ours)
        body = ours & (part == 0)
        fins = grown(ours & (part > 0) & (part != 4) & (part != 5), 5)          # pectorals lie on the body: not in the way
        ours_top, ours_bottom = edges(body)
        photo_top, photo_bottom = edges(want & ~fins)
        all_top, all_bottom = edges(ours)
        cols = np.where(ours.any(axis=0))[0]
        left, right, length = cols[0], cols[-1], cols[-1] - cols[0]
        rows = np.where(ours.any(axis=1))[0]
        high, low = rows[0], rows[-1]
        pad = 0.06
        # is the back line (belly line) of ours free of fin in this column? a fin above it hides the photograph's too
        free_top = np.array([np.isfinite(ours_top[x]) and not fins[:int(ours_top[x]) + 1, x].any() for x in range(ours.shape[1])])
        free_bottom = np.array([np.isfinite(ours_bottom[x]) and not fins[int(ours_bottom[x]):, x].any() for x in range(ours.shape[1])])
        gap_top = np.where(free_top, ours_top - photo_top, np.nan)             # pixels ours lies below the photograph's
        gap_bottom = np.where(free_bottom, ours_bottom - photo_bottom, np.nan)
        err = float(np.nanmean(np.abs(np.concatenate([gap_top[left:right], gap_bottom[left:right]]))))
        record.append(dict(round=n, shared=round(share, 4), mean_gap_px=round(err, 2)))
        say(f"  round {n}: shared {share:.4f}, back and belly lines off by {err:.2f} px ({err * px * 1000:.2f} mm)")
        if n == rounds:
            break
        x_of = lambda u: right + pad * length - u / (nu - 1) * length * (1 + 2 * pad)      # the cage counts from the tail (+X is the snout)
        y_of = lambda w: low + pad * (low - high) - w / (nw - 1) * (low - high) * (1 + 2 * pad)
        half = 0.5 * length * (1 + 2 * pad) / (nu - 1)
        step = np.full((nu, 2), np.nan)                                        # wanted move up, of top and of bottom (pixels)
        for u in range(nu):
            a, b = int(max(x_of(u) - half, 0)), int(min(x_of(u) + half, ours.shape[1] - 1))
            for k, gap in enumerate((gap_top, gap_bottom)):
                seen = gap[a:b + 1]
                seen = seen[np.isfinite(seen) & (np.abs(seen) < 25)]
                if len(seen) >= 3:
                    step[u, k] = float(np.median(seen))
        body_cols = np.where(body.any(axis=0))[0]
        for u in range(nu):                                                    # past the body's end the tail fin begins: its own cage's business
            if x_of(u) > body_cols[-1] - 2:
                step[u] = 0.0
        for k in range(2):                                                     # fill passed-over columns from neighbours
            ok = np.isfinite(step[:, k])
            step[:, k] = np.interp(np.arange(nu), np.where(ok)[0], step[ok, k]) if ok.sum() >= 2 else 0.0
        for u in range(nu):
            x = int(np.clip(x_of(u), left, right))
            zt = ours_top[x] if np.isfinite(ours_top[x]) else high
            zb = ours_bottom[x] if np.isfinite(ours_bottom[x]) else low
            for w in range(nw):
                t = float(np.clip((zb - y_of(w)) / max(zb - zt, 1.0), 0.0, 1.0))        # 0 at the belly line, 1 at the back line
                shifts[u, w, 1] += gain * px * ((1 - t) * step[u, 1] + t * step[u, 0])
    picture = np.zeros((*want.shape, 4), np.float32)
    picture[..., 0], picture[..., 1], picture[..., 3] = want, ours, 1.0
    img = bpy.data.images.new("cage_fit", want.shape[1], want.shape[0], alpha=True)
    img.pixels.foreach_set(picture[::-1].ravel())
    img.filepath_raw, img.file_format = os.path.join(W["OUT"], name + "_cage_body.png"), "PNG"
    img.save()
    bpy.data.images.remove(img)
    with open(os.path.join(W["OUT"], name + "_cage_body.json"), "w") as f:
        json.dump(dict(shifts=shifts.tolist(), record=record, metres_per_pixel=px), f)
    return dict(record=record, shifts_mm=(shifts[:, :, 1] * 1000).round(2).tolist())
