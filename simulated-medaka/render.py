"""Render a generated sequence: the pictures, and the ground truth read from the same scene through the same water.

    blender -b SEQ/scene.blend -P render.py -- [--start 1 --end N --step 1] [--jobs J --job j] [--samples 48]
        [--no-beauty] [--no-labels] [--percent 100] [--device auto|cpu]

Reads SEQ/sequence.json (beside the .blend); writes
    SEQ/render/0001.png ...     the picture (8-bit; grading, noise and compression come later, in post.py)
    SEQ/truth/0001.npz ...      ground truth for that frame:
        front    (H, W) uint8    track id of the nearest fish on each pixel's sight line with everything that is
                                 not a fish taken away (other fish do hide a fish)
        front_fin (H, W) bool    where that nearest fish surface is a fin membrane (body mesh attribute `fin` > 0.5)
        visibility (H, W) uint8  0..255: the share of that fish's light that reaches the camera at that pixel past what
                                 is in the way: 255 open water, 0 behind a pad, stem or rock, in between behind the
                                 fine plants (each strand lets about half through). Sixteen sight lines a pixel.
        visible  (H, W) uint8    = front where visibility >= visible_at (0.4): the fish seen at each pixel, 0 where none.
                                 A default only; any other threshold can be applied to front and visibility later.
        visible_fin (H, W) bool  where that visible thing is a fin membrane (the body mesh's `fin` attribute > 0.5),
                                 so a mask without fins is visible & ~visible_fin
        amodal   (H, W) uint64   bit k-1 set where fish k would be seen if nothing (plant, pot or other fish) hid it
        keypoints (n_fish, K, 2) float32  picture position of each named point, seen through the surface
        points3d  (n_fish, K, 3) float32  the same points in the tub (m)
    SEQ/truth/0001.canon.npz ... body coordinates, for motion labels (labels.py derives the motion):
        canon        uint16 (h, w, 3): where a fish is the first thing on the sight line (`front`), that surface
                     point's place on the RESTING fish: per axis, canon / canon_max = 0..1 over
                     centre -+ half metres of the unscaled model (x from the snout back, y across, z up). The same point of skin keeps its value however the
                     fish bends or moves, so matching values between two frames gives each pixel's motion.
                     Rendered like `front` (one more pass); --canon-only adds it to a sequence rendered without it.
    SEQ/truth/0001.com.npz ...  each fish's centre of mass in that frame (the point a tracker should follow):
        com       (n_fish, 3) float32  in the tub (m): the centroid of the volume enclosed by the body mesh as posed
                                       and deformed in this frame, uniform density. Body only: fins, eyes and other
                                       parts are left out (they carry next to no mass).
        com_px    (n_fish, 2) float32  where it is seen in the picture, through the rippled surface (as the key points)
        com_volume (n_fish,) float32   the enclosed volume (m3)
        com_method (n_fish,) uint8     1: volume centroid (sum of signed tetrahedra over the closed surface);
                                       0: the surface was not closed (com_open_edges > 0.2% of edges), so the
                                       area-weighted centroid of the surface was used instead
        com_open_edges (n_fish,) float32  share of the body mesh's edges that do not join exactly two faces
Frames already present are skipped, so a stopped run carries on, and several runs can share a sequence.

How the ground truth is made. Each frame is rendered again, twice, with every material replaced:
  visible pass  the water surface only bends (no mirror); each fish glows with its own number; specks are
                clear; everything else is black. One sample a pixel, no depth of field, no motion blur: each
                pixel holds exactly the number of the first thing its sight line meets below the surface.
  amodal pass   the same, but everything except fish is clear and fish do not hide each other: each fish adds
                its own power of 32 per surface crossed, so one picture holds every fish's whole outline.
Because the sight lines are bent at the very surface mesh the picture was rendered with, masks land where the
fish appear, not where they are. Key points are placed by solving the same bend analytically (water).
The surface's ripples are set on the mesh here, every frame, from the sequence's wave list.
"""
import argparse
import json
import math
import os
import sys
import time

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scene"))
import water      # noqa: E402

IDX_WATER, IDX_IGNORE = 1000, 1001
# canonical pass: each coordinate runs 0..1 over centre -+ half (metres of the resting, unscaled fish in its own frame:
# x from the snout at 0 back to the tail tip near -0.043, y across, z up). Measured extent of the model with a margin.
CANON_CENTRE = (-0.022, 0.0, 0.0)
CANON_HALF = (0.026, 0.012, 0.012)
PER_CHANNEL, BITS = 4, 5         # amodal pass: fish packed into each colour channel, and bits each (up to 31 surfaces crossed)
PER_PASS = 3 * PER_CHANNEL       # more fish than this take further amodal passes
# named points: (bone, end)
IDX_PARTIAL = 900          # pass index 900 + p: a thing in the way that lets p percent of the light through (matched plants)
COVERAGE_SAMPLES = 16      # sight lines per pixel in the coverage pass: visibility comes in sixteenths
VISIBLE_AT = 0.4           # default share of a fish's light that must arrive for the pixel to count as that fish seen
KEYPOINTS = (("snout", "head", "tail"), ("eye_L", "eye_L", "mid"), ("eye_R", "eye_R", "mid"), ("mid", "spine_15", "head"),
             ("tail_base", "spine_30", "tail"), ("tail_tip", "caudal_ray5_b", "tail"))


def use_gpu(want="auto"):
    if want == "cpu":
        bpy.context.scene.cycles.device = "CPU"
        return "CPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA", "METAL"):
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue
        prefs.get_devices()
        if any(d.type == kind for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == kind
            bpy.context.scene.cycles.device = "GPU"
            return kind
    return "CPU"


def label_materials():
    """The three replacement materials. All read each object's pass_index."""
    def base(name):
        m = bpy.data.materials.get(name)
        if m:
            bpy.data.materials.remove(m)
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        # the labels are written as emission, but nothing is lit by them: left to itself Cycles takes every triangle
        # of every fish for a lamp and builds its table of lights anew at each pass (about 19 s with twenty fish)
        m.cycles.emission_sampling = "NONE"
        nt = m.node_tree
        nt.nodes.clear()
        return m, nt

    def finish(nt, s):
        nt.links.new(s, nt.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])

    def math_(nt, op, a, b=None):
        n = nt.nodes.new("ShaderNodeMath")
        n.operation = op
        for v, s in ((a, n.inputs[0]), (b, n.inputs[1])):
            if v is None:
                continue
            if isinstance(v, bpy.types.NodeSocket):
                nt.links.new(v, s)
            else:
                s.default_value = v
        return n.outputs[0]

    def common(nt):
        idx = nt.nodes.new("ShaderNodeObjectInfo").outputs["Object Index"]
        is_water = math_(nt, "COMPARE", idx, float(IDX_WATER))
        is_water.node.inputs[2].default_value = 0.5
        bend = nt.nodes.new("ShaderNodeBsdfRefraction")
        bend.inputs["IOR"].default_value = water.N_WATER
        bend.inputs["Roughness"].default_value = 0.0
        bend.inputs["Color"].default_value = (1, 1, 1, 1)
        clear = nt.nodes.new("ShaderNodeBsdfTransparent")
        return idx, is_water, bend, clear

    def mix(nt, fac, a, b):
        n = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(fac, n.inputs[0])
        nt.links.new(a, n.inputs[1])
        nt.links.new(b, n.inputs[2])
        return n.outputs[0]

    # visible: number = index for bodies (1..99), index - 100 for a fish's other parts (101..199)
    m_vis, nt = base("synth_truth_visible")
    idx, is_water, bend, clear = common(nt)
    is_fish = math_(nt, "MULTIPLY", math_(nt, "GREATER_THAN", idx, 0.5), math_(nt, "LESS_THAN", idx, 199.5))
    number = math_(nt, "MULTIPLY", math_(nt, "MODULO", idx, 100.0), is_fish)
    em = nt.nodes.new("ShaderNodeEmission")
    comb = nt.nodes.new("ShaderNodeCombineColor")
    nt.links.new(math_(nt, "DIVIDE", number, 64.0), comb.inputs[0])
    fin = nt.nodes.new("ShaderNodeAttribute")                # the assets' body mesh marks its fin membranes: fin > 0.5
    fin.attribute_type, fin.attribute_name = "GEOMETRY", "fin"
    nt.links.new(math_(nt, "MULTIPLY", math_(nt, "GREATER_THAN", fin.outputs["Fac"], 0.5), is_fish), comb.inputs[1])
    nt.links.new(comb.outputs[0], em.inputs["Color"])
    s = mix(nt, is_fish, clear.outputs[0], em.outputs[0])   # "front": nothing but fish (and the bending surface) exists
    s = mix(nt, is_water, s, bend.outputs[0])
    finish(nt, s)

    # coverage: fish glow white, things in the way are black, and those that let a share of the light through
    # (pass index 900 + percent clear: the fine plants) let that share of the sight lines through
    m_cov, nt = base("synth_truth_coverage")
    idx, is_water, bend, clear = common(nt)
    is_fish = math_(nt, "MULTIPLY", math_(nt, "GREATER_THAN", idx, 0.5), math_(nt, "LESS_THAN", idx, 199.5))
    em = nt.nodes.new("ShaderNodeEmission")
    comb = nt.nodes.new("ShaderNodeCombineColor")
    for c in range(3):
        nt.links.new(is_fish, comb.inputs[c])
    nt.links.new(comb.outputs[0], em.inputs["Color"])
    partial = math_(nt, "MULTIPLY", math_(nt, "GREATER_THAN", idx, IDX_PARTIAL - 0.5), math_(nt, "LESS_THAN", idx, IDX_PARTIAL + 99.5))
    share = math_(nt, "MULTIPLY", partial, math_(nt, "DIVIDE", math_(nt, "SUBTRACT", idx, float(IDX_PARTIAL)), 100.0))
    is_ignore = math_(nt, "GREATER_THAN", idx, IDX_WATER + 0.5)
    s = mix(nt, share, em.outputs[0], clear.outputs[0])
    s = mix(nt, is_ignore, s, clear.outputs[0])
    s = mix(nt, is_water, s, bend.outputs[0])
    finish(nt, s)

    # amodal: bodies only, twelve to a pass: 32 ** slot in the body's colour channel, per front face crossed, and clear
    m_amo, nt = base("synth_truth_amodal")
    idx, is_water, bend, clear = common(nt)
    first = nt.nodes.new("ShaderNodeValue")                  # the pass's first fish, less one: set before each amodal pass
    first.name = "first"
    k = math_(nt, "SUBTRACT", math_(nt, "SUBTRACT", idx, 1.0), first.outputs[0])
    is_body = math_(nt, "MULTIPLY", math_(nt, "GREATER_THAN", k, -0.5), math_(nt, "LESS_THAN", k, PER_PASS - 0.5))
    chan = math_(nt, "FLOOR", math_(nt, "DIVIDE", math_(nt, "ADD", k, 0.01), float(PER_CHANNEL)))
    slot = math_(nt, "SUBTRACT", k, math_(nt, "MULTIPLY", chan, float(PER_CHANNEL)))
    front = math_(nt, "SUBTRACT", 1.0, nt.nodes.new("ShaderNodeNewGeometry").outputs["Backfacing"])
    val = math_(nt, "MULTIPLY", math_(nt, "MULTIPLY", math_(nt, "POWER", float(2 ** BITS), math_(nt, "ROUND", slot)), front), is_body)
    comb = nt.nodes.new("ShaderNodeCombineColor")
    for c in range(3):
        sel = math_(nt, "COMPARE", chan, float(c))
        sel.node.inputs[2].default_value = 0.5
        nt.links.new(math_(nt, "MULTIPLY", val, sel), comb.inputs[c])
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(comb.outputs[0], em.inputs["Color"])
    add = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(em.outputs[0], add.inputs[0])
    nt.links.new(clear.outputs[0], add.inputs[1])
    s = mix(nt, is_water, add.outputs[0], bend.outputs[0])
    finish(nt, s)
    # canonical: each fish surface point glows with its own place on the resting fish (Generated coordinates, with every
    # fish mesh given the same fixed texture space, so skin, scales, eyes and organs share one frame)
    m_can, nt = base("synth_truth_canon")
    idx, is_water, bend, clear = common(nt)
    is_fish = math_(nt, "MULTIPLY", math_(nt, "GREATER_THAN", idx, 0.5), math_(nt, "LESS_THAN", idx, 199.5))
    tc = nt.nodes.new("ShaderNodeTexCoord")
    em = nt.nodes.new("ShaderNodeEmission")
    # meshes shaped by geometry nodes alone (the scales) have no resting coordinates of their own: Generated follows the
    # bent fish there. They carry theirs as the attribute canon_rest, and say so with the object property canon_own.
    own = nt.nodes.new("ShaderNodeAttribute")
    own.attribute_type, own.attribute_name = "OBJECT", "canon_own"
    rest = nt.nodes.new("ShaderNodeAttribute")
    rest.attribute_type, rest.attribute_name = "GEOMETRY", "canon_rest"
    pick = nt.nodes.new("ShaderNodeMix")
    pick.data_type = "VECTOR"
    nt.links.new(own.outputs["Fac"], pick.inputs[0])
    nt.links.new(tc.outputs["Generated"], pick.inputs[4])
    nt.links.new(rest.outputs["Vector"], pick.inputs[5])
    nt.links.new(pick.outputs[1], em.inputs["Color"])
    s = mix(nt, is_fish, clear.outputs[0], em.outputs[0])
    s = mix(nt, is_water, s, bend.outputs[0])
    finish(nt, s)
    return m_vis, m_cov, m_amo, m_can


def canon_setup(sc):
    """Give every fish mesh the one fixed texture space the canonical pass reads, and the scales their resting places.
    The fish's own materials read Object coordinates, not Generated, so the picture is unchanged by this."""
    n_own = 0
    for ob in sc.objects:
        if ob.type == "MESH" and 0 < ob.pass_index < 200:
            ob.data.use_auto_texspace = False
            ob.data.texspace_location = CANON_CENTRE
            ob.data.texspace_size = CANON_HALF
            if len(ob.modifiers) and all(m.type == "NODES" for m in ob.modifiers):
                me = ob.data
                if "canon_rest" not in me.attributes:
                    co = np.empty(len(me.vertices) * 3, np.float32)
                    me.vertices.foreach_get("co", co)
                    co = (co.reshape(-1, 3) - np.array(CANON_CENTRE, np.float32)) / (2 * np.array(CANON_HALF, np.float32)) + 0.5
                    me.attributes.new("canon_rest", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", co.ravel())
                ob["canon_own"] = 1.0
                n_own += 1
    print(f"SYNTH canonical coordinates: {n_own} meshes carry their own resting places", flush=True)


def set_surface(ob, spec, t):
    """Put the ripples of time t on the surface mesh."""
    me = ob.data
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)
    co[:, 2] = water.height(spec, co[:, 0], co[:, 1], t)
    me.vertices.foreach_set("co", co.ravel())
    me.update()


def read_exr(path):
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(h, w, 4)[::-1]                          # top row first


def bone_points(meta, depsgraph):
    pts = np.zeros((len(meta["fish"]), len(KEYPOINTS), 3), np.float32)
    for i, fm in enumerate(meta["fish"]):
        rig = bpy.data.objects[fm["rig"]].evaluated_get(depsgraph)
        mw = rig.matrix_world
        for j, (_name, bone, end) in enumerate(KEYPOINTS):
            pb = rig.pose.bones[bone]
            p = pb.head if end == "head" else pb.tail if end == "tail" else (pb.head + pb.tail) / 2
            pts[i, j] = mw @ p
    return pts


def centres_of_mass(meta, depsgraph):
    """Volume centroid of each fish's body mesh as evaluated in the current frame. See the notes at the top."""
    n = len(meta["fish"])
    com, vol, method, open_share = np.zeros((n, 3), np.float32), np.zeros(n, np.float32), np.zeros(n, np.uint8), np.zeros(n, np.float32)
    for i, fm in enumerate(meta["fish"]):
        body = next(ob for ob in bpy.data.collections[fm["collection"]].all_objects
                    if ob.type == "MESH" and ob.name.split(".")[0].endswith("_body"))
        ev = body.evaluated_get(depsgraph)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        co = np.empty(len(me.vertices) * 3, np.float64)
        me.vertices.foreach_get("co", co)
        tri = np.empty(len(me.loop_triangles) * 3, np.int64)
        me.loop_triangles.foreach_get("vertices", tri)
        ev.to_mesh_clear()
        mw = np.array(ev.matrix_world)
        co = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
        tri = tri.reshape(-1, 3)
        e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
        _, counts = np.unique(e[:, 0] * (len(co) + 1) + e[:, 1], return_counts=True)
        open_share[i] = float((counts != 2).mean())
        ref = co.mean(axis=0)                                 # tetrahedra from a point near the body: small numbers
        a_, b_, c_ = co[tri[:, 0]] - ref, co[tri[:, 1]] - ref, co[tri[:, 2]] - ref
        v6 = np.einsum("ij,ij->i", a_, np.cross(b_, c_))
        if open_share[i] <= 0.002 and abs(v6.sum()) > 1e-15:
            com[i] = ref + (v6[:, None] * (a_ + b_ + c_)).sum(axis=0) / (4 * v6.sum())
            vol[i], method[i] = abs(v6.sum()) / 6, 1
        else:
            area = np.linalg.norm(np.cross(b_ - a_, c_ - a_), axis=1)
            com[i] = ref + (area[:, None] * (a_ + b_ + c_)).sum(axis=0) / (3 * area.sum())
            vol[i] = abs(v6.sum()) / 6
    return com, vol, method, open_share


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int)
    ap.add_argument("--end", type=int)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=1, help="share the frames between this many runs ...")
    ap.add_argument("--job", type=int, default=0, help="... of which this is number 0, 1, ...")
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--percent", type=int, default=100)
    ap.add_argument("--no-beauty", action="store_true")
    ap.add_argument("--no-labels", action="store_true")
    ap.add_argument("--com-only", action="store_true", help="only the centres of mass (no rendering): adds truth/NNNN.com.npz")
    ap.add_argument("--canon-only", action="store_true", help="only the canonical-coordinate pass: adds truth/NNNN.canon.npz "
                    "(body coordinates per fish pixel, from which the labels step derives motion) to a sequence rendered without it")
    ap.add_argument("--no-canon", action="store_true", help="leave the canonical-coordinate pass out")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--sharp", action="store_true", help="no depth of field or motion blur in the picture (for checking)")
    ap.add_argument("--out", help="where to write (default: beside the .blend)")
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    seq = os.path.dirname(bpy.data.filepath)
    out = a.out or seq
    with open(os.path.join(seq, "sequence.json")) as fh:
        meta = json.load(fh)
    sc = bpy.context.scene
    vl = bpy.context.view_layer
    cy = sc.cycles
    device = use_gpu(a.device)
    print("SYNTH device", device, flush=True)
    os.makedirs(os.path.join(out, "render"), exist_ok=True)
    os.makedirs(os.path.join(out, "truth"), exist_ok=True)
    tmp = os.path.join(out, "truth", f".tmp_{a.job}_{os.getpid()}_{int(time.time() * 1000) % 100000}")     # pids repeat between containers

    sc.render.resolution_percentage = a.percent
    sc.render.use_compositing = sc.render.use_sequencer = False
    sc.render.use_persistent_data = True
    sc.render.film_transparent = False
    # beauty settings
    P = meta["scene_params"]
    cy.samples = a.samples
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.03
    cy.use_denoising = True
    try:
        cy.denoiser = "OPTIX" if device == "OPTIX" else "OPENIMAGEDENOISE"
        cy.denoising_use_gpu = True
    except (TypeError, AttributeError):
        pass
    cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces = 10, 3, 4
    cy.transmission_bounces, cy.volume_bounces, cy.transparent_max_bounces = 8, 1, 64
    cy.caustics_reflective = cy.caustics_refractive = False
    cy.sample_clamp_indirect = 6.0
    sc.render.use_motion_blur = P["shutter"] > 0
    sc.render.motion_blur_shutter = P["shutter"]
    cam = sc.camera
    if a.sharp:
        sc.render.use_motion_blur = False
        cam.data.dof.use_dof = False
    surface = bpy.data.objects["synth_water"]
    world = sc.world
    m_vis, m_cov, m_amo, m_can = label_materials()
    canon_setup(sc)
    first_node = m_amo.node_tree.nodes["first"]
    names = [k[0] for k in KEYPOINTS]
    w = sc.render.resolution_x * a.percent // 100
    h = sc.render.resolution_y * a.percent // 100
    camn = dict(meta["camera"])
    s = w / camn["width"]
    camn.update(f_px=camn["f_px"] * s, cx=camn["cx"] * s, cy=camn["cy"] * s)
    n_fish = len(meta["fish"])

    start, end = a.start or sc.frame_start, a.end or sc.frame_end
    todo = list(range(start, end + 1, a.step))[a.job::a.jobs]
    t_all, done = time.time(), 0
    for n_f, f in enumerate(todo):
        pic = os.path.join(out, "render", f"{f:04d}.png")
        tru = os.path.join(out, "truth", f"{f:04d}.npz")
        cmf = os.path.join(out, "truth", f"{f:04d}.com.npz")
        can = os.path.join(out, "truth", f"{f:04d}.canon.npz")
        only = a.com_only or a.canon_only
        need_pic = not (a.no_beauty or only) and not os.path.exists(pic)
        need_tru = not (a.no_labels or only) and not os.path.exists(tru)
        need_com = n_fish > 0 and not os.path.exists(cmf) and not (a.no_labels and not a.com_only) and not a.canon_only
        need_can = n_fish > 0 and not os.path.exists(can) and not (a.no_labels or a.no_canon or a.com_only)
        if not (need_pic or need_tru or need_com or need_can):
            continue
        t0 = time.time()
        sc.frame_set(f)
        t = (f - meta["frame_start"]) / meta["fps"]
        set_surface(surface, meta["water"], t)
        for ob in sc.objects:                                 # geometry-node parts read the posed skin: make sure it is current
            if ob.type == "MESH" and ob.pass_index and ob.pass_index < 200:
                ob.update_tag()
        vl.update()
        if need_com:
            c3, cvol, cmeth, copen = centres_of_mass(meta, bpy.context.evaluated_depsgraph_get())
            cpx = water.project(meta["water"], camn, c3.astype(float), t)
            np.savez_compressed(cmf + ".tmp.npz", com=c3, com_px=cpx.astype(np.float32), com_volume=cvol, com_method=cmeth,
                                com_open_edges=copen, frame=f, time=t)
            os.replace(cmf + ".tmp.npz", cmf)
        if need_pic:
            vl.material_override = None
            sc.render.image_settings.file_format = "PNG"
            sc.render.image_settings.color_mode = "RGB"
            sc.render.image_settings.color_depth = "8"
            sc.render.filepath = pic
            bpy.ops.render.render(write_still=True)
        t1 = time.time()
        if need_tru or need_can:
            keep = dict(samples=cy.samples, adaptive=cy.use_adaptive_sampling, denoise=cy.use_denoising, mb=sc.render.use_motion_blur,
                        dof=cam.data.dof.use_dof, clamp=cy.sample_clamp_indirect, clampd=cy.sample_clamp_direct,
                        ftype=cy.pixel_filter_type, fwidth=cy.filter_width, vis=[getattr(world.cycles_visibility, r) for r in ("camera", "diffuse", "glossy", "transmission", "scatter")])
            cy.samples, cy.use_adaptive_sampling, cy.use_denoising = 1, False, False
            sc.render.use_motion_blur = False
            cam.data.dof.use_dof = False
            cy.sample_clamp_indirect = cy.sample_clamp_direct = 0.0
            cy.pixel_filter_type, cy.filter_width = "BOX", 0.01
            for r in ("camera", "diffuse", "glossy", "transmission", "scatter"):
                setattr(world.cycles_visibility, r, False)
            sc.render.image_settings.file_format = "OPEN_EXR"
            sc.render.image_settings.color_mode = "RGBA"
            sc.render.image_settings.color_depth = "32"
            sc.render.image_settings.exr_codec = "ZIP"
            spent = []
            def shot(name, mat):
                ts = time.time()
                vl.material_override = mat
                sc.render.filepath = f"{tmp}_{name}.exr"
                bpy.ops.render.render(write_still=True)
                tr = time.time()
                px = read_exr(sc.render.filepath)
                os.remove(sc.render.filepath)
                spent.append(f"{name} {tr - ts:.1f}+{time.time() - tr:.1f}")
                return px

            if need_tru or not os.path.exists(tru):
                vpx = shot("front", m_vis)
                front = np.rint(vpx[..., 0] * 64).astype(np.uint8)
                front_fin = (vpx[..., 1] > 0.5) & (front > 0)
            else:                                             # adding the canonical pass to a frame that has its labels
                with np.load(tru) as z:
                    front = z["front"]
            if need_can:
                # same sight lines as "front": where a fish is the first thing seen, its resting-body coordinates
                canon = shot("canon", m_can)[..., :3]
                # as 16-bit steps of the 0..1 range (under a micrometre): half floats are too coarse for sub-pixel matching
                canon = np.where((front > 0)[..., None], np.rint(np.clip(canon, 0, 1) * 65535), 0).astype(np.uint16)
                np.savez_compressed(can.replace(".npz", ".tmp.npz"), canon=canon, canon_max=65535, centre=np.array(CANON_CENTRE),
                                    half=np.array(CANON_HALF), frame=f, time=t)
                os.replace(can.replace(".npz", ".tmp.npz"), can)
            if need_tru:
                cy.samples = COVERAGE_SAMPLES
                cov = shot("coverage", m_cov)[..., 0]
                cy.samples = 1
                visibility = np.where(front > 0, np.rint(np.clip(cov, 0, 1) * 255), 0).astype(np.uint8)
                visible = np.where(visibility >= round(VISIBLE_AT * 255), front, 0).astype(np.uint8)
                visible_fin = front_fin & (visible > 0)
                amodal = np.zeros((h, w), np.uint64)
                crossings = 0
                for first in range(0, n_fish, PER_PASS):
                    first_node.outputs[0].default_value = float(first)
                    px = shot("amodal", m_amo)
                    for c in range(3):
                        v = np.rint(px[..., c]).astype(np.int64)
                        for sl in range(PER_CHANNEL):
                            k = first + c * PER_CHANNEL + sl
                            if k >= n_fish:
                                break
                            digit = (v >> (BITS * sl)) & (2 ** BITS - 1)
                            crossings = max(crossings, int(digit.max()))
                            amodal |= (digit > 0).astype(np.uint64) << np.uint64(k)
            vl.material_override = None
            cy.samples, cy.use_adaptive_sampling, cy.use_denoising = keep["samples"], keep["adaptive"], keep["denoise"]
            sc.render.use_motion_blur, cam.data.dof.use_dof = keep["mb"], keep["dof"]
            cy.sample_clamp_indirect, cy.sample_clamp_direct = keep["clamp"], keep["clampd"]
            cy.pixel_filter_type, cy.filter_width = keep["ftype"], keep["fwidth"]
            for r, v in zip(("camera", "diffuse", "glossy", "transmission", "scatter"), keep["vis"]):
                setattr(world.cycles_visibility, r, v)
            if need_tru:
                dg = bpy.context.evaluated_depsgraph_get()
                p3 = bone_points(meta, dg)
                kp = water.project(meta["water"], camn, p3.reshape(-1, 3).astype(float), t).reshape(n_fish, len(KEYPOINTS), 2) if n_fish else np.zeros((0, len(KEYPOINTS), 2))
                ts = time.time()
                np.savez_compressed(tru + ".tmp.npz", visible=visible, visible_fin=visible_fin, front=front, front_fin=front_fin,
                                    visibility=visibility, visible_at=VISIBLE_AT, amodal=amodal, keypoints=kp.astype(np.float32), points3d=p3,
                                    keypoint_names=np.array(names), frame=f, time=t, max_crossings=crossings)
                os.replace(tru + ".tmp.npz", tru)
                print("SYNTH passes", "; ".join(spent), f"; save {time.time() - ts:.1f}", flush=True)
            else:
                print("SYNTH passes", "; ".join(spent), flush=True)
        done += 1
        each = (time.time() - t_all) / done
        left = len(todo) - n_f - 1
        msg = (f"{time.strftime('%H:%M:%S')} frame {f}: picture {t1 - t0:.1f}s truth {time.time() - t1:.1f}s; "
               f"{each:.1f}s a frame, about {left * each / 60:.0f} min left")
        print("SYNTH", msg, flush=True)
        with open(os.path.join(out, f"progress_{a.job}.txt"), "w") as fh:
            fh.write(msg + "\n")
    print("SYNTH render finished", flush=True)


main()
