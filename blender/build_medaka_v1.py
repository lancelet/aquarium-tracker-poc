"""Build the medaka model in Blender from the aligned female scan.

Run inside Blender (the file data/assets/medaka.blend, which holds the object
"female_aligned": nose at the origin pointing +X, back +Z, sizes in metres):

    import runpy; m = runpy.run_path(".../blender/build_medaka.py"); m["build"]()

Everything here works in millimetres and converts to metres at the mesh.
Conventions: s = distance behind the snout as a fraction of standard length
(snout 0, tail base 1); theta = angle round the body, -90 deg at the belly
line, +90 deg at the back line. Measurements follow asai2011 (docs/references.bib).
"""
import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

MM = 0.001
N = 32                       # points round the body; k=0 belly line, k=16 back line
S_BODY = np.concatenate([np.linspace(0.02, 0.30, 15), np.linspace(0.30, 1.0, 36)[1:]])
THETA = -math.pi / 2 + 2 * math.pi * np.arange(N) / N
COLL = "medaka_v1"


def collection():
    c = bpy.data.collections.get(COLL)
    if not c:
        c = bpy.data.collections.new(COLL)
        bpy.context.scene.collection.children.link(c)
    return c


def replace_object(name, mesh):
    old = bpy.data.objects.get(name)
    if old:
        bpy.data.objects.remove(old, do_unlink=True)
    ob = bpy.data.objects.new(name, mesh)
    collection().objects.link(ob)
    return ob


def scan_points(name="female_aligned"):
    me = bpy.data.objects[name].data
    a = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", a)
    return a.reshape(-1, 3).astype(np.float64) / MM


# ---------------------------------------------------------------- sections

def measure_sections(scan="female_aligned"):
    """Cast rays outward from the body axis to get the radius r(s, theta).

    Fins are thin, so a median filter round the body removes them. Returns the
    raw and the cleaned radii, the axis height zc(s) and the standard length.
    """
    pts = scan_points(scan)
    total = -pts[:, 0].min()
    # tail base: the narrowest side profile in the rear of the fish
    xs = np.linspace(-0.95 * total, -0.70 * total, 60)
    hgt = [np.ptp(pts[np.abs(pts[:, 0] - x) < 0.15][:, 2]) for x in xs]
    SL = float(-xs[int(np.argmin(hgt))])
    bm = bmesh.new()
    bm.from_mesh(bpy.data.objects[scan].data)
    bvh = BVHTree.FromBMesh(bm)

    def cast(zc, yc):
        r = np.full((len(S_BODY), N), np.nan)
        for i, s in enumerate(S_BODY):
            o = Vector((-s * SL * MM, yc[i] * MM, zc[i] * MM))
            for k, th in enumerate(THETA):
                hit = bvh.ray_cast(o, Vector((0, math.cos(th), math.sin(th))))
                if hit[0] is not None:
                    r[i, k] = hit[3] / MM
        return r

    def clean(r):
        r = r.copy()
        for i in range(len(r)):                       # fill misses round the ring
            bad = np.isnan(r[i])
            if bad.any() and not bad.all():
                r[i, bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), r[i, ~bad], period=N)
        out = np.empty_like(r)
        for k in range(N):                            # median over 5 neighbours round the body
            out[:, k] = np.median(np.stack([r[:, (k + d) % N] for d in (-2, -1, 0, 1, 2)]), axis=0)
        return out

    yc = np.array([np.median(pts[np.abs(pts[:, 0] + s * SL) < 0.2][:, 1]) for s in S_BODY])
    zc = np.array([np.median(pts[np.abs(pts[:, 0] + s * SL) < 0.2][:, 2]) for s in S_BODY])
    r = clean(cast(zc, yc))
    zc = zc + (r[:, N // 2] - r[:, 0]) / 2            # re-centre between back and belly
    raw = cast(zc, yc)
    r = clean(raw)
    bm.free()
    return {"SL": SL, "total": float(total), "raw": raw, "r": r, "zc": zc, "yc": yc}


def tidy_sections(sec):
    """Mirror left and right, smooth along the body, and straighten the back.

    A live medaka's back is nearly a straight line from behind the head to the
    dorsal fin; the scanned specimen's tail droops. The rear of the axis is
    lifted so the back line continues the straight line of the trunk.
    """
    r = sec["r"].copy()
    r = (r + r[:, (-np.arange(N)) % N]) / 2           # k <-> N-k mirrors left and right
    for _ in range(2):
        p = np.vstack([r[:1], r, r[-1:]])
        r = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
    zc = sec["zc"].copy()
    top = zc + r[:, N // 2]
    trunk = (S_BODY > 0.30) & (S_BODY < 0.60)
    a, b = np.polyfit(S_BODY[trunk], top[trunk], 1)
    # how far the back has dropped below that line where the dorsal fin starts (s = 0.75);
    # the rear is then turned as one piece about s = 0.60
    at = int(np.argmin(np.abs(S_BODY - 0.75)))
    slope = ((a * S_BODY[at] + b) - top[at]) / 0.15
    d = np.maximum(0.0, S_BODY - 0.60)
    lift = slope * d * d / (d + 0.05)
    # but never lift the back above its own straight line; let the tail stalk sit 0.5 mm below it
    allowed = (a * S_BODY + b) - top - 0.5 * np.clip((S_BODY - 0.75) / 0.25, 0, 1)
    lift = np.where(S_BODY > 0.75, np.minimum(lift, allowed), lift)
    out = dict(sec)
    out.update(r=r, zc=zc + lift, droop_mm=float(lift[-1]), yc=np.zeros_like(zc))
    return out


def ring_points(sec, i):
    r, zc, x = sec["r"][i], sec["zc"][i], -S_BODY[i] * sec["SL"]
    return [(x, r[k] * math.cos(THETA[k]) + sec["yc"][i], zc + r[k] * math.sin(THETA[k])) for k in range(N)]


def sections_object(name, sec):
    """A wire object of the section rings, for looking at."""
    bm = bmesh.new()
    for i in range(len(S_BODY)):
        vs = [bm.verts.new(Vector(p) * MM) for p in ring_points(sec, i)]
        for k in range(N):
            bm.edges.new((vs[k], vs[(k + 1) % N]))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return replace_object(name, me)


# -------------------------------------------------------------------- body

def build_body(sec):
    """Quad tube through the sections, a mouth pocket at the front, a cap at the tail."""
    SL = sec["SL"]
    bm = bmesh.new()
    ls, lt, lpart = bm.verts.layers.float.new("s"), bm.verts.layers.float.new("theta"), bm.verts.layers.int.new("part")
    uv = bm.loops.layers.uv.new("UVMap")
    rings = []

    def add_ring(points, s, part=0):
        vs = []
        for k, p in enumerate(points):
            v = bm.verts.new(Vector(p) * MM)
            v[ls], v[lt], v[lpart] = s, THETA[k], part
            vs.append(v)
        return vs

    def skin(a, b):
        fs = []
        for k in range(N):
            fs.append(bm.faces.new((a[k], a[(k + 1) % N], b[(k + 1) % N], b[k])))
        return fs

    for i, s in enumerate(S_BODY):
        rings.append(add_ring(ring_points(sec, i), s))
    for a, b in zip(rings[:-1], rings[1:]):
        for k, f in enumerate(skin(a, b)):
            for lp in f.loops:                         # u along the body, v round it, seam on the belly
                kk = round((lp.vert[lt] + math.pi / 2) / (2 * math.pi) * N) % N
                if kk == 0 and k == N - 1:
                    kk = N
                lp[uv].uv = (lp.vert[ls], kk / N)

    # mouth: lips at the snout tip, then a pocket running back inside the head
    first = np.array(ring_points(sec, 0))
    c = first.mean(0)
    half_h = (first[:, 2].max() - first[:, 2].min()) / 2

    def mouth_ring(x, sy, sz, lift):
        q = first.copy()
        q[:, 0] = x
        q[:, 1] = (q[:, 1] - c[1]) * sy + c[1]
        q[:, 2] = (q[:, 2] - c[2]) * sz + c[2] + lift * half_h
        return q

    lip = add_ring(mouth_ring(0.0, 0.80, 0.30, 0.30), 0.0, part=1)
    lip_in = add_ring(mouth_ring(-0.35, 0.62, 0.16, 0.30), 0.0, part=2)
    cav1 = add_ring(mouth_ring(-1.2, 0.66, 0.34, 0.10), 0.0, part=2)
    cav2 = add_ring(mouth_ring(-2.2, 0.40, 0.22, 0.00), 0.0, part=2)
    skin(lip, rings[0])
    skin(lip_in, lip)
    skin(cav1, lip_in)
    skin(cav2, cav1)
    bm.edges.ensure_lookup_table()

    def cap(ring, bulge):
        # an 8 x 8 grid of quads whose four sides are the four quarters of the ring
        q, c0 = N // 4, N // 8
        g = [[None] * (q + 1) for _ in range(q + 1)]
        for t in range(q + 1):
            g[0][t] = ring[(c0 + t) % N]                  # v = 0
            g[t][q] = ring[(c0 + q + t) % N]              # u = q
            g[q][t] = ring[(c0 + 3 * q - t) % N]          # v = q
            g[t][0] = ring[(c0 + N - t) % N]              # u = 0
        new = []
        for v_ in range(1, q):
            for u_ in range(1, q):
                a, b = u_ / q, v_ / q
                p = ((1 - b) * g[0][u_].co + b * g[q][u_].co + (1 - a) * g[v_][0].co + a * g[v_][q].co
                     - ((1 - a) * (1 - b) * g[0][0].co + a * (1 - b) * g[0][q].co
                        + (1 - a) * b * g[q][0].co + a * b * g[q][q].co))
                g[v_][u_] = bm.verts.new(p)
                new.append(g[v_][u_])
        for v_ in range(q):
            for u_ in range(q):
                bm.faces.new((g[v_][u_], g[v_][u_ + 1], g[v_ + 1][u_ + 1], g[v_ + 1][u_]))
        cen = sum((v.co for v in ring), Vector()) / N
        rad = max((v.co - cen).length for v in ring)
        for v in new:
            w = 1 - min(1.0, (v.co - cen).length / rad) ** 2
            v.co.x += bulge * MM * w
            v[ls], v[lpart] = ring[0][ls], ring[0][lpart]

    cap(cav2, -0.3)
    cap(rings[-1], -0.5)
    for v in rings[-1]:
        v[lpart] = 3                                   # tail-base ring
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new("medaka_body")
    bm.to_mesh(me)
    bm.free()
    ob = replace_object("medaka_body", me)
    ob["SL_mm"] = SL
    return ob


def subdivided_positions(ob, levels=2):
    """Positions of the original cage points on the smoothed surface, in mm."""
    mod = ob.modifiers.new("_fit", "SUBSURF")
    mod.levels = levels
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    n = len(ob.data.vertices)
    a = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", a)
    ev.to_mesh_clear()
    ob.modifiers.remove(mod)
    return a.reshape(-1, 3)[:n].astype(np.float64) / MM, a.reshape(-1, 3).astype(np.float64) / MM


def fit_to_sections(ob, rounds=3):
    """Move the cage so the smoothed surface, not the cage, passes through the section points."""
    me = ob.data
    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    target = co.reshape(-1, 3).astype(np.float64) / MM
    part = np.empty(n, dtype=np.int32)
    me.attributes["part"].data.foreach_get("value", part)
    free = (part == 0) | (part == 3)
    cage = target.copy()
    for _ in range(rounds):
        me.vertices.foreach_set("co", (cage * MM).astype(np.float32).ravel())
        me.update()
        limit, _ = subdivided_positions(ob)
        cage[free] += (target - limit)[free]
    me.vertices.foreach_set("co", (cage * MM).astype(np.float32).ravel())
    me.update()
    limit, allpts = subdivided_positions(ob)
    return float(np.abs(target - limit)[free].max()), allpts


def gap_to_scan(points_mm, scan="female_aligned", s_max=None, SL=None):
    """Distance from points on the smoothed surface to the nearest scan surface, in mm."""
    bm = bmesh.new()
    bm.from_mesh(bpy.data.objects[scan].data)
    bvh = BVHTree.FromBMesh(bm)
    d = np.array([bvh.find_nearest(Vector(p) * MM)[3] / MM for p in points_mm])
    bm.free()
    return d


def mesh_report(ob):
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    rep = {"verts": len(bm.verts), "faces": len(bm.faces),
           "non_quads": sum(1 for f in bm.faces if len(f.verts) != 4),
           "open_edges": sum(1 for e in bm.edges if e.is_boundary),
           "non_manifold_edges": sum(1 for e in bm.edges if not e.is_manifold),
           "volume_mm3": round(bm.calc_volume() / MM ** 3, 1)}
    bm.free()
    return rep


# ---------------------------------------------------------------- features

def surface_point(sec, s, theta_deg):
    """Point on the tidy body surface (mm) and the outward direction there."""
    th = math.radians(theta_deg)
    k = ((th + math.pi / 2) / (2 * math.pi) * N) % N
    k0, f = int(k) % N, k - int(k)
    rr = (1 - f) * sec["r"][:, k0] + f * sec["r"][:, (k0 + 1) % N]
    r = float(np.interp(s, S_BODY, rr))
    zc = float(np.interp(s, S_BODY, sec["zc"]))
    d = Vector((0, math.cos(th), math.sin(th)))
    return Vector((-s * sec["SL"], 0, zc)) + d * r, d


def add_features(ob, sec):
    """Eye sockets, nostril pits and gill grooves, pressed into the body on both sides. Quads only."""
    SL = sec["SL"]
    R = 0.050 * SL                                    # eye radius: diameter about 10% of SL (asai2011)
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    ls, lt = bm.verts.layers.float["s"], bm.verts.layers.float["theta"]
    lpart = bm.verts.layers.int["part"]
    eyes = {}
    for side, sign in (("L", 1), ("R", -1)):
        mirror = lambda deg: deg if sign > 0 else 180 - deg
        # eye socket
        p, d = surface_point(sec, 0.125, mirror(22))
        eyes[side] = (p - d * 0.55 * R, d)
        bm.faces.ensure_lookup_table()
        sel = [f for f in bm.faces if all(v[lpart] == 0 for v in f.verts)
               and (f.calc_center_median() / MM - p).length < 0.92 * R]
        if sel:
            bmesh.ops.inset_region(bm, faces=sel, thickness=0.12 * MM, depth=-0.45 * R * MM, use_even_offset=True)
        # nostril
        p, d = surface_point(sec, 0.045, mirror(55))
        near = min((f for f in bm.faces if all(v[lpart] == 0 for v in f.verts)),
                   key=lambda f: (f.calc_center_median() / MM - p).length)
        bmesh.ops.inset_region(bm, faces=[near], thickness=0.06 * MM, depth=-0.15 * MM)
        # gill groove: one quad wide, from below the eye line round to the throat, just behind the head
        sel = []
        for f in bm.faces:
            ss = [v[ls] for v in f.verts]
            if not all(v[lpart] == 0 for v in f.verts) or min(ss) < 0.235 or max(ss) > 0.262:
                continue
            c = f.calc_center_median() / MM
            ang = math.degrees(math.atan2(c.z - float(np.interp(0.25, S_BODY, sec["zc"])), abs(c.y)))
            if c.y * sign > 0 and -72 < ang < 40:
                sel.append(f)
        if sel:
            front = {v for f in sel for v in f.verts if v[ls] < 0.245}
            bmesh.ops.inset_region(bm, faces=sel, thickness=0.05 * MM, depth=-0.7 * MM, use_even_offset=True)
            for v in front:                           # the gill cover's free edge: out a little and back over the groove
                out = Vector((0, v.co.y, v.co.z - float(np.interp(0.24, S_BODY, sec["zc"])) * MM)).normalized()
                v.co += out * 0.12 * MM + Vector((-0.25 * MM, 0, 0))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()
    return {"eye_radius_mm": R, "eyes": eyes}


def quad_sphere(name, radius_mm, cuts=3):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=cuts, use_grid_fill=True)
    for v in bm.verts:
        v.co = v.co.normalized() * radius_mm * MM
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


def material(name, **kw):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    b = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    for k, v in kw.items():
        if k in b.inputs:
            b.inputs[k].default_value = v
    return mat


def eye_material(R):
    """White of the eye, a bright iris ring and a black pupil, by angle from the eye's own +Z axis."""
    mat = material("medaka_eye", Roughness=0.25)
    nt = mat.node_tree
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    tc, sep, ramp = nt.nodes.new("ShaderNodeTexCoord"), nt.nodes.new("ShaderNodeSeparateXYZ"), nt.nodes.new("ShaderNodeValToRGB")
    div = nt.nodes.new("ShaderNodeMath")
    div.operation = "DIVIDE"
    div.inputs[1].default_value = R * MM
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    nt.links.new(sep.outputs["Z"], div.inputs[0])
    nt.links.new(div.outputs[0], ramp.inputs[0])
    ramp.color_ramp.interpolation = "CONSTANT"
    el = ramp.color_ramp.elements
    el[0].position, el[0].color = 0.0, (0.75, 0.76, 0.74, 1)
    el[1].position, el[1].color = 0.70, (0.80, 0.72, 0.42, 1)
    el.new(0.93).color = (0.005, 0.005, 0.005, 1)
    nt.links.new(ramp.outputs[0], b.inputs["Base Color"])
    return mat


def add_eyes(feat):
    R = feat["eye_radius_mm"]
    mat, glass = eye_material(R), material("medaka_cornea", Roughness=0.0, IOR=1.34, **{"Transmission Weight": 1.0})
    out = []
    for side, (c, d) in feat["eyes"].items():
        for kind, rad, m in (("eye", R, mat), ("cornea", R * 1.05, glass)):
            ob = replace_object(f"medaka_{kind}_{side}", quad_sphere(f"medaka_{kind}_{side}", rad))
            ob.data.materials.append(m)
            ob.data.transform(d.to_track_quat("Z", "Y").to_matrix().to_4x4())   # pupil looks outward
            ob.data.transform(__import__("mathutils").Matrix.Translation(c * MM))
            s = ob.modifiers.new("Subdivision", "SUBSURF")
            s.levels = 1
            out.append(ob)
    return out


# -------------------------------------------------------------------- fins

def build_fin(name, bases, dirs, lengths, t_base=0.30, t_tip=0.05, nseg=6):
    """A closed, tapered quad sheet. One column per entry; bases and dirs in mm, fin normal from neighbours."""
    n = len(bases)
    bm = bmesh.new()
    A, B = [], []
    for i in range(n):
        tan = (bases[min(i + 1, n - 1)] - bases[max(i - 1, 0)]).normalized()
        nrm = dirs[i].cross(tan).normalized()
        a, b = [], []
        for j in range(nseg + 1):
            f = j / nseg
            c = bases[i] + dirs[i] * lengths[i] * f
            t = (t_base + (t_tip - t_base) * f) * (0.6 if i in (0, n - 1) else 1.0)
            a.append(bm.verts.new((c + nrm * t / 2) * MM))
            b.append(bm.verts.new((c - nrm * t / 2) * MM))
        A.append(a)
        B.append(b)
    for i in range(n - 1):
        for j in range(nseg):
            bm.faces.new((A[i][j], A[i + 1][j], A[i + 1][j + 1], A[i][j + 1]))
            bm.faces.new((B[i][j], B[i][j + 1], B[i + 1][j + 1], B[i + 1][j]))
        bm.faces.new((A[i][0], B[i][0], B[i + 1][0], A[i + 1][0]))                     # base
        bm.faces.new((A[i][nseg], A[i + 1][nseg], B[i + 1][nseg], B[i][nseg]))         # outer edge
    for j in range(nseg):
        bm.faces.new((A[0][j], A[0][j + 1], B[0][j + 1], B[0][j]))                     # leading edge
        bm.faces.new((A[n - 1][j], B[n - 1][j], B[n - 1][j + 1], A[n - 1][j + 1]))     # trailing edge
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    ob = replace_object(name, me)
    s = ob.modifiers.new("Subdivision", "SUBSURF")
    s.levels = 1
    return ob


def columns(per_ray, between=1.0, special=None):
    """Ray values interleaved with membrane columns; `special` maps a gap index to its own factor."""
    out = []
    for i, v in enumerate(per_ray):
        out.append(v)
        if i < len(per_ray) - 1:
            f = (special or {}).get(i, between)
            out.append(f * (v + per_ray[i + 1]) / 2)
    return out


def add_fins(sec, sex):
    """Fins from the published proportions (asai2011 means, % of SL) and the look of the scans."""
    SL, M = sec["SL"], sex == "M"
    zc = lambda s: float(np.interp(s, S_BODY, sec["zc"]))
    top = lambda s: zc(s) + float(np.interp(s, S_BODY, sec["r"][:, N // 2]))
    bot = lambda s: zc(s) - float(np.interp(s, S_BODY, sec["r"][:, 0]))
    lerp = lambda a, b, n: [a + (b - a) * i / (n - 1) for i in range(n)]
    back = lambda deg, down=False: Vector((-math.sin(math.radians(deg)), 0, (-1 if down else 1) * math.cos(math.radians(deg))))
    fins = {}
    tag = "M" if M else "F"

    # dorsal: 6 rays, starts at 77.5% SL
    s0, base, h = 0.775, (0.086 if M else 0.075), (0.189 if M else 0.139)
    rel = [0.70, 0.95, 1.0, 1.0, 0.98, 0.80] if M else [0.75, 1.0, 1.0, 0.92, 0.80, 0.62]
    L = columns([x * h * SL for x in rel], 0.93, {4: 0.45} if M else None)   # male: notch before the last ray
    ss = lerp(s0, s0 + base, len(L))
    fins[f"medaka_fin_dorsal_{tag}"] = build_fin(f"medaka_fin_dorsal_{tag}",
        [Vector((-s * SL, 0, top(s) - 0.35)) for s in ss], [back(a) for a in lerp(42, 66, len(L))], L)

    # anal: 18 rays, starts at 61% SL
    s0, base, h = 0.61, (0.266 if M else 0.246), (0.178 if M else 0.138)
    rel = ([0.55, 0.85] + lerp(1.0, 0.88, 16)) if M else ([0.6, 0.9] + lerp(1.0, 0.42, 16))
    L = columns([x * h * SL for x in rel], 0.90 if M else 0.97)               # male: toothed edge
    ss = lerp(s0, s0 + base, len(L))
    fins[f"medaka_fin_anal_{tag}"] = build_fin(f"medaka_fin_anal_{tag}",
        [Vector((-s * SL, 0, bot(s) + 0.35)) for s in ss], [back(a, True) for a in lerp(30, 48, len(L))], L)

    # tail fin: about 20 rays, total length 1.21 x SL, squared-off end
    n = 2 * 20 - 1
    angs = lerp(-24, 24, n)
    zs = lerp(bot(1.0) + 0.15, top(1.0) - 0.15, n)
    fins["medaka_fin_caudal"] = build_fin("medaka_fin_caudal",
        [Vector((-SL + 0.6, 0, z)) for z in zs],
        [Vector((-math.cos(math.radians(a)), 0, math.sin(math.radians(a)))) for a in angs],
        [(0.21 * SL + 0.6) / math.cos(math.radians(a)) * (1 - 0.04 * math.cos(math.radians(a * 3.75))) for a in angs], nseg=8)

    for side, sign in (("L", 1), ("R", -1)):
        # pectoral: 10 rays, length 19% SL, base on the side just behind the gill cover
        n = 2 * 10 - 1
        pts = []
        for t in lerp(0, 1, n):
            p, d = surface_point(sec, 0.275 + 0.02 * t, (30 - 55 * t) if sign > 0 else 180 - (30 - 55 * t))
            pts.append(p - d * 0.3)
        dirs = []
        for t in lerp(0, 1, n):
            el, out = math.radians(28 - 50 * t), math.radians(32)
            dirs.append(Vector((-math.cos(out) * math.cos(el), sign * math.sin(out) * math.cos(el), math.sin(el))).normalized())
        rel = columns([0.7, 0.9, 1.0, 1.0, 0.97, 0.92, 0.85, 0.75, 0.62, 0.5], 0.97)
        fins[f"medaka_fin_pectoral_{side}"] = build_fin(f"medaka_fin_pectoral_{side}", pts, dirs,
                                                        [x * 0.192 * SL for x in rel], t_base=0.22)
        # pelvic: 6 rays, base at 50% SL low on the belly; longer in females
        n = 2 * 6 - 1
        pts = []
        for t in lerp(0, 1, n):
            p, d = surface_point(sec, 0.50 + 0.03 * t, -68 if sign > 0 else 180 + 68)
            pts.append(p - d * 0.3)
        dirs = [Vector((-math.cos(math.radians(a)), sign * 0.18, -math.sin(math.radians(a)))).normalized() for a in lerp(38, 14, n)]
        rel = columns([0.8, 1.0, 1.0, 0.9, 0.78, 0.6], 0.97)
        ln = (0.107 if M else 0.124) * SL
        fins[f"medaka_fin_pelvic_{side}_{tag}"] = build_fin(f"medaka_fin_pelvic_{side}_{tag}", pts, dirs,
                                                            [x * ln for x in rel], t_base=0.20)
    mat = material("medaka_fin", Roughness=0.4, Alpha=1.0)
    for ob in fins.values():
        ob.data.materials.append(mat)
    return fins


# ---------------------------------------------------------- skeleton, sliders

N_SPINE = 30                                           # vertebrae: 29-31 in asai2011
JOINTS = np.concatenate([np.linspace(0.26, 1.0, N_SPINE + 1), [1.145, 1.29]])
CHAIN = [f"spine_{i + 1:02d}" for i in range(N_SPINE)] + ["caudal_1", "caudal_2"]


def chain_weights(s):
    """Weights of a point at body fraction s on the head and the spine chain (tent functions)."""
    u = float(np.interp(s, JOINTS, np.arange(len(JOINTS)), left=-1.0, right=len(CHAIN)))
    if s < JOINTS[0]:
        u = max(-0.5, (s - JOINTS[0]) / (JOINTS[1] - JOINTS[0]))
    w = {"head": min(1.0, max(0.0, 0.5 - u))}
    for k, name in enumerate(CHAIN):
        v = 1 - abs(u - (k + 0.5))
        if k == 0 and u < 0.5:
            v = min(1.0, max(0.0, u + 0.5))
        if k == len(CHAIN) - 1 and u > k + 0.5:
            v = 1.0
        if v > 1e-4:
            w[name] = v
    return w


def build_rig(sec, feat):
    SL = sec["SL"]
    zc = lambda s: float(np.interp(s, S_BODY, sec["zc"]))
    arm = bpy.data.armatures.new("medaka_rig")
    rig = replace_object("medaka_rig", arm)
    rig.show_in_front = True
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.edit_bones

    def bone(name, head, tail, parent=None, connect=False):
        b = eb.new(name)
        b.head, b.tail = Vector(head) * MM, Vector(tail) * MM
        b.align_roll(Vector((0, 0, 1)))
        if parent:
            b.parent, b.use_connect = eb[parent], connect
        return b

    bone("head", (0, 0, zc(0.13)), (-0.26 * SL, 0, zc(0.26)))
    prev = "head"
    for k, name in enumerate(CHAIN):
        a, b = JOINTS[k], JOINTS[k + 1]
        bone(name, (-a * SL, 0, zc(min(a, 1))), (-b * SL, 0, zc(min(b, 1))), prev, True)
        prev = name
    bot = zc(0.09) - float(np.interp(0.09, S_BODY, sec["r"][:, 0]))
    bone("jaw", (-0.09 * SL, 0, bot + 0.5), (0, 0, zc(0.02) - 0.1), "head")
    for side, (c, d) in feat["eyes"].items():
        bone(f"eye_{side}", c, c + d * feat["eye_radius_mm"], "head")
    for side, sign in (("L", 1), ("R", -1)):
        p, d = surface_point(sec, 0.285, 2 if sign > 0 else 178)
        bone(f"pectoral_{side}", p - d * 0.3, p + Vector((-2.0, sign * 1.2, 0)), "spine_01")
        p, d = surface_point(sec, 0.515, -68 if sign > 0 else 248)
        bone(f"pelvic_{side}", p - d * 0.3, p + Vector((-1.5, sign * 0.3, -0.8)), "spine_10")
    bpy.ops.object.mode_set(mode="OBJECT")
    # numbers that drive the swimming wave: a travelling wave of bend down the spine
    rig["swim_bend_deg"], rig["swim_freq_hz"], rig["swim_wavelength"] = 0.0, 3.0, 1.0
    for k, name in enumerate(CHAIN):
        pb = rig.pose.bones[name]
        pb.rotation_mode = "XYZ"
        s_mid = (JOINTS[k] + JOINTS[k + 1]) / 2
        gain = 0.25 + 0.75 * ((s_mid - 0.26) / 1.03) ** 2          # the bend grows toward the tail
        fc = pb.driver_add("rotation_euler", 2)
        drv = fc.driver
        drv.type = "SCRIPTED"
        for var, prop in (("A", "swim_bend_deg"), ("F", "swim_freq_hz"), ("W", "swim_wavelength")):
            v = drv.variables.new()
            v.name = var
            v.targets[0].id = rig
            v.targets[0].data_path = f'["{prop}"]'
        drv.expression = f"radians(A)*{gain:.4f}*sin(2*pi*(F*frame/24-{s_mid:.4f}/W))"
    for name in ("jaw", "eye_L", "eye_R", "pectoral_L", "pectoral_R", "pelvic_L", "pelvic_R"):
        rig.pose.bones[name].rotation_mode = "XYZ"
    return rig


def shape_node_group(SL):
    """Geometry-nodes deformer: body depth, body width and belly fullness as fields over space."""
    name = "medaka_shape"
    if name in bpy.data.node_groups:
        bpy.data.node_groups.remove(bpy.data.node_groups[name])
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    ids = {}
    for label, default, lo, hi in (("Depth", 1.0, 0.8, 1.25), ("Width", 1.0, 0.7, 1.3), ("Belly mm", 0.0, -0.5, 2.0)):
        sk = ng.interface.new_socket(name=label, in_out="INPUT", socket_type="NodeSocketFloat")
        sk.default_value, sk.min_value, sk.max_value = default, lo, hi
        ids[label] = sk.identifier
    n, L = ng.nodes, ng.links
    gin, gout = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
    pos, sep, comb, setp = n.new("GeometryNodeInputPosition"), n.new("ShaderNodeSeparateXYZ"), n.new("ShaderNodeCombineXYZ"), n.new("GeometryNodeSetPosition")
    L.new(pos.outputs[0], sep.inputs[0])

    def math_(op, a, b=None):
        m = n.new("ShaderNodeMath")
        m.operation = op
        for i, x in enumerate((a, b)):
            if x is None:
                continue
            if isinstance(x, (int, float)):
                m.inputs[i].default_value = x
            else:
                L.new(x, m.inputs[i])
        return m.outputs[0]

    oy = math_("MULTIPLY", sep.outputs["Y"], math_("SUBTRACT", gin.outputs["Width"], 1.0))
    oz = math_("MULTIPLY", sep.outputs["Z"], math_("SUBTRACT", gin.outputs["Depth"], 1.0))
    s = math_("DIVIDE", sep.outputs["X"], -SL * MM)
    t = math_("DIVIDE", math_("SUBTRACT", s, 0.40), 0.16)
    bump = math_("EXPONENT", math_("MULTIPLY", math_("MULTIPLY", t, t), -1.0))
    below = math_("MINIMUM", math_("MAXIMUM", math_("DIVIDE", sep.outputs["Z"], -4.0 * MM), 0.0), 1.0)
    belly = math_("MULTIPLY", math_("MULTIPLY", bump, below), math_("MULTIPLY", gin.outputs["Belly mm"], -MM))
    L.new(oy, comb.inputs["Y"])
    L.new(math_("ADD", oz, belly), comb.inputs["Z"])
    L.new(gin.outputs["Geometry"], setp.inputs["Geometry"])
    L.new(comb.outputs[0], setp.inputs["Offset"])
    L.new(setp.outputs["Geometry"], gout.inputs["Geometry"])
    return ng, ids


def assemble(sec, feat, rig):
    """Weights and modifiers on every part: shape sliders, then the skeleton, then smoothing."""
    SL = sec["SL"]
    ng, ids = shape_node_group(SL)
    rig["shape_depth"], rig["shape_width"], rig["shape_belly_mm"] = 1.0, 1.0, 0.0
    lip_z = float(np.interp(0.02, S_BODY, sec["zc"])) + 0.2
    notes = []
    for ob in list(collection().objects):
        if ob.type != "MESH" or ob.name.startswith("sections"):
            continue
        levels = {m.type: (m.levels, m.render_levels) for m in ob.modifiers if m.type == "SUBSURF"}.get("SUBSURF", (1, 2))
        ob.modifiers.clear()
        ob.vertex_groups.clear()
        groups = {}

        def add(i, name, w):
            if name not in groups:
                groups[name] = ob.vertex_groups.new(name=name)
            groups[name].add([i], w, "REPLACE")

        single = None
        for key in ("eye_L", "eye_R", "pectoral_L", "pectoral_R", "pelvic_L", "pelvic_R"):
            if key in ob.name.replace("cornea", "eye").replace("fin_", ""):
                single = key
        for v in ob.data.vertices:
            if single:
                add(v.index, single, 1.0)
                continue
            s = -v.co.x / MM / SL
            w = chain_weights(s)
            if ob.name == "medaka_body" and s < 0.085:
                jaw = max(0.0, 1 - s / 0.085) * min(1.0, max(0.0, (lip_z - v.co.z / MM) / 0.5))
                w["head"] = w.get("head", 0) * (1 - jaw)
                if jaw > 1e-4:
                    w["jaw"] = jaw
            for name, x in w.items():
                add(v.index, name, x)
        gm = ob.modifiers.new("Shape", "NODES")
        gm.node_group = ng
        for label, prop in (("Depth", "shape_depth"), ("Width", "shape_width"), ("Belly mm", "shape_belly_mm")):
            try:
                # Blender 5: modifier inputs live under properties.inputs.<identifier>.value
                fc = ob.driver_add(f'modifiers["Shape"].properties.inputs.{ids[label]}.value')
                fc.driver.type = "AVERAGE"
                var = fc.driver.variables.new()
                var.targets[0].id = rig
                var.targets[0].data_path = f'["{prop}"]'
            except Exception as e:                      # fall back to plain values on the modifier
                notes.append(f"{ob.name}: no driver for {label}: {e}")
        am = ob.modifiers.new("Armature", "ARMATURE")
        am.object = rig
        sm = ob.modifiers.new("Subdivision", "SUBSURF")
        sm.levels, sm.render_levels = levels
    return notes


def set_sex(sex):
    """Show the male or the female fin set."""
    for ob in collection().objects:
        if ob.name.endswith(("_M", "_F")):
            hide = not ob.name.endswith("_" + sex)
            ob.hide_set(hide)
            ob.hide_render = hide
    bpy.data.objects["medaka_rig"]["sex"] = sex


def frozen_report():
    """Each visible part as it would be exported: smoothed, posed, then checked for holes."""
    dg = bpy.context.evaluated_depsgraph_get()
    out, vol = {}, 0.0
    for ob in collection().objects:
        if ob.type != "MESH" or ob.hide_get() or ob.name.startswith("sections"):
            continue
        bm = bmesh.new()
        bm.from_object(ob, dg)
        open_edges = sum(1 for e in bm.edges if not e.is_manifold)
        v = bm.calc_volume() / MM ** 3
        out[ob.name] = [len(bm.faces), open_edges, round(v, 2)]
        if "cornea" not in ob.name:
            vol += v
        bm.free()
    out["total_volume_mm3"] = round(vol, 1)
    return out


def build(sex="F"):
    sec_raw = measure_sections()
    sec = tidy_sections(sec_raw)
    sections_object("sections_1_raw", dict(sec_raw, r=np.where(np.isnan(sec_raw["raw"]), sec_raw["r"], sec_raw["raw"]))).hide_set(True)
    sections_object("sections_2_tidy", sec).hide_set(True)
    body = build_body(sec)
    fit_to_sections(body)
    feat = add_features(body, sec)
    sub = body.modifiers.new("Subdivision", "SUBSURF")
    sub.levels, sub.render_levels = 2, 3
    for p in body.data.polygons:
        p.use_smooth = True
    body.data.materials.append(material("medaka_body", Roughness=0.35))
    add_eyes(feat)
    for sx in ("F", "M"):
        add_fins(sec, sx)
    rig = build_rig(sec, feat)
    notes = assemble(sec, feat, rig)
    set_sex(sex)
    return {"sec": sec, "feat": feat, "notes": notes}
