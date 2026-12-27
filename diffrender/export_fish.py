"""Export the frozen fish of a model library file to arrays Mitsuba can load (run inside headless Blender).

    Blender -b --factory-startup -P diffrender/export_fish.py -- \
        data/diffrender/input/model_male_gold.blend data/diffrender/input/model_male_gold.json data/diffrender/mesh

Appends the collection named in the json, evaluates every mesh with its modifiers (the lattice cages), triangulates,
and writes one .npz per mesh and material slot to the output folder:
    V [n,3] float32 world positions (m)     N [n,3] vertex normals      F [m,3] uint32 triangles
    uv [n,2] (the first corner's UV of each vertex: seams are not split; body only)
    s, theta, fin, fin_level, ray_u, part, orbit [n] float32: the body's point attributes, in vertex order
Names: <key>.npz, or <key>__<slot>.npz when a mesh has several material slots (key as in the json's "parts").
Also cages.npz (the body cage's points, rest and deformed, for experiments) and export.json (what was written).
Nothing is decimated: the body goes out at its full 630k vertices.
"""

import json
import os
import sys

import bpy
import numpy as np

blend, meta_path, out = sys.argv[sys.argv.index("--") + 1:][:3]
meta = json.load(open(meta_path))
os.makedirs(out, exist_ok=True)

with bpy.data.libraries.load(blend, link=False) as (src, dst):
    dst.collections = [c for c in src.collections if c == meta["collection"]]
bpy.context.scene.collection.children.link(dst.collections[0])
dst.collections[0].hide_viewport = False   # the library's collection is disabled in viewports: left so, nothing in
for ob in dst.collections[0].all_objects:  # it is evaluated and the cages deform nothing
    ob.hide_viewport = False
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()

ATTRS = ("s", "theta", "fin", "fin_level", "ray_u", "part", "orbit")
written = {}
for key, name in meta["parts"].items():
    ob = bpy.data.objects[name]
    eo = ob.evaluated_get(dg)
    me = eo.to_mesh()
    me.calc_loop_triangles()
    nv, nt = len(me.vertices), len(me.loop_triangles)
    V = np.zeros(nv * 3, np.float32)
    me.vertices.foreach_get("co", V)
    V = V.reshape(-1, 3)
    M = np.array(eo.matrix_world, np.float64)
    V = (V @ M[:3, :3].T + M[:3, 3]).astype(np.float32)
    N = np.zeros(nv * 3, np.float32)
    me.vertex_normals.foreach_get("vector", N)
    N = N.reshape(-1, 3) @ np.linalg.inv(M[:3, :3]).astype(np.float32)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)
    F = np.zeros(nt * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", F)
    F = F.reshape(-1, 3)
    slot = np.zeros(nt, np.int32)
    me.loop_triangles.foreach_get("material_index", slot)
    data = {}
    for a in ATTRS:
        if a in me.attributes and me.attributes[a].domain == "POINT":
            d = np.zeros(nv, np.int32 if me.attributes[a].data_type == "INT" else np.float32)
            me.attributes[a].data.foreach_get("value", d)
            data[a] = d.astype(np.float32)
    if me.uv_layers:
        luv = np.zeros(len(me.loops) * 2, np.float32)
        me.uv_layers[0].data.foreach_get("uv", luv)
        lv = np.zeros(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", lv)
        uv = np.zeros((nv, 2), np.float32)
        uv[lv[::-1]] = luv.reshape(-1, 2)[::-1]          # the first corner of each vertex wins
        data["uv"] = uv
    slots = [m.name if m else None for m in ob.data.materials]
    for i in np.unique(slot):
        f = F[slot == i]
        used = np.unique(f)
        remap = np.full(nv, -1, np.int64)
        remap[used] = np.arange(len(used))
        stem = key.replace("match_male_gold_", "") + (f"__{i}" if len(np.unique(slot)) > 1 else "")
        np.savez(os.path.join(out, stem + ".npz"), V=V[used], N=N[used], F=remap[f].astype(np.uint32),
                 **{k: v[used] for k, v in data.items()})
        written[stem] = dict(object=name, slot=int(i), material=slots[i] if i < len(slots) else None,
                             vertices=int(len(used)), triangles=int(len(f)))
    base = np.zeros(len(ob.data.vertices) * 3, np.float32)
    ob.data.vertices.foreach_get("co", base)
    moved = np.abs(base.reshape(-1, 3).astype(np.float64) @ M[:3, :3].T + M[:3, 3] - V).max()
    written[stem]["max_cage_displacement_m"] = float(moved)       # how far the cages move this mesh from its rest shape
    eo.to_mesh_clear()

lat = bpy.data.objects[meta["cages"]["body"]]
ld = lat.data
np.savez(os.path.join(out, "cages.npz"),
         body_rest=np.array([p.co[:] for p in ld.points], np.float32),
         body_deformed=np.array([p.co_deform[:] for p in ld.points], np.float32),
         body_dims=np.array([ld.points_u, ld.points_v, ld.points_w]),
         body_matrix=np.array(lat.matrix_world, np.float32))
json.dump(dict(blender=bpy.app.version_string, source=os.path.basename(blend), meshes=written, view=meta["view"]),
          open(os.path.join(out, "export.json"), "w"), indent=1)
print("exported", {k: (v["vertices"], v["triangles"]) for k, v in written.items()})
