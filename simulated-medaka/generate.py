"""Assemble one synthetic sequence: the tub (scene), a shoal of medaka from the saved asset files, and
their motion (behaviour) written onto their skeletons. Saves a .blend ready for render.py and a
JSON description beside it.

    blender -b -P generate.py -- --out data/seq/NAME [--seed 1] [--frames 150] [--fish 14]
        [--size 1920x1080] [--quality cheap|full] [--params '{"fstop": 2.2, ...}']

The fish are appended, whole, from assets/medaka.blend (collection "medaka" or "medaka_male"): geometry, skeleton,
drivers and materials come from there untouched, so a rebuilt or reshaded asset file is picked up by simply
generating again. What this script changes on each appended copy is limited to:
  - size (the skeleton object's scale), position and pose keys;
  - the drivers' clock: "F*frame/24" (tail wave) and "PH*frame/24" (pectoral sculling) are replaced by keyed
    phase properties, so beat rate can follow speed without the wave jumping, at any frame rate;
  - pass_index on its objects, for the label passes;
  - with --quality cheap, modifier levels and visibility of parts too small to matter at footage size (see CHEAP).
If the drivers are ever written differently the replacement simply does not match and the script says so.
"""
import argparse
import json
import math
import os
import re
import runpy
import sys
import time

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))                  # everything is found from here: nothing outside this folder is read
DATA = os.environ.get("SIMULATED_MEDAKA_DATA", os.path.join(HERE, "data"))
sys.path.insert(0, os.path.join(HERE, "scene"))
import behaviour      # noqa: E402
import water          # noqa: E402

scene_mod = runpy.run_path(os.path.join(HERE, "scene", "scene.py"))

# What the shoal is made of. Fitted to the sample footage: pale blue-white fish of mixed sizes.
SHOAL = dict(
    count=26,                                 # about 10 in view at a time, as in the footage
    looks={"tub": 1.0},                       # the look assets/medaka.blend is saved with: the pale blue-white fish of the sample footage
    length_mm=(14.0, 30.0),                   # standard length, uniform
    girth_width=(1.00, 1.25), girth_depth=(0.95, 1.12),   # width and depth factors. By eye the footage's fish are a little plumper
             # from above than the model; not measured (blob widths in the footage leave out fins, masks here include them)
    collections={"F": "medaka", "M": "medaka_male"},      # the collection to append from each asset file, by sex
    male_share=0.5,                           # used only where the asset file's male is shaded (see has_collection)
)
# The cheaper fish. At footage size a fish is 100-450 px long at 1920 px width (twice that at 3840).
CHEAP = dict(body_subdivision=3,              # must stay at the asset's 3: the scales object (geometry nodes) follows the
                                              # skin point for point, and at 2 every bent fish grew glassy sheets (scales
                                              # stretched between wrong points). Found by isolation, one change at a time.
             other_subdivision=1,             # eyes, teeth, gills, organs: asset renders them at 2
             hide=("teeth", "gill_arches"),   # never seen from above
             )
FULL = dict(body_subdivision=3, other_subdivision=2, hide=())


def has_collection(path, collection):
    with bpy.data.libraries.load(path, link=False) as (src, _dst):
        return collection in src.collections


def append_fish(path, collection, k):
    """Append one copy of the asset's fish collection. Returns (collection, rig, objects)."""
    before = set(bpy.data.collections)
    with bpy.data.libraries.load(path, link=False) as (src, dst):
        if collection not in src.collections:
            raise RuntimeError(f"{path} has no collection {collection!r}")
        dst.collections = [collection]
    coll = dst.collections[0]
    coll.name = f"fish_{k:02d}"
    coll.hide_render = coll.hide_viewport = False              # the asset files keep the male's collection switched off for render
    bpy.context.scene.collection.children.link(coll)
    rigs = [ob for ob in coll.objects if ob.type == "ARMATURE"]
    if len(rigs) != 1:
        raise RuntimeError(f"{path}: expected one skeleton in {collection!r}, found {len(rigs)}")
    return coll, rigs[0], list(coll.objects)


def reclock(rig, fps):
    """Point the drivers' rhythms at keyed phase properties. Returns how many drivers were changed."""
    rig["swim_phase"] = 0.0
    rig["pec_phase"] = 0.0
    n = 0
    for d in rig.animation_data.drivers:
        e = d.driver.expression
        new = e.replace("F*frame/24", "SWP").replace("PH*frame/24", "PCP")
        new = re.sub(r"frame/24\b", f"frame/{fps:.4f}", new)          # what is left (breathing) keeps real time
        if new == e:
            continue
        for name, prop in (("SWP", "swim_phase"), ("PCP", "pec_phase")):
            if name in new and name not in d.driver.variables:
                v = d.driver.variables.new()
                v.name, v.type = name, "SINGLE_PROP"
                v.targets[0].id = rig
                v.targets[0].data_path = f'["{prop}"]'
        d.driver.expression = new
        n += 1
    return n


def set_quality(objects, q):
    for ob in objects:
        if ob.type != "MESH":
            continue
        part = ob.name.split(".")[0]
        is_body = part.endswith("_body")
        for m in ob.modifiers:
            if m.type == "SUBSURF":
                lv = q["body_subdivision"] if is_body else q["other_subdivision"]
                m.levels = m.render_levels = min(m.render_levels, lv)
        if any(part.endswith("_" + h) for h in q["hide"]):
            ob.hide_render = ob.hide_viewport = True


TAIL_TWIST = {"spine_28": 0.15, "spine_29": 0.25, "spine_30": 0.60}


def size_fins(rig, appearance):
    """Side fins smaller, the tail fin larger or smaller and its free edge rounder (the outer rays shorter), by this
    fish's own factors."""
    for bone in rig.pose.bones:
        if bone.name.startswith("pectoral_base"):
            bone.scale = (appearance.get("pectoral", 1.0),) * 3
        elif bone.name.startswith("caudal_ray") and bone.name.endswith("_a"):
            out = abs(int(bone.name[len("caudal_ray"):-2]) - 5) / 4.0          # 0 for the middle ray of the nine, 1 for the outer two
            bone.scale = (1.0, appearance.get("caudal", 1.0) * (1.0 - appearance.get("caudal_round", 0.0) * out ** 2), 1.0)


def key_curve(action, datablock, path, index, frames, values):
    fc = action.fcurve_ensure_for_datablock(datablock, path, index=index)
    n = len(frames)
    fc.keyframe_points.clear()
    fc.keyframe_points.add(n)
    co = np.empty(2 * n, np.float32)
    co[0::2], co[1::2] = frames, values
    fc.keyframe_points.foreach_set("co", co)
    fc.keyframe_points.foreach_set("interpolation", np.full(n, 1, np.int32))      # linear
    fc.update()


def animate(rig, k, sim, i, scale, frame0):
    """Write fish i of the simulation onto a skeleton: where it is, how it lies, and its controls."""
    n = sim["pos"].shape[1]
    frames = np.arange(frame0, frame0 + n, dtype=np.float32)
    rig.rotation_mode = "XYZ"                                  # roll about its own length, then pitch, then heading
    yaw, pitch, roll = np.unwrap(sim["yaw"][i]), sim["pitch"][i], sim["roll"][i]
    # the head swings a little against the tail (recoil), in time with the tail wave
    bend, ph = sim["ctl"]["swim_bend_deg"][i], sim["ctl"]["swim_phase"][i]
    yaw_out = yaw + np.radians(0.9 * bend) * np.sin(2 * math.pi * (ph - 0.18))
    SL = behaviour.MODEL_SL * scale
    loc = np.zeros((n, 3))
    for f in range(n):                                         # the snout (the model's origin) leads the pivot
        R = Euler((roll[f], -pitch[f], yaw_out[f]), "XYZ").to_matrix()
        loc[f] = sim["pos"][i, f] + np.array(R @ Vector((behaviour.PIVOT * SL, 0, 0)))
    if rig.animation_data is None:
        rig.animation_data_create()
    act = bpy.data.actions.new(f"fish_{k:02d}_motion")
    rig.animation_data.action = act
    for a in range(3):
        key_curve(act, rig, "location", a, frames, loc[:, a])
    for a, v in enumerate((roll, -pitch, yaw_out)):
        key_curve(act, rig, "rotation_euler", a, frames, v)
    for name, v in sim["ctl"].items():
        if name == "tail_twist_deg":                           # not one of the asset's controls: turned about the last joints' own length
            for bone, share in TAIL_TWIST.items():
                if bone in rig.pose.bones:
                    key_curve(act, rig, f'pose.bones["{bone}"].rotation_euler', 1, frames, np.radians(v[i]) * share)
            continue
        if name not in rig:
            rig[name] = 0.0
        key_curve(act, rig, f'["{name}"]', 0, frames, v[i])
    for name, v in (("swim_freq_hz", 0.0), ("pec_beat_hz", 0.0)):
        if name in rig:
            rig[name] = v


# How one fish differs from the next of the same variety: a small, natural spread about the look's own values
# (shade_gummy.LOOKS). (low, high) is where the middle 95% lie; the draw is a clipped normal about the midpoint.
# Tuned by eye on data/study/cast_sheet.jpg: seen side by side the fish differ, each still reads as the same kind.
CAST_SPREAD = {
    "tub": dict(melanin=(0.02, 0.26),        # black cells: from a clean white head to one with fine grey speckles
                leucin=(0.84, 1.0),          # the white coat: a little flesh showing through, or none
                xanthin=(0.0, 0.05),         # a trace of warmth
                window=(0.50, 0.70),         # how much the inside shows through the flank
                body_light=(0.74, 1.0),      # how far forward the blue band on the back runs (the plainest difference from above)
                fin_white=(0.48, 0.72), fin_hide=(0.24, 0.38), fin_solid=(0.11, 0.20),      # whiter or clearer fins
                eye_blue=(0.65, 1.0),
                white=(0.90, 1.0),           # not a shader setting: the white coat's brightness, as a share of shade_gummy.WHITE
                tint=(-0.035, 0.035)),       # nor this: the coat a touch warmer (+: more red, less blue) or cooler
    # as compared with the footage fish by fish on 2026-12-30 (fishnet-results/compare): whiter and more solid, the
    # blue band from none to most of the back, side fins small and faint, the tail fin a plain pale fan; and wider
    "tub2": dict(melanin=(0.04, 0.50), leucin=(0.88, 1.0), xanthin=(0.0, 0.10),
                 window=(0.25, 0.62), body_light=(0.10, 0.85),
                 fin_white=(0.30, 0.80), fin_hide=(0.25, 0.62), fin_solid=(0.12, 0.36),
                 eye_blue=(0.3, 1.0), white=(0.92, 1.08), tint=(-0.02, 0.06),
                 pectoral=(0.50, 0.95), caudal=(0.95, 1.35)),     # not shader settings: fin sizes against the asset's
    # as tub2, with the fins of the footage's close-ups of 2026-12-31 (fishnet-results/d/fins): a nearly clear film, a
    # pale rim and rays from faint to plain, the tail a rounded fan; side fins from faint to showing
    "tub3": dict(melanin=(0.04, 0.50), leucin=(0.88, 1.0), xanthin=(0.0, 0.10),
                 window=(0.25, 0.62), body_light=(0.10, 0.85),
                 fin_white=(0.15, 0.75), fin_hide=(0.06, 0.38), fin_solid=(0.12, 0.36), fin_rim=(0.25, 0.95), fin_rays=(0.15, 0.85),
                 eye_blue=(0.3, 1.0), white=(0.92, 1.08), tint=(-0.02, 0.06),
                 pectoral=(0.55, 1.05), caudal=(1.0, 1.4), caudal_round=(0.25, 0.60)),
}
NOT_SHADER = ("white", "tint", "pectoral", "caudal", "caudal_round")
CAST_SIZE = 60
# What the asset files were shaded with beyond shade_gummy.LOOKS[look], so that a fish made again without any
# change of its own comes out as the asset's (checked by rendering the two side by side)
CAST_BASE = {"tub": {"iridophore": 1.0}, "tub2": {"iridophore": 1.0}, "tub3": {"iridophore": 1.0}}


def cast(cast_seed, n=CAST_SIZE, shoal=None):
    """The individuals a sequence can draw its fish from: the same list for the same seed, whatever the sequence.
    Each: individual_id (1..n), look, sex, standard_length_mm, girth [width, depth], appearance {parameter: value}."""
    shoal = shoal or SHOAL
    out = []
    looks = sorted(shoal["looks"])
    pw = np.array([shoal["looks"][l] for l in looks], float)
    for i in range(n):
        r = np.random.default_rng([int(cast_seed), 9173, i])       # one generator each: a longer cast keeps its first members
        look = looks[int(r.choice(len(looks), p=pw / pw.sum()))]
        app = {}
        for name, (lo, hi) in CAST_SPREAD.get(look, {}).items():
            app[name] = round(float(np.clip(r.normal((lo + hi) / 2, (hi - lo) / 4), lo - (hi - lo) * 0.15, hi + (hi - lo) * 0.15)), 4)
            app[name] = app[name] if name == "tint" else max(0.0, app[name])
        for name in ("leucin", "body_light", "eye_blue", "white", "fin_white", "fin_hide", "fin_rim", "fin_rays"):
            if name in app:
                app[name] = min(1.2 if name == "white" and look != "tub" else 1.0, app[name])
        app["seed"] = round(float(r.uniform(0, 50)), 3)             # where the speckles and scale flecks fall
        out.append({"individual_id": i + 1, "look": look, "sex": "M" if r.uniform() < shoal["male_share"] else "F",
                    "standard_length_mm": round(float(r.uniform(*shoal["length_mm"])), 3),
                    "girth": [round(float(r.uniform(*shoal["girth_width"])), 4), round(float(r.uniform(*shoal["girth_depth"])), 4)],
                    "appearance": app})
    return out


_gummy = None


def reshade(objects, k, look_name, appearance):
    """Give fish k its own skin, scale, eye and body-lining materials: the look's values with this individual's in
    their place. The asset's meshes already carry what the materials read, so only the materials are made again."""
    global _gummy
    if _gummy is None:
        _gummy = runpy.run_path(os.path.join(HERE, "fish", "shade_gummy.py"))
    look = dict(_gummy["WILD"])
    look.update(_gummy["LOOKS"][look_name])
    look.update(CAST_BASE.get(look_name, {}))
    look.update({name: v for name, v in appearance.items() if name not in NOT_SHADER})
    fish = {"prefix": f"fish{k:02d}"}
    # the coat's own colour is a constant of shade_gummy, read when a material is made: set for this fish, put back after
    home = _gummy["skin_material"].__globals__
    white0 = home["WHITE"]
    w, t = appearance.get("white", 1.0), appearance.get("tint", 0.0)
    home["WHITE"] = (white0[0] * w * (1 + t), white0[1] * w, white0[2] * w * (1 - t))
    try:
        _reshade(objects, fish, look)
    finally:
        home["WHITE"] = white0


def _reshade(objects, fish, look):
    for ob in objects:
        if ob.type != "MESH":
            continue
        base = ob.name.split(".")[0]
        if base.endswith("_body"):
            ob.data.materials[0] = _gummy["skin_material"](fish, look)
        elif base.endswith("_scales"):
            ob.data.materials[0] = _gummy["scale_material"](fish, look)
        elif "_eye_" in base:
            eye = _gummy["eye_material"](fish, look)
            ob.data.materials[0] = ob.data.materials[1] = eye
        elif base.endswith("_in_cavity_lining"):
            co = [v.co for v in ob.data.vertices]
            box = (tuple(min(c[i] for c in co) for i in range(3)), tuple(max(c[i] for c in co) for i in range(3)))
            ob.data.materials[0] = _gummy["lining_material"](fish, look, box)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--fish", type=int)
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--quality", default="cheap", choices=("cheap", "full"))
    ap.add_argument("--asset", default=os.path.join(HERE, "assets", "medaka.blend"),
                    help="the file holding the fish: collections \"medaka\" (female) and \"medaka_male\"")
    ap.add_argument("--params", default="{}", help="JSON: overrides of scene.PARAMS")
    ap.add_argument("--shoal", default="{}", help="JSON: overrides of SHOAL")
    ap.add_argument("--behaviour", default="{}", help="JSON: overrides of behaviour.PARAMS")
    ap.add_argument("--no-fish", action="store_true")
    ap.add_argument("--cast-seed", type=int, help="draw the fish from the cast of this seed (see cast()): individuals that differ a "
                    "little in look and keep their identity from one sequence to the next. Without it: identical fish, as before")
    ap.add_argument("--cast-size", type=int, default=CAST_SIZE)
    ap.add_argument("--cast-pick", help="comma-separated individual_ids to use, in place of a random draw (for comparing)")
    ap.add_argument("--backdrop", choices=("scene", "plate", "matched"),
                    help="scene: the generic built tub; plate: the fish-free photograph flat under the water; "
                         "matched: the footage's tub rebuilt in 3D from that photograph (needs real/fit_plate.py run once)")
    ap.add_argument("--still", action="store_true", help="flat water: no ripples (for comparing against the photograph)")
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    over = json.loads(a.params)
    over.setdefault("seed", a.seed)
    study = os.path.join(DATA, "study")
    if a.backdrop:
        over["backdrop"] = a.backdrop
    if over.get("backdrop") == "plate":
        over.setdefault("plate_image", os.path.join(study, "background_2160.png"))
    if over.get("backdrop") == "matched":
        over.setdefault("matched_dir", os.path.join(HERE, "assets", "tub_calm"))
    over["resolution"] = tuple(int(v) for v in a.size.split("x"))
    made = scene_mod["build"](over)
    P = made["params"]
    fps = P["fps"]
    sc.frame_start, sc.frame_end = 1, a.frames

    shoal = dict(SHOAL)
    shoal.update(json.loads(a.shoal))
    n = 0 if a.no_fish else (a.fish or shoal["count"])
    if n > 60:
        raise SystemExit("at most 60 fish: the visible label pass numbers them in one colour channel")
    looks = list(shoal["looks"])
    pw = np.array([shoal["looks"][l] for l in looks], float)
    fish_look = [looks[j] for j in rng.choice(len(looks), n, p=pw / pw.sum())]
    SLs = rng.uniform(*shoal["length_mm"], n) * 1e-3
    members = None
    if a.cast_seed is not None and n:
        everyone = cast(a.cast_seed, a.cast_size, shoal)
        if a.cast_pick:
            ids = [int(v) for v in a.cast_pick.split(",")]
            assert len(ids) == n, "--cast-pick must name as many individuals as --fish"
        else:
            if n > len(everyone):
                raise SystemExit(f"{n} fish asked for from a cast of {len(everyone)}")
            ids = sorted(int(v) + 1 for v in np.random.default_rng([a.seed, 4421]).choice(len(everyone), n, replace=False))
        members = [everyone[i - 1] for i in ids]
        fish_look = [m["look"] for m in members]
        SLs = np.array([m["standard_length_mm"] for m in members]) * 1e-3
    tank = behaviour.make_tank(P)
    tank["home_centre"] = [0.6 * P["cam_xy"][k] + 0.4 * P["pot_centre"][k] for k in (0, 1)]      # over the bowl, where the footage's fish gather
    if P["backdrop"] == "matched":                             # where the plants are, as the fish meet them at mid depth
        import matched
        with open(os.path.join(P["matched_dir"], "fit.json")) as fh:
            fit = json.load(fh)
        dens = matched._pixels(os.path.join(P["matched_dir"], "plants.png"))[..., 0]
        step = 0.004
        gx = np.arange(tank["centre"][0] - tank["half"][0], tank["centre"][0] + tank["half"][0] + step, step)
        gy = np.arange(tank["centre"][1] - tank["half"][1], tank["centre"][1] + tank["half"][1] + step, step)
        X, Y = np.meshgrid(gx, gy)
        depths, maps = [0.02, 0.05, 0.09, 0.14, 0.20, 0.27], []
        for dz in depths:                                      # by line of sight: what the camera sees over a fish at that depth
            pix = matched.project(fit, np.stack([X.ravel(), Y.ravel(), np.full(X.size, -dz)], 1))
            u = np.clip(pix[:, 0] / fit["size"][0] * dens.shape[1], 0, dens.shape[1] - 1).astype(int)
            v = np.clip(pix[:, 1] / fit["size"][1] * dens.shape[0], 0, dens.shape[0] - 1).astype(int)
            inside = (pix[:, 0] >= 0) & (pix[:, 0] < fit["size"][0]) & (pix[:, 1] >= 0) & (pix[:, 1] < fit["size"][1])
            maps.append(np.where(inside, dens[v, u], 0.0).reshape(X.shape))      # out of the picture: unknown, taken as open
        maps = np.array(maps)
        tank["cover"] = {"x0": float(gx[0]), "y0": float(gy[0]), "step": step, "depths": depths,
                         "maps": np.round(maps / max(maps.max(), 1e-6), 3).tolist()}
    sim = behaviour.simulate(n, a.frames, fps, tank, SLs, seed=a.seed, params=json.loads(a.behaviour)) if n else None
    shared = behaviour.intersections(sim) if n else 0
    print(f"SYNTH gen fish sharing space: {shared} (pair, frame)s", flush=True)
    if shared:
        raise SystemExit("SYNTH error: fish pass through one another in this simulation")
    quality = CHEAP if a.quality == "cheap" else FULL
    fish_meta = []
    for i in range(n):
        k = i + 1
        path = a.asset
        sex = "M" if rng.uniform() < shoal["male_share"] and has_collection(path, shoal["collections"]["M"]) else "F"
        if members:
            sex = members[i]["sex"] if has_collection(path, shoal["collections"][members[i]["sex"]]) else "F"
        coll, rig, objects = append_fish(path, shoal["collections"][sex], k)
        changed = reclock(rig, fps)
        if changed == 0:
            print(f"SYNTH warning: no driver of {path} matched the clock replacement; tail beat will not follow speed")
        set_quality(objects, quality)
        scale = SLs[i] / behaviour.MODEL_SL
        gy, gz = rng.uniform(*shoal["girth_width"]), rng.uniform(*shoal["girth_depth"])
        if members:
            gy, gz = members[i]["girth"]
            reshade(objects, k, fish_look[i], members[i]["appearance"])
            size_fins(rig, members[i]["appearance"])
        rig.scale = (scale, scale * gy, scale * gz)
        for ob in objects:
            ob.pass_index = k if ob.name.split(".")[0].endswith("_body") else 100 + k
        animate(rig, k, sim, i, scale, sc.frame_start)
        fish_meta.append({"track_id": k, "look": fish_look[i], "sex": sex, "standard_length_mm": float(SLs[i] * 1e3),
                          "scale": float(scale), "girth": [float(gy), float(gz)], "rig": rig.name, "collection": coll.name,
                          "asset": os.path.basename(path), "asset_mtime": os.path.getmtime(path)})
        if members:
            fish_meta[-1].update(individual_id=members[i]["individual_id"], appearance=dict(members[i]["appearance"]))
        print(f"SYNTH fish {k}/{n} {fish_look[i]} SL {SLs[i] * 1e3:.1f} mm  ({time.time() - t0:.0f}s)", flush=True)

    spec = {"waves": [] if a.still else water.make_waves(rng), "rings": [water.make_ring(x, y, t) for x, y, t in (sim["rings"] if sim else [])]}
    meta = {"name": os.path.basename(os.path.normpath(a.out)), "seed": a.seed, "frames": a.frames, "fps": fps,
            "frame_start": sc.frame_start, "quality": a.quality, "scene_params": P, "camera": made["camera"],
            "water": spec, "fish": fish_meta, "tank": tank, "cast_seed": a.cast_seed, "cast_size": a.cast_size if a.cast_seed is not None else None,
            "behaviour_params": {**behaviour.PARAMS, **json.loads(a.behaviour)}}
    if sim:
        meta["sim"] = {"pos": sim["pos"].round(5).tolist(), "yaw": sim["yaw"].round(4).tolist(), "speed": sim["speed"].round(5).tolist(),
                       "mood": sim["mood"].tolist()}
    if tank.get("cover"):
        tank["cover"].pop("_a", None)
    with open(os.path.join(a.out, "sequence.json"), "w") as fh:
        json.dump(meta, fh)
    sc["synth_meta"] = "sequence.json"
    sc.render.engine = "CYCLES"
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(a.out, "scene.blend"), compress=True)
    print(f"SYNTH generated {a.out} in {time.time() - t0:.0f}s", flush=True)


main()
