"""Small experiment: can geometry be fitted through Mitsuba's silhouette gradients on this fish?

    data/diffrender/venv/bin/python diffrender/geom_probe.py [--iters 80] [--spp 16] [--width 280] [--integrator direct_projective]

The body (matte grey, the agreement test's lamp) is bent by a coarse cage of our own: NX x NZ control points over
its bounding box in the side view, each moving the nearby vertices up or down (bilinear weights), a stand-in for
the project's lattice cages. The target is the body as exported; the start has every control point pushed by up
to +-0.6 mm at random; Adam must bring the offsets back to zero from the picture alone.

The projective integrators accept perspective cameras only (Mitsuba 3.10: "Only perspective cameras are
supported"), so the side view is taken from 3 m with a field of view under one degree, which is orthographic
for practical purposes. With --integrator prb the same run is made WITHOUT silhouette gradients, to show what
they add.

Writes data/diffrender/geom/result_<integrator>.json and sheet_<integrator>.png.
"""

import json
import math
import os
import sys
import time

import numpy as np
from PIL import Image

import fishmi
from agree_mitsuba import label

mi, dr = fishmi.mi, fishmi.dr
NX, NZ = 8, 3


def arg(name, default, kind=float):
    return kind(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def main():
    iters, spp, width = arg("--iters", 80, int), arg("--spp", 16, int), arg("--width", 280, int)
    kind = arg("--integrator", "direct_projective", str)
    out = os.path.join(fishmi.DATA, "geom")
    os.makedirs(out, exist_ok=True)
    spec = json.load(open(os.path.join(fishmi.DATA, "agree", "scene.json")))
    cam = spec["camera"]
    target_pt, d = np.array(cam["target"]), np.array(cam["direction"]) / np.linalg.norm(cam["direction"])
    far = 3.0
    sensor = {"type": "perspective", "fov": 2 * math.degrees(math.atan(cam["span"] / 2 / far)), "fov_axis": "x",
              "near_clip": 0.1, "far_clip": 10.0,
              "to_world": mi.ScalarTransform4f().look_at(origin=(target_pt + d * far).tolist(), target=target_pt.tolist(), up=[0, 0, 1]),
              "film": {"type": "hdrfilm", "width": width, "height": round(width * cam["height"] / cam["width"]),
                       "pixel_format": "rgb", "rfilter": {"type": "box"}, "sample_border": True},
              "sampler": {"type": "independent"}}
    integrator = {"type": kind, "max_depth": 2} if kind == "prb" else {"type": kind}
    scene = fishmi.build(spec, "diffuse", integrator=integrator, only=("body__0",), sensor_dict=sensor)
    params = mi.traverse(scene)
    key = "body__0.positions"
    V0 = np.array(params[key]).reshape(-1, 3)
    lo, hi = V0.min(0), V0.max(0)
    fx = (V0[:, 0] - lo[0]) / (hi[0] - lo[0]) * (NX - 1)
    fz = (V0[:, 2] - lo[2]) / (hi[2] - lo[2]) * (NZ - 1)
    ix, iz = np.minimum(fx.astype(int), NX - 2), np.minimum(fz.astype(int), NZ - 2)
    tx, tz = fx - ix, fz - iz
    corners = [(mi.UInt32((ix + a) * NZ + iz + b), mi.Float(((tx if a else 1 - tx) * (tz if b else 1 - tz)).astype(np.float32)))
               for a in (0, 1) for b in (0, 1)]
    base = mi.Float(V0.ravel())
    zsel = mi.Float(np.tile(np.array([0, 0, 1], np.float32), len(V0)))
    vid = mi.UInt32(np.repeat(np.arange(len(V0)), 3).astype(np.uint32))

    def deform(offsets_mm):
        dz = dr.zeros(mi.Float, len(V0))
        for idx, w in corners:
            dz += dr.gather(mi.Float, offsets_mm, idx) * w
        return mi.TensorXf(base + dr.gather(mi.Float, dz * 1e-3, vid) * zsel, (len(V0), 3))

    def render(offsets, n, seed):
        params[key] = deform(offsets)
        params.update()
        return mi.render(scene, params, spp=n, seed=seed)

    zero = dr.zeros(mi.Float, NX * NZ)
    ref = render(zero, 512, 1)
    ref_np = fishmi.to_np(ref)
    ground = ref_np[0, 0]
    sil = lambda img: np.abs(img - ground).max(axis=2) > 1e-3
    rng = np.random.default_rng(3)
    start = rng.uniform(-0.6, 0.6, NX * NZ).astype(np.float32)
    first = fishmi.to_np(render(mi.Float(start), 256, 2))
    iou = lambda a, b: float((sil(a) & sil(b)).sum() / (sil(a) | sil(b)).sum())

    opt = mi.ad.Adam(lr=0.03)
    opt["c"] = mi.Float(start)
    curve, t0 = [], time.time()
    for it in range(iters):
        img = render(opt["c"], spp, 100 + it)
        loss = dr.mean(dr.square(img - ref))
        dr.backward(loss)
        opt.step()
        curve.append(float(np.array(loss).ravel()[0]))
        if it % 10 == 0 or it == iters - 1:
            c = np.array(opt["c"])
            print(f"  {kind} step {it:3d} loss {curve[-1]:.3e} offsets rms {np.sqrt((c ** 2).mean()):.3f} mm ({time.time() - t0:.0f} s)", flush=True)
    took = time.time() - t0
    c = np.array(opt["c"])
    last = fishmi.to_np(render(mi.Float(c), 256, 3))
    result = dict(integrator=kind, variant=fishmi.VARIANT, control_points=NX * NZ, triangles=int(len(np.array(params["body__0.faces"]).ravel()) // 3),
                  width=width, spp=spp, iterations=iters, seconds=took, seconds_per_step=took / iters,
                  offsets_rms_mm=dict(start=float(np.sqrt((start ** 2).mean())), end=float(np.sqrt((c ** 2).mean()))),
                  offsets_max_mm=dict(start=float(np.abs(start).max()), end=float(np.abs(c).max())),
                  outline_iou=dict(start=iou(first, ref_np), end=iou(last, ref_np)), loss=dict(start=curve[0], end=curve[-1]),
                  loss_curve=curve)
    json.dump(result, open(os.path.join(out, f"result_{kind}.json"), "w"), indent=1)
    tiles = [label(ref_np, "target"), label(first, "start: cage pushed at random, up to 0.6 mm"),
             label(last, f"after {iters} steps ({kind})"), label(np.abs(last - ref_np) * 4, "|end - target| x4")]
    Image.fromarray(np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])).save(os.path.join(out, f"sheet_{kind}.png"))
    print(json.dumps({k: v for k, v in result.items() if k != "loss_curve"}, indent=1))


if __name__ == "__main__":
    main()
