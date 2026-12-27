"""Recovery test: render a target in Mitsuba from known light and shader settings, then find them again from
deliberately wrong starts by gradient descent on the picture.

    data/diffrender/venv/bin/python diffrender/recover.py [--iters 300] [--spp 12] [--width 280] [--only A]
                                                         [--sensitivity-only] [--scan] [--replot] [--tag NAME]
                                                         [--disorder 0.25]

Eleven numbers are fitted together: the light's azimuth, elevation and irradiance (a "lobe" light, see fishmi.py),
the ambient level, the body colour (3), the dark pigment amount, the flank's silver coverage, the reflector's
spacing and its tilt spread. The lobe's width, the reflector's layers and disorder, and the fin colour are held at
their true values. The loss is the mean squared difference in linear RGB over the fish's pixels only (the
background is left out, so that it does not hand over the ambient level). Adam, on each value mapped through a
sigmoid onto its allowed range; a fresh random seed each step.

Also a sensitivity study at the true values (central differences, common random numbers): how much the picture
changes per parameter, and which parameters' changes look alike (the correlation of their estimates under the
Gauss-Newton approximation). That says what a picture can and cannot tell apart, independent of the optimiser.

Writes to data/diffrender/recover/: result[_tag].json, curves[_tag].png, sheet[_tag]_<start>.png (target, start,
fitted, difference), sensitivity[_tag].json.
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
K = "body__0.bsdf."

# name: (true, low, high)
SPACE = {
    "az": (25.0, -90.0, 90.0), "el": (35.0, -30.0, 89.0), "irradiance": (1.3, 0.05, 4.0), "ambient": (0.15, 0.0, 1.0),
    "flesh_r": (0.80, 0.02, 1.0), "flesh_g": (0.56, 0.02, 1.0), "flesh_b": (0.24, 0.02, 1.0),
    "melanin": (0.7, 0.0, 2.5), "silver_flank": (0.5, 0.0, 1.0), "spacing": (160.0, 70.0, 250.0), "tilt": (10.0, 1.0, 30.0),
}
FIXED = {"sigma": 15.0, "layers": 40.0, "disorder": 0.25}
STARTS = {
    "A": dict(az=-20.0, el=60.0, irradiance=0.6, ambient=0.40, flesh_r=0.5, flesh_g=0.5, flesh_b=0.5, melanin=0.2,
              silver_flank=0.1, spacing=120.0, tilt=20.0),
    "B": dict(az=70.0, el=10.0, irradiance=2.5, ambient=0.05, flesh_r=0.3, flesh_g=0.6, flesh_b=0.8, melanin=1.6,
              silver_flank=0.9, spacing=220.0, tilt=4.0),
    "C": dict(az=-45.0, el=15.0, irradiance=1.0, ambient=0.25, flesh_r=0.9, flesh_g=0.9, flesh_b=0.9, melanin=0.05,
              silver_flank=0.02, spacing=190.0, tilt=15.0),
}


def arg(name, default, kind=float):
    return kind(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def to_value(name, z):
    _, lo, hi = SPACE[name]
    return lo + (hi - lo) / (1.0 + dr.exp(-z))


def to_latent(name, value):
    _, lo, hi = SPACE[name]
    f = min(max((value - lo) / (hi - lo), 1e-3), 1 - 1e-3)
    return math.log(f / (1 - f))


def apply(params, v, fixed):
    params[K + "flesh"] = mi.Color3f(v["flesh_r"], v["flesh_g"], v["flesh_b"])
    for k in ("melanin", "silver_flank", "spacing", "tilt"):
        params[K + k] = mi.Float(v[k])
    params[K + "layers"] = mi.Float(fixed["layers"])
    params[K + "disorder"] = mi.Float(fixed["disorder"])
    params["env.data"] = fishmi.lobe_data(v["az"], v["el"], v["irradiance"], fixed["sigma"], v["ambient"])
    params.update()


def picture(scene, params, v, fixed, spp, seed=0):
    apply(params, {k: mi.Float(x) for k, x in v.items()}, fixed)
    passes = max(1, spp // 256)
    return np.mean([fishmi.to_np(mi.render(scene, params, spp=spp // passes, seed=seed + 7919 * k)) for k in range(passes)], axis=0)


def sensitivity(scene, params, truth, fixed, mask, path, spp=1024):
    """Central differences of the picture in every parameter, in units of 1% of the parameter's range."""
    names = list(SPACE) + list(fixed)
    ranges = {**{k: SPACE[k][2] - SPACE[k][1] for k in SPACE}, "sigma": 30.0, "layers": 63.0, "disorder": 0.40}
    cols = []
    for n in names:
        h = 0.02 * ranges[n]
        pics = []
        for s in (-1, 1):
            v, f = dict(truth), dict(fixed)
            (v if n in v else f)[n] += s * h
            pics.append(picture(scene, params, v, f, spp)[mask])
        cols.append(((pics[1] - pics[0]) / (2 * h) * 0.01 * ranges[n]).ravel())
    J = np.stack(cols, 1).astype(np.float64)
    out = {}
    for label_, keep in (("fitted", [i for i, n in enumerate(names) if n in SPACE]), ("all", list(range(len(names))))):
        Jk = J[:, keep]
        F = Jk.T @ Jk
        cov = np.linalg.pinv(F)
        sd = np.sqrt(np.diag(cov))
        corr = cov / np.outer(sd, sd)
        nm = [names[i] for i in keep]
        alone = 1.0 / np.sqrt(np.diag(F))
        pairs = sorted(((abs(corr[i, j]), nm[i], nm[j], float(corr[i, j])) for i in range(len(nm)) for j in range(i)), reverse=True)
        out[label_] = dict(names=nm,
                           rms_change_per_1pct_of_range=[float(np.sqrt((Jk[:, i] ** 2).mean())) for i in range(len(nm))],
                           # how much worse each is known when the others are unknown too (1 = no worse)
                           inflation_from_tradeoffs=[float(sd[i] / alone[i]) for i in range(len(nm))],
                           condition_number=float(np.linalg.cond(F)),
                           strongest_correlations=[(a, b, round(c, 3)) for _, a, b, c in pairs[:8]])
    json.dump(out, open(path, "w"), indent=1)
    return out


def main():
    if "--replot" in sys.argv:
        tag = "_" + arg("--tag", "", str) if "--tag" in sys.argv else ""
        return plot(json.load(open(os.path.join(fishmi.DATA, "recover", f"result{tag}.json"))), os.path.join(fishmi.DATA, "recover", f"curves{tag}.png"))
    iters, spp, width = arg("--iters", 300, int), arg("--spp", 12, int), arg("--width", 280, int)
    tag = arg("--tag", "", str)
    tag = "_" + tag if tag else ""
    fixed = dict(FIXED, disorder=arg("--disorder", FIXED["disorder"]))
    out = os.path.join(fishmi.DATA, "recover")
    os.makedirs(out, exist_ok=True)
    spec = json.load(open(os.path.join(fishmi.DATA, "agree", "scene_lobe.json")))
    scene = fishmi.build(spec, "skin", width=width, integrator={"type": "prb", "max_depth": spec["bounces"] + 2, "rr_depth": 1000})
    params = mi.traverse(scene)
    truth = {k: v[0] for k, v in SPACE.items()}
    target = picture(scene, params, truth, fixed, 4096, seed=12345)
    ground = target[0, 0]
    mask = np.abs(target - ground).max(axis=2) > 1e-3
    mask3 = mi.TensorXf(np.repeat(mask[..., None], 3, 2).astype(np.float32))
    ref = mi.TensorXf(target)
    n_fish = float(mask.sum() * 3)
    same = float((((picture(scene, params, truth, fixed, 4096, seed=999) - target) ** 2)[mask]).mean())
    print(f"target {target.shape}, fish pixels {int(mask.sum())}, loss of the truth against itself (noise) {same:.3e}")

    t = time.time()
    sens = sensitivity(scene, params, truth, fixed, mask, os.path.join(out, f"sensitivity{tag}.json"))
    print(f"sensitivity ({time.time() - t:.0f} s)")
    for kind in ("fitted", "all"):
        s = sens[kind]
        print(" ", kind, "condition number %.2e" % s["condition_number"])
        for n, r, infl in zip(s["names"], s["rms_change_per_1pct_of_range"], s["inflation_from_tradeoffs"]):
            print(f"    {n:13s} picture change per 1% of range {r:.2e}   inflation from trade-offs x{infl:.1f}")
        print("    strongest correlations", s["strongest_correlations"])
    if "--scan" in sys.argv:
        # the loss along the reflector's spacing with everything else at its true value: is there one valley or several?
        grid = [float(x) for x in np.arange(70.0, 251.0, 10.0)]
        scan = [float((((picture(scene, params, dict(truth, spacing=x), fixed, 1024, seed=5) - target) ** 2)[mask]).mean()) for x in grid]
        json.dump(dict(spacing=grid, loss=scan, noise_loss=same), open(os.path.join(out, f"scan_spacing{tag}.json"), "w"), indent=1)
        print("loss along spacing (others true):", " ".join(f"{x:.0f}:{y:.1e}" for x, y in zip(grid, scan)))
    if "--sensitivity-only" in sys.argv:
        return

    runs = {}
    only = arg("--only", "", str)
    for name, start in STARTS.items():
        if only and name not in only.split(","):
            continue
        opt = mi.ad.Adam(lr=0.05)
        for k in SPACE:
            opt[k] = mi.Float(to_latent(k, start[k]))
        curve, t0 = [], time.time()
        for it in range(iters):
            opt.set_learning_rate(0.05 if it < 0.5 * iters else (0.02 if it < 0.8 * iters else 0.008))
            apply(params, {k: to_value(k, opt[k]) for k in SPACE}, fixed)
            img = mi.render(scene, params, spp=spp, seed=1000 + it)
            loss = dr.sum(dr.square(img - ref) * mask3) / n_fish
            dr.backward(loss)
            opt.step()
            curve.append(float(np.array(loss).ravel()[0]))
            if it % 25 == 0 or it == iters - 1:
                print(f"  {name} {it:4d} loss {curve[-1]:.3e}  ({time.time() - t0:.0f} s)", flush=True)
        took = time.time() - t0
        got = {k: float(np.array(to_value(k, opt[k])).ravel()[0]) for k in SPACE}
        fit = picture(scene, params, got, fixed, 4096, seed=4242)
        first = picture(scene, params, start, fixed, 1024, seed=4242)
        final = float((((fit - target) ** 2)[mask]).mean())
        runs[name] = dict(start=start, recovered=got, loss_curve=curve, seconds=took, iterations=iters,
                          final_loss_4096spp=final, start_loss=float((((first - target) ** 2)[mask]).mean()),
                          mean_abs_difference=float(np.abs(fit - target)[mask].mean()))
        d = np.abs(fit - target)
        tiles = [label(target, "target (known settings)"), label(first, f"start {name}"),
                 label(fit, f"fitted, {iters} steps, {took:.0f} s"), label(d * 8, "|fitted - target| x8 (linear)")]
        Image.fromarray(np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])).save(os.path.join(out, f"sheet{tag}_{name}.png"))
        print(f"  {name}: final loss {final:.3e} (noise {same:.3e}), {took:.0f} s")
        for k in SPACE:
            print(f"    {k:13s} true {truth[k]:8.3f}  start {start[k]:8.3f}  recovered {got[k]:8.3f}")
    result = dict(variant=fishmi.VARIANT, mitsuba=mi.__version__, drjit=dr.__version__, width=width, spp=spp, truth=truth,
                  fixed=fixed, noise_loss=same, fish_pixels=int(mask.sum()), runs=runs)
    json.dump(result, open(os.path.join(out, f"result{tag}.json"), "w"), indent=1)
    plot(result, os.path.join(out, f"curves{tag}.png"))


def plot(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = ["#257de0", "#f47230", "#00b894"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    for (name, run), c in zip(result["runs"].items(), colours):
        y = np.array(run["loss_curve"])
        ax.plot(np.arange(len(y)), y, color=c, lw=2, label=f"start {name}")
        ax.plot([len(y) + 8], [run["final_loss_4096spp"]], "o", color=c, ms=8, mec="white", mew=2, clip_on=False)
        ax.annotate(f"{name}  {run['final_loss_4096spp']:.1e}", (len(y) + 8, run["final_loss_4096spp"]), xytext=(9, 5 if name != "C" else -7),
                    textcoords="offset points", va="center", color="#191919", fontsize=8, annotation_clip=False)
    ax.axhline(result["noise_loss"], color="#666666", lw=1, ls=(0, (4, 3)))
    ax.annotate("floor: truth against itself, two 4096 spp renders", (0, result["noise_loss"]), xytext=(4, 5), textcoords="offset points",
                color="#666666", fontsize=8)
    ax.annotate("dots: the fitted values re-rendered at 4096 spp", (len(y) + 8, 3e-4), xytext=(-4, 0), textcoords="offset points",
                color="#666666", fontsize=8, ha="right")
    ax.set_yscale("log")
    ax.set_xlabel("step", color="#191919")
    ax.set_ylabel("loss: mean squared difference over the fish (linear RGB)", color="#191919", fontsize=8)
    ax.set_title(f"Recovery from three wrong starts\nLines: loss at each step, {result['spp']} spp, so they level off at that render's noise",
                 fontsize=9, color="#191919", loc="left")
    ax.set_xlim(-5, len(y) + 70)
    ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors="#666666", labelsize=8)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)


if __name__ == "__main__":
    main()
