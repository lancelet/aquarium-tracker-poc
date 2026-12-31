#!/usr/bin/env python3
"""Print randomised overrides of scene.PARAMS for the fully built ("scene") tub, as JSON, for one seed.

    python scene/vary.py SEED          # -> {"soil_colour": [...], "rock_count": ..., ...}

For training variety: each seed gives a different floor material, rocks, bowl, lily, feathery plants, water,
light and a slightly different camera. Ranges are deliberately wider than the one tub in the sample footage.
Standard library only, so it runs with any python.
"""
import colorsys
import json
import random
import sys


def tint(rng, base, hue=0.04, sat=0.25, val=0.30):
    h, s, v = colorsys.rgb_to_hsv(*base)
    h = (h + rng.uniform(-hue, hue)) % 1.0
    s = min(1.0, max(0.0, s * (1 + rng.uniform(-sat, sat))))
    v = min(1.0, max(0.0, v * (1 + rng.uniform(-val, val))))
    return [round(c, 4) for c in colorsys.hsv_to_rgb(h, s, v)]


def vary(seed):
    rng = random.Random(seed * 7919 + 13)
    u = rng.uniform
    P = {"backdrop": "scene", "fps": 29.97}
    # floor material: dark soil, pale sand, grey or red-brown gravel; fine to coarse
    soil = rng.choice([(0.075, 0.055, 0.038), (0.075, 0.055, 0.038), (0.30, 0.25, 0.17), (0.16, 0.15, 0.14), (0.20, 0.09, 0.05),
                       (0.035, 0.032, 0.030)])
    P["soil_colour"] = tint(rng, soil, 0.02, 0.3, 0.3)
    lo = u(1.8, 5.0)
    P["soil_size_mm"] = [round(lo, 2), round(lo * u(1.5, 2.4), 2)]
    P["soil_count"] = int(4200 * (3.0 / lo) ** 1.3 * u(0.8, 1.1))
    P["soil_count"] = max(1500, min(9000, P["soil_count"]))
    # rocks: none to many, small to large, several stones' colours
    P["rock_count"] = rng.choice([0, 6, 12, 20, 26, 34, 44])
    r0 = u(10, 24)
    P["rock_size_mm"] = [round(r0, 1), round(r0 * u(1.5, 2.3), 1)]
    P["rock_colour"] = tint(rng, rng.choice([(0.46, 0.36, 0.085), (0.30, 0.29, 0.27), (0.50, 0.44, 0.33), (0.20, 0.13, 0.09)]), 0.03, 0.3, 0.3)
    P["shard_colour"] = tint(rng, (0.70, 0.30, 0.12), 0.03, 0.3, 0.3)
    # bowl: place, size, colour (terracotta, glazed dark, pale), algae
    P["pot_centre"] = [round(0.034 + u(-0.03, 0.03), 4), round(0.011 + u(-0.02, 0.02), 4)]
    P["pot_radius"] = round(u(0.110, 0.140), 4)
    P["pot_colour"] = tint(rng, rng.choice([(0.60, 0.17, 0.04), (0.60, 0.17, 0.04), (0.10, 0.10, 0.11), (0.45, 0.40, 0.33), (0.08, 0.16, 0.22)]),
                           0.02, 0.25, 0.25)
    P["pot_algae"] = round(u(0.0, 0.6), 3)
    P["tub_colour"] = tint(rng, rng.choice([(0.30, 0.31, 0.31), (0.06, 0.06, 0.07), (0.55, 0.55, 0.52), (0.10, 0.16, 0.30)]), 0.02, 0.2, 0.25)
    # lily: where its crown is, how many stems, pad size and colour
    P["lily_xy"] = [round(u(-0.06, 0.06), 4), round(u(-0.05, 0.05), 4)]
    pr = u(11, 24)
    P["pad_radius_mm"] = [round(pr, 1), round(pr + u(1, 6), 1)]
    P["pad_colour"] = tint(rng, rng.choice([(0.10, 0.19, 0.03), (0.16, 0.20, 0.03), (0.07, 0.13, 0.04), (0.20, 0.10, 0.05)]), 0.03, 0.3, 0.3)
    P["stem_count_up"] = rng.choice([0, 2, 4, 6, 6, 9, 12])
    P["stem_count_down"] = rng.choice([0, 1, 3, 3, 5])
    P["stem_colour"] = tint(rng, (0.45, 0.38, 0.03), 0.05, 0.3, 0.35)
    P["stem_radius_mm"] = round(u(0.8, 1.5), 2)
    # feathery plants: none to five patches along the tub walls and in corners, sparse to dense, shallow to deep tops
    patches = []
    for _ in range(rng.choice([0, 1, 2, 3, 3, 4, 5])):
        side = rng.choice("LRTB")
        if side in "LR":
            hx, hy = u(0.02, 0.07), u(0.04, 0.17)
            cx = (-1 if side == "L" else 1) * (0.20 - hx - u(0.0, 0.03))
            cy = u(-0.18 + hy, 0.18 - hy)
        else:
            hx, hy = u(0.04, 0.16), u(0.02, 0.05)
            cy = (-1 if side == "B" else 1) * (0.18 - hy - u(0.0, 0.02))
            cx = u(-0.20 + hx, 0.20 - hx)
        area = hx * hy
        strands = int(max(120, min(2600, area / (0.05 * 0.17) * 1800 * u(0.35, 1.3))))
        patches.append([round(cx, 4), round(cy, 4), round(hx, 4), round(hy, 4), round(u(-0.20, -0.03), 3), -0.33, strands])
    P["moss_patches"] = patches
    P["moss_colour"] = tint(rng, rng.choice([(0.055, 0.15, 0.012), (0.04, 0.10, 0.02), (0.10, 0.16, 0.02), (0.10, 0.09, 0.03)]), 0.03, 0.3, 0.35)
    # water: clear to green, a few to many floating specks
    P["water_tint"] = [round(u(0.72, 0.92), 3), round(u(0.88, 0.97), 3), round(u(0.68, 0.92), 3)]
    P["water_density"] = round(u(0.6, 2.6), 2)
    P["specks"] = dict(count=rng.choice([500, 2000, 4000, 8000]), size_mm=(0.06, 0.24), colour=(1.0, 1.0, 0.95))
    # light: sun height, bearing and strength; sky; the mirrored bright band
    P["sun_elev_deg"] = round(u(35, 80), 1)
    P["sun_azim_deg"] = round(u(0, 360), 1)
    P["sun_strength"] = round(u(1.5, 4.5), 2)
    P["sun_angle_deg"] = round(rng.choice([2.0, 4.0, 10.0, 25.0]), 1)       # hard sun to hazy
    P["sky_strength"] = round(u(1.0, 2.4), 2)
    P["sky_left_gain"] = round(u(0.9, 1.3), 2)
    P["band"] = dict(strength=round(u(0.0, 3.6), 2), elev_deg=(-3.0, 2.6), colour=(1.0, 1.0, 0.97))
    # camera: a little off-centre, turned, tilted, nearer or further
    P["cam_xy"] = [round(u(-0.02, 0.02), 4), round(u(-0.015, 0.015), 4)]
    P["cam_roll_deg"] = round(u(-8, 8), 2)
    P["cam_tilt_deg"] = [round(u(-1.5, 1.5), 2), round(u(-1.5, 1.5), 2)]
    P["cam_height"] = round(u(0.10, 0.16), 4)
    # the blurred blue edge near the lens: from a thin strip along the bottom of the picture to out of sight
    # (the picture's bottom edge is 0.325 x the distance below the lens; the edge is wavy, about 0.07 deep)
    P["foreground"] = dict(colour=tint(rng, (0.12, 0.17, 0.50), 0.08, 0.5, 0.4), z=0.055,
                           y_edge=round(P["cam_xy"][1] - (P["cam_height"] - 0.055) * u(0.37, 0.56), 4))
    return P


def wider(seed, matched):
    """Set 4: more variety in what the camera and the fish do, aimed at what the network trained on sets 1 to 3 was
    least sure of in the real footage: large fish near the surface, out of focus, bright and blooming.
    Returns the overrides for generate.py's --params, --shoal and --behaviour, and for post.py's --params."""
    rng = random.Random(seed * 104729 + 7)
    u = rng.uniform
    logu = lambda lo, hi: lo * (hi / lo) ** rng.random()
    if matched:
        P = {"backdrop": "matched", "fps": 29.97, "sun_strength": round(u(1.2, 2.8), 2), "sun_angle_deg": rng.choice([8.0, 25.0, 25.0, 40.0]),
             "sky_strength": round(u(0.9, 1.5), 2)}
    else:
        P = vary(seed)
    P["fstop"] = round(logu(1.0, 4.5), 2)                      # wide open: fish away from the focus are soft, as the phone's are
    P["focus_apparent"] = round(u(0.25, 0.32), 3)
    P["shutter"] = round(logu(0.1, 0.6), 3)                    # some smear on fast fish
    shoal = {"length_mm": [round(u(12.0, 16.0), 1), round(u(28.0, 36.0), 1)], "girth_width": [1.0, round(u(1.2, 1.4), 2)],
             "girth_depth": [0.95, round(u(1.08, 1.2), 2)]}
    behaviour = {"depth_pref": [round(u(0.006, 0.02), 3), round(u(0.16, 0.24), 3)], "depth_pref_shape": round(u(1.4, 4.0), 2)}
    if hard(seed):
        # the hard third: fish crowd together under the camera and go in under the plants, so that many are partly
        # hidden by a plant or by one another (what the network trained on sets 1 to 3 found least often)
        behaviour.update({"home": [round(u(0.05, 0.07), 3), round(u(0.035, 0.045), 3)], "home_gain": 2.0, "avoid_gain": round(u(0.5, 1.0), 2),
                          "attract_gain": round(u(0.3, 0.5), 2), "cover_gain": round(u(0.5, 1.2), 2), "cover_sparse": 0.5, "cover_dense": 0.85})
        if matched:
            P["matched_strands"] = int(u(1800, 2800))
    post = {"exposure": round(u(0.95, 1.3), 3), "bloom": round(u(0.3, 1.4), 2), "bloom_threshold": round(u(0.30, 0.55), 2),
            "soft_sigma_at_1920": round(logu(0.35, 1.3), 2), "saturation": round(u(0.85, 1.15), 3),
            "white_balance": [round(u(0.95, 1.05), 3), 1.0, round(u(0.95, 1.05), 3)], "noise": round(u(0.006, 0.018), 4),
            "crf": rng.choice([23, 25, 27, 29, 31]), "seed": seed}
    return {"params": P, "shoal": shoal, "behaviour": behaviour, "post": post}


def hard(seed, share=3):
    return seed % share == 0


def closer(seed, matched):
    """Set 5: as set 4, corrected against the footage fish by fish (fishnet-results/compare, 2026-12-30). The fish are the
    "tub2" look (whiter, more solid, small side fins, a tail fin that shows), with a few of the old look; less blur and
    glow than set 4, whose softest fish had no outline left; more sun, so pale fish clip as the footage's do; and
    half the sequences are crowded ones, where fish cross over and under one another."""
    W = wider(seed, matched)
    rng = random.Random(seed * 7919 + 11)
    u = rng.uniform
    logu = lambda lo, hi: lo * (hi / lo) ** rng.random()
    P, shoal, behaviour, post = W["params"], W["shoal"], W["behaviour"], W["post"]
    P["fstop"] = round(logu(1.8, 5.6), 2)
    if matched:
        P["sun_strength"] = round(u(1.8, 3.4), 2)
    shoal["looks"] = {"tub2": 0.85, "tub": 0.15}
    for k in ("home", "home_gain", "avoid_gain", "attract_gain", "cover_gain", "cover_sparse", "cover_dense"):
        behaviour.pop(k, None)
    P.pop("matched_strands", None)
    if hard(seed, 2):
        behaviour.update({"home": [round(u(0.045, 0.07), 3), round(u(0.03, 0.045), 3)], "home_gain": 2.0, "avoid_gain": round(u(0.2, 0.8), 2),
                          "attract_gain": round(u(0.3, 0.6), 2), "cover_gain": round(u(0.5, 1.2), 2), "cover_sparse": 0.5, "cover_dense": 0.85})
        if matched:
            P["matched_strands"] = int(u(1800, 2800))
    post.update({"exposure": round(u(0.95, 1.2), 3), "bloom": round(u(0.15, 0.7), 2), "bloom_threshold": round(u(0.40, 0.60), 2),
                 "soft_sigma_at_1920": round(logu(0.35, 0.85), 2)})
    return {"params": P, "shoal": shoal, "behaviour": behaviour, "post": post}


def finny(seed, matched):
    """Set 6: as set 5, for fins and tails. Most fish have the "tub3" look (fins a nearly clear film with a pale rim
    and rays, the tail a rounded fan: what close-ups of the footage show, fishnet-results/d/fins, 2026-12-31), the
    rest the earlier looks; the fish turn and bend more, as the footage's do, so tails are seen curled and from the
    side; and the picture is a little sharper, so that the fins' fine parts survive."""
    W = closer(seed, matched)
    rng = random.Random(seed * 15485863 + 5)
    u = rng.uniform
    logu = lambda lo, hi: lo * (hi / lo) ** rng.random()
    W["shoal"]["looks"] = {"tub3": 0.75, "tub2": 0.15, "tub": 0.10}
    W["behaviour"].update({"hover": dict(interval=1.1, gain=0.45, gain_sd=0.5, turn_sd=round(u(0.55, 0.95), 2), dwell=5.0),
                           "cruise": dict(interval=0.55, gain=1.6, gain_sd=0.45, turn_sd=round(u(0.32, 0.6), 2), dwell=7.0),
                           "turn_bend": round(u(18.0, 30.0), 1), "bend_gain": round(u(3.4, 5.0), 2), "bend_max": round(u(11.0, 15.0), 1)})
    W["post"]["soft_sigma_at_1920"] = round(logu(0.3, 0.7), 2)
    return W


def repost(seed):
    """The camera's look alone, for grading an already rendered sequence again (batch/set3v.sh)."""
    return wider(seed, True)["post"]


if __name__ == "__main__":
    if len(sys.argv) > 2:                                       # vary.py SEED matched|scene params|shoal|behaviour|post [set5|set6]
        make = {"set5": closer, "set6": finny}.get(sys.argv[4] if len(sys.argv) > 4 else "", wider)
        print(json.dumps(make(int(sys.argv[1]), sys.argv[2] == "matched")[sys.argv[3]]))
    else:
        print(json.dumps(vary(int(sys.argv[1]))))
