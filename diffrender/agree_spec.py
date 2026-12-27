"""Write the scene description both renderers build for the agreement test (plain python, no dependencies).

    python3 diffrender/agree_spec.py            -> data/diffrender/agree/scene.json, scene_lobe.json

One description, read by cycles_scene.py (headless Blender) and by agree_mitsuba.py, so that neither has numbers
of its own. Lengths in metres, colours and radiances in linear Rec.709, the lamp as a radiance (W/m2/sr in render
units: what a pixel reads when it looks straight at the lamp).
"""

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(os.environ.get("AQUARIUM_DATA_DIR", os.path.join(ROOT, "data")), "diffrender")
view = json.load(open(os.path.join(DATA, "input", "model_male_gold.json")))["view"]

spec = {
    "camera": {"target": view["target"], "direction": view["direction_camera_sits_on"], "distance": 0.2,
               "span": view["span_m"], "width": 560, "height": 320},
    # a square lamp in front of the fish, above it and a little toward the head
    "light": {"direction": [0.35, 0.75, 0.56], "distance": 0.12, "size": 0.04, "radiance": 12.0},
    "env": 0.15,                       # the world: the same grey in every direction, and the picture's background
    "bounces": 3,                      # scattering events after the first (Cycles max_bounces; Mitsuba max_depth - 2)
    "grey": 0.5,
    "skin": {"flesh": [0.80, 0.56, 0.24], "melanin": 1.0, "silver_cover": 1.0, "silver_flank": 0.25,
             "spacing": 190.0, "layers": 40.0, "disorder": 0.45, "tilt": 13.0, "fin_colour": [0.70, 0.60, 0.30]},
    "other": {"body__2": [0.34, 0.17, 0.15], "eye_L__0": [0.30, 0.30, 0.32], "eye_L__1": [0.30, 0.30, 0.32],
              "eye_L__2": [0.01, 0.01, 0.01], "rest": [0.2, 0.2, 0.2]},
}
os.makedirs(os.path.join(DATA, "agree"), exist_ok=True)
json.dump(spec, open(os.path.join(DATA, "agree", "scene.json"), "w"), indent=1)
# the same fish under the soft "lobe" light the fitting tests use (see fishmi.py), to check that it too carries over
lobe = dict(spec, light={"type": "lobe", "az": 25.0, "el": 35.0, "irradiance": 1.3, "sigma": 15.0})
json.dump(lobe, open(os.path.join(DATA, "agree", "scene_lobe.json"), "w"), indent=1)
print("wrote scene.json and scene_lobe.json in", os.path.join(DATA, "agree"))
