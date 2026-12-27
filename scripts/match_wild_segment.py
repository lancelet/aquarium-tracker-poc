"""Cut the fish out of each reference photograph with SAM 2, in the fish's own frame.

    data/tools/venv/bin/python -I scripts/match_wild_segment.py [names ...]

(-I: the photographs came from the web. The venv is the labelling pilot's: torch and sam2.) The photograph is
resampled into the fish's frame as in match_wild_outline.py (u along snout to tail tip, v across, 1000 px to the
length). SAM 2 is then asked twice, with points placed by that frame:
    body     points along the body's middle, and points that are NOT wanted on where the fins stand and on the ground
    whole    points on the body and out on each fin; unwanted points on the ground only
Writes to data/renders/shading/match: <name>_seg_body.png, <name>_seg_whole.png (masks), <name>_seg.png (the
photograph with both edges drawn: body white, whole fish yellow; wanted points green, unwanted red) and
<name>_frame.png (the photograph in the fish's frame).

Where fins stand differs from fish to fish: a reference may give its own points in refs/match_wild.json as
"fin_points": [[u, v], ...] (default: a guess that suits a male with fins raised).
"""

import json
import os
import runpy
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
o = runpy.run_path(os.path.join(ROOT, "scripts", "match_wild_outline.py"))
MATCH, PHOTOS, PER, U0, V = o["MATCH"], o["PHOTOS"], o["PER"], o["U0"], o["V"]
CHECKPOINT = os.path.expanduser("~/xanylabeling_data/models/sam2_hiera_large_video_mps-r20240901/sam2_hiera_large.pt")
BODY = [(0.10, 0.0), (0.25, 0.01), (0.40, 0.0), (0.55, 0.0), (0.70, 0.0)]
FINS = [(0.90, 0.0), (0.93, -0.05), (0.93, 0.05), (0.68, -0.075), (0.62, 0.085), (0.70, 0.085)]
GROUND = [(0.20, -0.22), (0.50, -0.25), (0.20, 0.25), (0.50, 0.27), (-0.04, -0.15), (-0.04, 0.15), (1.04, -0.22), (1.04, 0.22)]


def pixels(points):
    return np.array([[(u - U0) * PER, (v + V) * PER] for u, v in points], np.float32)


def model():
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    device = os.environ.get("SAM_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")    # SAM_DEVICE=cpu when the GPU is busy rendering
    last = None
    for config in ("configs/sam2/sam2_hiera_l.yaml", "sam2_hiera_l.yaml"):
        try:
            return SAM2ImagePredictor(build_sam2(config, CHECKPOINT, device=device))
        except Exception as e:                                          # the config's name changed between releases
            last = e
    raise last


def ask(predictor, wanted, unwanted):
    pts = np.concatenate([pixels(wanted), pixels(unwanted)])
    labels = np.array([1] * len(wanted) + [0] * len(unwanted), np.int32)
    masks, scores, _ = predictor.predict(point_coords=pts, point_labels=labels, multimask_output=True)
    best = int(np.argmax(scores))
    return masks[best].astype(bool), float(scores[best])


def segment(predictor, name, spec):
    w, h, x, y = spec["crop"]
    photo = Image.open(os.path.join(PHOTOS, spec["photo"])).convert("RGB")
    if spec["flop"]:
        photo, x = photo.transpose(Image.FLIP_LEFT_RIGHT), photo.size[0] - (x + w)
    frame = o["framed"](photo, (spec["snout"][0] + x, spec["snout"][1] + y), (spec["tail"][0] + x, spec["tail"][1] + y))
    frame.save(os.path.join(MATCH, name + "_frame.png"))
    fins = [tuple(p) for p in spec.get("fin_points", FINS)]
    with torch.inference_mode():
        predictor.set_image(np.asarray(frame))
        body, body_score = ask(predictor, BODY, GROUND + fins)
        whole, whole_score = ask(predictor, BODY + fins, GROUND)
    whole |= body
    for tag, m in (("body", body), ("whole", whole)):
        Image.fromarray((m * 255).astype(np.uint8)).save(os.path.join(MATCH, f"{name}_seg_{tag}.png"))
    shown = np.asarray(frame).copy()
    for m, colour in ((whole, (255, 230, 0)), (body, (255, 255, 255))):
        edge = m ^ (np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(5))) > 127)
        shown[edge] = colour
    shown = Image.fromarray(shown)
    d = ImageDraw.Draw(shown)
    for pts, colour in ((BODY + fins, (0, 255, 0)), (GROUND, (255, 0, 0))):
        for px, py in pixels(pts):
            d.ellipse((px - 4, py - 4, px + 4, py + 4), fill=colour)
    shown.save(os.path.join(MATCH, name + "_seg.png"))
    print(f"{name}: body {body.mean() * 100:.1f}% of frame (score {body_score:.2f}), whole {whole.mean() * 100:.1f}% (score {whole_score:.2f})", flush=True)


def main():
    specs = json.load(open(os.path.join(ROOT, "refs", "match_wild.json")))
    predictor = model()
    for n in sys.argv[1:] or specs:
        segment(predictor, n, specs[n])


if __name__ == "__main__":
    main()
