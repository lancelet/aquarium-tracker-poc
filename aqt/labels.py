"""The project's label file: one COCO-style JSON per clip.

  info         clip, source video, git commit, and how the labels were made
  categories   [{id, name}], id = index into aqt.CLASSES + 1
  images       [{id, frame_index, time_s, width, height}], one per frame
  annotations  [{id, image_id, category_id, track_id, bbox [x, y, w, h],
                 segmentation (COCO RLE), area, centroid [x, y], score, source}]

centroid is the mean position of the mask's pixels: the approximate centre of
mass of the visible part of the animal. When an animal is partly hidden it
shifts toward the visible part; area is there to spot those frames.

source is "auto" (from a model) or "human" (checked by a person).
See docs/labelling-rules.md for what is and is not labelled.
"""

import json

import numpy as np
from pycocotools import mask as rle

from aqt import CLASSES


def categories():
    return [{"id": k + 1, "name": name} for k, name in enumerate(CLASSES)]


def encode_mask(mask):
    """Binary (H, W) mask -> (RLE dict with str counts, bbox [x, y, w, h], area, centroid [x, y])."""
    encoded = rle.encode(np.asfortranarray(mask.astype(np.uint8)))
    bbox = [float(v) for v in rle.toBbox(encoded)]
    area = int(rle.area(encoded))
    encoded["counts"] = encoded["counts"].decode("ascii")
    x0, y0 = int(bbox[0]), int(bbox[1])
    ys, xs = np.nonzero(mask[y0:y0 + int(bbox[3]) + 1, x0:x0 + int(bbox[2]) + 1])
    centroid = [round(x0 + float(xs.mean()) + 0.5, 2), round(y0 + float(ys.mean()) + 0.5, 2)] if area else None
    return encoded, bbox, area, centroid


def decode_mask(segmentation):
    return rle.decode({"size": segmentation["size"], "counts": segmentation["counts"].encode("ascii")}).astype(bool)


def save(path, data):
    with open(path, "w") as f:
        json.dump(data, f)


def load(path):
    with open(path) as f:
        return json.load(f)
