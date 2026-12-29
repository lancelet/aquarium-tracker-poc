"""A toy packed sequence for the tests: three ellipses drifting in straight lines, written as fishnet.pack writes."""
import json
import os

import numpy as np

from fishnet import config as C

START = np.array([[60.0, 50.0], [190.0, 60.0], [120.0, 140.0]])
STEP = np.array([[3.0, 1.0], [-2.0, 2.0], [1.0, -2.5]])
HALF_LENGTH, HALF_WIDTH = np.array([30.0, 24.0, 36.0]), np.array([7.0, 6.0, 8.0])


def toy_sequence(path, frames=10, height=192, width=256):
    K = len(START)
    rng = np.random.default_rng(0)
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float64)
    rgb = rng.integers(90, 130, (frames, height, width, 3)).astype(np.uint8)
    ids, flags = np.zeros((frames, height, width), np.uint8), np.zeros((frames, height, width), np.uint8)
    flow, uv = np.zeros((frames, height, width, 4), np.float16), np.zeros((frames, height, width, 3), np.uint8)
    tab = {"present": np.ones((frames, K), bool), "com": np.zeros((frames, K, 2), np.float32),
           "com_vis": np.full((frames, K), C.COM_SEEN, np.uint8), "world": np.zeros((frames, K, 3), np.float32),
           "depth": np.zeros((frames, K), np.float32), "kpt": np.zeros((frames, K, len(C.KEYPOINTS), 3), np.float32),
           "size": np.zeros((frames, K), np.float32), "bbox": np.zeros((frames, K, 4), np.float32), "area": np.zeros((frames, K), np.float32),
           "occlusion": np.zeros((frames, K), np.float32), "truncated": np.zeros((frames, K), bool), "unscored": np.zeros((frames, K), bool),
           "length_mm": np.array([28.0, 24.0, 32.0], np.float32), "sex": np.array([1, 0, 1], np.uint8), "girth": np.ones((K, 2), np.float32),
           "individual": np.arange(K, dtype=np.int32), "track_ids": np.arange(1, K + 1, dtype=np.int32)}
    for t in range(frames):
        for k in range(K):
            c = START[k] + STEP[k] * t
            u = STEP[k] / np.linalg.norm(STEP[k])
            n = np.array([-u[1], u[0]])
            along, across = (xs - c[0]) * u[0] + (ys - c[1]) * u[1], (xs - c[0]) * n[0] + (ys - c[1]) * n[1]
            inside = (along / HALF_LENGTH[k]) ** 2 + (across / HALF_WIDTH[k]) ** 2 <= 1
            ids[t][inside] = k + 1
            flags[t][inside] |= C.AMODAL | C.UV | C.FWD | C.BWD
            flags[t][inside & (along > -0.4 * HALF_LENGTH[k])] |= C.BODY
            flow[t][inside] = [STEP[k, 0], STEP[k, 1], -STEP[k, 0], -STEP[k, 1]]
            uv[t][inside] = np.stack([127.5 + 127.5 * along / HALF_LENGTH[k], 127.5 + 127.5 * across / HALF_WIDTH[k], np.full_like(along, 128)], -1)[inside]
            rgb[t][inside] = (230, 230, 240)
            L, W = HALF_LENGTH[k], HALF_WIDTH[k]
            points = [c + L * u, c + 0.7 * L * u + 0.5 * W * n, c + 0.7 * L * u - 0.5 * W * n, c, c - 0.6 * L * u, c - L * u]
            tab["kpt"][t, k] = [[p[0] + 0.5, p[1] + 0.5, 2] for p in points]
            tab["com"][t, k] = c + 0.5
            y, x = np.nonzero(inside)
            box = [x.min(), y.min(), x.max() - x.min() + 1, y.max() - y.min() + 1]
            tab["bbox"][t, k], tab["size"][t, k], tab["area"][t, k] = box, np.hypot(box[2], box[3]), inside.sum()
    os.makedirs(path, exist_ok=True)
    for name, a in (("rgb", rgb), ("ids", ids), ("flags", flags), ("flow", flow), ("uv", uv)):
        np.save(os.path.join(path, name + ".npy"), a)
    np.savez(os.path.join(path, "tables.npz"), **tab)
    with open(os.path.join(path, "meta.json"), "w") as fh:
        json.dump({"name": os.path.basename(path), "frames": frames, "height": height, "width": width, "fps": 30.0, "fish": K, "has_flow": True,
                   "has_body": True, "has_cast": True, "backdrop": "toy", "keypoints": list(C.KEYPOINTS)}, fh)
    return path
