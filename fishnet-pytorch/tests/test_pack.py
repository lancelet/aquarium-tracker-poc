import unittest

import numpy as np

from fishnet.pack import rle_pixels


def coco_rle(mask):
    """COCO's compressed run-length code of a mask, written out from its definition."""
    flat = mask.flatten(order="F")
    change = np.flatnonzero(np.diff(flat)) + 1
    counts = np.diff(np.concatenate([[0], change, [len(flat)]])).tolist()
    if flat[0]:
        counts = [0] + counts
    s = ""
    for i, x in enumerate(counts):
        if i > 2:
            x -= counts[i - 2]
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = x != -1 if c & 0x10 else x != 0
            s += chr((c | 0x20 if more else c) + 48)
    return {"size": list(mask.shape), "counts": s}


class RlePixels(unittest.TestCase):
    def test_random_masks(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            h, w = rng.integers(1, 40, 2)
            mask = rng.random((h, w)) < rng.choice([0.02, 0.3, 0.7, 0.98])
            got = np.zeros((h, w), bool)
            got[rle_pixels(coco_rle(mask))] = True
            self.assertTrue((got == mask).all())

    def test_long_runs(self):
        mask = np.zeros((300, 400), bool)
        mask[40:260, 100:101] = True
        mask[0, 0] = True
        got = np.zeros_like(mask)
        got[rle_pixels(coco_rle(mask))] = True
        self.assertTrue((got == mask).all())

    def test_none_is_empty(self):
        self.assertEqual(len(rle_pixels(None)[0]), 0)
