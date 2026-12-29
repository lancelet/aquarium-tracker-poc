import os
import tempfile
import unittest

import torch

from fishnet import config as C
from fishnet.model import FishNet, load_weights

SMALL = dict(widths=(8, 16, 24, 32, 48), depths=(1, 1, 1, 1, 1), top=16)


class Network(unittest.TestCase):
    def test_output_sizes(self):
        out, state = FishNet(**SMALL)(torch.randn(2, 3, 64, 96))
        for name, c in C.FULL.items():
            self.assertEqual(tuple(out[name].shape), (2, c, 64, 96))
        for name, c in C.HALF.items():
            self.assertEqual(tuple(out[name].shape), (2, c, 32, 48))
        self.assertEqual(len(state), 4)

    def test_a_clip_at_once_equals_frame_by_frame(self):
        torch.manual_seed(0)
        model = FishNet(**SMALL).eval()
        for p in model.parameters():                      # the last norm of each block starts at zero; wake everything up
            p.data.add_(0.05 * torch.randn_like(p))
        x = torch.randn(2 * 3, 3, 64, 64)                 # two clips of three frames
        with torch.no_grad():
            together, _ = model(x, frames=3)
            for clip in range(2):
                state = None
                for t in range(3):
                    one, state = model(x[clip * 3 + t][None], state)
                    for name in one:
                        self.assertTrue(torch.allclose(one[name][0], together[name][clip * 3 + t], atol=1e-5), name)

    def test_state_matters(self):
        torch.manual_seed(0)
        model = FishNet(**SMALL).eval()
        for p in model.parameters():
            p.data.add_(0.05 * torch.randn_like(p))
        a, b = torch.randn(1, 3, 64, 64), torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            _, state = model(a)
            fresh, _ = model(b)
            carried, _ = model(b, state)
        self.assertGreater(float((fresh["fish"] - carried["fish"]).abs().max()), 1e-4)

    def test_picture_head(self):
        y, _ = FishNet(**SMALL)(torch.randn(2, 3, 64, 64), picture=True)
        self.assertEqual(tuple(y.shape), (2, 3, 64, 64))

    def test_load_trunk_leaves_the_heads(self):
        torch.manual_seed(0)
        a, b = FishNet(**SMALL), FishNet(**SMALL)
        with tempfile.TemporaryDirectory() as d:
            torch.save({"model": a.state_dict()}, os.path.join(d, "m.pt"))
            missing = load_weights(b, os.path.join(d, "m.pt"), "trunk")
        self.assertTrue(all(k.startswith("heads.") for k in missing))
        self.assertTrue(torch.equal(a.encoder.stages[0][0][0].weight, b.encoder.stages[0][0][0].weight))
        self.assertFalse(torch.equal(a.heads[0][0].weight, b.heads[0][0].weight))
