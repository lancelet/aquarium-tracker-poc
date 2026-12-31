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
        self.assertEqual(len(state), 5)

    def test_fin_outputs(self):
        out, _ = FishNet(**SMALL, fins=True)(torch.randn(2, 3, 64, 96))
        for name, c in C.ALL_FULL.items():
            self.assertEqual(tuple(out[name].shape), (2, c, 64, 96))
        for name, c in C.HALF.items():
            self.assertEqual(tuple(out[name].shape), (2, c, 32, 48))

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

    def test_with_the_frame_before_a_clip_at_once_equals_frame_by_frame(self):
        torch.manual_seed(0)
        model = FishNet(**SMALL, pair=True, fins=True).eval()
        for p in model.parameters():
            p.data.add_(0.05 * torch.randn_like(p))
        x = torch.randn(2 * 3, 3, 64, 64)
        with torch.no_grad():
            together, _ = model(x, frames=3)
            for clip in range(2):
                state = None
                for t in range(3):
                    one, state = model(x[clip * 3 + t][None], state)
                    for name in one:
                        self.assertTrue(torch.allclose(one[name][0], together[name][clip * 3 + t], atol=1e-5), name)

    def test_the_frame_before_matters_where_the_picture_changed(self):
        torch.manual_seed(0)
        model = FishNet(**SMALL, pair=True).eval()
        for p in model.parameters():
            p.data.add_(0.05 * torch.randn_like(p))
        model.memory.gates.weight.data.zero_(), model.memory.gates.bias.data.fill_(-20.0)      # no memory but the frame before
        for up in (model.up4, model.up3, model.up2):
            up.gru.gates.weight.data.zero_(), up.gru.gates.bias.data.fill_(20.0)
        a, b = torch.randn(1, 3, 64, 64), torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            alone, _ = model(b)
            same, _ = model(torch.cat([b, b]), frames=2)
            after, _ = model(torch.cat([a, b]), frames=2)
        self.assertGreater(float((after["fish"][1] - alone["fish"][0]).abs().max()), 1e-4)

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


class WholePictureAttention(unittest.TestCase):
    def test_starts_as_the_identity_and_fits_any_size(self):
        torch.manual_seed(0)
        plain, with_attention = FishNet(**SMALL), FishNet(**SMALL, attention=2)
        with_attention.load_state_dict(plain.state_dict(), strict=False)
        for shape in ((1, 3, 64, 64), (1, 3, 96, 160)):
            x = torch.randn(shape)
            a, _ = plain.eval()(x)
            b, _ = with_attention.eval()(x)
            self.assertTrue(torch.allclose(a["fish"], b["fish"], atol=1e-5))

    def test_cells_far_apart_affect_each_other(self):
        torch.manual_seed(0)
        from fishnet.model import Attention
        block = Attention(48)
        for p in block.parameters():
            p.data.add_(0.1 * torch.randn_like(p))
        x = torch.randn(1, 48, 6, 10)
        y = x.clone()
        y[:, :, 0, 0] += 1.0
        self.assertGreater(float((block(x) - block(y))[:, :, 5, 9].abs().max()), 1e-5)
