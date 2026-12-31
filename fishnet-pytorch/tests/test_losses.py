import tempfile
import unittest

import torch

from fishnet.data import Sequence, SyntheticPairs, collate_pairs
from fishnet.evaluate import as_outputs
from fishnet.losses import hide_cells, losses, missed_per_fish, picture_loss, targets

from .support import toy_sequence


class Losses(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        seq = Sequence(toy_sequence(cls.dir.name + "/toy"))
        ds = SyntheticPairs([seq], frames=3, size=128, length=4, fixed=True, gap=3)
        cls.tgt = targets(collate_pairs([ds[0], ds[1]]))

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_the_labels_as_outputs_cost_nothing(self):
        parts, _ = losses(as_outputs(self.tgt), self.tgt)
        for name in ("fish", "dice", "body", "amodal", "offset", "kpt", "flow", "uv", "attr", "fin", "fins", "motion"):
            self.assertLess(float(parts[name]), 1e-3, name)

    def test_wrong_outputs_cost_something_and_have_gradients(self):
        out = {k: (torch.zeros_like(v) + 0.3).requires_grad_() for k, v in as_outputs(self.tgt).items()}
        parts, total = losses(out, self.tgt)
        total.backward()
        for name in ("fish", "body", "amodal", "centre", "offset", "kpt", "flow", "uv", "attr", "fin", "motion"):
            self.assertGreater(float(parts[name]), 1e-3, name)
            self.assertTrue(torch.isfinite(out[name].grad).all() and out[name].grad.abs().sum() > 0, name)

    def test_without_fin_outputs_there_are_no_fin_losses(self):
        out = {k: v for k, v in as_outputs(self.tgt).items() if k not in ("fin", "motion")}
        self.assertFalse({"fin", "fins", "motion"} & set(losses(out, self.tgt)[0]))

    def test_a_small_fish_without_its_fins_costs_as_much_as_a_large_one(self):
        ids = torch.zeros(1, 64, 64, dtype=torch.long)
        ids[0, :40, :40], ids[0, 50:56, 50:56] = 1, 2
        region = (ids > 0)[:, None]
        whole = torch.full((1, 1, 64, 64), 20.0)
        no_small, no_large = whole.clone(), whole.clone()
        no_small[0, 0][ids[0] == 2], no_large[0, 0][ids[0] == 1] = -20.0, -20.0
        self.assertAlmostEqual(float(missed_per_fish(whole, ids, region)), 0.0, places=4)
        self.assertAlmostEqual(float(missed_per_fish(no_small, ids, region)), 0.5, places=4)
        self.assertAlmostEqual(float(missed_per_fish(no_large, ids, region)), 0.5, places=4)

    def test_identity_loss_prefers_one_vector_per_fish(self):
        good = as_outputs(self.tgt)
        bad = dict(good, emb=torch.ones_like(good["emb"]))
        self.assertLess(float(losses(good, self.tgt)[0]["emb"]), float(losses(bad, self.tgt)[0]["emb"]))


class HiddenCells(unittest.TestCase):
    def test_half_hidden_in_whole_cells(self):
        g = torch.Generator().manual_seed(0)
        x = torch.rand(64, 3, 128, 128)
        masked, hidden = hide_cells(x, g)
        self.assertAlmostEqual(float(hidden.float().mean()), 0.5, delta=0.05)
        self.assertTrue(torch.equal(masked[~hidden.expand_as(x)], x[~hidden.expand_as(x)]))
        cell = hidden[:, :, ::16, ::16].repeat_interleave(16, 2).repeat_interleave(16, 3)
        self.assertTrue(torch.equal(cell, hidden))

    def test_loss_counts_only_hidden_cells(self):
        x = torch.rand(2, 3, 64, 64)
        hidden = torch.zeros(2, 1, 64, 64, dtype=torch.bool)
        hidden[:, :, :32] = True
        pred = x.clone()
        pred[:, :, 32:] += 1.0
        self.assertEqual(float(picture_loss(pred, x, hidden)), 0.0)
