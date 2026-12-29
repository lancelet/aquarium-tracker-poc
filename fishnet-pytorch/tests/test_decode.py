import tempfile
import unittest

import numpy as np
import torch

from fishnet.data import Sequence
from fishnet.decode import body_length, decode
from fishnet.evaluate import label_outputs

from .support import HALF_LENGTH, toy_sequence


class Decode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.seq = Sequence(toy_sequence(cls.dir.name + "/toy"))

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_the_labels_decode_to_the_fish(self):
        seq = self.seq
        for t in (0, 5):
            fish, label = decode(label_outputs(seq, t, torch.device("cpu")))
            self.assertEqual(len(fish["xy"]), seq.fish)
            ids = torch.from_numpy(np.asarray(seq.arrays["ids"][t]).astype(np.int64))
            for j in range(seq.fish):
                k = int(np.linalg.norm(seq.tab["com"][t] - fish["xy"][j].numpy(), axis=1).argmin())
                self.assertLess(np.linalg.norm(seq.tab["com"][t, k] - fish["xy"][j].numpy()), 0.5)
                mine, true = label == j + 1, ids == k + 1
                self.assertGreater(float((mine & true).sum() / (mine | true).sum()), 0.98)
                self.assertLess(float(np.abs(fish["kpt"][j].numpy() - seq.tab["kpt"][t, k, :, :2]).max()), 0.5)
                step = seq.tab["com"][t + 1, k] - seq.tab["com"][t, k]
                self.assertLess(float(np.abs(fish["fwd"][j].numpy() - step).max()), 0.1)
                self.assertLess(float(np.abs(fish["bwd"][j].numpy() + step).max()), 0.1)
                self.assertAlmostEqual(float(body_length(fish["kpt"])[j]), 1.6 * HALF_LENGTH[k], delta=0.5)      # snout to tail base

    def test_nothing_found_in_an_empty_frame(self):
        out = label_outputs(self.seq, 0, torch.device("cpu"))
        out = {k: torch.full_like(v, -20.0) if k in ("fish", "centre") else v for k, v in out.items()}
        fish, label = decode(out)
        self.assertEqual(len(fish["xy"]), 0)
        self.assertEqual(int(label.max()), 0)
