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
        out = {k: torch.full_like(v, -20.0) if k in ("fish", "fin", "centre") else v for k, v in out.items()}
        fish, label = decode(out)
        self.assertEqual(len(fish["xy"]), 0)
        self.assertEqual(int(label.max()), 0)

    def test_what_only_the_fin_output_marks_is_fish_too(self):
        out = label_outputs(self.seq, 0, torch.device("cpu"))
        fins = out["fin"] > 0
        self.assertGreater(int(fins.sum()), 100)
        without = {k: v for k, v in dict(out, fish=torch.where(fins, -20.0, out["fish"])).items() if k not in ("fin", "motion")}
        _, bare = decode(without)
        _, whole = decode(dict(out, fish=without["fish"]))
        self.assertEqual(int((bare[fins[0, 0]] > 0).sum()), 0)
        self.assertEqual(int((whole[fins[0, 0]] > 0).sum()), int(fins.sum()))


class UnjoinedPixels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.seq = Sequence(toy_sequence(cls.dir.name + "/toy"))
        cls.out = label_outputs(cls.seq, 0, torch.device("cpu"))
        cls.ids = torch.from_numpy(np.asarray(cls.seq.arrays["ids"][0]).astype(np.int64))

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def overlap(self, label, k):
        mine = label == int(label[self.ids == k + 1].mode().values)
        return float((mine & (self.ids == k + 1)).sum() / (mine | (self.ids == k + 1)).sum())

    def test_a_fish_with_no_centre_is_still_a_fish(self):
        out = {k: v.clone() for k, v in self.out.items()}
        x, y = np.rint(self.seq.tab["com"][0, 2]).astype(int)
        out["centre"][..., y - 20:y + 20, x - 20:x + 20] = -20.0
        fish, label = decode(out, new_pixels=300)
        self.assertEqual(len(fish["xy"]), 3)
        self.assertEqual(int(fish["rescued"].sum()), 1)
        j = int(fish["rescued"].nonzero()[0])
        self.assertLess(np.linalg.norm(fish["xy"][j].numpy() - self.seq.tab["com"][0, 2]), 1.0)
        self.assertGreater(self.overlap(label, 2), 0.98)
        lost, _ = decode(out, rescue=False)
        self.assertEqual(len(lost["xy"]), 2)

    def test_a_tail_whose_votes_fall_short_stays_with_its_fish(self):
        out = {k: v.clone() for k, v in self.out.items()}
        c = self.seq.tab["com"][0, 2]
        ys, xs = np.mgrid[0:out["offset"].shape[2], 0:out["offset"].shape[3]] * 2
        end = torch.from_numpy(((self.ids.numpy()[::2, ::2] == 3) & (np.hypot(xs - c[0], ys - c[1]) > 22)))
        out["offset"][0][:, end] *= 0.0                                         # these pixels vote for themselves
        fish, label = decode(out)
        self.assertEqual(len(fish["xy"]), 3)
        self.assertFalse(bool(fish["rescued"].any()))
        self.assertGreater(self.overlap(label, 2), 0.98)
        self.assertLess(np.linalg.norm(fish["xy"][[int(label[self.ids == 3].mode().values) - 1]].numpy() - c), 1.0)
        _, short = decode(out, rescue=False)
        self.assertLess(self.overlap(short, 2), 0.9)

    def test_a_speck_touching_nothing_is_dropped(self):
        out = {k: v.clone() for k, v in self.out.items()}
        out["fish"][..., 5:12, 5:12] = 20.0
        fish, label = decode(out)
        self.assertEqual(len(fish["xy"]), 3)
        self.assertEqual(int(label[5:12, 5:12].max()), 0)

    def test_a_piece_at_the_pictures_edge_is_a_fish(self):
        out = {k: v.clone() for k, v in self.out.items()}
        out["fish"][..., 0:12, 0:20] = 20.0
        fish, label = decode(out)
        self.assertEqual(len(fish["xy"]), 4)
        self.assertEqual(int(fish["rescued"].sum()), 1)
        self.assertEqual(int((label[0:12, 0:20] == 1 + int(fish["rescued"].nonzero()[0])).sum()), 240)
        inside = {k: v.clone() for k, v in self.out.items()}
        inside["fish"][..., 3:15, 3:23] = 20.0
        fish, label = decode(inside)
        self.assertEqual(len(fish["xy"]), 3)
        self.assertEqual(int(label[3:15, 3:23].max()), 0)

    def test_two_bumps_on_one_fish_are_one_fish(self):
        out = {k: v.clone() for k, v in self.out.items()}
        x, y = np.rint(self.seq.tab["com"][0, 2]).astype(int)
        out["centre"][..., y + 10, x + 14] = 3.0
        for merge in ("near", "vote"):
            fish, label = decode(out, merge=merge)
            self.assertEqual(len(fish["xy"]), 3)
            self.assertGreater(self.overlap(label, 2), 0.98)
