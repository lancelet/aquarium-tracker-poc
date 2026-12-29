import tempfile
import unittest

import numpy as np

from fishnet import config as C
from fishnet.data import Sequence, SyntheticPairs, collate_pairs, cut_window

from .support import toy_sequence


class CutWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.seq = Sequence(toy_sequence(cls.dir.name + "/toy"))

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def windows(self):
        for angle, mirror, scale in ((0.0, False, 1.0), (0.7, False, 1.2), (-2.1, True, 0.9), (3.0, True, 1.3)):
            yield cut_window(self.seq, 2, 4, (125.0, 95.0), scale, angle, mirror, 256), mirror

    def test_centre_is_the_middle_of_the_fish(self):
        for win, _ in self.windows():
            for i in range(4):
                for k in range(self.seq.fish):
                    ys, xs = np.nonzero(win["ids"][i] == k + 1)
                    if len(xs) > 200 and (win["flags"][i][ys, xs] & C.AMODAL).all() and xs.min() > 0 and ys.min() > 0 and xs.max() < 255 and ys.max() < 255:
                        self.assertLess(np.hypot(xs.mean() - win["com"][i, k, 0], ys.mean() - win["com"][i, k, 1]), 1.5)

    def test_motion_is_the_step_of_the_centre(self):
        # the toy fish move rigidly, so in any crop each one's motion is its centre's step to the next frame
        for win, _ in self.windows():
            for k in range(self.seq.fish):
                m = (win["ids"][0] == k + 1) & (win["flags"][0] & C.FWD > 0)
                if m.sum() > 50:
                    f = win["flow"][0][m].astype(np.float32).mean(0)
                    step = win["com"][1, k] - win["com"][0, k]
                    self.assertLess(np.abs(f[:2] - step).max(), 0.02)
                    self.assertLess(np.abs(f[2:] + step).max(), 0.02)

    def test_left_eye_stays_on_the_fish_s_left(self):
        # in a picture with y down, a fish's left is clockwise from its heading unless the crop is a mirror image
        for win, mirror in self.windows():
            k = win["kpt"][0, :self.seq.fish]
            head, left = k[:, 0, :2] - k[:, 3, :2], k[:, 1, :2] - k[:, 3, :2]
            cross = head[:, 0] * left[:, 1] - head[:, 1] * left[:, 0]
            first = cut_window(self.seq, 2, 1, (125.0, 95.0), 1.0, 0.0, False, 256)["kpt"][0, :self.seq.fish]
            h0, l0 = first[:, 0, :2] - first[:, 3, :2], first[:, 1, :2] - first[:, 3, :2]
            self.assertTrue((np.sign(cross) == np.sign(h0[:, 0] * l0[:, 1] - h0[:, 1] * l0[:, 0])).all())

    def test_heat_peaks_at_centres(self):
        win, _ = next(self.windows())
        for k in range(self.seq.fish):
            x, y = np.rint(win["com"][0, k]).astype(int)
            if 0 <= x < 256 and 0 <= y < 256:
                self.assertEqual(win["heat"][0, y, x], 255)

    def test_pairs_collate(self):
        ds = SyntheticPairs([self.seq], frames=3, size=128, length=4, fixed=True, gap=3)
        batch = collate_pairs([ds[0], ds[1]])
        self.assertEqual(tuple(batch["rgb"].shape), (4, 3, 128, 128, 3))
        self.assertEqual(tuple(batch["com"].shape), (4, 3, C.K_MAX, 2))


class HiddenFish(unittest.TestCase):
    def test_a_covered_fish_keeps_its_centre_and_outline(self):
        from fishnet.data import SyntheticPairs, collate_pairs, hide_fish
        from fishnet.losses import targets
        import torch
        with tempfile.TemporaryDirectory() as d:
            toy_sequence(d, frames=12)
            batch = collate_pairs([SyntheticPairs([Sequence(d)], frames=8, size=128, fixed=True)[0]])
        before = {k: v.clone() for k, v in batch.items()}
        g = torch.Generator().manual_seed(3)
        hide_fish(batch, share=1.0, generator=g)
        changed = (batch["ids"] != before["ids"])
        self.assertTrue(changed.any())
        self.assertTrue((batch["ids"][changed] == 0).all())
        self.assertFalse(changed[:, :3].any())
        self.assertTrue((batch["heat"] == before["heat"]).all())
        a, b = targets(batch), targets(before)
        self.assertTrue((a["amodal"] == b["amodal"]).all())
        self.assertLess(int(a["fish"].sum()), int(b["fish"].sum()))
