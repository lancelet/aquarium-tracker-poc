import unittest

import numpy as np
import torch

from fishnet.teach import cut, path_of, prompts, tidy


class Tidying(unittest.TestCase):
    def masks(self):
        m = np.zeros((4, 20, 128, 128), bool)
        m[0, :, 10:20, 10:30] = True
        m[1, 5:, 10:20, 11:30] = True                      # the same fish again
        m[2, :, 40:50, 10:30] = True
        m[3, :3, 30:34, 30:34] = True                      # seen too briefly
        return m

    def test_keeps_each_fish_once_and_drops_brief_ones(self):
        self.assertEqual(tidy(self.masks()), [0, 2])

    def test_drops_a_mask_that_takes_the_picture(self):
        m = self.masks()
        m[2, 4] = True
        self.assertEqual(tidy(m), [0])


class Prompting(unittest.TestCase):
    def test_one_prompt_a_track_at_its_clearest_frame(self):
        label = np.zeros((2, 60, 80), np.uint8)
        label[:, 20:30, 10:40] = 1
        fish = [{"xy": torch.tensor([[25.0, 25.0]]), "score": torch.tensor([s])} for s in (0.4, 0.9)]
        got = prompts(fish, label, [np.array([7]), np.array([7])])
        self.assertEqual(len(got), 1)
        self.assertEqual((got[0]["track"], got[0]["frame"], got[0]["points"]), (7, 1, [[25, 25]]))
        x0, y0, x1, y1 = got[0]["box"]
        self.assertTrue(x0 < 10 and y0 < 20 and x1 > 40 and y1 > 30)

    def test_key_points_on_the_mask_join_the_point_and_the_box_can_be_left_out(self):
        label = np.zeros((1, 60, 80), np.uint8)
        label[:, 20:30, 10:40] = 1
        fish = [{"xy": torch.tensor([[25.0, 25.0]]), "score": torch.tensor([0.9]), "kpt": torch.tensor([[[12.0, 25.0], [70.0, 25.0]]])}]
        got = prompts(fish, label, [np.array([7])], pad=-1, spine=True)
        self.assertEqual(got[0]["points"], [[25, 25], [12, 25]])
        self.assertIsNone(got[0]["box"])


class Looking(unittest.TestCase):
    def test_follows_the_fish_through_frames_it_is_not_seen_in(self):
        m = np.zeros((9, 200, 300), bool)
        for t in (0, 8):
            m[t, 90:110, 20 + 20 * t:60 + 20 * t] = True
        centres, half = path_of(m, smooth=1)
        self.assertAlmostEqual(centres[4, 0], 120.0, delta=1.0)
        self.assertEqual(half, 90)

    def test_is_black_where_the_square_leaves_the_picture(self):
        got = cut(np.full((10, 10), 7, np.uint8), (0.0, 5.0), 3)
        self.assertTrue((got[:, :3] == 0).all() and (got[:, 3:] == 7).all())
