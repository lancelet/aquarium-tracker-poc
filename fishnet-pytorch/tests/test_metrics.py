import unittest

import numpy as np

from fishnet.metrics import pair_up, tracking


class Pairs(unittest.TestCase):
    def test_pairs_within_reach_only(self):
        pairs = pair_up(np.array([[0.0, 0.0], [100.0, 0.0]]), np.array([[3.0, 0.0], [120.0, 0.0]]), np.array([10.0, 10.0]))
        self.assertEqual([(int(i), int(j)) for i, j in pairs], [(0, 0)])

    def test_prefers_more_pairs_to_closer_pairs(self):
        pairs = pair_up(np.array([[0.0, 0.0], [8.0, 0.0]]), np.array([[7.0, 0.0], [16.0, 0.0]]), np.array([9.0, 9.0]))
        self.assertEqual(len(pairs), 2)


def truth(paths, frames):
    return [[(k, x + 2.0 * t, y, 10.0, True) for k, (x, y) in enumerate(paths)] for t in range(frames)]


class TrackingScores(unittest.TestCase):
    paths = [(0.0, 0.0), (0.0, 100.0)]

    def test_perfect(self):
        G = truth(self.paths, 20)
        r = tracking([[(k + 7, x, y) for k, x, y, _, _ in frame] for frame in G], G)
        self.assertEqual((r["mota"], r["idf1"], r["identity_switches"]), (1.0, 1.0, 0))

    def test_a_swap_is_one_switch_each(self):
        G = truth(self.paths, 20)
        P = [[((k if t < 10 else 1 - k) + 1, x, y) for k, x, y, _, _ in frame] for t, frame in enumerate(G)]
        r = tracking(P, G)
        self.assertEqual(r["identity_switches"], 2)
        self.assertAlmostEqual(r["idf1"], 0.5)
        self.assertAlmostEqual(r["mota"], 1 - 2 / 40)

    def test_misses_and_false_finds(self):
        G = truth(self.paths, 20)
        P = [[(1, x, y) for k, x, y, _, _ in frame if k == 0] + ([(9, 500.0, 500.0)] if t < 5 else []) for t, frame in enumerate(G)]
        r = tracking(P, G)
        self.assertEqual((r["missed"], r["false"]), (20, 5))
        self.assertAlmostEqual(r["mota"], 1 - 25 / 40)
        self.assertAlmostEqual(r["idf1"], 2 * 20 / (25 + 40))

    def test_spare_fish_cost_nothing(self):
        G = [[(0, 2.0 * t, 0.0, 10.0, True), (1, 2.0 * t, 100.0, 10.0, False)] for t in range(20)]
        found_both = [[(k + 1, x, y) for k, x, y, _, _ in frame] for frame in G]
        found_one = [[(1, x, y) for k, x, y, _, _ in frame if k == 0] for frame in G]
        for P in (found_both, found_one):
            r = tracking(P, G)
            self.assertEqual((r["mota"], r["idf1"], r["missed"], r["false"]), (1.0, 1.0, 0, 0))
