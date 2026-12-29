import unittest

import numpy as np

from fishnet.tracker import Tracker, stitch


def one_hot(i, n=8):
    v = np.zeros(n)
    v[i] = 1
    return v


def run(paths, hide=(), tracker=None):
    """paths: (frames, fish, 2). hide: (frame, fish) pairs left out. Returns the track of each fish per frame, 0 if hidden."""
    tracker = tracker or Tracker()
    T, K = paths.shape[:2]
    got = np.zeros((T, K), int)
    for t in range(T):
        who = [k for k in range(K) if (t, k) not in hide]
        nxt, prv = paths[min(t + 1, T - 1)], paths[max(t - 1, 0)]
        ids = tracker.step(t, paths[t, who], (nxt - paths[t])[who], (prv - paths[t])[who], np.array([one_hot(k) for k in who]).reshape(-1, 8),
                           np.full(len(who), 100.0), np.ones(len(who)))
        got[t, who] = ids
    return got, tracker


class Tracking(unittest.TestCase):
    def test_keeps_ids_when_paths_cross(self):
        t = np.arange(40, dtype=float)[:, None]
        paths = np.stack([np.concatenate([100 + 5 * t, 200 + 0 * t], 1), np.concatenate([300 - 5 * t, 204 + 0 * t], 1)], 1)
        got, _ = run(paths)
        self.assertTrue((got == got[0]).all())
        self.assertNotEqual(got[0, 0], got[0, 1])

    def test_coasts_through_a_gap(self):
        t = np.arange(40, dtype=float)[:, None]
        paths = np.concatenate([100 + 4 * t, 50 + 2 * t], 1)[:, None]
        got, _ = run(paths, hide={(f, 0) for f in range(10, 22)})
        self.assertEqual(got[30, 0], got[5, 0])

    def test_a_new_fish_gets_a_new_track(self):
        t = np.arange(20, dtype=float)[:, None]
        paths = np.stack([np.concatenate([100 + 2 * t, 100 + 0 * t], 1), np.concatenate([600 + 0 * t, 400 - 2 * t], 1)], 1)
        got, _ = run(paths, hide={(f, 1) for f in range(8)})
        self.assertEqual(len({got[19, 0], got[19, 1], 0}), 3)

    def test_a_weak_peak_starts_nothing(self):
        tr = Tracker()
        ids = tr.step(0, np.array([[10.0, 10.0]]), np.zeros((1, 2)), np.zeros((1, 2)), one_hot(0)[None], np.array([100.0]), np.array([0.2]))
        self.assertEqual(int(ids[0]), 0)


class Stitching(unittest.TestCase):
    def rows(self, spans):
        return [(t, tid, x0 + 2.0 * t, 100.0, 1.0, 100.0) for tid, (a, b, x0) in spans.items() for t in range(a, b)]

    def test_joins_a_track_to_its_continuation(self):
        rename = stitch(self.rows({1: (0, 50, 0.0), 2: (90, 130, 0.0)}), {1: one_hot(0), 2: one_hot(0)})
        self.assertEqual(rename[2], 1)

    def test_does_not_join_across_a_long_gap(self):
        rename = stitch(self.rows({1: (0, 50, 0.0), 2: (200, 240, 0.0)}), {1: one_hot(0), 2: one_hot(0)})
        self.assertEqual(rename[2], 2)

    def test_does_not_join_different_fish_or_distant_tracks(self):
        rows = self.rows({1: (0, 50, 0.0), 2: (90, 130, 0.0)})
        self.assertEqual(stitch(rows, {1: one_hot(0), 2: one_hot(1)})[2], 2)
        far = self.rows({1: (0, 50, 0.0), 2: (52, 90, 3000.0)})
        self.assertEqual(stitch(far, {1: one_hot(0), 2: one_hot(0)})[2], 2)

    def test_chains(self):
        rename = stitch(self.rows({1: (0, 30, 0.0), 2: (40, 70, 0.0), 3: (80, 100, 0.0)}), {k: one_hot(0) for k in (1, 2, 3)})
        self.assertEqual((rename[2], rename[3]), (1, 1))
