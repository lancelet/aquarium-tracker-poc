import tempfile
import unittest

import torch

from fishnet.data import Sequence
from fishnet.evaluate import label_outputs, score_sequence

from .support import toy_sequence


class LabelsScorePerfectly(unittest.TestCase):
    def test_the_labels_through_decoding_tracking_and_scoring(self):
        with tempfile.TemporaryDirectory() as d:
            seq = Sequence(toy_sequence(d + "/toy"))
            dev = torch.device("cpu")
            r = score_sequence(seq, ((t, label_outputs(seq, t, dev)) for t in range(seq.frames)), dev)
        self.assertEqual((r["precision"], r["recall"]), (1.0, 1.0))
        self.assertGreater(r["mask_iou_of_found_mean"], 0.98)
        self.assertGreater(r["panoptic_quality"], 0.98)
        self.assertLess(r["motion_from_last_frame_error_px"], 0.1)
        self.assertLess(r["motion_to_next_frame_error_px"], 0.1)
        self.assertLess(r["keypoint_error_px_median"], 0.2)
        self.assertLess(r["length_error_mm_mean"], 1e-3)
        self.assertEqual(r["sex_accuracy"], 1.0)
        self.assertLess(r["centre_step_from_last_frame_error_px"], 0.1)
        self.assertEqual(r["f1_by_third_of_the_frames"], [1.0, 1.0, 1.0])
        self.assertEqual((r["tracking"]["mota"], r["tracking"]["idf1"], r["tracking"]["identity_switches"]), (1.0, 1.0, 0))
