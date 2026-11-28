import unittest
from importlib.util import find_spec

import numpy as np

from training.flux_grasp_localisation.frames import decision_pair
from training.flux_grasp_localisation.head import Detector, centres
from training.flux_grasp_localisation.score import assigned_folds, conformal


class GraspLocalisationTests(unittest.TestCase):
    def test_first_attempt_only(self):
        calls = [
            {"frame": i * 6, "phase": s}
            for i, s in enumerate(
                [
                    "head_approach",
                    "head_approach",
                    "head_descend",
                    "head_descend",
                    "head_close",
                    "retry",
                    "descend",
                ]
            )
        ]
        self.assertEqual(decision_pair(calls), (6, 18))
        with self.assertRaises(ValueError):
            decision_pair(calls[:4])

    def test_native_and_act_coordinates_share_camera_coordinates(self):
        np.testing.assert_array_equal(centres(12, 20)[0, 0], [15.5, 15.5])
        self.assertAlmostEqual(float(centres(5, 6)[0, 0, 0]), 640 / 12 - 0.5, places=4)

    def test_paired_fold_and_parent_error_radius(self):
        rows = [{"parent": str(i), "split": "train"} for i in range(101)] * 2
        folds = assigned_folds(rows + [{"parent": "val", "split": "validation"}])
        self.assertEqual(len(folds), 101)
        self.assertEqual(folds, assigned_folds(rows[::-1]))
        self.assertEqual(conformal(range(20)), 18)
        with self.assertRaises(ValueError):
            conformal([1, 2, 3])

    def test_local_feature_readout_moves_with_bright_token(self):
        grids = np.zeros((8, 12, 20, 2), dtype="f")
        coordinates = []
        for i in range(8):
            grids[i, 4, i + 1, :] = 1
            coordinates.append(centres(12, 20)[4, i + 1])
        head = Detector.fit(grids, np.array(coordinates))
        features = np.zeros_like(grids[0])
        features[6, 13] = 1
        if find_spec("cv2") is None:
            self.skipTest("OpenCV required to accumulate votes")
        _, peak = head.heat(features)
        self.assertLess(np.linalg.norm(np.asarray(peak) - centres(12, 20)[6, 13]), 5)
