"""Check the learned-mask and optical-geometry boundary used at replay time."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from .fast_mask_policy import FastMaskPerception
from .optical_perception import OpticalPerception
from .perception import CLASSES


class FastMaskContract(unittest.TestCase):
    def test_masks_replace_optical_parts_and_preserve_the_same_camera_geometry(self):
        provider = FastMaskPerception.__new__(FastMaskPerception)
        provider.session = Mock()
        provider.input_name = "images"
        provider.confidence, provider.iou = 0.25, 0.7
        predictions = np.zeros((1, 4 + len(CLASSES) + 1, 1), np.float32)
        predictions[0, :4, 0] = (320, 320, 40, 40)
        predictions[0, 4 + CLASSES.index("nut_m30"), 0] = 0.8
        predictions[0, -1, 0] = 1
        provider.session.run.return_value = [
            predictions,
            np.ones((1, 1, 4, 4), np.float32),
        ]
        geometry = {
            "detections": [{"class_name": "optical_part"}],
            "fixture_keypoints": np.ones((14, 3)),
            "camera_from_fixture": {"inliers": 12},
        }
        with patch.object(OpticalPerception, "predict", return_value=geometry):
            result = provider.predict(np.zeros((360, 640, 3), np.uint8), "left")
        self.assertEqual([d["class_name"] for d in result["detections"]], ["nut_m30"])
        self.assertEqual(int(result["detections"][0]["mask"].sum()), 40 * 40)
        self.assertIs(result["fixture_keypoints"], geometry["fixture_keypoints"])
        self.assertIs(result["camera_from_fixture"], geometry["camera_from_fixture"])
        self.assertEqual(geometry["detections"][0]["class_name"], "optical_part")
