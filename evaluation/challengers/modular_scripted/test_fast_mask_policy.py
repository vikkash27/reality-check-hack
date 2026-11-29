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
        session = Mock()
        provider.heads = {"fast": (session, "images", 640, 0.25, 0.7)}
        provider.routes = dict.fromkeys(CLASSES, "fast")
        predictions = np.zeros((1, 4 + len(CLASSES) + 1, 1), np.float32)
        predictions[0, :4, 0] = (320, 320, 40, 40)
        predictions[0, 4 + CLASSES.index("nut_m30"), 0] = 0.8
        predictions[0, -1, 0] = 1
        session.run.return_value = [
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

    def test_class_selection_filters_each_head_and_maps_960_to_native_pixels(self):
        provider = FastMaskPerception.__new__(FastMaskPerception)
        provider.heads, provider.routes = {}, dict.fromkeys(CLASSES, "fast")
        provider.routes["bolt_m16x50"] = "bolt"
        for name, size in (("fast", 640), ("bolt", 960)):
            session = Mock()
            provider.heads[name] = (session, "images", size, 0.25, 0.7)
            predictions = np.zeros((1, 4 + len(CLASSES) + 1, 2), np.float32)
            predictions[0, :4, :] = np.array([320, 320, 40, 40])[:, None] * (size / 640)
            predictions[0, 4, 0] = 0.85 if name == "bolt" else 0.95
            predictions[0, 4 + CLASSES.index("fixture"), 1] = 0.7
            predictions[0, -1, :] = 1
            session.run.return_value = [predictions, np.ones((1, 1, 4, 4), np.float32)]
        with patch.object(OpticalPerception, "predict", return_value={}):
            row = provider.predict(np.zeros((360, 640, 3), np.uint8), "left")
        bolt, fixture = row["detections"]
        self.assertEqual(
            (bolt["class_name"], fixture["class_name"]), ("bolt_m16x50", "fixture")
        )
        self.assertAlmostEqual(bolt["confidence"], 0.85)
        np.testing.assert_allclose(bolt["box_xyxy"], [300, 160, 340, 200])
        self.assertEqual(int(bolt["mask"].sum()), 1600)
        for session, _, size, _, _ in provider.heads.values():
            self.assertEqual(
                session.run.call_args.args[1]["images"].shape, (1, 3, size, size)
            )
