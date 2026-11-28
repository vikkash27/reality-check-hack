"""Run with the exported candidate first on PYTHONPATH."""

import base64
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from fixture.held_tip import tip_estimate, update

FIXTURES = Path(__file__).parent / "fixtures"


class WristTipTests(unittest.TestCase):
    def test_shallow_tip_from_live_wrist(self):
        tip = tip_estimate(cv2.imread(str(FIXTURES / "3-pivot-696.jpg")))
        np.testing.assert_allclose(tip, [-0.066, 0.00062, 0.110], atol=0.003)

    def test_deep_offset_is_bounded_after_two_views(self):
        skill = SimpleNamespace(stage="pivot", stage_step=810)
        for step in (816, 822):
            # Lossless crop from the decoded native JPEG, in its original location.
            frame = np.zeros((360, 640, 3), dtype=np.uint8)
            frame[105:215, 308:374] = cv2.imread(
                str(FIXTURES / f"linux-3-{step}-crop.png")
            )
            packet = {
                "step": step,
                "proprio": {"gripper": 0.21},
                "images": {
                    "wrist": base64.b64encode(cv2.imencode(".png", frame)[1].tobytes())
                },
            }
            update(skill, packet)
            self.assertEqual(hasattr(skill, "measured_tip"), step == 822)
        np.testing.assert_allclose(
            skill.measured_tip, [-0.052, 0.00065, 0.153], atol=0.002
        )

    def test_ordinary_grasp_and_blank_frame(self):
        observed = tip_estimate(cv2.imread(str(FIXTURES / "71-pivot-830.jpg")))
        self.assertGreater(observed[2], 0.120)
        self.assertIsNone(tip_estimate(np.zeros((360, 640, 3), np.uint8)))

    def test_two_observations_and_one_latch(self):
        skill = SimpleNamespace(stage="pivot", stage_step=690)
        for step in (696, 702):
            jpeg = (FIXTURES / f"3-pivot-{step}.jpg").read_bytes()
            update(
                skill,
                {
                    "step": step,
                    "proprio": {"gripper": 0.21},
                    "images": {"wrist": base64.b64encode(jpeg)},
                },
            )
            self.assertEqual(hasattr(skill, "measured_tip"), step == 702)
