import base64
import math
import sys
from pathlib import Path
from unittest import SkipTest, TestCase
from unittest.mock import patch


class NutSkillTests(TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import cv2
            import numpy as np
        except ImportError as exc:
            raise SkipTest("Nut RGB/IK tests use the native OpenCV environment") from exc
        calibration = Path(__file__).resolve().parents[1] / "evaluation/challengers/vision_ik"
        with patch.object(sys, "path", [str(calibration), *sys.path]):
            from evaluation.challengers.fixture import nut, perception
        cls.np, cls.cv2, cls.nut, cls.perception = np, cv2, nut, perception

    def test_hex_alignment_keeps_shortest_equivalent_rotation(self):
        for start in (-3.0, 0.0, 2.9):
            result = self.nut.equivalent(.17, start)
            self.assertLessEqual(abs(result - start), math.pi / 6)
            self.assertAlmostEqual(math.sin(6 * (result - .17)), 0.)

    def test_missing_nut_replies_with_valid_open_hold(self):
        np = self.np
        policy = self.nut.NutSkill()
        obs = {"step": 288}
        command = np.arange(6) / 10
        with patch.object(self.perception, "fixture_targets", return_value=None), \
                patch.object(self.perception, "locate_part", return_value=None):
            policy.reset(obs, command)
        self.assertTrue(policy.failed)
        action = policy.act(obs)
        self.assertEqual(action["type"], "action_chunk")
        self.assertEqual(action, policy.act(obs))
        for row in action["actions"]:
            self.assertEqual(row["values"], [0.] * 6)
            self.assertEqual(row["gripper"], 1.)
        np.testing.assert_array_equal(command, policy.command)

    def test_rim_recovers_centre_and_orientation_from_camera(self):
        np, cv2 = self.np, self.cv2
        xy = np.array([.78, -.20])
        top = self.nut.TABLE_Z + .0256
        camera = (np.r_[xy + [.01, -.006], top + .24], np.diag([1., 1., -1.]), 305.)
        def pixels(points):
            return np.rint((points - camera[0][:2]) * [305 / .24, -305 / .24] + [319.5,179.5]).astype("int32")
        phase = .21
        directions = phase + math.pi / 6 + np.arange(6) * math.pi / 3
        vertices = xy + .046 / math.sqrt(3) * np.column_stack((np.cos(directions), np.sin(directions)))
        image = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.fillConvexPoly(image, pixels(vertices), (205,205,205))
        cv2.circle(image, tuple(pixels(xy)), 15, (30,30,30), -1)
        ok, jpeg = cv2.imencode(".jpg", image)
        self.assertTrue(ok)
        obs = {"images":{"wrist": base64.b64encode(jpeg).decode()}, "proprio":{}}
        with patch.object(self.nut, "wrist_camera", return_value=camera):
            centre, normal = self.nut.flat_rim(obs, xy + [.007,-.005])
            self.assertIsNone(self.nut.flat_rim(obs, xy + [.09,.02]))
        self.assertLess(np.linalg.norm(centre-xy), .001)
        self.assertLess(abs(self.nut.equivalent(normal, phase) - phase), math.radians(3))
