import base64
import json
from pathlib import Path
from unittest import SkipTest, TestCase
from importlib.util import find_spec

if find_spec("numpy") is None or (find_spec("cv2") is None and find_spec("PIL") is None):
    raise SkipTest("requires NumPy and an image decoder for the held-bolt vision tests")

import numpy as np

from evaluation.challengers.fixture import held_bolt as hb

FRAMES = Path(__file__).resolve().parents[1] / "evaluation/challengers/fixture/held_bolt_evidence/frames"
CASES = json.loads((FRAMES / "cases.json").read_text())["cases"]


def lateral_mm(tip, truth, proprio):
    return float(np.linalg.norm((hb.palm_rotation(proprio) @ (tip - truth))[:2]) * 1e3)


class GeometryTests(TestCase):
    def test_project_and_ray_are_inverse(self):
        point = np.array([.048, .001, .12])
        direction = hb.ray(hb.project(point))
        expected = (point - hb.CAMERA_CENTRE) / np.linalg.norm(point - hb.CAMERA_CENTRE)
        np.testing.assert_allclose(direction, expected, atol=1e-6)  # CAD axes are rounded to 5 digits

    def test_camera_looks_down_the_fingers(self):
        # Public bracket CAD: the optical axis is the approach tilted 22.5 deg towards the fingers.
        forward = hb.CAMERA_AXES[:, 2]
        self.assertAlmostEqual(float(np.degrees(np.arccos(forward[2]))), 22.5, places=2)
        np.testing.assert_allclose(hb.CAMERA_AXES.T @ hb.CAMERA_AXES, np.eye(3), atol=1e-4)
        u, v = hb.project(hb.PRIOR_TIP_IN_PALM)
        self.assertTrue(0 < u < hb.WIDTH and hb.HEIGHT / 2 < v < hb.HEIGHT)

    def test_tip_at_height_recovers_a_point_on_the_ray(self):
        case = CASES[0]
        truth = np.array(case["truth_tip_in_palm"])
        proprio = case["proprio"]
        z = (np.asarray(proprio["ee_pos"]) + hb.palm_rotation(proprio) @ truth)[2]
        wrong_depth = hb.CAMERA_CENTRE + (truth - hb.CAMERA_CENTRE) * 1.04
        fit = hb.HeldBolt(wrong_depth, hb.PRIOR_AXIS_IN_PALM, True)
        np.testing.assert_allclose(hb.tip_at_height(fit, proprio, z), truth, atol=1e-6)

    def test_xy_correction_moves_the_goal_by_the_offset_change(self):
        case = CASES[0]
        fit = hb.HeldBolt(hb.PRIOR_TIP_IN_PALM + [.002, .001, -.003], hb.PRIOR_AXIS_IN_PALM, True)
        expected = (hb.palm_rotation(case["proprio"]) @ np.array([-.002, -.001, .003]))[:2]
        np.testing.assert_allclose(hb.xy_correction(fit, case["proprio"]), expected, atol=1e-12)


class RecordedFrameTests(TestCase):
    """Wrist frames from the development teacher after the turn; truth is used only to score."""

    def test_each_seed_within_two_and_a_half_millimetres(self):
        for case in CASES:
            with self.subTest(seed=case["seed"], step=case["step"]):
                fit = hb.estimate((FRAMES / case["wrist"]).read_bytes())
                self.assertTrue(fit.ok, fit.reason)
                self.assertEqual(fit.method, "head_and_pivot")
                truth = np.array(case["truth_tip_in_palm"])
                self.assertLess(lateral_mm(fit.tip_in_palm, truth, case["proprio"]), 2.5)
                self.assertGreater(fit.axis_in_palm @ np.array(case["truth_axis_in_palm"]), np.cos(np.radians(3)))
                np.testing.assert_allclose(fit.tip_base(case["proprio"]),
                                           np.asarray(case["proprio"]["ee_pos"]) + hb.palm_rotation(case["proprio"]) @ fit.tip_in_palm)

    def test_base64_and_array_inputs_agree(self):
        raw = (FRAMES / CASES[1]["wrist"]).read_bytes()
        a = hb.estimate(raw)
        b = hb.estimate(base64.b64encode(raw).decode())
        np.testing.assert_allclose(a.tip_in_palm, b.tip_in_palm)

    def test_tracker_keeps_last_good_fit_through_an_unreadable_frame(self):
        tracker = hb.HeldBoltTracker()
        raw = (FRAMES / CASES[0]["wrist"]).read_bytes()
        first = tracker.update({"images": {"wrist": raw}})
        blank = tracker.update({"images": {"wrist": np.zeros((hb.HEIGHT, hb.WIDTH, 3), np.uint8)}})
        self.assertTrue(blank.ok)
        self.assertFalse(blank.diagnostics["frame_ok"])
        np.testing.assert_allclose(blank.tip_in_palm, first.tip_in_palm)


class FallbackTests(TestCase):
    def test_blank_image_reports_failure_and_returns_prior(self):
        fit = hb.estimate(np.full((hb.HEIGHT, hb.WIDTH, 3), 90, np.uint8))
        self.assertFalse(fit.ok)
        self.assertEqual(fit.method, "prior")
        self.assertEqual(fit.reason, "shank_edges_not_visible")
        np.testing.assert_allclose(fit.tip_in_palm, hb.PRIOR_TIP_IN_PALM)

    def test_wrong_image_size_is_rejected(self):
        fit = hb.estimate(np.zeros((10, 10, 3), np.uint8))
        self.assertFalse(fit.ok)
        self.assertEqual(fit.reason, "bad_wrist_image")
