"""Camera-only geometry and fresh stereo verification regressions."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np

from . import observation_recovery as recovery
from .generic_skills import BOLTS, _bolt_points
from .goal_assignment import Assignment, Part


def camera(eye, target):
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 1, 0])
    right /= np.linalg.norm(right)
    rotation = np.array([right, np.cross(forward, right), forward])
    return {"rotation": rotation, "translation": -rotation @ eye, "focal": 305.0}


class GeometryRecoveryTests(unittest.TestCase):
    def test_duplicate_bolt_sizes_use_two_calibrated_metric_masks(self):
        cams = {
            role: camera(np.array(eye), np.array([0, 0, 0.02]))
            for role, eye in [
                ("left", [-0.35, -0.25, 0.4]),
                ("right", [0.35, -0.25, 0.4]),
            ]
        }
        views = {}
        for role, cam in cams.items():
            detections = []
            for center, name in [
                (np.array([-0.08, 0, 0.02]), "bolt_m16x50"),
                (np.array([0.08, 0, 0.025]), "bolt_m24x70"),
            ]:
                shape = _bolt_points(BOLTS[name], [[1, 0, 0]])[0] + center
                pixels = recovery._project_fixture(shape, cam)
                mask = np.zeros((360, 640), np.uint8)
                cv2.fillConvexPoly(
                    mask, cv2.convexHull(np.rint(pixels).astype(np.int32)), 1
                )
                detections.append(
                    {"class_name": "bolt_m16x50", "confidence": 0.95, "mask": mask}
                )
            views[role] = {"camera_from_fixture": cam, "detections": detections}
        result = recovery.resolve_duplicate_sizes(views)
        self.assertEqual(
            {d["class_name"] for d in result["left"]["detections"]},
            {"bolt_m16x50", "bolt_m24x70"},
        )
        self.assertTrue(
            any("geometry_evidence" in d for d in result["left"]["detections"])
        )
        self.assertTrue(
            all(d["class_name"] == "bolt_m16x50" for d in views["left"]["detections"])
        )

    def test_single_view_duplicate_evidence_abstains(self):
        views = {"wrist": {"detections": [], "camera_from_fixture": None}}
        self.assertIs(recovery.resolve_duplicate_sizes(views), views)

    def test_stale_or_absent_identity_never_verifies_release(self):
        assignment = Assignment(
            "bolt_m16x50",
            (0, 0, 0),
            "bore_m16",
            (0.0072, 0.0035, 0.115),
            "inserted",
            0.65,
            0,
        )
        old = Part(np.zeros(3), 0.8, [])
        self.assertIsNone(recovery.reacquire_released(assignment, {}, {}, None, 20))
        self.assertIsNone(recovery.reacquire_released(assignment, {}, {}, (0, old), 81))
        self.assertIsNone(recovery.reacquire_released(assignment, {}, {}, (0, old), 20))

    def test_release_requires_two_views_and_one_mm_depth(self):
        assignment = Assignment(
            "bolt_m16x50", (0, 0, 0), "bore_m16", (0, 0, 0.115), "inserted", 0.65, 0
        )
        expected = recovery.release_center(assignment)
        cams = {
            role: camera(np.array(eye), expected)
            for role, eye in [("left", [-0.3, 0, 0.4]), ("right", [0.3, 0, 0.4])]
        }
        views = {r: {"camera_from_fixture": c} for r, c in cams.items()}
        images = {}
        for role in cams:
            image = np.zeros((360, 640, 3), np.uint8)
            cv2.ellipse(image, (319, 179), (9, 6), 0, 0, 360, (200, 200, 200), -1)
            images[role] = image
        previous = (10, Part(expected.copy(), 0.8, [object(), object()]))
        self.assertIsNone(
            recovery.reacquire_released(
                assignment, {"left": views["left"]}, images, previous, 12
            )
        )
        with patch.object(
            recovery, "_fit_rays", return_value=(expected + [0, 0, 0.002], np.zeros(2))
        ):
            self.assertIsNone(
                recovery.reacquire_released(assignment, views, images, previous, 12)
            )
        with patch.object(
            recovery, "_fit_rays", return_value=(expected, np.array([0.0004, 0.0005]))
        ):
            result = recovery.reacquire_released(
                assignment, views, images, previous, 12
            )
        self.assertIsNotNone(result)
        self.assertEqual(len(result.views), 2)
