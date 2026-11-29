"""Current calibrated side-camera fallback for resumed wrist-occluded alignment."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np
from kinematics import HOME

from .bounded_policy import BoundedPolicy
from .generic_skills import SEAT_KPT, GenericSkill
from .goal_assignment import Assignment
from .test_generic_skills import camera_at


class SideAlignmentEvidence(unittest.TestCase):
    def setUp(self):
        a = Assignment(
            "nut_m24",
            (0.2, 0.1, 0.01),
            "hex_m24",
            (0.2, 0.1, 0.115),
            "inserted",
            0.8,
            0,
        )
        self.skill = GenericSkill(a, 0, HOME)
        self.skill.registration = (np.eye(3), np.zeros(3))
        self.skill.held = np.array([0.0, 0.0, -0.1])
        self.skill.held_axis = np.array([0.0, 0.0, 1.0])
        self.skill.resumed_alignment = True
        self.skill.stage = "align"
        self.skill.observation_step = 10
        self.proprio = {"ee_pos": [0.2, 0.1, 0.3], "ee_quat": [1.0, 0.0, 0.0, 0.0]}

    def view(self, role, *, step=10, seat_dx=0.002, held_dx=0.002):
        eye = (
            np.array([0.8, -0.4, 0.6]) if role == "left" else np.array([-0.3, 0.6, 0.6])
        )
        expected = np.array([0.2, 0.1, 0.2])
        camera = camera_at(eye, expected)
        rotation = camera.axes.T
        points = np.zeros((14, 3))
        mouth = np.array(self.skill.assignment.target_xyz)
        points[SEAT_KPT[self.skill.seat]] = [
            *camera.pixels(mouth + [seat_dx, 0, 0]),
            0.9,
        ]
        uv = camera.pixels(expected + [held_dx, 0, 0])
        mask = np.zeros((360, 640), np.uint8)
        cv2.circle(mask, tuple(np.rint(uv).astype(int)), 4, 1, -1)
        return {
            "observation_step": step,
            "fixture_keypoints": points,
            "camera_from_fixture": {
                "rotation": rotation,
                "translation": -rotation @ eye,
                "focal": camera.focal,
            },
            "detections": [{"class_name": "nut_m24", "confidence": 0.9, "mask": mask}],
        }

    def views(self, **kwargs):
        return {
            "wrist": {},
            "left": self.view("left", **kwargs),
            "right": self.view("right", **kwargs),
        }

    def test_current_independent_sides_resolve_occluded_wrist_in_base_frame(self):
        views = self.views()
        self.assertTrue(self.skill.needs_fresh_views)
        np.testing.assert_allclose(
            self.skill._destination_bias(
                views, self.proprio, np.array(self.skill.assignment.target_xyz)
            ),
            [0.002, 0],
            atol=1e-9,
        )
        self.assertTrue(
            self.skill._visual_align(
                views, self.proprio, np.array(self.skill.assignment.target_xyz)
            )
        )
        self.assertLess(self.skill.last_held_error_m, 0.006)

    def test_stale_or_single_side_is_not_two_current_estimates(self):
        for absent in (False, True):
            views = self.views()
            views["right"] = {} if absent else self.view("right", step=9)
            self.assertIsNone(self.skill._side_destination_bias(views, self.proprio))
            self.assertFalse(self.skill._learn_held(views, self.proprio))

    def test_side_disagreement_rejects_seat_and_held_updates(self):
        views = self.views()
        views["right"] = self.view("right", seat_dx=0.012, held_dx=-0.02)
        self.assertIsNone(self.skill._side_destination_bias(views, self.proprio))
        before = self.skill.held.copy()
        self.assertFalse(self.skill._learn_held(views, self.proprio))
        np.testing.assert_array_equal(self.skill.held, before)

    def test_duplicate_camera_is_not_independent_evidence(self):
        views = self.views()
        views["right"] = views["left"]
        self.assertIsNone(self.skill._side_destination_bias(views, self.proprio))
        self.assertFalse(self.skill._learn_held(views, self.proprio))

    def test_fallback_only_applies_to_resumed_final_alignment(self):
        views = self.views()
        self.skill.resumed_alignment = False
        self.assertIsNone(self.skill._side_destination_bias(views, self.proprio))
        self.assertFalse(self.skill._learn_held(views, self.proprio))
        self.skill.resumed_alignment = True
        self.skill.stage = "carry"
        self.assertIsNone(self.skill._side_destination_bias(views, self.proprio))

    def test_valid_wrist_does_not_require_or_compare_side_estimates(self):
        points = np.zeros((14, 3))
        points[SEAT_KPT[self.skill.seat]] = [320, 180, 0.9]
        views = {"wrist": {"fixture_keypoints": points, "observation_step": 10}}

        class Camera:
            def unproject(camera, uv, z):
                return np.array(self.skill.assignment.target_xyz) + [0.002, 0, 0]

        with (
            patch(
                "evaluation.challengers.modular_scripted.generic_skills._camera",
                return_value=Camera(),
            ),
            patch.object(
                self.skill,
                "_held_error",
                return_value=(np.array([0.002, 0, 0]), np.zeros(3)),
            ),
            patch.object(
                self.skill,
                "_side_destination_bias",
                side_effect=AssertionError("wrist already valid"),
            ),
        ):
            np.testing.assert_allclose(
                self.skill._destination_bias(
                    views, self.proprio, np.array(self.skill.assignment.target_xyz)
                ),
                [0.002, 0],
            )
            self.assertTrue(self.skill._learn_held(views, self.proprio))

    def test_stale_wrist_with_changed_palm_is_never_reprojected_as_current(self):
        views = self.views()
        views["wrist"] = {
            "observation_step": 9,
            "observation_palm": [0.2, 0.1, 0.25, 1, 0, 0, 0],
        }
        with patch.object(
            self.skill, "_held_error", wraps=self.skill._held_error
        ) as fit:
            self.assertTrue(self.skill._learn_held(views, self.proprio))
        self.assertEqual(
            [call.args[0] for call in fit.call_args_list], ["left", "right"]
        )
        self.assertIsNone(
            self.skill._destination_bias(
                {"wrist": views["wrist"]},
                self.proprio,
                np.array(self.skill.assignment.target_xyz),
            )
        )

    def test_observation_stamp_changes_only_actually_refreshed_views(self):
        policy = BoundedPolicy()
        policy._reset("e")
        policy.current = {
            role: {"observation_step": 1} for role in ("wrist", "left", "right")
        }
        obs = {"step": 10, "proprio": self.proprio}
        policy._stamp_current_views(obs, all_views=False)
        self.assertEqual(
            [policy.current[r]["observation_step"] for r in ("wrist", "left", "right")],
            [10, 1, 1],
        )
        policy._stamp_current_views(obs, all_views=True)
        self.assertEqual(
            [policy.current[r]["observation_step"] for r in ("wrist", "left", "right")],
            [10, 10, 10],
        )
