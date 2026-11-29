"""Analytic fixtures for the generic move executor's observation contract."""

import math
import unittest
from types import SimpleNamespace

import cv2
import numpy as np
from kinematics import HOME, TABLE_Z, arm, rx

from .generic_skills import (
    BOLTS,
    STOP_STEP,
    Camera,
    GenericSkill,
    PartPose,
    _axis_rotation,
    _bolt_points,
    _bolt_pose,
    _grasp,
)


def camera_at(eye, focus):
    forward = focus - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    return Camera(
        eye, np.column_stack((right, np.cross(forward, right), forward)), 305.0
    )


def matching_bolt(name, center, axis):
    points = _bolt_points(BOLTS[name], [axis])[0] + center
    observations = []
    for eye in (np.array([1.12, -0.2, 0.37]), np.array([0.46, 0.42, 0.53])):
        camera = camera_at(eye, center)
        uv = camera.pixels(points)
        contour = cv2.convexHull(np.rint(uv).astype(np.int32))
        mask = np.zeros((360, 640), dtype=np.uint8)
        cv2.fillConvexPoly(mask, contour, 1)
        moments = cv2.moments(mask)
        centroid = np.array([moments["m10"], moments["m01"]]) / moments["m00"]
        observations.append((camera, centroid, {"mask": mask, "confidence": 0.95}))
    return observations


def assignment(part="washer_m33", seat="tray", target_pose="any"):
    return SimpleNamespace(
        source_class=part,
        source_xyz=(0.14, 0.15, 0.010),
        seat_name=seat,
        target_xyz=(-0.075, 0.0, 0.004),
        target_pose=target_pose,
        support_class=None,
    )


def obs(step, grip=1.0, position=None):
    return {
        "step": step,
        "proprio": {
            "gripper": grip,
            "ee_pos": arm(HOME)[0] if position is None else position,
            "ee_quat": [0, 1, 0, 0],
            "joint_pos": HOME,
        },
    }


class GenericSkillsContract(unittest.TestCase):
    def test_multiview_fits_bolt_head_direction_for_three_starts(self):
        name = "bolt_m16x50"
        for mode, axis, height in (
            ("side", np.array([1.0, 0.0, 0.0]), 0.013),
            ("upright", np.array([0.0, 0.0, -1.0]), 0.030),
            ("leaning", np.array([0.5, 0.0, math.sqrt(0.75)]), 0.032),
        ):
            with self.subTest(mode=mode):
                center = np.array([0.59, 0.12, TABLE_Z + height])
                matches = matching_bolt(name, center, axis)
                fit = _bolt_pose(name, center.copy(), matches)
                self.assertIsNotNone(fit)
                self.assertEqual(fit.mode, mode)
                self.assertGreater(fit.axis @ axis, 0.90)
                self.assertIsNone(_bolt_pose(name, center.copy(), matches[:1]))

    def test_head_sign_ignores_silhouette_centroid_bias(self):
        name = "bolt_m16x50"
        center = np.array([0.59, 0.12, TABLE_Z + 0.013])
        axis = np.array([1.0, 0.0, 0.0])
        matches = matching_bolt(name, center, axis)
        fit = _bolt_pose(name, center + axis * 0.005, matches)
        self.assertIsNotNone(fit)
        self.assertGreater(fit.axis @ axis, 0.90)
        self.assertLess(np.linalg.norm(fit.center - center), 0.007)

    def test_grasp_termpoints_and_held_axis_mapping(self):
        center = np.array([0.59, 0.12, -0.158])
        upright = PartPose(center, np.array([0.0, 0.0, -1.0]), "upright")
        grasp, rotation = _grasp("bolt_m16x50", upright, 0.0, 0)
        self.assertGreater(grasp[2], center[2])
        side = PartPose(center, np.array([1.0, 0.0, 0.0]), "side")
        grasp, rotation = _grasp("bolt_m16x50", side, 0.0, 0)
        self.assertGreater(grasp[0], center[0])
        local_axis = rotation.T @ side.axis
        desired = np.array([0.0, 0.0, 1.0])
        mapped = _axis_rotation(local_axis, desired, rx(math.pi))
        np.testing.assert_allclose(mapped @ local_axis, desired, atol=1e-6)
        np.testing.assert_allclose(mapped.T @ mapped, np.eye(3), atol=1e-6)

    def test_unobserved_part_abstains_and_uses_episode_watchdog(self):
        skill = GenericSkill(assignment(), 0, HOME)
        transform = np.eye(3), np.array([0.5, 0.08, TABLE_Z])
        first = skill.act(obs(0), {}, transform)
        self.assertIs(first, skill.act(obs(0), {"wrist": {}}, transform))
        self.assertEqual(skill.stage, "localize")
        self.assertTrue(skill.needs_fresh_views)
        result = skill.act(obs(42), {}, transform)
        self.assertTrue(skill.failed)
        self.assertEqual(skill.reason, "assigned_part_pose_unobserved")
        self.assertTrue(all(row["gripper"] == 1.0 for row in result["actions"]))
        holding = GenericSkill(assignment(), STOP_STEP - 5, HOME)
        holding.stage = "insert"
        holding.grip = 0.0
        result = holding.act(obs(STOP_STEP, grip=0.3), {}, transform)
        self.assertTrue(holding.failed)
        self.assertEqual(holding.reason, "episode_watchdog")
        self.assertTrue(all(row["gripper"] == 0.0 for row in result["actions"]))

    def test_missing_wrist_evidence_freezes_insert_then_retracts(self):
        skill = GenericSkill(assignment(), 0, HOME)
        skill.registration = np.eye(3), np.array([0.59, 0.0, TABLE_Z])
        skill.held = np.array([0.0, 0.0, 0.130])
        skill.held_axis = np.array([0.0, 0.0, -1.0])
        skill.stage = "insert"
        skill.grip = 0.0
        _, release, rotation = skill._place_geometry()
        near = release - rotation @ skill.held + [0.0, 0.0, 0.019]
        for step in range(1, 8):
            packet = skill.act(
                obs(step, grip=0.4, position=near), {"wrist": {}}, skill.registration
            )
            self.assertTrue(all(row["gripper"] == 0.0 for row in packet["actions"]))
            self.assertTrue(
                all(
                    np.max(abs(np.asarray(row["values"]))) < 0.051
                    for row in packet["actions"]
                )
            )
        self.assertEqual(skill.stage, "recover")
        self.assertEqual(skill.reason, "final_servo_evidence_lost")

    def test_live_seat_keypoint_offsets_at_camera_height(self):
        skill = GenericSkill(
            assignment("washer_m33", "bore_m30", "flat_over_bore"), 0, HOME
        )
        skill.registration = np.eye(3), np.array([0.6, 0.1, TABLE_Z])
        proprio = obs(0)["proprio"]
        from .generic_skills import _camera

        camera = _camera("wrist", {}, skill.registration, proprio)
        mouth = np.array(skill.assignment.target_xyz) + skill.registration[1]
        shift = np.array([0.004, -0.005])
        keypoints = np.zeros((14, 3))
        keypoints[6] = np.r_[camera.pixels(mouth + np.r_[shift, 0.0]), 0.9]
        reported = skill._destination_bias(
            {"wrist": {"fixture_keypoints": keypoints}}, proprio, mouth
        )
        np.testing.assert_allclose(reported, shift, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
