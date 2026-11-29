"""Joint/FK-only regressions, without simulator rollouts or model inference."""

import copy
import json
import unittest
from unittest.mock import patch

import numpy as np
from kinematics import HOME

from . import bounded_motion as motion


def packet(q=None, velocity=None):
    return {
        "proprio": {
            "joint_pos": (HOME if q is None else q).tolist(),
            "joint_vel": (np.zeros(6) if velocity is None else velocity).tolist(),
        }
    }


def action(delta, grip=0.28):
    return {"type": "joint_delta", "values": list(delta), "gripper": grip}


def chunk(rows):
    return {"type": "action_chunk", "actions": rows, "chunk_len": len(rows)}


class BoundedMotionTests(unittest.TestCase):
    def assert_bounded(self, response, initial):
        rows = response["actions"] if response["type"] == "action_chunk" else [response]
        q = initial.copy()
        for row in rows:
            next_q = q + row["values"]
            self.assertIsNone(motion._path_reason(q, next_q))
            self.assertLessEqual(np.max(abs(next_q - q)), 0.05 + 1e-12)
            q = next_q
        return q

    def test_ordinary_chunk_is_identical_object_and_bytes(self):
        original = chunk([action([0.002, 0, 0, 0, 0, 0]) for _ in range(16)])
        before = json.dumps(original)
        result, target, reason = motion.guard_chunk(original, HOME, packet(), 0.28)
        self.assertIs(result, original)
        self.assertEqual(json.dumps(result), before)
        self.assertIsNone(reason)
        np.testing.assert_allclose(target, HOME + np.array([0.032, 0, 0, 0, 0, 0]))

    def test_single_safe_row_preserved(self):
        original = action([0, 0.001, 0, 0, 0, 0], 0.9)
        result, _, reason = motion.guard_chunk(original, HOME, packet(), 0.28)
        self.assertIs(result, original)
        self.assertIsNone(reason)

    def test_normal_measured_motion_does_not_add_velocity_twice(self):
        original = chunk([action([0.005, 0, 0, 0, 0, 0]) for _ in range(8)])
        result, _, reason = motion.guard_chunk(
            original, HOME, packet(velocity=np.array([0.1, 0, 0, 0, 0, 0])), 0.28
        )
        self.assertIs(result, original)
        self.assertIsNone(reason)

    def test_large_increment_corrected_and_no_input_mutation(self):
        original = chunk([action([0.2, 0, 0, 0, 0, 0])])
        before = copy.deepcopy(original)
        result, target, reason = motion.guard_chunk(original, HOME, packet(), 0.28)
        self.assertEqual(original, before)
        self.assertIsNotNone(reason)
        np.testing.assert_allclose(self.assert_bounded(result, HOME), target)
        self.assertGreater(np.linalg.norm(target - HOME), 0)

    def test_speed_violation_corrected(self):
        original = chunk([action([0.05] * 6)])
        self.assertIsNotNone(motion._path_reason(HOME, HOME + 0.05))
        result, target, reason = motion.guard_chunk(original, HOME, packet(), 0.28)
        self.assertIn("speed", reason)
        np.testing.assert_allclose(self.assert_bounded(result, HOME), target)

    def test_changed_row_truncates_future_chunk(self):
        rows = [
            action([0.001, 0, 0, 0, 0, 0]),
            action([0.002, 0, 0, 0, 0, 0]),
            action([0.2, 0, 0, 0, 0, 0]),
            action([0, 0.01, 0, 0, 0, 0]),
        ]
        original = chunk(rows)
        result, target, reason = motion.guard_chunk(original, HOME, packet(), 0.28)
        self.assertEqual(len(result["actions"]), 3)
        self.assertIs(result["actions"][0], rows[0])
        self.assertIs(result["actions"][1], rows[1])
        self.assertEqual(result["chunk_len"], 3)
        np.testing.assert_allclose(self.assert_bounded(result, HOME), target)
        self.assertIsNotNone(reason)

    def test_native_tool0_speed_checked_when_proxy_is_stationary(self):
        real_origins = motion.origins
        baseline = real_origins(HOME)

        def geometry(q):
            points = real_origins(q)
            points[-2] = baseline[-2] + np.array([0.8 * (q[0] - HOME[0]), 0, 0])
            points[-1] = baseline[-1]
            return points

        with patch.object(motion, "origins", side_effect=geometry):
            self.assertEqual(
                motion._path_reason(HOME, HOME + np.array([0.04, 0, 0, 0, 0, 0])),
                "commanded_tool0_speed",
            )
            self.assertEqual(
                motion._measured_reason(HOME, HOME, np.array([1.0, 0, 0, 0, 0, 0])),
                "measured_tool0_speed",
            )

    def test_measured_overspeed_causes_active_braking(self):
        velocity = np.array([2.0, 0, 0, 0, 0, 0])
        result, target, reason = motion.guard_chunk(
            chunk([action([0.002, 0, 0, 0, 0, 0])]),
            HOME,
            packet(velocity=velocity),
            0.28,
        )
        self.assertEqual(reason, "active_retreat:measured_tool0_speed")
        self.assertLess(float(np.dot(target - HOME, velocity)), 0)
        self.assertEqual(result["actions"][0]["gripper"], 0.28)
        self.assert_bounded(result, HOME)

    def test_zero_delta_does_not_latch_hold_on_overspeed(self):
        result, target, _ = motion.guard_chunk(
            chunk([action([0] * 6)]),
            HOME,
            packet(velocity=np.array([2.0, 0, 0, 0, 0, 0])),
            0.28,
        )
        self.assertGreater(np.linalg.norm(target - HOME), 1e-6)
        self.assert_bounded(result, HOME)

    def test_target_lead_returns_bounded_active_catchup(self):
        command = HOME + np.array([0.15, 0, 0, 0, 0, 0])
        result, target, reason = motion.guard_chunk(
            chunk([action([0.002, 0, 0, 0, 0, 0])]), command, packet(), 0.28
        )
        self.assertEqual(reason, "active_retreat:measured_target_lead")
        self.assertLess(
            np.linalg.norm(motion.origins(target)[-1] - motion.origins(HOME)[-1]),
            np.linalg.norm(motion.origins(command)[-1] - motion.origins(HOME)[-1]),
        )
        self.assert_bounded(result, command)

    def test_joint_limit_path_is_rejected(self):
        q = HOME.copy()
        q[0] = motion.UPPER[0] - 0.001
        self.assertEqual(
            motion._path_reason(q, q + np.array([0.01, 0, 0, 0, 0, 0])), "joint_limit"
        )

    def test_forearm_clearance_is_checked(self):
        with patch.object(motion, "_forearm_margin", return_value=-0.001):
            self.assertEqual(
                motion._path_reason(HOME, HOME + np.array([0.001, 0, 0, 0, 0, 0])),
                "forearm_tool_clearance",
            )

    def test_workspace_path_is_checked(self):
        with patch.object(motion, "safe", return_value=False):
            self.assertEqual(
                motion._path_reason(HOME, HOME + np.array([0.001, 0, 0, 0, 0, 0])),
                "workspace",
            )

    def test_no_correctable_tail_keeps_safe_prefix_only(self):
        original = chunk(
            [action([0.001, 0, 0, 0, 0, 0]), action([0.002, 0, 0, 0, 0, 0])]
        )
        actual = motion._path_reason

        def test_path(start, end):
            return actual(start, end) if np.array_equal(start, HOME) else "workspace"

        with patch.object(motion, "_path_reason", side_effect=test_path):
            result, target, reason = motion.guard_chunk(original, HOME, packet(), 0.28)
        self.assertEqual(len(result["actions"]), 1)
        self.assertEqual(reason, "bounded_prefix:workspace")
        np.testing.assert_allclose(target, HOME + np.array([0.001, 0, 0, 0, 0, 0]))

    def test_invalid_nonfinite_input_rejected(self):
        with self.assertRaises(ValueError):
            motion.guard_chunk(
                chunk([action([float("nan"), 0, 0, 0, 0, 0])]), HOME, packet(), 0.28
            )

    def test_malformed_chunk_length_rejected(self):
        response = chunk([action([0] * 6)])
        response["chunk_len"] = 2
        with self.assertRaises(ValueError):
            motion.guard_chunk(response, HOME, packet(), 0.28)

    def test_missing_velocity_is_explicit(self):
        obs = packet()
        del obs["proprio"]["joint_vel"]
        with self.assertRaisesRegex(ValueError, "joint_vel"):
            motion.guard_chunk(chunk([action([0] * 6)]), HOME, obs, 0.28)


if __name__ == "__main__":
    unittest.main()
