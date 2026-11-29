"""Joint/FK-only regressions, without simulator rollouts or model inference."""

import copy
import json
import unittest
from types import SimpleNamespace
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


class GraspDescentTests(unittest.TestCase):
    def descent(self, distance):
        jacobian = motion.arm(HOME)[2]
        return jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + 0.001 * np.eye(6),
            np.array([0.0, 0.0, -distance, 0.0, 0.0, 0.0]),
        )

    def check_slow(self, response, initial, measured):
        rows = response["actions"] if response["type"] == "action_chunk" else [response]
        q = initial.copy()
        for row in rows:
            target = q + row["values"]
            self.assertIsNone(motion._path_reason(q, target))
            self.assertIsNone(motion._descent_path_reason(q, target, measured))
            q = target
        return q

    def test_fast_descent_is_unchanged_without_phase_flag(self):
        original = chunk([action(self.descent(0.004))])
        result, _, reason = motion.guard_chunk(original, HOME, packet(), 0.28)
        self.assertIs(result, original)
        self.assertIsNone(reason)

    def test_phase_flag_bounds_actual_emitted_grasp_descent(self):
        original = chunk([action(self.descent(0.004)) for _ in range(4)])
        result, target, reason = motion.guard_chunk(
            original, HOME, packet(), 0.28, grasp_descent=True
        )
        self.assertIn("grasp_descent_speed", reason)
        self.assertEqual(len(result["actions"]), 4)
        np.testing.assert_allclose(self.check_slow(result, HOME, HOME), target)
        self.assertGreater(np.linalg.norm(target - HOME), 0)
        self.assertEqual(result["actions"][0]["gripper"], 0.28)

    def test_scaled_descent_reuses_four_rows_with_one_measured_bound(self):
        original = chunk([action(self.descent(0.004)) for _ in range(4)])
        result, target, _ = motion.guard_chunk(
            original, HOME, packet(), 0.28, grasp_descent=True
        )
        self.assertEqual(len(result["actions"]), 4)
        self.check_slow(result, HOME, HOME)
        descent = np.max(
            motion._grasp_points(HOME)[:, 2] - motion._grasp_points(target)[:, 2]
        )
        self.assertGreater(descent, 0.0018)
        self.assertLessEqual(descent, motion.GRASP_DESCENT_LEAD + 1e-9)
        ratios = [
            np.linalg.norm(row["values"])
            / np.linalg.norm(original["actions"][i]["values"])
            for i, row in enumerate(result["actions"])
        ]
        np.testing.assert_allclose(ratios, np.repeat(ratios[0], 4))

    def test_real_step123_uses_one_exact_four_row_verification(self):
        measured = np.array(
            [
                -3.0716593495645874,
                -1.8888681979877482,
                -2.1399540880430297,
                -0.6835775708383472,
                1.570758395498222,
                -0.5639890728405988,
            ]
        )
        velocity = np.array(
            [
                0.04170791095216451,
                0.029444524298298882,
                0.032213692771593215,
                -0.05943529470477677,
                0.00042792692549261264,
                -0.24767432228422256,
            ]
        )
        command = np.array(
            [
                -3.0687781935930216,
                -1.8868268436592364,
                -2.1377623395911636,
                -0.6877531784267213,
                1.5707665197419491,
                -0.5815803494997289,
            ]
        )
        original = chunk(
            [
                action(
                    [
                        9.291977973757692e-05,
                        -0.00691527740261888,
                        -0.0020967496452641843,
                        0.009000000000000008,
                        1.2568545716407087e-06,
                        8.8866701650675e-05,
                    ],
                    1.0,
                )
                for _ in range(4)
            ]
        )
        with patch.object(motion, "_path_reason", wraps=motion._path_reason) as checked:
            result, target, reason = motion.guard_chunk(
                original, command, packet(measured, velocity), 1.0, grasp_descent=True
            )
        self.assertEqual(len(result["actions"]), 4)
        self.assertLessEqual(checked.call_count, 8)
        self.assertIn("grasp_descent", reason)
        self.check_slow(result, command, measured)
        np.testing.assert_allclose(
            target, command + np.sum([r["values"] for r in result["actions"]], axis=0)
        )

    def test_estimated_scale_is_still_exactly_checked_and_shrunk(self):
        original = chunk([action(self.descent(0.004)) for _ in range(4)])
        real = motion._descent_path_reason
        calls = []

        def first_candidate_fails(start, target, measured):
            calls.append(1)
            return "workspace" if len(calls) == 1 else real(start, target, measured)

        with patch.object(
            motion, "_descent_path_reason", side_effect=first_candidate_fails
        ):
            result, _, _ = motion.guard_chunk(
                original, HOME, packet(), 0.28, grasp_descent=True
            )
        self.assertGreater(len(calls), 4)
        self.assertEqual(len(result["actions"]), 4)
        self.check_slow(result, HOME, HOME)

    def test_descent_observation_horizon_is_four_rows(self):
        original = chunk([action(self.descent(0.00002)) for _ in range(16)])
        result, _, reason = motion.guard_chunk(
            original, HOME, packet(), 0.28, grasp_descent=True
        )
        self.assertEqual(len(result["actions"]), 4)
        self.assertEqual(reason, "bounded:grasp_descent_observation_horizon")

    def test_already_slow_descent_is_exact_passthrough(self):
        original = chunk([action(self.descent(0.0003))])
        result, _, reason = motion.guard_chunk(
            original, HOME, packet(), 0.28, grasp_descent=True
        )
        self.assertIs(result, original)
        self.assertIsNone(reason)

    def test_measured_fast_descent_brakes_upward(self):
        velocity = self.descent(0.004) / motion.DT
        result, target, reason = motion.guard_chunk(
            chunk([action(self.descent(0.004))]),
            HOME,
            packet(velocity=velocity),
            0.28,
            grasp_descent=True,
        )
        self.assertEqual(reason, "active_retreat:grasp_descent_measured_speed")
        self.assertTrue(
            np.all(
                motion._grasp_points(target)[:, 2]
                >= motion._grasp_points(HOME)[:, 2] - 1e-9
            )
        )
        self.assertGreater(np.linalg.norm(target - HOME), 0)
        self.assertEqual(result["actions"][0]["gripper"], 0.28)

    def test_stalled_palm_cannot_accumulate_downward_targets(self):
        command = HOME + self.descent(0.0035)
        original_lead = np.max(
            motion._grasp_points(HOME)[:, 2] - motion._grasp_points(command)[:, 2]
        )
        self.assertGreater(original_lead, motion.GRASP_DESCENT_LEAD)
        for _ in range(8):
            response, command, reason = motion.guard_chunk(
                chunk([action(self.descent(0.004))]),
                command,
                packet(),
                0.28,
                grasp_descent=True,
            )
            lead = np.max(
                motion._grasp_points(HOME)[:, 2] - motion._grasp_points(command)[:, 2]
            )
            self.assertLessEqual(lead, motion.GRASP_DESCENT_LEAD + 1e-8)
            self.assertIsNotNone(reason)
            self.assertTrue(response["actions"])

    def test_unchanged_lift_is_not_slowed(self):
        original = chunk([action(-self.descent(0.004))])
        result, _, reason = motion.guard_chunk(
            original, HOME, packet(), 0.28, grasp_descent=True
        )
        self.assertIs(result, original)
        self.assertIsNone(reason)

    def test_slow_descent_can_continue_after_old_78_step_deadline(self):
        from . import generic_skills

        assignment = SimpleNamespace(
            source_class="nut_m36", seat_name="tray", support_class=None
        )
        skill = generic_skills.GenericSkill(assignment, 0, HOME)
        ee, rotation, _ = motion.arm(HOME)
        skill.registration = (np.eye(3), np.zeros(3))
        skill.stage = "descend"
        skill.grasp_rotation = rotation
        skill.grasp = ee + rotation[:, 2] * generic_skills.PAD_CENTER - [0.0, 0.0, 0.04]
        skill.prior = skill.grasp.copy()
        obs = {
            "step": 80,
            "proprio": dict(packet()["proprio"], ee_pos=ee.tolist(), gripper=1.0),
        }
        with (
            patch.object(generic_skills, "_rotation", return_value=rotation),
            patch.object(skill, "_near", return_value=False),
            patch.object(skill, "_motion", return_value="slow descent") as move,
        ):
            result = skill._advance(obs, {}, skill.registration, 0.0)
        self.assertEqual(result, "slow descent")
        move.assert_called_once()
        self.assertEqual(skill.stage, "descend")

    def test_fingertip_rotation_is_checked_with_stationary_palm(self):
        q = HOME.copy()
        target = HOME.copy()
        target[5] += 0.02
        with patch.object(motion, "_grasp_points") as points:

            def rotating(value):
                out = np.zeros((3, 3))
                out[1, 2] = -0.1 * (value[5] - HOME[5])
                return out

            points.side_effect = rotating
            self.assertEqual(
                motion._descent_path_reason(q, target, q), "grasp_descent_speed"
            )


class DescentProgressTests(unittest.TestCase):
    def skill(self, gap=0.1325):
        from . import generic_skills

        assignment = SimpleNamespace(
            source_class="nut_m24", seat_name="hex_m24", support_class=None
        )
        skill = generic_skills.GenericSkill(assignment, 0, HOME)
        ee, rotation, _ = motion.arm(HOME)
        goal = ee - [0.0, 0.0, gap]
        skill.stage = "descend"
        skill.registration = (np.eye(3), np.zeros(3))
        skill.grasp_rotation = rotation
        skill.grasp = goal + rotation[:, 2] * generic_skills.PAD_CENTER
        skill.prior = skill.grasp.copy()
        return skill, ee, goal, rotation

    def observation(self, step, palm):
        return {
            "step": step,
            "proprio": dict(packet()["proprio"], ee_pos=palm.tolist(), gripper=1.0),
        }

    def test_field_progress_outlives_180_steps_and_reaches_close(self):
        from . import generic_skills

        skill, ee, goal, rotation = self.skill()
        with (
            patch.object(generic_skills, "_rotation", return_value=rotation),
            patch.object(skill, "_motion", return_value="descending"),
        ):
            self.assertEqual(
                skill._advance(self.observation(0, ee), {}, skill.registration, 0.0),
                "descending",
            )
            above = goal + [0.0, 0.0, 0.0303]
            self.assertEqual(
                skill._advance(
                    self.observation(180, above), {}, skill.registration, 0.0
                ),
                "descending",
            )
            telemetry = skill.descent_telemetry()
            self.assertAlmostEqual(telemetry["remaining_m"], 0.0303)
            self.assertGreater(telemetry["phase_limit_steps"], 230)
            self.assertEqual(telemetry["progress_age_steps"], 0)
            skill._advance(
                self.observation(230, goal + [0.0, 0.0, 0.005]),
                {},
                skill.registration,
                0.0,
            )
        self.assertEqual(skill.stage, "close")
        self.assertFalse(skill.descent_telemetry()["active"])

    def test_stalled_palm_retries_without_waiting_full_extended_budget(self):
        from . import generic_skills

        skill, ee, _, rotation = self.skill()
        with (
            patch.object(generic_skills, "_rotation", return_value=rotation),
            patch.object(skill, "_motion", return_value="descending"),
        ):
            skill._advance(self.observation(0, ee), {}, skill.registration, 0.0)
            skill._advance(self.observation(41, ee), {}, skill.registration, 0.0)
        self.assertEqual(skill.stage, "localize")
        self.assertEqual(skill.reason, "descent_no_measured_progress")

    def test_even_converging_descent_has_a_400_step_ceiling(self):
        from . import generic_skills

        skill, ee, goal, rotation = self.skill(1.0)
        with (
            patch.object(generic_skills, "_rotation", return_value=rotation),
            patch.object(skill, "_motion", return_value="descending"),
        ):
            skill._advance(self.observation(0, ee), {}, skill.registration, 0.0)
            skill._advance(
                self.observation(399, goal + [0.0, 0.0, 0.6]),
                {},
                skill.registration,
                0.0,
            )
            skill._advance(
                self.observation(400, goal + [0.0, 0.0, 0.59]),
                {},
                skill.registration,
                0.0,
            )
        self.assertEqual(skill.descent_state["phase_limit_steps"], 400)
        self.assertEqual(skill.stage, "localize")
        self.assertEqual(skill.reason, "waypoint_timeout_descend")

    def test_telemetry_is_a_copy(self):
        skill, ee, _, _ = self.skill()
        skill._record_descent(self.observation(0, ee)["proprio"], 0)
        view = skill.descent_telemetry()
        view["remaining_m"] = 100
        self.assertNotEqual(skill.descent_telemetry()["remaining_m"], 100)


if __name__ == "__main__":
    unittest.main()
