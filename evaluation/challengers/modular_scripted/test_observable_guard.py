"""Focused stock-observable command-boundary regressions, without physics."""

import copy
import io
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from kinematics import HOME, TABLE_Z, arm

from . import generic_policy as policy_module
from .goal_assignment import Assignment
from .locked_primitives import FixtureSequence
from .safety import ObservableMotionGuard, _forearm_margin, origins
from .test_target_ambiguity import merge, scene


def packet(q=None, velocity=None, step=0):
    q = HOME.copy() if q is None else np.asarray(q)
    return {
        "episode_id": "guard-unit",
        "step": step,
        "proprio": {
            "joint_pos": q.tolist(),
            "joint_vel": (np.zeros(6) if velocity is None else velocity).tolist(),
            "ee_pos": arm(q)[0].tolist(),
            "gripper": 0.28,
        },
    }


def assignment(name="nut_m30", confidence=0.9):
    return Assignment(
        name,
        (0.2, -0.12, 0.02),
        "hex_m30",
        (0.07735, 0.0775, 0.115),
        "inserted",
        confidence,
        0,
    )


def proposal(delta=None, grip=0.28):
    row = {
        "type": "joint_delta",
        "values": ([0.002, 0, 0, 0, 0, 0] if delta is None else list(delta)),
        "gripper": grip,
    }
    return {"type": "action_chunk", "actions": [copy.deepcopy(row) for _ in range(10)]}


class ObservableGuardTests(unittest.TestCase):
    transform = (np.eye(3), np.array([0.5, 0.0, TABLE_Z]))

    def apply(self, guard, action=None, **kw):
        defaults = {
            "grip": 0.28,
            "assignment": assignment(),
            "transform": self.transform,
            "evidence": lambda *_: None,
        }
        defaults.update(kw)
        return guard.apply(
            proposal() if action is None else action, HOME, packet(), **defaults
        )

    def test_valid_nonzero_single_step_and_full_tool_speed(self):
        guard = ObservableMotionGuard()
        response, target, _, reason, fatal = self.apply(guard, proposal([0.04] * 6))
        self.assertIsNone(reason)
        self.assertFalse(fatal)
        self.assertEqual(len(response["actions"]), 1)
        delta = np.array(response["actions"][0]["values"])
        self.assertGreater(np.linalg.norm(delta), 0.0)
        np.testing.assert_allclose(target, HOME + delta)
        displacement = np.linalg.norm(guard._tool(target) - guard._tool(HOME), axis=1)
        self.assertLessEqual(displacement.max() / 0.05, 0.1000001)

    def test_bad_estimates_do_not_poison_base_frame_target_baseline(self):
        guard = ObservableMotionGuard()
        self.assertIsNone(self.apply(guard)[3])
        key = ("nut_m30", "hex_m30")
        baseline = guard.last_targets[key].copy()
        bad = replace(assignment(), target_xyz=(0.3, 0.0775, 0.115), confidence=0.49)
        self.assertIn("untrusted_target", self.apply(guard, assignment=bad)[3])
        np.testing.assert_array_equal(guard.last_targets[key], baseline)
        shifted = (np.eye(3), self.transform[1] + [0.051, 0, 0])
        self.assertEqual(
            self.apply(guard, transform=shifted)[3], "target_jump_reobserve"
        )
        np.testing.assert_array_equal(guard.last_targets[key], baseline)
        shifted = (np.eye(3), self.transform[1] + [0.049, 0, 0])
        self.assertIsNone(self.apply(guard, transform=shifted)[3])
        for bad in (
            replace(assignment(), confidence=np.nan),
            replace(assignment(), target_xyz=(0.0, 0.0, 2.0)),
        ):
            self.assertIsNotNone(self.apply(ObservableMotionGuard(), assignment=bad)[3])
        self.assertEqual(
            self.apply(guard, transform=(np.full((3, 3), np.nan), self.transform[1]))[
                3
            ],
            "invalid_transform_reobserve",
        )

    def test_gripper_only_close_and_release_require_valid_evidence(self):
        for grip in (0.0, 1.0):
            with self.subTest(grip=grip):
                result = self.apply(
                    ObservableMotionGuard(),
                    proposal(np.zeros(6), grip),
                    evidence=lambda *_: "low_mask_confidence_reobserve",
                )
                self.assertEqual(result[3], "low_mask_confidence_reobserve")
                self.assertEqual(result[0]["actions"][0]["gripper"], 0.28)
                self.assertFalse(any(result[0]["actions"][0]["values"]))

    def test_measured_velocity_and_tracking_residual_abort_with_checked_brake(self):
        guard = ObservableMotionGuard()
        velocity = np.zeros(6)
        velocity[0] = 1.35
        result = guard.apply(proposal(), HOME, packet(velocity=velocity), grip=0.28)
        self.assertEqual(result[3], "measured_tool_speed_proxy")
        self.assertTrue(result[4])
        self.assertFalse(any(result[0]["actions"][0]["values"]))
        initial = HOME.copy()
        initial[0] += 0.10
        result = guard.apply(proposal(grip=1.0), initial, packet(), grip=0.28)
        self.assertIn("tracking_residual_proxy", result[3])
        self.assertTrue(result[4])
        self.assertLess(
            np.linalg.norm(result[1] - HOME), np.linalg.norm(initial - HOME)
        )
        self.assertEqual(result[0]["actions"][0]["gripper"], 0.28)
        self.assertTrue(guard.braking)
        with patch.object(guard, "_geometry_depth", side_effect=[0.0, 0.0, 0.01]):
            result = guard.apply(proposal(), initial, packet(), grip=0.28)
        self.assertIn("braking_path_blocked", result[3])
        self.assertFalse(any(result[0]["actions"][0]["values"]))
        self.assertFalse(guard.braking)

    def test_forearm_sweep_and_table_check_are_separate_from_flange(self):
        before, after = HOME.copy(), HOME.copy()
        before[3:5] = 0.86, 2.8
        after[3:5] = 0.86, 4.8
        self.assertGreater(_forearm_margin(before, before, 1), 0.0)
        self.assertGreater(_forearm_margin(after, after, 1), 0.0)
        self.assertLess(_forearm_margin(before, after, 16), 0.0)
        self.assertGreater(origins(HOME)[-1, 2], TABLE_Z)
        with patch(
            "kinematics.arm",
            return_value=(
                np.array([0.5, 0.0, TABLE_Z - 0.01]),
                np.eye(3),
                np.zeros((6, 6)),
            ),
        ):
            self.assertEqual(
                ObservableMotionGuard._geometry_reason(HOME, None),
                "tool_envelope_table",
            )

    def test_last_5cm_requires_vertical_approach(self):
        guard = ObservableMotionGuard()
        delta = np.zeros(6)
        delta[1] = 0.005
        before = guard._tool(HOME)
        after = guard._tool(HOME + delta)
        if not np.any(after[:, 2] < before[:, 2] - 1e-6):
            delta[1] *= -1
        surface = np.array([0.5, 0.0, before[:, 2].min() - 0.02])
        result = self.apply(guard, proposal(delta), approach_point=surface)
        self.assertEqual(result[3], "nonvertical_final_approach_reobserve")
        self.assertFalse(any(result[0]["actions"][0]["values"]))

    def test_relevant_masks_below_half_or_inconsistent_reobserve(self):
        policy = policy_module.TrainedGenericPolicy()
        policy._reset("guard-unit")
        policy.current = merge(scene("nut_m30", (0.2, -0.12, 0.02)))
        self.assertIsNone(policy._motion_evidence(assignment(), True))
        for view in policy.current.values():
            for det in view["detections"]:
                det["confidence"] = 0.50
        self.assertIsNone(policy._motion_evidence(assignment(), True))
        for view in policy.current.values():
            for det in view["detections"]:
                det["confidence"] = 0.49
        self.assertEqual(
            policy._motion_evidence(assignment(), True), "low_mask_confidence_reobserve"
        )
        policy.current = merge(scene("nut_m30", (0.2, -0.12, 0.02)))
        policy.current["right"]["detections"][0]["mask"] = np.roll(
            policy.current["right"]["detections"][0]["mask"], 80, axis=1
        )
        self.assertEqual(
            policy._motion_evidence(assignment(), True),
            "inconsistent_multiview_reobserve",
        )

    def test_unresolved_choose_scan_cannot_emit_unassigned_motion(self):
        policy = policy_module.TrainedGenericPolicy()
        policy._reset("guard-unit")
        policy._observe = lambda *_args, **_kwargs: None
        policy.goals, policy.goal_parts, policy.transform = {}, {}, self.transform
        observation = packet()
        observation["instruction"] = "Put the M30 nut in its matching pocket."
        with redirect_stdout(io.StringIO()):
            response = policy.act(observation)
        self.assertEqual(policy.reason, "unresolved_source_pose")
        self.assertEqual(policy.motion_guard_reason, "unassigned_motion_reobserve")
        self.assertEqual(len(response["actions"]), 1)
        self.assertFalse(any(response["actions"][0]["values"]))
        self.assertEqual(response["actions"][0]["gripper"], 1.0)

    def test_accepted_locked_handover_synchronizes_single_actual_target(self):
        first, second = assignment(), assignment("bolt_m16x50")
        policy = policy_module.TrainedGenericPolicy()
        policy._reset("guard-unit")
        sequence = FixtureSequence([first, second], HOME.copy(), self.transform)
        sequence.retry = policy.retry
        sequence.leaf = SimpleNamespace(
            done=True, stage="carry", primitive=SimpleNamespace(command=HOME.copy())
        )
        policy.skill, policy.active, policy.transform = sequence, first, self.transform
        policy._observe = lambda *_args, **_kwargs: None
        policy._motion_evidence = lambda *_: None

        class Leaf:
            done = False
            failed = False
            grip = 0.28
            reason = "valid"
            stage = "carry"

            def __init__(self):
                self.primitive = SimpleNamespace(command=HOME.copy())

            def act(self, *_args, **_kwargs):
                return proposal()

            def sync_command(self, target):
                self.primitive.command = target.copy()

        with (
            patch(
                "evaluation.challengers.modular_scripted.locked_primitives.locked_skill",
                return_value=Leaf(),
            ),
            redirect_stdout(io.StringIO()),
        ):
            response = policy.act(packet())
        self.assertIsNone(policy.motion_guard_reason)
        self.assertEqual(policy.skill.index, 1)
        self.assertEqual(policy.active.source_class, "bolt_m16x50")
        self.assertEqual(len(response["actions"]), 1)
        emitted = np.array(response["actions"][0]["values"])
        self.assertGreater(np.linalg.norm(emitted), 0.0)
        np.testing.assert_allclose(policy.command, HOME + emitted)
        np.testing.assert_allclose(policy.skill.leaf.primitive.command, policy.command)

    def test_locked_handover_terminal_proposal_uses_new_owner_and_rolls_back(self):
        first, second = (
            assignment(),
            replace(assignment("bolt_m16x50", 0.49), seat_name="bore_m16"),
        )
        policy = policy_module.TrainedGenericPolicy()
        policy._reset("guard-unit")
        sequence = FixtureSequence([first, second], HOME.copy(), self.transform)
        sequence.retry = policy.retry
        sequence.leaf = SimpleNamespace(
            done=True, stage="carry", primitive=SimpleNamespace(command=HOME.copy())
        )
        policy.skill = sequence
        policy.active = first
        policy.transform = self.transform
        policy._observe = lambda *_args, **_kwargs: None
        policy._motion_evidence = lambda *_: None

        class Leaf:
            done = True
            failed = False
            grip = 0.28
            reason = "terminal"
            stage = "approach"

            def __init__(self):
                self.primitive = SimpleNamespace(command=HOME.copy())

            def act(self, *_args, **_kwargs):
                return proposal()

        with (
            patch(
                "evaluation.challengers.modular_scripted.locked_primitives.locked_skill",
                return_value=Leaf(),
            ),
            redirect_stdout(io.StringIO()),
        ):
            response = policy.act(packet())
        self.assertEqual(policy.motion_guard_reason, "untrusted_target_reobserve")
        self.assertEqual(policy.proposal_assignment.source_class, "bolt_m16x50")
        self.assertEqual(policy.proposal_stage, "approach")
        self.assertEqual(policy.skill.index, 0)
        self.assertEqual(policy.active.source_class, "nut_m30")
        self.assertIsNone(policy.followup)
        self.assertEqual(len(response["actions"]), 1)
        self.assertEqual(response["actions"][0]["gripper"], 1.0)
        np.testing.assert_allclose(
            policy.command, HOME + np.array(response["actions"][0]["values"])
        )
