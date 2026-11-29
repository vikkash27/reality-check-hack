import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from .bounded_policy import (
    BoundedPolicy,
    EvidenceUnavailable,
    ordinary_request,
    reachable,
)


class BoundedRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.policy = BoundedPolicy()
        self.policy._reset("episode")
        self.obs = {
            "episode_id": "episode",
            "step": 0,
            "instruction": "Put a nut on the bolt.",
        }
        self.action = {
            "type": "action_chunk",
            "actions": [{"type": "joint_delta", "values": [0.001] * 6, "gripper": 1.0}],
        }
        self.policy._view_motion = Mock(return_value=self.action)

    def test_recognizes_skills_from_instruction(self):
        self.assertTrue(ordinary_request("Move the bolt to the tray."))
        self.assertTrue(
            ordinary_request(
                "Insert the smaller bolt into its hole and seat the nut in its hex pocket."
            )
        )
        self.assertFalse(ordinary_request("Put the M30 nut on the standing bolt."))
        self.assertFalse(reachable([0, 0, -2]))
        self.assertFalse(reachable([float("nan"), 0, 1]))

    def test_changed_target_gets_one_new_observation_then_uses_it(self):
        self.policy.route = "archived"
        key = ("archived", "Bolt", "pickup")
        old = np.array([0.11, 0.1, 0])
        fresh = np.array([0.22, 0.1, 0])
        self.policy.targets[key] = old
        self.policy._archive_geometry = Mock(
            side_effect=[(key, fresh), (key, fresh + 0.001)]
        )
        self.policy._archive_action = Mock(return_value=self.action)
        self.policy._archive_unresolved = Mock(return_value=False)
        self.assertEqual(self.policy._proposal(self.obs), self.action)
        self.assertEqual(self.policy.last_guard, "target_jump")
        self.policy._proposal(dict(self.obs, step=2))
        self.assertIsNone(self.policy.pending)
        np.testing.assert_allclose(self.policy.targets[key], fresh + 0.001)
        self.assertEqual(self.policy._view_motion.call_count, 1)

    def test_localization_falls_back_at_15_real_steps(self):
        self.policy.route = "learned"
        self.policy.localizing_since = 230
        self.policy._fallback = Mock(return_value=self.action)
        self.policy._learned_action = Mock(return_value=self.action)
        self.policy._learned_geometry = Mock(return_value=(None, None, None))
        self.policy._proposal(dict(self.obs, step=244))
        self.policy._fallback.assert_not_called()
        self.assertEqual(self.policy._proposal(dict(self.obs, step=245)), self.action)
        self.policy._fallback.assert_called_once_with(
            dict(self.obs, step=245), "localization_budget"
        )

    def test_multistep_abstaining_archive_does_not_restart_or_scan(self):
        self.policy.route = "learned"
        self.policy._archive_action = Mock(return_value=self.action)
        self.policy._archive_unresolved = Mock(return_value=True)
        self.policy._grounded_recovery = Mock(return_value=None)
        self.policy._recover_learned = lambda obs, old: self.policy._fallback(
            obs, "still_unresolved"
        )
        self.policy._begin_recovery(self.obs, "unresolved")
        start = self.policy.localizing_since
        with self.assertRaises(EvidenceUnavailable):
            self.policy._proposal(dict(self.obs, step=6))
        for step in (7, 12, 15, 20, 80, 250):
            with self.assertRaises(EvidenceUnavailable):
                self.policy._proposal(dict(self.obs, step=step))
        self.assertEqual(self.policy.route, "unavailable")
        self.assertEqual(self.policy.localizing_since, start)
        self.assertEqual(self.policy.recovery_count, 1)
        self.assertEqual(self.policy.fallback_count, 1)
        self.policy._view_motion.assert_called_once()
        self.policy._archive_action.assert_called_once()

    def test_clock_budget_counts_nested_calls_once_and_reserves_next_view(self):
        now = [0.0]
        self.policy.localization_clock = lambda: now[0]

        def predict():
            now[0] += 3.0

        def observe():
            self.policy._localization_call("predict", predict)
            self.policy._localization_call("predict", predict)

        self.policy._localization_call("observe", observe)
        self.assertEqual(self.policy.localization_seconds, 6.0)
        self.assertEqual(self.policy._remaining_localization(), 14.0)
        self.policy.localization_seconds = 19.0
        from .bounded_policy import LocalizationBudgetExhausted

        with self.assertRaises(LocalizationBudgetExhausted):
            self.policy._localization_call("predict", predict)
        self.assertEqual(now[0], 6.0)

    def test_sane_first_pass_skips_reobserve(self):
        self.policy.route = "learned"
        self.policy._learned_action = Mock(return_value=self.action)
        self.policy._learned_geometry = Mock(
            return_value=(("part", "seat", "pickup"), np.array([0.2, 0.1, 0.1]), None)
        )
        self.assertEqual(self.policy._proposal(self.obs), self.action)
        self.policy._view_motion.assert_not_called()
        self.assertEqual(self.policy.first_pass_accepts, 1)
        self.assertIsNone(self.policy.incident)

    def test_carrying_keeps_original_skill_grip_assignment_and_stage(self):
        self.policy.grip = 0.2
        original = SimpleNamespace(stage="transfer", held=np.array([0.0, 0.0, 0.1]))
        assignment = SimpleNamespace(source_class="nut_m24", target_xyz=(0.2, 0.1, 0.1))
        self.policy.skill, self.policy.active = original, assignment
        self.policy._execute = Mock(return_value=self.action)
        self.policy._begin_recovery(self.obs, "occluded")
        self.policy._recover(dict(self.obs, step=1))
        self.assertIs(self.policy.skill, original)
        self.assertIs(self.policy.active, assignment)
        self.assertEqual(original.stage, "transfer")
        self.assertEqual(self.policy.grip, 0.2)
        self.policy._view_motion.assert_not_called()
        self.policy._execute.assert_called_once()

    def test_incident_deadline_survives_fallback_without_measured_progress(self):
        self.policy.route = "learned"
        self.policy._new_incident(dict(self.obs, step=20))
        self.policy.incident["committed"] = True
        self.policy._learned_action = Mock(return_value=self.action)
        self.policy._learned_geometry = Mock(return_value=(None, None, None))
        self.policy._proposal(dict(self.obs, step=34))
        with self.assertRaises(EvidenceUnavailable):
            self.policy._proposal(dict(self.obs, step=35))
        self.assertEqual(self.policy.route, "unavailable")
        self.assertEqual(self.policy.localizing_since, 20)
        self.assertIn("no_measured_progress", self.policy.fallback_reason)

    def test_only_measured_progress_resets_incident(self):
        self.policy._commit_recovery(
            dict(self.obs, proprio={"ee_pos": [0.1, 0.1, 0.2]}),
            "fresh",
            np.array([0.2, 0.1, 0.2]),
        )
        self.assertFalse(
            self.policy._measured_progress(
                dict(self.obs, proprio={"ee_pos": [0.099, 0.1, 0.2]})
            )
        )
        self.assertTrue(
            self.policy._measured_progress(
                dict(self.obs, proprio={"ee_pos": [0.106, 0.1, 0.2]})
            )
        )
        self.assertIsNone(self.policy.incident)
        self.assertIsNone(self.policy.localizing_since)

    def test_budget_selects_lower_confidence_consistent_multiview_estimate(self):
        from .goal_assignment import Assignment, Part

        a = Assignment(
            "nut_m24",
            (0.2, 0.1, 0.01),
            "hex_m24",
            (0.2, 0.1, 0.115),
            "inserted",
            0.4,
            0,
        )
        self.policy.transform = (np.eye(3), np.zeros(3))
        self.policy.plan = (a,)
        self.policy.last_observation_step = 0
        self.policy.localization_seconds = 20.0
        self.policy._execute = Mock(return_value=self.action)
        part = Part(np.array(a.source_xyz), 0.4, ["left", "right"])
        with (
            patch(
                "evaluation.challengers.modular_scripted.bounded_policy._localize",
                return_value={a.source_class: part},
            ),
            patch(
                "evaluation.challengers.modular_scripted.bounded_policy.placement_state",
                return_value="unsatisfied",
            ),
        ):
            response = self.policy._fallback(self.obs, "wall_budget")
        self.assertEqual(response, self.action)
        self.assertEqual(
            self.policy.selected_evidence, "consistent_multiview_assignment"
        )
        self.assertEqual(self.policy.active.source_class, "nut_m24")
        self.assertEqual(self.policy.fallback_count, 1)

    def test_invalid_or_stale_observation_never_becomes_an_invented_target(self):
        from .goal_assignment import Assignment, Part

        a = Assignment(
            "nut_m24",
            (0.2, 0.1, 0.01),
            "hex_m24",
            (0.2, 0.1, 0.115),
            "inserted",
            0.4,
            0,
        )
        self.policy.transform = (np.eye(3), np.zeros(3))
        self.policy.plan = (a,)
        self.policy.last_observation_step = 0
        self.policy.localization_seconds = 20.0
        self.policy._archive_action = Mock()
        part = Part(np.array([np.nan, 0.1, 0.01]), 0.9, ["left", "right"])
        with (
            patch(
                "evaluation.challengers.modular_scripted.bounded_policy._localize",
                return_value={a.source_class: part},
            ),
            patch(
                "evaluation.challengers.modular_scripted.bounded_policy.placement_state",
                return_value="unsatisfied",
            ),
        ):
            self.policy._new_incident(self.obs)["reobserved"] = True
            with self.assertRaises(EvidenceUnavailable):
                self.policy._fallback(dict(self.obs, step=30), "wall_budget")
        self.assertEqual(self.policy.route, "unavailable")
        self.policy._archive_action.assert_not_called()

    def test_lateral_raise_waypoint_is_measured_progress(self):
        origin = np.array([0.1, 0.1, 0.2])
        self.policy._commit_recovery(
            dict(self.obs, proprio={"ee_pos": origin.tolist()}),
            "fresh",
            np.array([0.2, 0.1, 0.1]),
        )
        with patch(
            "evaluation.challengers.modular_scripted.bounded_policy.arm",
            return_value=(origin + np.array([0, 0.02, 0.02]), None, None),
        ):
            self.assertTrue(
                self.policy._measured_progress(
                    dict(
                        self.obs,
                        proprio={
                            "ee_pos": (origin + np.array([0, 0.006, 0.006])).tolist()
                        },
                    )
                )
            )
        self.assertIsNone(self.policy.incident)

    def test_rejected_frozen_binding_uses_verified_generic_assignment(self):
        from .generic_skills import GenericSkill
        from .goal_assignment import Assignment, Part

        a = Assignment(
            "bolt_m16x50",
            (0.2, 0.1, 0.025),
            "bore_m16",
            (0.2, 0.1, 0.115),
            "inserted",
            0.4,
            0,
        )
        self.policy.transform = (np.eye(3), np.zeros(3))
        self.policy.plan = (a,)
        self.policy.last_observation_step = 0
        self.policy._execute = Mock(return_value=self.action)
        part = Part(np.array(a.source_xyz), 0.4, ["left", "right"])
        rejected = SimpleNamespace(
            operation="bore",
            failed=True,
            act=Mock(return_value=self.action),
        )
        with (
            patch(
                "evaluation.challengers.modular_scripted.bounded_policy._localize",
                return_value={a.source_class: part},
            ),
            patch(
                "evaluation.challengers.modular_scripted.bounded_policy.placement_state",
                return_value="unsatisfied",
            ),
            patch(
                "evaluation.challengers.modular_scripted.locked_primitives.fixture_sequence",
                return_value=None,
            ),
            patch(
                "evaluation.challengers.modular_scripted.locked_primitives.tray_sequence",
                return_value=None,
            ),
            patch(
                "evaluation.challengers.modular_scripted.locked_primitives.locked_skill",
                return_value=rejected,
            ),
        ):
            self.policy._fallback(self.obs, "one_reobserve")
        self.assertIsInstance(self.policy.skill, GenericSkill)
        self.assertEqual(self.policy.skill.assignment.source_class, a.source_class)
        self.assertEqual(self.policy.last_phase, self.policy.skill.stage)
        self.policy._execute.assert_called_once()

    def test_multiview_loop_stops_before_next_prediction_reserve(self):
        from .bounded_policy import LocalizationBudgetExhausted
        from .generic_policy import TrainedGenericPolicy

        now = [0.0]
        self.policy.localization_clock = lambda: now[0]
        self.policy.localization_seconds = 14.0
        calls = []

        def predict(*args, **kwargs):
            calls.append(1)
            now[0] += 3.0

        self.policy.perception = SimpleNamespace(predict=predict)

        def observe(controller, obs, *, all_views):
            for _ in range(6):
                controller.perception.predict(None, "left")

        with (
            patch.object(TrainedGenericPolicy, "_observe", observe),
            self.assertRaises(LocalizationBudgetExhausted),
        ):
            self.policy._observe(self.obs, all_views=True)
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.policy.localization_seconds, 17.0)
        self.assertIs(self.policy.perception.predict, predict)


class CarriedSkillHookTests(unittest.TestCase):
    def test_hook_preserves_held_pose_grip_and_rejects_changed_goal_identity(self):
        from dataclasses import replace

        from kinematics import HOME

        from .generic_skills import GenericSkill, PartPose
        from .goal_assignment import Assignment

        a = Assignment(
            "nut_m24",
            (0.2, 0.1, 0.01),
            "hex_m24",
            (0.2, 0.1, 0.115),
            "inserted",
            0.7,
            0,
        )
        skill = GenericSkill(a, 0, HOME)
        held = np.array([0.01, 0.02, 0.11])
        axis = np.array([0.0, 0.0, 1.0])
        pose = PartPose(np.array([0.2, 0.1, 0.01]), axis, "flat", 0.2)
        skill.held, skill.held_axis, skill.pose, skill.grip = held, axis, pose, 0.2
        skill.failed = True
        skill.stage = "failed"
        self.assertFalse(skill.recover_target(replace(a, source_class="nut_m30"), 80))
        self.assertTrue(
            skill.recover_target(replace(a, target_xyz=(0.201, 0.1, 0.115)), 80)
        )
        self.assertIs(skill.held, held)
        self.assertIs(skill.held_axis, axis)
        self.assertIs(skill.pose, pose)
        self.assertEqual(skill.grip, 0.2)
        self.assertEqual(skill.stage, "carry")
        self.assertFalse(skill.failed)
