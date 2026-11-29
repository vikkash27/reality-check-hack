import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from .bounded_policy import (
    BoundedPolicy,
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
        self.policy._recovery_motion = Mock(return_value=self.action)
        self.policy._observe = Mock()
        self.policy._infer = Mock(return_value=[])
        self.obs["proprio"] = {
            "ee_pos": [0.4, 0.0, 0.3],
            "ee_quat": [1.0, 0.0, 0.0, 0.0],
            "joint_pos": self.policy.command.tolist(),
            "joint_vel": [0.0] * 6,
            "gripper": 1.0,
        }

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
        self.policy._proposal(dict(self.obs, step=6))
        for step in (7, 12, 15, 20, 80, 250):
            self.policy._proposal(dict(self.obs, step=step))
        self.assertEqual(start, 0)
        self.assertEqual(self.policy.route, "recovery")
        self.assertIsNone(self.policy.localizing_since)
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
        self.policy._proposal(dict(self.obs, step=35))
        self.assertEqual(self.policy.route, "recovery")
        self.assertIsNone(self.policy.localizing_since)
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
            self.policy._fallback(dict(self.obs, step=30), "wall_budget")
        self.assertEqual(self.policy.route, "recovery")
        self.assertIsNone(self.policy.step_recovery["assignment"])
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
            BoundedPolicy._observe(self.policy, self.obs, all_views=True)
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


class StepRecoveryTests(unittest.TestCase):
    def setUp(self):
        from .generic_skills import GenericSkill, PartPose
        from .goal_assignment import Assignment

        self.a = Assignment(
            "nut_m24",
            (0.2, 0.1, 0.01),
            "hex_m24",
            (0.2, 0.1, 0.115),
            "inserted",
            0.7,
            0,
        )
        self.p = BoundedPolicy()
        self.p._reset("e")
        self.p.transform = (np.eye(3), np.zeros(3))
        self.p.active = self.a
        self.p.plan = (self.a,)
        self.skill = GenericSkill(self.a, 0, self.p.command)
        self.skill.held = np.array([0.0, 0.0, 0.11])
        self.skill.held_axis = np.array([0.0, 0.0, 1.0])
        self.skill.pose = PartPose(
            np.array(self.a.source_xyz), np.array([0.0, 0.0, 1.0]), "flat", 0.1
        )
        self.skill.grip = 0.2
        self.skill.stage = "align"
        self.p.skill = self.skill
        self.p.grip = 0.2
        self.obs = {
            "episode_id": "e",
            "step": 300,
            "proprio": {
                "ee_pos": [0.4, 0.0, 0.3],
                "ee_quat": [1.0, 0.0, 0.0, 0.0],
                "joint_pos": self.p.command.tolist(),
                "joint_vel": [0.0] * 6,
                "gripper": 0.2,
            },
        }
        self.action = {
            "type": "action_chunk",
            "actions": [{"type": "joint_delta", "values": [0.001] * 6, "gripper": 0.2}]
            * 8,
        }
        self.p._recovery_motion = Mock(return_value=self.action)

    def test_failed_carried_skill_is_captured_before_base_clears_it(self):
        from .generic_policy import TrainedGenericPolicy

        held = self.skill.held

        def fail(*args, **kwargs):
            self.skill.failed = True
            self.skill.stage = "failed"
            self.skill.reason = "align_unobserved"
            self.p.skill = self.p.active = None
            return self.action

        with patch.object(TrainedGenericPolicy, "_execute", side_effect=fail):
            response = self.p._execute(self.obs, already_fresh=True)
        self.assertEqual(response, self.action)
        self.assertIs(self.p.skill, self.skill)
        self.assertIs(self.p.active, self.a)
        self.assertIs(self.p.step_recovery["skill"], self.skill)
        self.assertIs(self.skill.held, held)
        self.assertEqual(self.p.step_recovery["grip"], 0.2)
        np.testing.assert_allclose(self.p.step_recovery["goal"], [0.4, 0.0, 0.33])
        self.assertEqual(self.p.step_recovery["resume_stage"], "align")

    def test_unreachable_target_uses_same_identity_previous_reachable_goal(self):
        from dataclasses import replace

        self.p._remember_assignment(self.a)
        bad = replace(self.a, target_xyz=(9.0, 9.0, 9.0))
        self.p.active = bad
        self.skill.assignment = bad
        self.p._execute(self.obs, already_fresh=True)
        self.assertIs(self.p.step_recovery["assignment"], self.a)
        self.assertEqual(self.p.last_recovery_reason, "unreachable_target")
        self.assertEqual(self.p.grip, 0.2)

    def test_one_step_descent_chunks_reuse_the_view_but_refresh_at_twelve_steps(self):
        from .generic_policy import TrainedGenericPolicy

        self.skill.stage = "descend"
        self.p.last_observation_step = 300
        with patch.object(
            TrainedGenericPolicy, "_execute", return_value=self.action
        ) as execute:
            for step in (301, 311, 312):
                self.p._execute(dict(self.obs, step=step))
            fresh = [call.kwargs["already_fresh"] for call in execute.call_args_list]
        self.assertEqual(fresh, [True, True, False])

    def test_stale_previous_empty_hand_estimate_drives_only_guarded_standoff(self):
        self.p.grip = 1.0
        self.skill.grip = 1.0
        self.skill.held = None
        self.p._remember_assignment(self.a)
        self.p.localization_seconds = 20.0
        self.p.last_observation_step = 0
        self.p._queue_step_recovery(self.obs, "old_source")
        state = self.p.step_recovery
        state["mode"] = "observe"
        from .bounded_policy import LocalizationBudgetExhausted

        self.p._observe = Mock(side_effect=LocalizationBudgetExhausted("budget"))
        self.p._step_recovery_proposal(dict(self.obs, step=400))
        self.assertEqual(state["mode"], "guarded_approach")
        self.assertEqual(self.p.selected_evidence, "previous_reachable_source_standoff")
        self.assertGreater(state["goal"][2], self.a.source_xyz[2] + 0.20)
        self.assertEqual(self.p._recovery_motion.call_args.args[2], 1.0)
        self.assertNotEqual(self.skill.stage, "descend")

    def test_committed_feedback_remains_real_and_cadence_bounded_after_budget(self):
        from .generic_policy import TrainedGenericPolicy

        self.p._remember_assignment(self.a)
        self.p.localization_seconds = 20.0
        calls = []

        def observe(controller, obs, *, all_views):
            calls.append((obs["step"], all_views))

        with patch.object(TrainedGenericPolicy, "_observe", observe):
            for step in (300, 301, 307, 308, 316, 324):
                BoundedPolicy._observe(
                    self.p, dict(self.obs, step=step), all_views=True
                )
        self.assertEqual(calls, [(300, True), (308, False), (316, False), (324, True)])
        self.assertEqual(self.p.localization_seconds, 20.0)

    def test_no_target_budget_exhaustion_does_not_raise_or_infer_spin(self):
        from .bounded_policy import LocalizationBudgetExhausted

        self.p.skill = self.p.active = None
        self.p.grip = 1.0
        self.p.plan = ()
        self.p.localization_seconds = 20.0
        self.p._observe = Mock(side_effect=LocalizationBudgetExhausted("budget"))
        self.p._infer = Mock()
        self.p._queue_step_recovery(self.obs, "missing")
        state = self.p.step_recovery
        state["mode"] = "observe"
        for step in (340, 348, 356, 364):
            self.p._proposal(dict(self.obs, step=step))
        self.assertEqual(state["mode"], "search")
        self.assertLessEqual(self.p._observe.call_count, 1)
        self.p._infer.assert_not_called()
        self.assertEqual(self.p.grip, 1.0)

    def test_recovered_skill_can_act_after_old_step_and_time_watchdogs(self):
        self.skill.stage = "release"
        self.skill.stage_step = 1150
        self.skill.step_limit = 1200
        self.skill.act_limit_s = 85.0
        self.skill.registration = self.p.transform
        late = dict(self.obs, step=1150)
        packet = self.skill._advance(late, {}, self.p.transform, 65.0)
        self.assertIsNotNone(packet)
        self.assertFalse(self.skill.failed)
        self.assertEqual(self.p.retry.step_limit, 1200)
        self.assertEqual(self.p.retry.act_limit_s, 85.0)

    def test_recovery_action_is_replayed_and_descent_flag_never_archived(self):
        self.p._proposal = Mock(return_value=self.action)
        self.p.route = "learned"
        self.p.last_phase = "descend"
        with patch(
            "evaluation.challengers.modular_scripted.bounded_policy.guard_chunk",
            return_value=(self.action, self.p.command, None),
        ) as guard:
            first = self.p.act(self.obs)
            self.assertEqual(self.p.act(self.obs), first)
        self.assertTrue(guard.call_args.kwargs["grasp_descent"])
        self.p._proposal.assert_called_once()
        self.p.history.clear()
        self.p.route = "archived"
        self.p.pending = {}
        with patch(
            "evaluation.challengers.modular_scripted.bounded_policy.guard_chunk",
            return_value=(self.action, self.p.command, None),
        ) as guard:
            self.p.act(self.obs)
        self.assertFalse(guard.call_args.kwargs["grasp_descent"])

    def test_observe_reserve_admits_tracking_before_predict_reserve_is_exhausted(self):
        from .generic_policy import TrainedGenericPolicy

        self.p._remember_assignment(self.a)
        self.p.localization_seconds = 11.6
        self.p.localization_costs = {"predict": 0.1, "observe": 5.8}
        calls = []

        def observe(controller, obs, *, all_views):
            calls.append(all_views)

        with patch.object(TrainedGenericPolicy, "_observe", observe):
            BoundedPolicy._observe(self.p, self.obs, all_views=False)
        self.assertEqual(calls, [True])
        self.assertEqual(self.p.localization_seconds, 11.6)
        self.assertEqual(self.p.tracking_step, 300)
