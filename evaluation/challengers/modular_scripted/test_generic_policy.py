"""Regression checks for observation-only sequencing and held retries."""

import base64
import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from . import generic_policy as module
from .goal_assignment import Assignment
from .safety import guard


class GenericEpisodeContract(unittest.TestCase):
    def setUp(self):
        self.goals = {
            "washer_m16": self.part([0.01, 0.01, 0.119]),
            "bolt_m16x50": self.part([0.01, 0.01, 0.125]),
        }
        self.current = {
            "washer_m16": self.part([-0.24, 0.10, 0.003]),
            "bolt_m16x50": self.part([-0.24, 0.18, 0.014]),
        }
        self.plan = [
            Assignment(
                "washer_m16",
                (0, 0, 0),
                "bore_m16",
                (0.01, 0.01, 0.115),
                "flat_over_bore",
                0.9,
                0,
            ),
            Assignment(
                "bolt_m16x50",
                (0, 0, 0),
                "bore_m16",
                (0.01, 0.01, 0.115),
                "inserted",
                0.9,
                1,
                "washer_m16",
            ),
        ]

    @staticmethod
    def part(xyz):
        return SimpleNamespace(xyz=np.asarray(xyz), confidence=0.9)

    def policy(self):
        owner = self
        policy = module.TrainedGenericPolicy()
        policy.episode = None

        def observe(_obs, *, all_views):
            self.assertTrue(all_views)
            policy.goal_parts = owner.goals
            policy.transform = (np.eye(3), np.zeros(3))

        policy._observe = observe
        return policy

    @staticmethod
    def obs(step):
        return {
            "episode_id": "wire-test",
            "step": step,
            "instruction": "Place the washer over the bore, then the bolt through it.",
            "proprio": {"gripper": 1.0},
        }

    def test_two_observed_placements_continue_without_reparsing(self):
        owner = self
        order = []

        class Skill:
            def __init__(self, assignment, step, commanded_q):
                name = assignment.source_class
                order.append(name)
                np.testing.assert_array_equal(
                    assignment.source_xyz, owner.current[name].xyz
                )
                self.name = name
                self.stage = "place"
                self.failed = False
                self.done = False
                self.reason = "release"

            def act(self, obs, views, transform, act_seconds):
                owner.current[self.name] = owner.goals[self.name]
                self.done = True
                return module.hold(1.0, 4)

        policy = self.policy()
        with (
            patch.object(module, "_localize", side_effect=lambda _: self.current),
            patch.object(module, "infer_assignments", return_value=self.plan) as infer,
            patch.object(module, "GenericSkill", Skill),
            redirect_stdout(io.StringIO()),
        ):
            first = policy.act(self.obs(0))
            self.assertEqual(policy.act(self.obs(0)), first)
            policy.act(self.obs(4))
            policy.act(self.obs(8))
            policy.act(self.obs(12))
        infer.assert_called_once()
        self.assertEqual(order, ["washer_m16", "bolt_m16x50"])
        self.assertEqual(policy.completed, 2)
        self.assertEqual(policy.stopped, "observed_scene_match")

    def test_verified_part_requires_matching_live_support(self):
        current = {"bolt_m16x50": self.goals["bolt_m16x50"]}
        self.assertEqual(
            module.placement_state(self.plan[1], current, self.goals), "uncertain"
        )
        current["washer_m16"] = self.part([0.04, 0.01, 0.119])
        self.assertEqual(
            module.placement_state(self.plan[1], current, self.goals), "unsatisfied"
        )

    def test_grounded_instruction_can_place_and_verify_without_goal_detection(self):
        owner = self
        self.goals = {}
        assignment = Assignment(
            "washer_m16",
            tuple(self.current["washer_m16"].xyz),
            "tray",
            (-0.0735, 0.0, 0.004),
            "any",
            0.68,
            0,
            evidence="instruction",
            instruction_clause="place the m16 washer in the tray",
        )

        class Skill:
            def __init__(self, target, step, commanded_q):
                owner.assertEqual(target, assignment)
                self.failed = False
                self.done = False
                self.reason = "release"

            def act(self, obs, views, transform, act_seconds):
                owner.current["washer_m16"] = owner.part([-0.0735, 0.0, 0.0055])
                self.done = True
                return module.hold(1.0, 4)

        policy = self.policy()
        with (
            patch.object(module, "_localize", side_effect=lambda _: self.current),
            patch.object(
                module, "infer_assignments", return_value=[assignment]
            ) as infer,
            patch.object(module, "GenericSkill", Skill),
            redirect_stdout(io.StringIO()),
        ):
            policy.act(self.obs(0))
            policy.act(self.obs(4))
            policy.act(self.obs(8))
        self.assertEqual(infer.call_count, 2)
        infer.assert_called_with(self.obs(0)["instruction"], {}, None, completed=[])
        self.assertEqual(policy.completed, 1)
        self.assertEqual(policy.stopped, "observed_scene_match")

    def test_ambiguous_empty_plan_reobserves_without_dispatch(self):
        policy = self.policy()
        with (
            patch.object(module, "_localize", side_effect=lambda _: self.current),
            patch.object(module, "infer_assignments", return_value=[]),
            patch.object(module, "GenericSkill") as skill,
            redirect_stdout(io.StringIO()),
        ):
            policy.act(self.obs(0))
        skill.assert_not_called()
        self.assertEqual(policy.reason, "unresolved_seat_evidence")
        self.assertIsNone(policy.stopped)

    def test_failure_while_holding_keeps_grip_and_stops(self):
        class FailedSkill:
            grip = 0.0
            failed = True
            reason = "retract_blocked"

            def __init__(self, assignment, step, commanded_q):
                pass

            def act(self, obs, views, transform, act_seconds):
                return module.hold(0.0, 4)

        policy = self.policy()
        with (
            patch.object(module, "_localize", side_effect=lambda _: self.current),
            patch.object(module, "infer_assignments", return_value=self.plan),
            patch.object(module, "GenericSkill", FailedSkill),
            redirect_stdout(io.StringIO()),
        ):
            policy.act(self.obs(0))
            next_action = policy.act(self.obs(4))
        self.assertEqual(policy.stopped, "skill_failed_holding:retract_blocked")
        self.assertTrue(all(row["gripper"] == 0.0 for row in next_action["actions"]))

    def test_guard_rejects_nonfinite_commands_before_clipping(self):
        proposal = {"type": "joint_delta", "gripper": 1.0, "values": [np.inf] + [0] * 5}
        with self.assertRaises(ValueError):
            guard(proposal, module.HOME)
        proposal.update(gripper=np.nan, values=[0] * 6)
        with self.assertRaises(ValueError):
            guard(proposal, module.HOME)

    def test_tray_wall_occlusion_allows_physical_visible_nut_centroid(self):
        assignment = Assignment(
            "nut_m36",
            (0.16, -0.15, 0.02),
            "tray",
            (-0.0735, 0, 0.004),
            "any",
            0.68,
            0,
            evidence="instruction",
        )
        tray = {"nut_m36": self.part([-0.082, 0.016, 0.0347])}
        self.assertEqual(module.placement_state(assignment, tray, {}), "satisfied")
        tray["nut_m36"] = self.part([-0.082, 0.016, 0.045])
        self.assertEqual(module.placement_state(assignment, tray, {}), "unsatisfied")

    def test_optical_provider_receives_one_allowed_packet_before_predictions(self):
        ok, jpeg = cv2.imencode(".jpg", np.zeros((360, 640, 3), dtype=np.uint8))
        self.assertTrue(ok)
        images = dict.fromkeys(module.ROLES, base64.b64encode(jpeg).decode())
        packet = dict(self.obs(0), images=images, goal=images, task_id="do-not-read")
        calls = []

        class Optical:
            def set_observation(self, observation):
                calls.append(("observe", tuple(observation)))

            def predict(self, bgr, role):
                calls.append(("predict", role))
                return {"detections": (), "camera_from_fixture": None}

        policy = module.TrainedGenericPolicy()
        policy._reset(packet["episode_id"])
        policy.perception = Optical()
        policy._observe(packet, all_views=True)
        self.assertEqual(
            calls,
            [("observe", ("episode_id", "step", "images", "goal", "proprio"))]
            + [("predict", role) for role in 2 * module.ROLES],
        )


if __name__ == "__main__":
    unittest.main()


class AlternateViewFallbackTests(unittest.TestCase):
    def policy(self):
        policy = module.TrainedGenericPolicy()
        policy._reset("fallback")
        policy.locked_primitives = True
        policy.transform = (np.eye(3), np.zeros(3))
        policy.scan_idx = 1
        policy.scan_observation_origin = (np.zeros(6), "original")
        return policy

    def test_fallback_waits_for_actual_motion_and_fresh_rgb(self):
        policy = self.policy()
        obs = {"proprio": {"joint_pos": np.zeros(6)}, "images": {"wrist": "fresh"}}
        with patch(
            "evaluation.challengers.modular_scripted.locked_primitives.fixture_sequence"
        ) as make:
            self.assertIsNone(policy._maybe_fixture_fallback(obs, {}))
            obs["proprio"]["joint_pos"] = np.full(6, 0.03)
            obs["images"]["wrist"] = "original"
            self.assertIsNone(policy._maybe_fixture_fallback(obs, {}))
        make.assert_not_called()
        self.assertFalse(policy.fixture_fallback_attempted)

    def test_handoff_keeps_command_and_completed_operation(self):
        policy = self.policy()
        completed = Assignment(
            "bolt_m16x50", (0, 0, 0), "bore_m16", (0, 0, 0.115), "inserted", 0.9, 0
        )
        pending = Assignment(
            "nut_m30", (0.2, 0, 0), "hex_m30", (0.08, 0.08, 0.115), "inserted", 0.65, 1
        )
        policy.plan = (completed, pending)
        policy.command = module.HOME + 0.01
        command = policy.command.copy()
        sequence = SimpleNamespace(assignments=(pending,), assignment=pending)
        obs = {"proprio": {"joint_pos": np.full(6, 0.03)}, "images": {"wrist": "fresh"}}
        response = module.hold(1.0, 4)
        with (
            patch(
                "evaluation.challengers.modular_scripted.locked_primitives.fixture_sequence",
                return_value=sequence,
            ) as make,
            patch.object(policy, "_execute", return_value=response),
        ):
            self.assertEqual(
                policy._maybe_fixture_fallback(obs, {}, (completed,)), response
            )
            self.assertIsNone(policy._maybe_fixture_fallback(obs, {}, (completed,)))
        np.testing.assert_array_equal(make.call_args.args[1], command)
        self.assertEqual(make.call_args.kwargs["completed"], (completed,))
        self.assertEqual(policy.plan, (completed, pending))
        self.assertIs(sequence.retry, policy.retry)
        self.assertEqual(make.call_count, 1)

    def test_unsupported_fallback_abstains_once(self):
        policy = self.policy()
        obs = {"proprio": {"joint_pos": np.full(6, 0.03)}, "images": {"wrist": "fresh"}}
        with (
            patch(
                "evaluation.challengers.modular_scripted.locked_primitives.fixture_sequence",
                return_value=None,
            ) as make,
            patch(
                "evaluation.challengers.modular_scripted.locked_primitives.tray_sequence",
                return_value=None,
            ),
        ):
            self.assertIsNone(policy._maybe_fixture_fallback(obs, {}))
            self.assertIsNone(policy._maybe_fixture_fallback(obs, {}))
        self.assertEqual(make.call_count, 1)
        self.assertIsNone(policy.skill)


class TrayRecaptureIdempotenceTests(unittest.TestCase):
    def test_tray_fallback_uses_same_single_attempt_and_command(self):
        policy = AlternateViewFallbackTests().policy()
        assignment = Assignment(
            "bolt_m30x100",
            (0.2, 0.1, 0.02),
            "tray",
            (-0.0735, 0, 0.004),
            "any",
            0.65,
            0,
        )
        sequence = SimpleNamespace(assignments=(assignment,), assignment=assignment)
        obs = {"proprio": {"joint_pos": np.full(6, 0.03)}, "images": {"wrist": "fresh"}}
        response = module.hold(1.0, 4)
        with (
            patch(
                "evaluation.challengers.modular_scripted.locked_primitives.fixture_sequence",
                return_value=None,
            ),
            patch(
                "evaluation.challengers.modular_scripted.locked_primitives.tray_sequence",
                return_value=sequence,
            ) as make,
            patch.object(policy, "_execute", return_value=response),
        ):
            self.assertEqual(policy._maybe_fixture_fallback(obs, {}), response)
            self.assertIsNone(policy._maybe_fixture_fallback(obs, {}))
        self.assertEqual(make.call_count, 1)
        np.testing.assert_array_equal(make.call_args.args[1], policy.command)
        self.assertEqual(policy.plan, (assignment,))


class ReleasedPartMemoryTests(unittest.TestCase):
    def test_memory_is_episode_scoped_and_requires_fresh_stereo_twice(self):
        from .observation_recovery import assignment_key

        policy = module.TrainedGenericPolicy()
        policy._reset("first")
        assignment = Assignment(
            "bolt_m16x50",
            (0, 0, 0),
            "bore_m16",
            (0.0072, 0.0035, 0.115),
            "inserted",
            0.65,
            0,
        )
        policy.plan = (assignment,)
        policy.followup = assignment.source_class
        part = SimpleNamespace(
            xyz=np.array([0.0072, 0.0035, 0.12]),
            confidence=0.65,
            views=[object(), object()],
        )
        policy._remember_parts({"step": 10}, {assignment.source_class: part})
        self.assertIn(assignment_key("first", assignment), policy.last_observed_parts)
        with patch(
            "evaluation.challengers.modular_scripted.observation_recovery.reacquire_released",
            return_value=part,
        ):
            first = {}
            policy._recover_release({"step": 20}, first)
            self.assertNotIn(assignment.source_class, first)
            replay = {}
            policy._recover_release({"step": 20}, replay)
            self.assertNotIn(assignment.source_class, replay)
            fresh = {}
            policy._recover_release({"step": 24}, fresh)
            self.assertIs(fresh[assignment.source_class], part)
        policy._reset("second")
        self.assertFalse(policy.last_observed_parts)
        self.assertFalse(policy.release_observations)

    def test_exhausted_ambiguity_keeps_bounded_reobservation(self):
        policy = module.TrainedGenericPolicy()
        policy._reset("views")
        policy.scan_origin = (np.zeros(3), 0)
        policy.scan_idx = module.MAX_SCAN_POSES
        response = policy._scan({"step": 48}, "unresolved_semantic_plan")
        self.assertIsNone(policy.stopped)
        self.assertEqual(len(response["actions"]), 4)
