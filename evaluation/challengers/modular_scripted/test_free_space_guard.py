"""Static checks of the production free-space admission without robot motion."""

import io
import unittest
from contextlib import redirect_stdout

import numpy as np
from kinematics import HOME, TABLE_Z, arm

from . import test_observable_guard as guard_tests
from .goal_assignment import _localize
from .safety import ObservableMotionGuard, origins
from .test_observable_guard import assignment, packet, proposal
from .test_target_ambiguity import merge, scene


class FreeSpaceGuardTests(unittest.TestCase):
    transform = (np.eye(3), np.array([0.5, 0, TABLE_Z]))
    surface = np.array([0.7, -0.12, TABLE_Z + 0.02])
    obstacles = ((surface, 0.07),)

    def run_guard(
        self, q=HOME, delta=None, velocity=None, command=None, grip=1.0, **updates
    ):
        guard = ObservableMotionGuard()
        obs = packet(q, velocity)
        obs["proprio"]["gripper"] = grip
        options = {
            "grip": grip,
            "assignment": assignment(),
            "transform": self.transform,
            "evidence": lambda *_: None,
            "approach_point": self.surface,
            "free_space_evidence": lambda: self.obstacles,
        }
        options.update(updates)
        action = proposal([0.028, 0, 0, 0, 0, 0] if delta is None else delta, grip)
        initial = q if command is None else command
        response, target, _, reason, _ = guard.apply(action, initial, obs, **options)
        speed = (
            np.linalg.norm(
                guard._speed_points(target) - guard._speed_points(initial), axis=1
            ).max()
            / 0.05
        )
        return guard, response["actions"][0], speed, reason

    def test_clear_real_policy_boundary_and_unloaded_retreat(self):
        for locked in (False, True):
            for stage in ("approach", "retreat"):
                with self.subTest(locked=locked, stage=stage):
                    policy = guard_tests.LivePickupGuardTests().policy(locked)
                    policy.grip = 1.0
                    policy.skill.stage = stage
                    delta = 0.024 if stage == "approach" else 0.014
                    policy.skill.act = lambda *a, delta=delta, **k: proposal(
                        [delta, 0, 0, 0, 0, 0], 1.0
                    )
                    policy.goals = merge(scene("nut_m30", policy.active.target_xyz))
                    policy.goal_parts = _localize(policy.goals)
                    xyz = (
                        policy.active.source_xyz
                        if stage == "approach"
                        else policy.active.target_xyz
                    )
                    if stage == "retreat":
                        policy.motion_guard.last_targets[("nut_m30", "hex_m30")] = (
                            self.transform[1] + policy.active.target_xyz
                        )

                    def observe(_obs, *, all_views, policy=policy, xyz=xyz):
                        policy.current = merge(scene("nut_m30", xyz))
                        policy.fresh_free_space_registration = all_views

                    policy._observe = observe
                    obs = packet(velocity=np.array([0.30, 0, 0, 0, 0, 0]))
                    obs["proprio"]["gripper"] = 1.0
                    with redirect_stdout(io.StringIO()):
                        reply = policy.act(obs)
                    self.assertIsNone(policy.motion_guard_reason)
                    self.assertEqual(policy.motion_guard.applied_speed_limit, 0.45)
                    self.assertGreater(policy.motion_guard.observed_tool_speed, 0.12)
                    q = HOME + reply["actions"][0]["values"]
                    self.assertGreater(
                        np.linalg.norm(origins(q)[-2] - origins(HOME)[-2]) / 0.05, 0.1
                    )

    def test_uncertain_corridor_loaded_and_unlocated_parts_default_to_slow(self):
        for evidence in (
            None,
            lambda: None,
            list,
            lambda: [(self.surface, np.nan)],
            lambda: [([0, 0], 0.1)],
            lambda: [([np.nan, 0, 0], 0.1)],
            lambda: [(arm(HOME)[0], 0.08)],
        ):
            with self.subTest(evidence=evidence):
                guard, _, speed, reason = self.run_guard(free_space_evidence=evidence)
                self.assertIsNone(reason)
                self.assertEqual(guard.applied_speed_limit, 0.10)
                self.assertLessEqual(speed, 0.10)
        guard, row, speed, _ = self.run_guard(grip=0.28)
        self.assertEqual((guard.applied_speed_limit, row["gripper"]), (0.10, 0.28))
        self.assertLessEqual(speed, 0.10)

    def test_source_visibility_and_released_part_must_be_verified(self):
        policy = guard_tests.LivePickupGuardTests().policy(False)
        policy.current = merge(scene("nut_m30", policy.active.source_xyz))
        policy.goals = merge(scene("nut_m30", policy.active.target_xyz))
        policy.goal_parts = _localize(policy.goals)
        parts = _localize(policy.current)
        policy.proposal_stage = "approach"
        self.assertIsNone(policy._observed_obstacles(parts, policy.active))
        policy.fresh_free_space_registration = True
        self.assertIsNotNone(policy._observed_obstacles(parts, policy.active))
        policy.proposal_stage = "retreat"
        self.assertIsNone(policy._observed_obstacles(parts, policy.active))
        policy.proposal_stage = "approach"
        policy.goals = merge(
            scene("nut_m30", policy.active.target_xyz),
            scene("washer_m12", (0.05, 0.05, 0.01)),
        )
        self.assertIsNone(policy._observed_obstacles(parts, policy.active))

    def test_braking_after_lost_evidence_checks_command_tracking_and_keeps_grip(self):
        command = HOME.copy()
        command[0] += 0.008
        guard, row, speed, reason = self.run_guard(
            command=command,
            velocity=np.array([0.3, 0, 0, 0, 0, 0]),
            evidence=lambda *_: "inconsistent_multiview_reobserve",
        )
        self.assertEqual(reason, "inconsistent_multiview_reobserve")
        self.assertTrue(guard.braking)
        self.assertLess(row["values"][0], 0.0)
        self.assertEqual(row["gripper"], 1.0)
        self.assertLessEqual(speed, 0.10)

    def test_candidate_row_crossing_last_fifty_mm_uses_slow_tier(self):
        q = np.array([-2.932028, -1.584728, -2.414895, -0.721021, 1.570474, 0.615173])
        delta = np.array([0, -0.02230188, -0.00929556, 0.03159744, 0, 0])
        top = TABLE_Z + 0.115
        self.assertGreater(ObservableMotionGuard._tool(q)[:, 2].min() - top, 0.05)
        self.assertLess(ObservableMotionGuard._tool(q + delta)[:, 2].min() - top, 0.05)
        guard, _, speed, _ = self.run_guard(
            q=q, delta=delta, approach_point=np.array([0.7, 0, top])
        )
        self.assertEqual(guard.applied_speed_limit, 0.10)
        self.assertLessEqual(speed, 0.10)
        guard, _, speed, reason = self.run_guard(
            q=q,
            delta=delta,
            velocity=delta / 0.05,
            approach_point=np.array([0.7, 0, top]),
        )
        self.assertEqual(reason, "measured_tool_speed_proxy")
        self.assertLessEqual(speed, 0.10)

    def test_clear_centered_pose_emits_more_than_thirty_cm_per_second(self):
        q = np.array([-2.932028, -1.15, -1.65, -1.920644, 1.570474, 0.615173307])
        guard, _, speed, reason = self.run_guard(q=q, delta=[-0.038, 0, 0, 0, 0, 0])
        self.assertIsNone(reason)
        self.assertEqual(guard.applied_speed_limit, 0.45)
        self.assertGreater(speed, 0.30)
        self.assertLessEqual(speed, 0.45)

    def test_obstacle_at_public_upper_arm_offset_excludes_fast_motion(self):
        obstacle = [(np.array([0.0141422, -0.17713334, 0.25731735]), 0.02)]
        guard, _, speed, _ = self.run_guard(
            delta=[0.020, 0, 0, 0, 0, 0], free_space_evidence=lambda: obstacle
        )
        self.assertEqual(guard.applied_speed_limit, 0.10)
        self.assertLessEqual(speed, 0.10)

    def test_physical_tool0_is_limited_even_when_old_proxy_passes(self):
        q = np.array(
            [-2.84470589, -1.52578253, -2.00998616, -1.12933807, 1.73685751, 0.73306263]
        )
        delta = np.array(
            [0.02728271, -0.02729255, 0.02814082, -0.0282348, -0.02557816, -0.01450337]
        )
        orig = origins(q + delta) - origins(q)
        self.assertGreater(np.linalg.norm(orig[-2]) / 0.05, 0.45)
        self.assertLess(np.linalg.norm(orig[-1]) / 0.05, 0.45)
        guard = ObservableMotionGuard()
        _, target, _ = guard._feedback(proposal(delta, 1)["actions"][0], q, 0.45)
        self.assertLessEqual(
            np.linalg.norm(origins(target)[-2] - origins(q)[-2]) / 0.05, 0.45
        )
        for bad in ([0], [np.nan, 0, 0], "missing"):
            guard, _, _, reason = self.run_guard(approach_point=bad)
            self.assertEqual(reason, "invalid_approach_reobserve")
            self.assertEqual(guard.applied_speed_limit, 0.10)
