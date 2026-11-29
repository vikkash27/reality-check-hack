"""Elapsed-step, visual reacquisition and archived command-clock regressions."""

import io
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from kinematics import TABLE_Z

from .generic_policy import TrainedGenericPolicy
from .goal_assignment import SEATS
from .locked_primitives import FixtureSequence
from .test_observable_guard import assignment, packet, proposal
from .test_target_ambiguity import merge, scene


class BoundedRecoveryTests(unittest.TestCase):
    def policy(self, grip=1.0):
        p = TrainedGenericPolicy()
        p._reset("guard-unit")
        p.grip = grip
        p.active = assignment()
        p.plan = (p.active,)
        p.transform = (np.eye(3), np.array([0.5, 0.0, TABLE_Z]))
        p.skill = SimpleNamespace(
            assignment=p.active,
            stage="approach",
            stage_step=0,
            failed=False,
            done=False,
            locked_motion=False,
            reason=None,
            grip=grip,
            act=lambda *_a, **_k: proposal(grip=grip),
            sync_command=lambda _: None,
        )
        return p

    def act(self, p, step, xyz=None, weak=False):
        obs = packet(p.command, step=step)
        obs["proprio"]["gripper"] = p.grip
        if xyz is not None:

            def observe(*_, **kwargs):
                p.current = merge(scene("nut_m30", xyz))
                if weak:
                    for view in p.current.values():
                        for det in view["detections"]:
                            det["confidence"] = 0.45

            p._observe = observe
        with redirect_stdout(io.StringIO()):
            return p.act(obs)["actions"][0]

    def test_confirmed_jump_updates_actual_pickup_and_resumes(self):
        p = self.policy()
        self.act(p, 0, (0.2, -0.12, 0.02))
        self.assertFalse(any(self.act(p, 1, (0.260, -0.12, 0.02))["values"]))
        self.assertEqual(p.motion_guard_reason, "pickup_jump_reobserve")
        self.assertIsNotNone(p.recapture)
        self.assertTrue(any(self.act(p, 2, (0.261, -0.12, 0.02))["values"]))
        self.assertIsNone(p.recapture)
        self.assertIsNone(p.motion_guard_reason)
        self.assertGreater(p.active.source_xyz[0], 0.25)
        self.assertEqual(p.active, p.skill.assignment)

    def test_occluded_held_part_continues_recent_reachable_carry(self):
        p = self.policy(0.28)
        p.skill.stage = "carry"
        p.completed = 1
        self.act(p, 10, (0.2, -0.12, 0.02))
        initial = self.act(p, 11, (0.2, -0.12, 0.02), weak=True)
        second = self.act(p, 12, (0.2, -0.12, 0.02), weak=True)
        self.assertFalse(any(initial["values"]))
        self.assertTrue(any(second["values"]))
        self.assertEqual(second["gripper"], 0.28)
        self.assertEqual(p.completed, 1)
        self.assertIsNone(p.stopped)
        self.assertEqual(p.accepted_at, 10)

    def test_unreachable_source_uses_checked_camera_motion(self):
        p = self.policy()
        self.act(p, 0, (0.2, -0.12, 0.02))
        last = p.last_pickup[1].copy()
        self.act(p, 1, (0.2, -0.12, -0.02))
        row = self.act(p, 2, (0.2, -0.12, -0.02))
        self.assertEqual(p.reason, "active_view_recovery")
        self.assertTrue(any(row["values"]))
        self.assertEqual(row["gripper"], 1.0)
        np.testing.assert_allclose(p.last_pickup[1], last)
        self.assertIsNone(p.stopped)

    def test_safety_veto_survives_recapture(self):
        p = self.policy(0.28)
        p._observe = lambda *_a, **_k: None
        p._motion_evidence = lambda *_: None
        for step in (1, 2, 3):
            obs = packet(p.command, np.ones(6) * 6, step)
            with redirect_stdout(io.StringIO()):
                row = p.act(obs)["actions"][0]
            self.assertFalse(any(row["values"]))
            self.assertEqual(row["gripper"], 0.28)
            self.assertEqual(p.motion_guard_reason, "measured_tool_speed_proxy")

    def test_deadline_uses_sim_steps_and_attempts_actual_archive_once_per_packet(self):
        for boundary in (215, 219):
            p = self.policy()
            p.locked_primitives = True
            p.skill.stage, p.skill.stage_step = "localize", 200
            p.skill.act = lambda *_a, **_k: proposal([0.0] * 6, 1.0)
            archive_calls = []

            def missing(obs, *args, calls=archive_calls):
                calls.append(obs["step"])

            with patch(
                __package__ + ".locked_primitives.archived_localize",
                side_effect=missing,
            ):
                self.act(p, 200, (0.2, -0.12, 0.02), weak=True)
                self.act(p, boundary, (0.2, -0.12, 0.02), weak=True)
                self.act(p, boundary, (0.2, -0.12, 0.02), weak=True)
            self.assertEqual(p.localize_fallback_at, boundary)
            self.assertEqual(archive_calls.count(boundary), 1)
            self.assertEqual(p.reason, "active_view_recovery")

    def test_archived_queue_consumes_six_distinct_rows_on_real_clock(self):
        p = self.policy()
        p.archived = True
        p._motion_evidence = lambda *_: None
        calls = []

        def advance(obs, *_a, **_k):
            calls.append(obs["step"])
            rows = [
                {
                    "type": "joint_delta",
                    "values": [0.0005 * (i + 1), 0, 0, 0, 0, 0],
                    "gripper": 1.0,
                }
                for i in range(6)
            ]
            return {"type": "action_chunk", "actions": rows}

        p.skill.act = advance
        for step in range(13):
            row = self.act(p, step)
            self.assertAlmostEqual(row["values"][0], 0.0005 * (step % 6 + 1))
            self.assertEqual(self.act(p, step), row)
        self.assertEqual(calls, [0, 6, 12])

    def test_low_assignment_confidence_can_be_reestimated(self):
        p = self.policy()
        p.active = p.skill.assignment = replace(
            p.active, confidence=0.45, target_xyz=SEATS["hex_m30"]
        )
        self.act(p, 0, (0.2, -0.12, 0.02))
        self.assertEqual(p.motion_guard_reason, "untrusted_target_reobserve")
        row = self.act(p, 1, (0.2, -0.12, 0.02))
        self.assertTrue(any(row["values"]))
        self.assertGreaterEqual(p.active.confidence, 0.5)

    def test_confirmed_source_rebinds_the_locked_sequence_leaf(self):
        p = self.policy()
        p.locked_primitives = True
        original = p.active
        p.skill = FixtureSequence([original], p.command, p.transform)
        p.skill.leaf = SimpleNamespace(stage="approach")
        p.current = merge(scene("nut_m30", (0.263, -0.12, 0.02)))
        source = p.transform[0] @ np.array([0.263, -0.12, 0.02]) + p.transform[1]
        p.recapture = {"reason": "pickup_jump_reobserve", "source": source}
        obs = packet(p.command, step=10)
        obs["proprio"]["gripper"] = 1.0
        changed = replace(original, source_xyz=(0.263, -0.12, 0.02))
        fresh = FixtureSequence([changed], p.command, p.transform)
        bad = FixtureSequence([original], p.command, p.transform)
        with patch(
            __package__ + ".locked_primitives.archived_localize",
            side_effect=[(bad, p.transform), (fresh, p.transform)],
        ) as locate:
            p._refresh_pickup(obs)
            self.assertIs(p.active, original)
            p._refresh_pickup(obs)
        self.assertEqual(locate.call_count, 2)
        self.assertIs(p.active, changed)
        self.assertIs(p.skill, fresh)
        self.assertTrue(p.archived)
