"""Regressions for two independent, image-grounded fixture motions."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .goal_assignment import SEATS, Assignment
from .locked_primitives import FixtureSequence, fixture_sequence


class LockedSequenceTests(unittest.TestCase):
    def test_independent_second_operation_starts_on_next_call(self):
        assignments = [
            Assignment(name, (0, 0, 0), seat, SEATS[seat], "inserted", 0.8, i)
            for i, (name, seat) in enumerate(
                (("nut_m30", "hex_m30"), ("bolt_m16x50", "bore_m16"))
            )
        ]
        target = np.zeros(6)
        transform = (np.eye(3), np.zeros(3))
        sequence = FixtureSequence(assignments, target, transform)
        sequence.retry = object()
        constructed = []

        def make_leaf(assignment, command, obs, _transform, protect):
            constructed.append((assignment, command.copy(), obs["step"], protect))
            return SimpleNamespace(
                done=True,
                failed=False,
                reason=None,
                grip=1.0,
                primitive=SimpleNamespace(command=command.copy()),
                act=lambda *_: obs["step"],
                sync_command=lambda _: None,
            )

        with patch(
            "evaluation.challengers.modular_scripted.locked_primitives.locked_skill",
            make_leaf,
        ):
            self.assertEqual(sequence.act({"step": 0}, {}, transform, 0), 0)
            self.assertFalse(sequence.done)
            sequence.sync_command(target + 0.01)
            self.assertEqual(sequence.act({"step": 8}, {}, transform, 0), 8)
        self.assertTrue(sequence.done)
        self.assertEqual(
            [(a.seat_name, s, p) for a, _, s, p in constructed],
            [("hex_m30", 0, False), ("bore_m16", 8, True)],
        )
        np.testing.assert_array_equal(constructed[1][1], target + 0.01)

    def test_single_instruction_does_not_start_fixture_sequence(self):
        self.assertIsNone(
            fixture_sequence(
                {"instruction": "Put the washer in the tray."},
                np.zeros(6),
                (np.eye(3), np.zeros(3)),
                {},
            )
        )


class LockedWaypointProgressTests(unittest.TestCase):
    def skill(self):
        from kinematics import HOME

        from .locked_primitives import LockedSkill
        from .servo import RetryBudget

        primitive = SimpleNamespace(stage="align", command=HOME.copy(), stage_step=0)
        response = {
            "type": "action_chunk",
            "actions": [{"type": "joint_delta", "values": [0.0] * 6, "gripper": 0.0}],
        }
        skill = LockedSkill(
            primitive, lambda obs: response, None, (np.eye(3), np.zeros(3)), "bore"
        )
        skill.first = False
        skill.bound = True
        skill.grip = 0.0
        skill.retry = RetryBudget()
        return skill, HOME

    def test_stagnation_recentres_once_preserves_grip_and_replay(self):
        skill, home = self.skill()
        obs = lambda step: {"step": step, "proprio": {"joint_pos": home.tolist()}}
        skill.act(obs(0), {}, None, 0)
        response = skill.act(obs(96), {}, None, 0)
        self.assertEqual(skill.act(obs(96), {}, None, 0), response)
        self.assertEqual(skill.retry.used, 1)
        self.assertTrue(all(row["gripper"] == 0.0 for row in response["actions"]))
        self.assertEqual(skill.primitive.stage_step, 100)
        skill.act(obs(192), {}, None, 0)
        self.assertTrue(skill.failed)
        self.assertEqual(skill.reason, "locked_waypoint_stalled:align")
        self.assertEqual(skill.retry.used, 1)

    def test_healthy_motion_and_short_final_alignment_continue(self):
        skill, home = self.skill()
        for step in (0, 24, 64, 96, 128, 192):
            joints = home.copy()
            joints[1] += step * 0.0003
            self.assertIsNone(
                skill._stalled_motion(
                    {"step": step, "proprio": {"joint_pos": joints}}, 0
                )
            )
        self.assertEqual(skill.retry.used, 0)
        self.assertFalse(skill.failed)

    def test_completed_assignment_is_skipped_before_relocalizing(self):
        from kinematics import TABLE_Z

        from .goal_assignment import Assignment

        completed = Assignment(
            "bolt_m16x50", (0, 0, 0), "bore_m16", SEATS["bore_m16"], "inserted", 0.9, 0
        )
        seats = {
            "hole_xy": np.array(SEATS["bore_m16"][:2]),
            "pocket_xy": np.array(SEATS["hex_m30"][:2]),
            "top_z": TABLE_Z + 0.115,
        }
        with (
            patch("fixture.perception.fixture_targets", return_value=seats),
            patch(
                "fixture.perception.locate_part",
                return_value={"xy": np.array([0.3, 0.2])},
            ) as locate,
        ):
            result = fixture_sequence(
                {
                    "instruction": "Insert the smaller bolt in its hole, then seat the nut in its hex pocket."
                },
                np.zeros(6),
                (np.eye(3), np.array([0, 0, TABLE_Z])),
                {},
                completed=(completed,),
            )
        self.assertIsNotNone(result)
        self.assertEqual([a.source_class for a in result.assignments], ["nut_m30"])
        self.assertEqual(locate.call_args.args[1], "nut")
        self.assertEqual(locate.call_count, 1)
