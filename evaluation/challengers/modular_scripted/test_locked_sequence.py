"""Regressions for two independent, image-grounded fixture motions."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .goal_assignment import Assignment, SEATS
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
                done=True, failed=False, reason=None, grip=1.0,
                primitive=SimpleNamespace(command=command.copy()), act=lambda *_: obs["step"],
                sync_command=lambda _: None,
            )

        with patch("evaluation.challengers.modular_scripted.locked_primitives.locked_skill", make_leaf):
            self.assertEqual(sequence.act({"step": 0}, {}, transform, 0), 0)
            self.assertFalse(sequence.done)
            sequence.sync_command(target + 0.01)
            self.assertEqual(sequence.act({"step": 8}, {}, transform, 0), 8)
        self.assertTrue(sequence.done)
        self.assertEqual([(a.seat_name, s, p) for a, _, s, p in constructed],
                         [("hex_m30", 0, False), ("bore_m16", 8, True)])
        np.testing.assert_array_equal(constructed[1][1], target + 0.01)

    def test_single_instruction_does_not_start_fixture_sequence(self):
        self.assertIsNone(fixture_sequence(
            {"instruction": "Put the washer in the tray."}, np.zeros(6),
            (np.eye(3), np.zeros(3)), {},
        ))
