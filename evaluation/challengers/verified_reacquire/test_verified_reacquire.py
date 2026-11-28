"""Focused state-machine checks. Put the runnable source export on PYTHONPATH."""

import unittest
from unittest.mock import Mock

import numpy as np

from verified_reacquire import SourcePatch, VerifyLift


class CompletingLift:
    def advance(self, obs):
        self.stage = self.native_stage
        return "last lift chunk"


class Lift(VerifyLift, CompletingLift):
    def __init__(self, native_stage="transfer"):
        self.stage = "lift"
        self.native_stage = native_stage
        self.source = Mock()
        self.source.measure.return_value = (0.91, 0.01)
        self.refined = True
        self.contact_z = 0.0
        self.verified_retries = self.retries = 0
        self.verification = []

    def observe(self, grip=0.073, rise=0.15):
        return self.advance(
            {
                "step": 348,
                "images": {"right": "current"},
                "proprio": {"gripper": grip, "ee_pos": [0.6, -0.4, rise]},
            }
        )


class LiftTests(unittest.TestCase):
    def test_second_attempt_only_after_empty_lift_and_positive_source(self):
        skill = Lift()
        self.assertEqual(skill.observe(), "last lift chunk")
        self.assertEqual(skill.stage, "retry")
        self.assertEqual(skill.verified_retries, 1)
        skill.stage = "lift"
        skill.observe()
        self.assertEqual(skill.stage, "recovery_hold")
        for action in skill.observe()["actions"]:
            self.assertEqual(action["values"], [0.0] * 6)
            self.assertEqual(action["gripper"], 0.0)

    def test_ambiguous_source_abstains_but_preserves_native_wrist_retry(self):
        for original, expected in [("transfer", "recovery_hold"), ("retry", "retry")]:
            skill = Lift(original)
            skill.source.measure.return_value = (0.2, 0.2)
            skill.observe()
            self.assertEqual(skill.stage, expected)
            self.assertEqual(skill.verified_retries, 0)

    def test_occupied_or_insufficient_lift_keeps_original_chunk(self):
        for grip, rise in [(0.26, 0.15), (0.07, 0.02)]:
            skill = Lift()
            skill.observe(grip, rise)
            self.assertEqual(skill.stage, "transfer")
        skill = Lift()
        skill.source.measure.return_value = (0.0, 0.95)
        skill.observe()
        self.assertEqual(skill.stage, "transfer")

    def test_destination_cannot_become_reacquisition_source(self):
        self.assertIsNone(
            SourcePatch.capture({}, np.array([0.7, -0.3]), np.array([0.7, -0.29]))
        )


if __name__ == "__main__":
    unittest.main()
