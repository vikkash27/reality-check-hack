import json
import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.environ["PC_TEACHER"])
from kinematics import HOME, TABLE_Z

from .compare import HERE, read_case, summarize
from .participant import PickupAndTransport


class FakePickup:
    def __init__(self):
        self.calls = []
        self.grip = 0.05

    def act(self, packet):
        self.calls.append(packet["step"])
        return {
            "type": "action_chunk",
            "actions": [
                {"type": "joint_delta", "values": [0.003] * 6, "gripper": self.grip}
            ]
            * 4,
        }


def observation(step=0, z=0.17, opening=0.5):
    return {
        "episode_id": "case",
        "step": step,
        "images": {"right": "x"},
        "goal": {"right": "x", "wrist": "y"},
        "proprio": {"ee_pos": [0.65, -0.22, TABLE_Z + z], "gripper": opening},
    }


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.model = FakePickup()
        self.policy = PickupAndTransport()
        self.policy.configure(self.model, np.zeros(6))
        for f, value in (
            ("decode", None),
            ("detect_tray", (np.array([0.7, 0.1]), 0.0)),
        ):
            p = patch(
                f"evaluation.challengers.act_bolt.participant.{f}", return_value=value
            )
            p.start()
            self.addCleanup(p.stop)

    def test_discrete_handoff_and_actual_target(self):
        target = HOME.copy()
        for step in (0, 4, 8):
            action = self.policy.act(observation(step))
            for cmd in action["actions"]:
                np.testing.assert_allclose(cmd["values"], [0.003] * 6, atol=1e-14)
                target += cmd["values"]
        before = target.copy()
        returned = self.policy.act(observation(12, z=0.22))
        self.assertEqual(self.model.calls, [0, 4, 8])
        self.assertEqual(self.policy.diagnostics()["stage"], "transport_high")
        for cmd in returned["actions"]:
            target += cmd["values"]
        self.assertFalse(np.array_equal(target, before))
        np.testing.assert_allclose(self.policy.target, target, atol=1e-14)
        np.testing.assert_allclose(self.policy.executor.command, target, atol=1e-14)

    def test_opening_rejects_empty_grasp(self):
        for step in (0, 4, 8, 12, 16):
            self.policy.act(
                observation(step, z=0.23 if step >= 12 else 0.17, opening=0.02)
            )
        self.assertIsNone(self.policy.executor)

    def test_matching_partial_close_is_not_obstruction(self):
        self.model.grip = 0.19
        for step in (0, 4, 8, 12, 16):
            self.policy.act(
                observation(step, z=0.23 if step >= 12 else 0.17, opening=0.184)
            )
        self.assertIsNone(self.policy.executor)

    def test_open_command_resets_close_reference(self):
        for step in (0, 4, 8):
            self.policy.act(observation(step))
        self.model.grip = 1
        self.policy.act(observation(12))
        self.policy.act(observation(16, z=0.23))
        self.assertIsNone(self.policy.executor)

    def test_duplicate_out_of_order_and_new_episode(self):
        first = self.policy.act(observation())
        target = self.policy.target.copy()
        duplicate = self.policy.act(observation())
        duplicate["actions"][0]["values"][0] = 1
        self.assertEqual(self.policy.act(observation()), first)
        np.testing.assert_array_equal(self.policy.target, target)
        with self.assertRaisesRegex(ValueError, "prefix"):
            self.policy.act(observation(7))
        self.policy.act(dict(observation(), episode_id="next"))
        self.assertEqual(self.model.calls, [0, 0])
        np.testing.assert_array_equal(self.policy.target, target)

    def test_snapshot_fails_without_local_weights(self):
        import tempfile

        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(os.environ, {"RC_WEIGHTS_DIR": d}),
        ):
            # Test only in the learner runtime when explicitly supplied.
            try:
                from training.act_bolt.participant import Participant
            except ImportError:
                self.skipTest(
                    "Learning runtime is exercised separately by snapshot selftest"
                )
            with self.assertRaises(FileNotFoundError):
                Participant().load()

    def test_frozen_champion_hashes_and_panel(self):
        cases = json.loads((HERE / "panel.json").read_text())["cases"]
        self.assertEqual(len({c["seed"] for c in cases}), 16)
        rows = [
            read_case(HERE / "evidence/champion", arm="champion", **case)
            for case in cases
        ]
        summ = summarize(rows)
        self.assertEqual(
            (
                summ["complete"],
                summ["stops"],
                summ["first_events"]["two_pad_lift_55mm"],
            ),
            (14, 1, 16),
        )

    def test_recorded_control_transports_after_bilateral_lift(self):
        paths = list((HERE / "evidence/recorded").glob("*-recorded.json"))
        self.assertEqual(len(paths), 3)
        for p in paths:
            r = json.loads(p.read_text())
            e = r["events"]
            self.assertLessEqual(e["two_pad_lift_10mm"], e["handoff"])
            self.assertLess(e["handoff"], e["rest_placement"])
            self.assertTrue(r["success"])
            self.assertEqual(r["max_controller_target_error_rad"], 0.0)
