import unittest
from unittest.mock import Mock

import numpy as np

from .bounded_policy import BoundedPolicy, ordinary_request, reachable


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

    def test_abstention_by_fallback_moves_to_a_new_view(self):
        self.policy._archive_action = Mock(return_value=None)
        self.policy._archive_unresolved = Mock(return_value=True)
        self.policy._fallback(self.obs, "localization_budget")
        self.assertEqual(self.policy.route, "learned")
        self.assertEqual(self.policy.last_phase, "search")
        self.policy._view_motion.assert_called_once_with(self.obs)
