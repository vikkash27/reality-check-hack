"""Regress the action convention and decision-boundary eligibility."""

import unittest

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "requires numpy")
class ExportTests(unittest.TestCase):
    def test_applied_targets_and_absolute_grip(self):
        from data_pipeline.act_bolt.raw import validate_trajectory

        targets = np.arange(24).reshape(4, 6) * 0.001
        requested = np.zeros((3, 7))
        requested[:, 6] = [0.75, 0.25, 0]
        applied = np.column_stack((np.diff(targets, axis=0), requested[:, 6]))
        journal = {
            "state": np.zeros((3, 7)),
            "target": targets,
            "requested": requested,
            "action": applied,
        }
        state, actions = validate_trajectory(journal, 3)
        self.assertEqual(state.dtype, np.float32)
        np.testing.assert_array_equal(actions, applied.astype(np.float32))
        journal["action"][1, 6] = -0.5
        with self.assertRaisesRegex(ValueError, "Gripper range"):
            validate_trajectory(journal, 3)
        journal["action"][1, 6] = 0.25
        journal["action"][1, 0] = 0
        with self.assertRaises(AssertionError):
            validate_trajectory(journal, 3)

    def test_contiguous_windows_at_fresh_starts_only(self):
        from data_pipeline.act_bolt.raw import starts

        calls = np.array([0, 4, 10, 14])
        np.testing.assert_array_equal(starts(calls, 18, 8), [0, 4, 10])
