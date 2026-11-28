import unittest

import numpy as np

from .adapter import legal_prefix, normalized_state, normalized_targets


class AdapterTests(unittest.TestCase):
    def test_command_delta_and_absolute_gripper_roundtrip(self):
        actions = np.array(
            [
                [0.01, -0.02, 0.03, -0.04, 0.05, -0.05, 0.8],
                [-0.01, 0, 0.01, 0.02, 0.03, 0, 0.2],
            ],
            np.float32,
        )
        target, mask = normalized_targets(actions)
        np.testing.assert_allclose(legal_prefix(target[0], 2), actions, atol=1e-7)
        self.assertEqual(int(mask.sum()), 14)
        self.assertFalse(mask[0, 2:].any())
        self.assertFalse(mask[0, :, :][..., 7:].any())
        self.assertEqual(normalized_state([0, 0, 0, 0, 0, 0, 1])[0, 0, 6], 1)

    def test_invalid_units_and_ranges_fail(self):
        for values in (
            [0.051, 0, 0, 0, 0, 0, 0.5],
            [0, 0, 0, 0, 0, 0, 1.1],
            [float("nan"), 0, 0, 0, 0, 0, 0.5],
        ):
            with self.assertRaises(ValueError):
                normalized_targets([values])
        with self.assertRaises(ValueError):
            legal_prefix(np.zeros((40, 132)), 17)
