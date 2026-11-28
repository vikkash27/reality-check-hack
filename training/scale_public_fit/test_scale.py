import unittest

import numpy as np

from training.scale_public_fit.model import context, patches
from training.scale_public_fit.participant import commands


class ScaleTests(unittest.TestCase):
    def test_kernel_channel_and_spatial_order(self):
        frame = np.arange(6 * 24 * 40 * 3, dtype=np.uint8).reshape(1, 6, 24, 40, 3)
        np.testing.assert_equal(
            patches(frame)[0, 2, 3, 4].reshape(3, 4, 4),
            frame[0, 2, 12:16, 16:20].transpose(2, 0, 1),
        )

    def test_full_chunk_authority_and_shadow(self):
        base = np.tile([0.01] * 6 + [1.0], (16, 1))
        student = np.tile([-0.02] * 6 + [0.0], (6, 1))
        np.testing.assert_equal(commands(base, student, "shadow", 0.4), base)
        np.testing.assert_allclose(
            commands(base, student, "flux", 0.4), 0.8 * base + 0.2 * student[0]
        )
        np.testing.assert_allclose(commands(base, student, "zero", 0.4)[:, 6], 0.88)
        np.testing.assert_equal(commands(base, student, "standalone", 0.4), student)

    def test_context_is_public(self):
        self.assertEqual(context(np.zeros((2, 7)), [0, 6], [1, 2]).shape, (2, 24))
