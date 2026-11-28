"""Tail padding must be absent from both objective heads, including their gradients."""
import unittest

import numpy as np
import torch

from .fit import NAMES, label_bins, per_window_loss


class SupervisionTests(unittest.TestCase):
    def test_padding_is_ignored(self):
        model_values = torch.full((2, 6, 7), .4, requires_grad=True)
        truth = torch.full((2, 6, 7), .2)
        mask = torch.tensor([[1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0]], dtype=torch.bool)
        loss = per_window_loss(model_values, truth, mask)[0].mean()
        loss.backward()
        self.assertEqual(float(model_values.grad[~mask].abs().sum()), 0.)
        for column in range(7):
            self.assertGreater(float(model_values.grad[..., column][mask].abs().sum()), 0.)
        truth[~mask] = .9
        torch.testing.assert_close(loss, per_window_loss(model_values, truth, mask)[0].mean())

    def test_closed_release_phase_is_not_an_opening(self):
        actions = np.zeros((3, 6, 7), dtype=np.float32)
        actions[2, :, 6] = 1
        labels = label_bins(actions, np.ones((3, 6), dtype=bool), np.array([0,6,12]), 18,
                            ["close","release","release"])
        self.assertEqual([NAMES[i] for i in labels], ["closing", "late_closed", "opening"])


if __name__ == "__main__":
    unittest.main()
