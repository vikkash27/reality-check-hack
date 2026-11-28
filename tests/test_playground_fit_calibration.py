"""Regression checks for phase weighting and train-only model selection."""

import unittest

try:
    import numpy as np
except ImportError:
    np = None

from training.playground_fit_calibration import (
    fit_matrices,
    movement_mask,
    partition,
    phase_metrics,
    training_weights,
)


@unittest.skipIf(np is None, "requires training NumPy")
class CalibratedReadout(unittest.TestCase):
    def test_dynamic_rows_and_phase_average(self):
        action = np.zeros((16, 7), dtype=np.float32)
        action[0, 6] = 1.0
        data = {"state": np.zeros(7), "action": action}
        w = {"file": "a", "parent": "p", "source": "real_proxy", "task": "bolt"}
        self.assertEqual(movement_mask(action, 0).sum(), 1)
        metric = phase_metrics([w], {"a": data}, [np.zeros_like(action)])["all"]
        self.assertAlmostEqual(metric["balanced"]["gripper_mae"], 0.5)
        self.assertAlmostEqual(metric["all_steps"]["gripper_mae"], 1 / 16)
        (weights,) = training_weights([w], {"a": data})
        self.assertAlmostEqual(weights[0], 0.5)
        self.assertAlmostEqual(sum(weights[1:]), 0.5)

    def test_ridge_recovers_linear_euler_correction(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is in the model environment")
        rng = torch.Generator().manual_seed(3)
        x = torch.randn(4, 16, 12, generator=rng)
        true_velocity = x @ torch.randn(12, 7, generator=rng)
        (solution,) = fit_matrices(x, true_velocity, torch.ones(4, 16), [1.0e-7])
        self.assertLess(float((x @ solution - true_velocity).abs().max()), 1.0e-5)

    def test_parent_folds_never_split_variants(self):
        rows = [{"source": "sim", "task": "bolt", "parent": str(i)} for i in (0, 0, 1, 1, 2, 2)]
        folds = partition(rows)
        self.assertEqual(set(folds), {0, 1, 2})
        self.assertEqual(folds[::2], folds[1::2])
