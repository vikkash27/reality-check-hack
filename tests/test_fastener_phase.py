"""Protect the specialist's public input boundary and absolute-gripper decoder."""

import unittest

try:
    import torch
    from training.fastener_phase.fit import fit, unpack
    from training.fastener_phase.policy import FastenerPolicy, features
    from training.fastener_phase.prepare import TRAIN, VALID
    from training.fastener_phase.summarize import divergence
    import numpy as np
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None, "requires the learning environment")
class SpecialistChecks(unittest.TestCase):
    def test_excludes_seed_and_teacher_phase_from_served_state(self):
        self.assertFalse(set(TRAIN) & set(VALID))
        public = {"step": 9, "proprio": {"joint_pos": [0.1] * 6, "gripper": 0.85}}
        self.assertTrue(
            torch.equal(
                features(None, public),
                features(None, dict(public, seed=5, phase="lift")),
            )
        )
        self.assertEqual(len(features(None, public)), 8)

    def test_training_and_reload_preserve_distinct_short_commands(self):
        torch.set_num_threads(1)
        rows = [
            {"phase": "approach", "target": np.array([[0.025] * 6 + [1.0]] * 6)},
            {"phase": "lift", "target": np.array([[-0.01] * 6 + [0.0]] * 2)},
        ]
        xs = [torch.zeros(8), torch.ones(8)]
        export, info = fit(rows, xs)
        self.assertGreater(info["trainable"], 0)
        restored = FastenerPolicy()
        restored.restore(export)
        for row, x in zip(rows, xs, strict=True):
            np.testing.assert_array_equal(unpack(restored.decode(x)), row["target"])

    def test_first_physical_difference_is_separate_from_command_difference(self):
        base = {
            "applied": [0.0] * 7,
            "target": [0.0] * 6,
            "joint": [0.0] * 6,
            "part_xyz": [0.0] * 3,
        }
        metrics = divergence(
            [base, base],
            [
                dict(base, applied=[0.01] * 6 + [1.0]),
                dict(base, part_xyz=[0.003, 0.0, 0.0]),
            ],
        )
        self.assertEqual(metrics["first_applied_delta_difference_gt_0p0001_rad"], 0)
        self.assertEqual(metrics["first_part_difference_gt_2mm"], 1)
        self.assertIsNone(metrics["first_measured_joint_difference_gt_0p01_rad"])
