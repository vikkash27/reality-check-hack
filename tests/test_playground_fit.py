"""Cheap checks for the split, masking and held-out metric boundaries."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
except ImportError:
    np = None

from training.playground_fit import aggregate, train_bounds
from training.playground_fit_data import HORIZON, check_groups, pick_starts, sim_windows


class ParentSplits(unittest.TestCase):
    def test_different_variants_share_one_parent(self):
        with self.assertRaisesRegex(ValueError, "leaked parent"):
            check_groups([{"parent": "same", "split": "train", "variant": "clean"},
                          {"parent": "same", "split": "validation", "variant": "retry"}])


@unittest.skipIf(np is None, "numpy is part of the training environment")
class FitBoundaries(unittest.TestCase):
    def test_no_window_crosses_an_injected_row_or_lacks_final_observation(self):
        valid = [True] * 48
        valid[19] = False
        starts = pick_starts(valid, 100)
        self.assertTrue(starts)
        self.assertTrue(all(valid[i:i+HORIZON] == [True]*HORIZON and i+HORIZON < len(valid) for i in starts))

    def test_failed_episode_never_reads_images_or_imitation_labels(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            path = output / "failed"
            path.mkdir()
            (path / "episode.json").write_text(json.dumps({"outcome": {"success": False}}))
            self.assertEqual(sim_windows([output], output)[0], [])

    def test_forged_admission_flags_cannot_include_intervention_or_prefix(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "injected"
            path.mkdir()
            (path / "episode.json").write_text(json.dumps({
                "outcome": {"success": True, "score": 12}, "reproduced": True, "split": "train",
                "replay": {"success": True, "hashes_match": True}, "generator_sha256": "fake"
            }))
            rows = [{"step": n, "imitation_ok": True, "injected": n % 2 == 0,
                     "segment": "clean" if n % 2 == 0 else "prefix"} for n in range(2 * HORIZON)]
            (path / "steps.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
            self.assertEqual(sim_windows([root], root)[0], [])

    def test_validation_outlier_excluded_from_normalization(self):
        a = {"state": np.zeros(7), "action": np.zeros((HORIZON, 7))}
        b = {"state": np.ones(7), "action": np.ones((HORIZON, 7))}
        bounds = train_bounds([{"split": "train", "file": "a"}, {"split": "validation", "file": "b"}],
                              {"a": a, "b": b})
        self.assertEqual(bounds["action_normalization"]["q99"], [0.0]*7)

    def test_validation_means_weight_each_parent_equally(self):
        def record(parent, error):
            return {"parent": parent, "source": "sim", "task": "tray", "variant": "clean",
                    "joint_mae_rad": error, "gripper_mae": error, "joint_over_limit_fraction": 0.,
                    "grip_out_of_range_fraction": 0.}
        values = aggregate([record("one", 0.), record("one", 0.), record("two", 1.)])
        self.assertEqual(values["all"]["gripper_mae"], 0.5)


if __name__ == "__main__":
    unittest.main()
