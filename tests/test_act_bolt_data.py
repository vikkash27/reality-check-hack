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


class ReleaseTests(unittest.TestCase):
    def test_content_address_and_disjoint_parents(self):
        import hashlib
        import json
        from pathlib import Path

        manifest = (
            Path(__file__).resolve().parents[1]
            / "data_pipeline/act_bolt/evidence/manifest.json"
        )
        content = manifest.read_bytes()
        self.assertEqual(
            hashlib.sha256(content).hexdigest(),
            "328b1e53fc911c77afd38cdc4b3d067e8ea899b7f8ef49f7e287db4f2b49d4f3",
        )
        release = json.loads(content)
        parents = release["parents"]
        for key in ("parent", "seed", "initial_hash", "trajectory_sha256"):
            self.assertEqual(len({ep[key] for ep in parents}), 105)
        self.assertEqual(
            {k: len(v) for k, v in release["splits"].items()},
            {"train": 101, "validation": 4},
        )
        self.assertEqual(
            release["cross_split_identical_jpeg_counts"], {"current": 0, "goal": 0}
        )
        self.assertEqual(
            release["files"]["lerobot/train/meta/stats.json"],
            release["files"]["lerobot/validation/meta/stats.json"],
        )
        for ep in parents:
            self.assertIn(ep["seed"], release["splits"][ep["split"]])
            self.assertEqual(release["files"][ep["raw"]], ep["raw_sha256"])
