import importlib.util
import unittest

HAS_DEPS = all(importlib.util.find_spec(m) for m in ("numpy", "PIL"))


@unittest.skipUnless(HAS_DEPS, "Transfer capture requires the practice engine's NumPy and Pillow")
class TransferTeacherTests(unittest.TestCase):
    def test_applied_command_uses_target_history_and_absolute_opening(self):
        import numpy as np

        from data_pipeline.transfer_teacher.capture import applied

        prev = np.arange(6) * 0.1
        actual = applied(prev, prev + 0.012, 0.75)
        np.testing.assert_allclose(actual, [0.012] * 6 + [0.75])
        for after, grip in [(prev + 0.051, 0.5), (prev, float("nan")), (prev, 1.1)]:
            with self.assertRaises(ValueError):
                applied(prev, after, grip)

    def test_samples_include_lead_in_to_contacts_and_full_future(self):
        from data_pipeline.transfer_teacher.capture import phase_frames

        phases = ["item0.approach"] * 21 + ["item0.close"] * 16 + ["item0.lift"] * 28
        starts = phase_frames(phases)
        self.assertEqual(starts, sorted(set(starts)))
        self.assertIn(0, starts)
        self.assertIn(13, starts)
        self.assertIn(21, starts)
        self.assertTrue(all(t + 16 <= len(phases) for t in starts))

    def test_group_split_rejects_withheld_shapes_families_scenes_and_parents(self):
        from data_pipeline.transfer_teacher.freeze import validate_groups

        train = {
            "catalog_split": "development",
            "split": "train",
            "parent": "a",
            "family": "drop",
            "object_id": "block",
            "scene_group": "a0",
        }
        valid = {
            "catalog_split": "validation",
            "split": "validation",
            "parent": "b",
            "family": "capture",
            "object_id": "sphere",
            "scene_group": "b0",
        }
        validate_groups([train, valid])
        for key in ("family", "object_id", "scene_group", "parent"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_groups([train, dict(valid, **{key: train[key]})])
        with self.assertRaises(ValueError):
            validate_groups([dict(train, catalog_split="final")])

    def test_replay_mismatch_aborts_before_writing_a_window(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace

        import numpy as np

        from data_pipeline.transfer_teacher.capture import replay

        zeros = np.zeros(6)
        d = SimpleNamespace(qpos=zeros, qvel=zeros, ctrl=zeros)
        imgs = {cam: np.zeros((108, 192, 3), dtype=np.uint8) for cam in ("wrist", "left", "right")}
        world = SimpleNamespace(
            data=d,
            target=zeros,
            reset=lambda: None,
            observe=lambda: {"instruction": "Place the block.", "images": imgs, "goal": imgs},
        )
        trace = {"phase": ["item0.close"] * 16, "command": np.zeros((16, 7)), "state_hash": ["wrong"] * 17}
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "diverged"):
            replay(world, trace, Path(tmp), {"parent": "x"})
