import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from training.flux_goals import CAMERAS, GOALS, GoalWindows, build, eligible_starts

HAS_ARRAYS = all(importlib.util.find_spec(m) is not None for m in ("numpy", "PIL"))
HAS_TORCH = importlib.util.find_spec("torch") is not None


class GoalViewTests(unittest.TestCase):
    @unittest.skipUnless(HAS_ARRAYS, "requires numpy")
    def test_eligible_starts_include_terminal_window_and_exclude_injected_rows(self):
        self.assertEqual(eligible_starts([True] * 16), [0])
        self.assertEqual(eligible_starts([True] * 15 + [False] + [True] * 17), [16, 17])

    def test_held_out_seed_is_excluded_before_reading_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "raw" / "reserved"
            folder.mkdir(parents=True)
            (folder / "episode.json").write_text(json.dumps({"task_id": "bolt_to_tray", "seed": 30001}))
            with self.assertRaisesRegex(ValueError, "No replayed eligible"):
                build([folder.parent], root / "out")
            self.assertFalse((root / "out").exists())

    @unittest.skipUnless(HAS_ARRAYS and HAS_TORCH, "requires numpy, pillow and torch")
    def test_six_camera_temporal_pairing_and_applied_targets(self):
        from PIL import Image
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "raw/episode"
            (folder / "goal").mkdir(parents=True)
            for cam, offset in zip(("wrist", "left", "right"), (0, 20, 40)):
                (folder / "images" / cam).mkdir(parents=True)
                Image.new("RGB", (640, 360), (200 + offset, 0, 0)).save(folder / f"goal/{cam}.jpg")
                for t in range(18):
                    Image.new("RGB", (640, 360), (offset + 3*t, 0, 0)).save(folder / f"images/{cam}/{t:04d}.jpg")
            ep = {"task_id": "bolt_to_tray", "seed": 10004, "parent_id": "bolt_to_tray:10004", "split": "train",
                  "instruction": "Put the bolt in the tray.", "variant": "delayed_close",
                  "outcome": {"success": True, "score": 90.0}, "reproduced": True,
                  "replay": {"steps": 17, "success": True, "hashes_match": True}}
            (folder / "episode.json").write_text(json.dumps(ep))
            rows = [dict(step=i, applied=1, action=[i/1000] * 6 + [0.75], proposed_action=[0.] * 7,
                         proprio=dict(joint_pos=[float(i)]*6, gripper=0.5), injected=(i == 0),
                         imitation_ok=(i != 0), segment="intervention" if i == 0 else "recovery") for i in range(17)]
            (folder / "steps.jsonl").write_text("\n".join(map(json.dumps, rows)))
            build([folder.parent], root / "out")
            ds = GoalWindows(root / "out", "train")
            self.assertEqual(len(ds), 1)
            self.assertEqual(len(GoalWindows(root / "out", "validation")), 0)
            batch = ds[0]
            self.assertEqual(batch["task"], [ep["instruction"]])
            self.assertEqual(tuple(batch["action"].shape), (1, 16, 7))
            self.assertTrue(batch["eligible"].all())
            self.assertEqual(batch["state"][0, 0, 0].item(), 1.)
            self.assertAlmostEqual(batch["action"][0, 0, 0].item(), .001)
            self.assertAlmostEqual(batch["action"][0, -1, 0].item(), .016)
            for current, goal in zip(CAMERAS, GOALS):
                self.assertEqual(tuple(batch[current].shape), (1, 17, 3, 108, 192))
                self.assertEqual(batch[goal].shape, batch[current].shape)
                self.assertFalse(torch.equal(batch[current][:, 0], batch[current][:, -1]))
                self.assertTrue(torch.equal(batch[goal][:, 0], batch[goal][:, -1]))
                self.assertFalse(torch.equal(batch[current], batch[goal]))


if __name__ == "__main__":
    unittest.main()
