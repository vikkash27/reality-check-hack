import hashlib
import json
from importlib.util import find_spec
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training.modal_pilot import PINNED_DATASET_REPO, PINNED_DATASET_SHA
from training.pilot_window import CAMERA_KEYS, export_pilot_window


@unittest.skipUnless(find_spec("numpy"), "requires NumPy from the policy runtime")
class PilotWindowTests(unittest.TestCase):
    def test_exports_runnable_arrays_with_train_only_quantiles(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "audit_report.json").write_text(json.dumps({
                "dataset": {"repo": PINNED_DATASET_REPO, "resolved_revision": PINNED_DATASET_SHA, "fps": 20},
            }))
            (root / "episode_manifest.json").write_text(json.dumps([{
                "episode_index": 2, "split": "train", "source_path": "demo", "source_sha": "test",
                "lineage": {"parent": None},
            }]))
            state = np.zeros((18, 7), dtype=np.float32)
            state[:16, :6] = 1
            state[16:, :6] = 99
            action = np.zeros_like(state)
            action[:16, 0] = 0.01
            action[16:, 0] = 99
            np.savez(
                root / "labels.npz", usable=np.array([True] * 17 + [False]),
                split=np.array([0] * 16 + [1, 0]),
            )
            frames = np.zeros((17, 3, 360, 640), dtype=np.uint8)
            dataset = SimpleNamespace(
                starts=[0], episode=[2], frame=[13], fps=20, state=state, action=action,
                window=lambda pos, seed: {
                    "state": SimpleNamespace(numpy=lambda: state[pos]),
                    "action": SimpleNamespace(numpy=lambda: action[pos:pos + 16]),
                    **{camera: SimpleNamespace(numpy=lambda: frames) for camera in CAMERA_KEYS},
                    "task": "Move the bolt.", "window_seed": seed,
                },
            )
            output = root / "result"
            with patch("training.pilot_window.build_ur12e_dataset", return_value=dataset):
                export_pilot_window(root, root, output)
                with self.assertRaises(FileExistsError):
                    export_pilot_window(root, root, output)

            provenance = json.loads((output / "provenance.json").read_text())
            self.assertEqual(provenance["normalization"]["n_frames"], 16)
            self.assertEqual(provenance["frame_index"], 13)
            self.assertEqual(provenance["last_rgb_frame_index"], 29)
            self.assertEqual(provenance["camera_keys"], list(CAMERA_KEYS))
            payload = output / "window.npz"
            self.assertEqual(hashlib.sha256(payload.read_bytes()).hexdigest(), provenance["npz_sha256"])
            with np.load(payload, allow_pickle=False) as batch:
                self.assertEqual(batch["task"].tolist(), ["Move the bolt."])
                np.testing.assert_array_equal(batch["state_q99"], state[0])
                np.testing.assert_array_equal(batch["action_q99"], action[0])
                self.assertEqual(batch["images.wrist"].shape, (1, 17, 3, 360, 640))
                self.assertEqual(batch["action"].shape, (1, 16, 7))
                self.assertEqual(batch["window_seed"].tolist(), [2576136978528537427])


if __name__ == "__main__":
    unittest.main()
