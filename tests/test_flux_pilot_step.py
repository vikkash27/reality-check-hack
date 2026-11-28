"""UR12e training-boundary regressions. Heavy dependencies are optional locally."""
from dataclasses import replace
import importlib.util
from pathlib import Path
import tempfile
import unittest

from training import flux_pilot_step as pilot


@unittest.skipUnless(importlib.util.find_spec("flux_action") and importlib.util.find_spec("torch"),
                     "requires pinned upstream FLUX and torch")
class PilotTrainingTest(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import torch

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "text_encoder").mkdir()
        (self.root / "video_vae.safetensors").touch()
        (self.root / "flux-3-action-base.safetensors").touch()
        self.path = self.root / "window.npz"
        self.data = {key: np.zeros((1, 17, 3, 20, 30), dtype=np.uint8) for key in pilot.CAMERAS}
        self.data.update(state=np.zeros((1, 7), dtype=np.float32),
                         action=np.zeros((1, 16, 7), dtype=np.float32),
                         task=np.array(["place the bolt"]), window_seed=np.array([17]))
        for stream in ("state", "action"):
            self.data[f"{stream}_q01"] = np.zeros(7)
            self.data[f"{stream}_q99"] = np.ones(7)
        self.data["action"][0, 0, 6] = 0.73
        np.savez(self.path, **self.data)
        torch.manual_seed(42)

    def test_horizon_and_one_native_backward_then_reload(self):
        import torch
        from flux_action.models.text_encoder import MockTextEncoder
        from flux_action.policy import FluxActionPolicy

        class CountingFrameEncoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.clips = []

            def encode_task(self, video):
                self.clips.append(video.shape[2])
                b, _, t, h, w = video.shape
                return video.new_zeros(b, 96, t, h // 32, w // 32)

            def encode_frame(self, frame):
                return self.encode_task(frame[:, :, None])

        batch, bounds = pilot._load_transition(self.path)
        self.assertEqual(batch["action"].shape, (1, 1, 7))
        self.assertAlmostEqual(batch["action"][0, 0, 6].item(), 0.73, places=5)
        cfg = pilot._configure(self.root, bounds, 42)
        tiny = replace(cfg, trunk_weights=None, torch_dtype="float32", dit_config={
            "hidden_size": 32, "num_heads": 1, "depth": 1, "depth_single_blocks": 1,
            "axes_dim": [8, 8, 8, 8], "context_in_dim": 32,
        })
        encoder = CountingFrameEncoder()
        policy = FluxActionPolicy(tiny, video_vae=encoder, text_encoder=MockTextEncoder(32))
        stats = pilot._train_projection(policy, batch, lambda _, operation: operation())
        self.assertEqual(encoder.clips, [1, 1])
        self.assertEqual([k for k, p in policy.named_parameters() if p.requires_grad], [pilot.PROJECTION])
        self.assertGreater(stats["gradient_l2"], 0)
        self.assertGreater(stats["parameter_change_l2"], 0)
        pilot._write_and_reload_projection(policy, self.root / "overlay.safetensors")
        observation = {key: batch[key][:, 0] for key in pilot.CAMERAS}
        observation.update(state=batch["state"][:, 0], task=batch["task"])
        prediction = policy.predict_action_chunk(observation)
        self.assertEqual(prediction.shape, (1, 1, 7))
        self.assertTrue(torch.isfinite(prediction).all())

    def test_invalid_proxy_rejected_before_upstream(self):
        import numpy as np

        self.data["action"][0, -1, 0] = 1.25
        np.savez(self.path, **self.data)
        with self.assertRaisesRegex(ValueError, "bounded joint increments"):
            pilot._load_transition(self.path)
