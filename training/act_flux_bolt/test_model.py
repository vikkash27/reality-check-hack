"""Run against staged pinned source using the baseline's LeRobot environment."""

import unittest

import torch

from .model import Inputs, build


class EncoderSwapTests(unittest.TestCase):
    def test_spatial_layout_and_roles(self):
        inputs = Inputs(
            {
                key: [float("std" in key)] * 7
                for key in ("state_mean", "state_std", "action_mean", "action_std")
            },
            "cpu",
        )
        x = torch.randn(2, 3, 96, 5, 6)
        b = inputs.batch(x, torch.zeros(2, 7))
        for role, key in enumerate(("wrist", "left", "right")):
            value = b["observation.images." + key]
            torch.testing.assert_close(value[:, :96], x[:, role])
            maps = torch.zeros_like(value[:, 96:])
            maps[:, role] = 1
            torch.testing.assert_close(value[:, 96:], maps)
        torch.manual_seed(18371)
        model = build("cpu")
        model.train()
        b["action"] = torch.randn(2, 8, 7)
        b["action_is_pad"] = torch.zeros(2, 8, dtype=torch.bool)
        loss, metrics = model(b)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for name in (
            "model.encoder_img_feat_input_proj.weight",
            "model.action_head.weight",
        ):
            self.assertGreater(model.get_parameter(name).grad.norm().item(), 0)
        self.assertIn("kld_loss", metrics)
        self.assertEqual(inputs.predict(model, b).shape, (2, 8, 7))
        self.assertFalse(
            any(k.startswith("model.backbone.") for k in model.state_dict())
        )
        self.assertEqual(
            model.model.encoder_img_feat_input_proj.weight.shape, (256, 99, 1, 1)
        )
