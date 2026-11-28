import json

import torch
from safetensors.torch import load_file
from torch import nn

from training.act_bolt import model as plain


class SpatialMaps(nn.Module):
    def forward(self, maps):
        return {"feature_map": maps}


class Inputs(plain.Inputs):
    def batch(self, images, state):
        # Append each camera's identity to every spatial token, even under ablation.
        maps = images.to(self.device, dtype=torch.float32)
        batch, views, _, height, width = maps.shape
        roles = torch.eye(views, device=self.device).view(1, views, views, 1, 1)
        tagged = torch.cat([maps, roles.expand(batch, views, views, height, width)], 2)
        return {
            **{key: tagged[:, i] for i, key in enumerate(plain.INPUTS)},
            "observation.state": (state.to(self.device) - self.state_mean)
            / self.state_std,
        }


def build(device):
    policy = plain.build(device, plain.ARCH)
    policy.model.backbone = SpatialMaps()
    policy.model.encoder_img_feat_input_proj = nn.Conv2d(
        99, plain.ARCH["dim_model"], 1
    ).to(device)
    return policy


def restore(root):
    record = json.loads((root / "export.json").read_bytes())
    if plain.sha(root / "model.safetensors") != record["model_sha256"]:
        raise ValueError("ACT digest mismatch")
    if record["arch"] != plain.ARCH:
        raise ValueError("Unsupported ACT architecture")
    model = build("cuda")
    model.load_state_dict(load_file(str(root / "model.safetensors")), strict=True)
    return model.eval(), Inputs(record["stats"], "cuda")
