"""Offline LeRobot ACT export and public observation transformation."""

import base64
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from PIL import Image
from safetensors.torch import load_file

from .spec import CAMERAS, EXECUTE, HORIZON, SIZE

INPUTS = ["observation.images." + role for role in CAMERAS]
ARCH = {
    "dim_model": 256,
    "n_heads": 8,
    "dim_feedforward": 1024,
    "n_encoder_layers": 4,
    "n_decoder_layers": 1,
    "n_vae_encoder_layers": 2,
    "latent_dim": 32,
    "kl_weight": 1.0,
    "chunk_size": HORIZON,
    "n_action_steps": EXECUTE,
    "optimizer_lr": 1e-4,
    "optimizer_lr_backbone": 1e-5,
    "optimizer_weight_decay": 1e-4,
    "pretrained_backbone_weights": None,
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(device, arch):
    feats = {
        k: PolicyFeature(FeatureType.VISUAL, (3, SIZE[1], SIZE[0])) for k in INPUTS
    }
    feats["observation.state"] = PolicyFeature(FeatureType.STATE, (7,))
    config = ACTConfig(
        device=device,
        input_features=feats,
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
        **arch,
    )
    return ACTPolicy(config).to(device)


def sample(packet):
    imgs = []
    for role in CAMERAS:
        with Image.open(io.BytesIO(base64.b64decode(packet["images"][role]))) as im:
            imgs.append(
                np.asarray(
                    im.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR)
                ).transpose(2, 0, 1)
            )
    state = [*packet["proprio"]["joint_pos"], packet["proprio"]["gripper"]]
    return np.stack(imgs), np.asarray(state, dtype=np.float32)


class Inputs:
    def __init__(self, stats, device):
        self.device = device
        for k in ("state_mean", "state_std", "action_mean", "action_std"):
            setattr(self, k, torch.tensor(stats[k], dtype=torch.float32, device=device))
        self.mean, self.std = [
            torch.tensor(a, device=device).reshape(1, 1, 3, 1, 1)
            for a in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        ]

    def batch(self, images, state):
        rgb = (images.to(self.device, dtype=torch.float32) / 255 - self.mean) / self.std
        data = {k: rgb[:, i].contiguous() for i, k in enumerate(INPUTS)}
        data["observation.state"] = (
            state.to(self.device) - self.state_mean
        ) / self.state_std
        return data

    @torch.inference_mode()
    def predict(self, model, batch):
        pred = (
            model.predict_action_chunk(batch).float() * self.action_std
            + self.action_mean
        )
        if not torch.isfinite(pred).all():
            raise ValueError("Non-finite ACT output")
        return torch.cat(
            (pred[..., :6].clamp(-0.05, 0.05), pred[..., 6:].clamp(0, 1)), dim=-1
        )


def restore(root, device):
    root = Path(root)
    export = json.loads((root / "export.json").read_text())
    if (
        sha(root / "model.safetensors") != export["model_sha256"]
        or sha(root / "config.json") != export["config_sha256"]
    ):
        raise ValueError("ACT snapshot digest mismatch")
    arch = json.loads((root / "config.json").read_text())
    if arch != ARCH:
        raise ValueError("Unsupported ACT configuration")
    model = build(device, arch)
    model.load_state_dict(load_file(str(root / "model.safetensors")), strict=True)
    return model.eval(), Inputs(export["stats"], device)
