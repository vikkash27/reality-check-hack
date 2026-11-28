"""Six-view native FLUX action features and a learned metric over short applied commands."""

import base64
import io
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from rc_sdk.policy import Policy
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from policy.actions import format_actions
from training.flux_goals import CANVAS, STREAMS
from training.flux_pilot_step import (
    PROJECTION,
    UPSTREAM_REVISION,
    _align_attention_dtypes,
    _configure,
)
from training.modal_pilot import PINNED_FLUX_BASE_SHA
from training.playground_fit import INVENTORY_SHA, SEED
from training.playground_fit_data import frame_array, sha256

HORIZON = 6
VISUAL = 128
PHASES = ("approach", "descend", "close", "lift", "transfer", "lower", "release")


def native(weights, bounds):
    from flux_action.policy import FluxActionPolicy

    if (
        weights.name != PINNED_FLUX_BASE_SHA
        or sha256(weights / "inventory.json") != INVENTORY_SHA
    ):
        raise ValueError("Pinned FLUX base inventory mismatch")
    torch.manual_seed(SEED)
    cfg = _configure(weights, bounds, SEED)
    # Use the verified native 16-token denoiser; the specialist decodes six commands.
    cfg.chunk_size = cfg.n_action_steps = 16
    cfg.camera_keys, cfg.canvas_hw = STREAMS, CANVAS
    cfg.validate_inference()
    model = FluxActionPolicy(cfg).to("cuda").eval().requires_grad_(False)
    _align_attention_dtypes(model.video_vae)
    return model


def observation(obs):
    batch = {}
    for key in STREAMS:
        role = key.split(".")[1]
        group = "goal" if role.startswith("goal_") else "images"
        with Image.open(
            io.BytesIO(
                base64.b64decode(obs[group][role.removeprefix("goal_")], validate=True)
            )
        ) as im:
            batch[key] = torch.from_numpy(frame_array(im).copy())[None].cuda()
    state = [*obs["proprio"]["joint_pos"], obs["proprio"]["gripper"]]
    batch.update(state=torch.tensor([state], device="cuda"), task=[obs["instruction"]])
    return batch


@torch.inference_mode()
def features(model, obs):
    state = [
        *obs["proprio"]["joint_pos"],
        obs["proprio"]["gripper"],
        min(obs["step"], 420) / 210,
    ]
    small = torch.tensor(state, dtype=torch.float32)
    if model is None:
        return small
    captured = []

    def capture(module, args):
        pooled = args[0].float().mean(dim=1)
        captured.append(F.adaptive_avg_pool1d(pooled, VISUAL)[0].cpu())

    hook = model.get_submodule(
        PROJECTION.removesuffix(".weight")
    ).register_forward_pre_hook(capture)
    try:
        model.predict_action_chunk(observation(obs))
    finally:
        hook.remove()
    if len(captured) != 1:
        raise RuntimeError("Expected exactly one native action-token readout")
    return torch.cat([small, captured[0]])


class PhaseMetric(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(width, 48), nn.Tanh(), nn.Linear(48, 24))
        self.phase = nn.Linear(24, len(PHASES))
        self.direction = nn.Linear(24, 7)

    def embed(self, normalized):
        return F.normalize(self.encode(normalized), dim=-1)


class FastenerPolicy(Policy):
    def load(self):
        root = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        recipe = json.loads((root / "recipe.json").read_text())
        if (
            recipe["upstream"] != UPSTREAM_REVISION
            or sha256(root / "head.safetensors") != recipe["head_sha256"]
        ):
            raise ValueError("Specialist snapshot provenance mismatch")
        self.trunk = native(root / recipe["base"], recipe["bounds"])
        self.restore(load_file(str(root / "head.safetensors")))

    def restore(self, tensors):
        self.mean, self.std = tensors["mean"], tensors["std"]
        self.keys, self.commands, self.lengths = (
            tensors["keys"],
            tensors["commands"],
            tensors["lengths"],
        )
        self.metric = PhaseMetric(len(self.mean)).eval()
        self.metric.load_state_dict(
            {k[4:]: v for k, v in tensors.items() if k.startswith("net.")}
        )

    @torch.inference_mode()
    def decode(self, x):
        x = ((x - self.mean) / self.std).clamp(-8, 8)
        key = self.metric.embed(x[None])
        i = int((self.keys - key).square().sum(dim=1).argmin())
        return format_actions(self.commands[i, : int(self.lengths[i])].tolist())

    def act(self, obs):
        return self.decode(features(self.trunk, obs))
