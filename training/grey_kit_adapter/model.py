"""A continuous rank-16 approach head on the frozen native FLUX action-token readout."""

import base64
import io
import json
import os
from pathlib import Path

import torch
from PIL import Image
from rc_sdk.policy import Policy
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from training.flux_goals import CANVAS, STREAMS
from training.flux_pilot_step import (
    PROJECTION,
    UPSTREAM_REVISION,
    _align_attention_dtypes,
    _configure,
)
from training.grey_kit_adapter.controller import Handoff
from training.modal_pilot import PINNED_FLUX_BASE_SHA
from training.playground_fit import INVENTORY_SHA, SEED
from training.playground_fit_data import frame_array, sha256

BOUNDS = {
    "state_normalization": {"q01": [-6.2832] * 6 + [0.0], "q99": [6.2832] * 6 + [1.0]},
    "action_normalization": {"q01": [-0.05] * 6 + [0.0], "q99": [0.05] * 6 + [1.0]},
}


def native(weights):
    from flux_action.policy import FluxActionPolicy

    if (
        weights.name != PINNED_FLUX_BASE_SHA
        or sha256(weights / "inventory.json") != INVENTORY_SHA
    ):
        raise ValueError("Unexpected native FLUX inventory")
    torch.manual_seed(SEED)
    cfg = _configure(weights, BOUNDS, SEED)
    cfg.chunk_size = cfg.n_action_steps = 16
    cfg.camera_keys, cfg.canvas_hw = STREAMS, CANVAS
    cfg.validate_inference()
    trunk = FluxActionPolicy(cfg).to("cuda").eval().requires_grad_(False)
    _align_attention_dtypes(trunk.video_vae)
    return trunk


def wire_batch(obs):
    arr = {}
    for key in STREAMS:
        role = key.split(".")[1]
        group = "goal" if role.startswith("goal_") else "images"
        with Image.open(
            io.BytesIO(base64.b64decode(obs[group][role.removeprefix("goal_")]))
        ) as im:
            arr[key] = frame_array(im).copy()[None]
    arr["state"] = [*obs["proprio"]["joint_pos"], obs["proprio"]["gripper"]]
    return arr


@torch.inference_mode()
def feature(trunk, arr, step, instruction):
    batch = {key: torch.as_tensor(arr[key], device="cuda") for key in STREAMS}
    state = torch.as_tensor(arr["state"], dtype=torch.float32)
    batch.update(state=state[None].cuda(), task=[instruction])
    pooled = []

    def capture(module, args):
        pooled.append(F.adaptive_avg_pool1d(args[0].float().mean(1), 128)[0].cpu())

    hook = trunk.get_submodule(
        PROJECTION.removesuffix(".weight")
    ).register_forward_pre_hook(capture)
    try:
        trunk.predict_action_chunk(batch)
    finally:
        hook.remove()
    if len(pooled) != 1:
        raise RuntimeError("Expected one native denoiser action readout")
    return torch.cat([state, torch.tensor([step / 24]), pooled[0]])


class Heading(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.down = nn.Linear(width, 16)
        self.up = nn.Linear(16, 6)
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))

    def forward(self, x):
        z = ((x[..., : len(self.center)] - self.center) / self.scale).clamp(-5, 5)
        return 0.05 * torch.tanh(self.up(torch.tanh(self.down(z))))


class GreyKitPolicy(Policy):
    def load(self):
        from transfer_dispatch.policy import TransferDispatchPolicy

        root = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        recipe = json.loads((root / "grey-kit.json").read_text())
        if (
            recipe["upstream"] != UPSTREAM_REVISION
            or sha256(root / "heading.safetensors") != recipe["head_sha256"]
        ):
            raise ValueError("Unexpected grey-kit head")
        self.trunk = native(root / recipe["base"])
        self.head = Heading(136).eval()
        self.head.load_state_dict(load_file(str(root / "heading.safetensors")))
        classical = TransferDispatchPolicy()
        classical.load()
        self.handoff = Handoff(classical, self.predict)

    @torch.inference_mode()
    def predict(self, obs):
        return self.head(
            feature(self.trunk, wire_batch(obs), obs["step"], obs["instruction"])
        ).tolist()

    def act(self, obs):
        return self.handoff.act(obs)
