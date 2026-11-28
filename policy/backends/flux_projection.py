"""Offline inference for the UR12e projection fitted on real and simulator demonstrations."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
from pathlib import Path

from training.flux_pilot_step import CAMERAS
from training.playground_fit import INVENTORY_SHA, load_policy
from training.playground_fit_data import HORIZON, frame_array


def validate_snapshot(root, config):
    if config.get("chunk_size") != HORIZON:
        raise ValueError(f"The UR12e projection predicts {HORIZON} actions per chunk")
    root = Path(root).resolve()

    def local_file(name):
        path = root / name
        if path.resolve() != path or not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing or non-local snapshot file: {name}")
        return path

    recipe = local_file("recipe.json").read_bytes()
    if hashlib.sha256(recipe).hexdigest() != config.get("recipe_sha256"):
        raise ValueError("Fitted UR12e recipe digest mismatch")
    inventory = local_file("inventory.json").read_bytes()
    if hashlib.sha256(inventory).hexdigest() != INVENTORY_SHA:
        raise ValueError("Unexpected FLUX base inventory")
    # The exporter verifies every base payload before publishing the immutable
    # snapshot. Size and location checks here avoid a second 25 GB cold read.
    for name, entry in json.loads(inventory).items():
        if local_file(name).stat().st_size != entry["size"]:
            raise ValueError(f"Truncated base snapshot file: {name}")
    local_file("projection.safetensors")


class FluxProjectionBackend:
    def load(self, weights_dir, config):
        validate_snapshot(weights_dir, config)
        import torch

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("UR12e FLUX inference requires a BF16-capable CUDA GPU")
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", F3_NATTEN_BACKEND="flex-fna")
        self.policy = load_policy(weights_dir, weights_dir, device="cuda", trained=True)

    def reset(self, episode_id):
        self.policy.reset()

    def predict_actions(self, obs):
        import torch
        from PIL import Image

        device = self.policy.device
        proprio = obs["proprio"]
        batch = {"state": torch.tensor([[*proprio["joint_pos"], proprio["gripper"]]],
                                       dtype=torch.float32, device=device),
                 "task": [obs["instruction"]]}
        for key in CAMERAS:
            role = key.removeprefix("images.")
            with Image.open(io.BytesIO(base64.b64decode(obs["images"][role], validate=True))) as image:
                pixels = frame_array(image).copy()
            batch[key] = torch.from_numpy(pixels).unsqueeze(0).to(device)
        with torch.inference_mode():
            chunk = self.policy.predict_action_chunk(batch)
        if tuple(chunk.shape) != (1, HORIZON, 7) or not torch.isfinite(chunk).all():
            raise ValueError("FLUX returned an invalid UR12e action chunk")
        return chunk[0].detach().float().cpu().tolist()
