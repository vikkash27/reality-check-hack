"""Offline Cosmos3-Edge world-action backend for the UR12e event contract.

The checkpoint is a LoRA adapter on ``lerobot/Cosmos3-Edge``. Both the adapter
and the base snapshot must already be directories inside the weights folder.
Nothing is downloaded. Predicted rows are the seven trained event channels.
Each joint increment is then limited to the pack's 0.6 m/s flange stop.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Mapping

import numpy as np

from policy.flange_limit import HOME_Q, limit_joint_step

_IMAGE_KEYS = (
    "observation.images.wrist",
    "observation.images.left",
    "observation.images.right",
)
_OBS_KEYS = ("wrist", "left", "right")


def _resolve(weights_dir: Path, value: object, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a path inside the weights directory")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{label} must be a relative path inside the weights directory")
    resolved = (weights_dir / path).resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Missing {label} directory: {resolved}")
    return resolved


class CosmosEdgeBackend:
    def __init__(self) -> None:
        self._policy = None
        self._pre = None
        self._post = None
        self._command = HOME_Q.copy()
        self._scratch: tempfile.TemporaryDirectory[str] | None = None

    def load(self, weights_dir: Path, config: Mapping[str, Any]) -> None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        adapter = _resolve(weights_dir, config.get("adapter_dir"), "adapter_dir")
        base = _resolve(weights_dir, config.get("base_dir"), "base_dir")
        if not (adapter / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(f"Cosmos3-Edge adapter weights are missing: {adapter}")
        if not (base / "config.json").is_file():
            raise FileNotFoundError(f"Cosmos3-Edge base snapshot is missing config.json: {base}")
        self._scratch = tempfile.TemporaryDirectory(prefix="cosmos3-edge-")
        local_adapter = Path(self._scratch.name)
        shutil.copytree(adapter, local_adapter, dirs_exist_ok=True)
        adapter_cfg_path = local_adapter / "adapter_config.json"
        policy_cfg_path = local_adapter / "config.json"
        adapter_cfg = json.loads(adapter_cfg_path.read_text())
        policy_cfg = json.loads(policy_cfg_path.read_text())
        adapter_cfg["base_model_name_or_path"] = str(base)
        policy_cfg["pretrained_path"] = str(base)
        adapter_cfg_path.write_text(json.dumps(adapter_cfg))
        policy_cfg_path.write_text(json.dumps(policy_cfg))
        import torch
        from peft import PeftModel
        from lerobot.policies.cosmos3.modeling_cosmos3 import Cosmos3EdgePolicy
        from lerobot.policies.factory import make_pre_post_processors

        device = "cuda" if torch.cuda.is_available() else "cpu"
        policy = Cosmos3EdgePolicy.from_pretrained(base)
        policy = PeftModel.from_pretrained(policy, local_adapter)
        policy.to(device)
        policy.eval()
        pre, post = make_pre_post_processors(policy.config, pretrained_path=local_adapter)
        self._policy = policy
        self._pre = pre
        self._post = post
        self._command = HOME_Q.copy()

    def reset(self, episode_id: str) -> None:
        del episode_id
        self._command = HOME_Q.copy()
        if self._policy is not None:
            self._policy.reset()

    def predict_actions(self, obs: Mapping[str, Any]) -> list[list[float]]:
        if self._policy is None or self._pre is None or self._post is None:
            raise RuntimeError("CosmosEdgeBackend has not been loaded")
        import torch

        batch = self._pre(self._observation(obs))
        with torch.no_grad():
            chunk = self._policy.predict_action_chunk(batch)
        action = self._post(chunk)
        rows = action.detach().float().cpu().numpy()
        if rows.ndim == 3:
            rows = rows[0]
        limited: list[list[float]] = []
        for raw in rows[:16]:
            increment = limit_joint_step(self._command, np.asarray(raw[:6], dtype=np.float64))
            self._command = self._command + increment
            gripper = float(np.clip(raw[6], 0.0, 1.0))
            limited.append([*(float(v) for v in increment), gripper])
        if not limited:
            raise RuntimeError("Cosmos3-Edge returned no actions")
        return limited

    def _observation(self, obs: Mapping[str, Any]) -> dict[str, Any]:
        import base64
        import io

        import numpy as np
        import torch
        from PIL import Image

        images = obs.get("images")
        if not isinstance(images, dict):
            raise ValueError("Observation is missing images")
        prepared: dict[str, Any] = {}
        for key, name in zip(_OBS_KEYS, _IMAGE_KEYS):
            encoded = images.get(key)
            if not isinstance(encoded, str):
                raise ValueError(f"Observation images.{key} must be a base64 JPEG")
            with Image.open(io.BytesIO(base64.b64decode(encoded))) as img:
                array = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
            if array.shape != (360, 640, 3):
                raise ValueError(f"images.{key} must be 640x360 RGB, got {array.shape[1]}x{array.shape[0]}")
            prepared[name] = torch.from_numpy(array.transpose(2, 0, 1).copy())
        proprio = obs.get("proprio")
        if not isinstance(proprio, dict):
            raise ValueError("Observation is missing proprio")
        joints = proprio.get("joint_pos")
        gripper = proprio.get("gripper")
        if not isinstance(joints, list) or len(joints) != 6:
            raise ValueError("proprio.joint_pos must contain 6 values")
        state = [float(v) for v in joints] + [float(gripper)]
        prepared["observation.state"] = torch.tensor(state, dtype=torch.float32)
        velocity = proprio.get("joint_vel")
        if not isinstance(velocity, list) or len(velocity) != 6:
            velocity = [0.0] * 6
        prepared["observation.velocity"] = torch.tensor([float(v) for v in velocity], dtype=torch.float32)
        instruction = obs.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Observation instruction is empty")
        prepared["task"] = instruction
        return prepared
