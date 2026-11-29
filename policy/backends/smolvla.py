"""Offline Reality Check policy for a seven-channel fine-tuned SmolVLA export."""

from __future__ import annotations

import base64
from collections import OrderedDict
import copy
import io
import json
import os
from pathlib import Path
import threading

from rc_sdk.contract import CAMERA_VIEWS, observation_error
from rc_sdk.policy import Policy

from policy.actions import format_actions

STATE = "observation.state"
IMAGE = "observation.images."
CAMERAS = (*CAMERA_VIEWS, *(f"goal_{view}" for view in CAMERA_VIEWS))
PREDICT = 32
SERVE = 16
INCREMENTS = "verified_applied_commanded_joint_increments_rad_and_absolute_gripper"


def local_path(root: Path, name: str, *, directory: bool = False) -> Path:
    path = root / name
    exists = path.is_dir() if directory else path.is_file()
    if not exists or path.resolve() != path or not path.is_relative_to(root):
        raise FileNotFoundError(f"Required local SmolVLA asset is missing: {name}")
    return path


def load_metadata(weights_dir: Path):
    root = weights_dir.resolve()
    manifest_path = local_path(root, "smolvla_export.json")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != "rc-smolvla-export-v1" or manifest.get("action_semantics") != INCREMENTS:
        raise ValueError("SmolVLA weights must describe the seven-channel applied increment model")
    model = local_path(root, "policy", directory=True)
    proc = local_path(root, "processor", directory=True)
    for name in ("config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"):
        local_path(root, f"policy/{name}")
    for name in ("config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json"):
        local_path(root, f"processor/{name}")
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        pipeline = json.loads((model / name).read_text())
        for step in pipeline["steps"]:
            if step.get("state_file"):
                local_path(root, f"policy/{step['state_file']}")
            for artifact in step.get("artifacts", {}).values():
                candidate = root / "policy" / artifact
                if not candidate.is_relative_to(model):
                    raise FileNotFoundError(f"Nonlocal SmolVLA processor artifact: {artifact}")
                local_path(root, str(candidate.relative_to(root)), directory=candidate.is_dir())
    return model, proc


def jpeg_tensor(payload, view):
    import numpy as np
    from PIL import Image
    import torch

    with Image.open(io.BytesIO(base64.b64decode(payload, validate=True))) as image:
        if image.format != "JPEG" or image.size != (640, 360):
            raise ValueError(f"{view} must be a 640×360 JPEG")
        pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
        return torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1))).float().div_(255)


class SmolVLABackend:
    def load(self, weights_dir, config=None):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        model, processor = load_metadata(weights_dir)

        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        cfg = SmolVLAConfig.from_pretrained(model, local_files_only=True)
        input_shapes = {name: tuple(feature.shape) for name, feature in cfg.input_features.items()}
        expected = {STATE: (7,), **{IMAGE + view: (3, 360, 640) for view in CAMERAS}}
        if input_shapes != expected or tuple(cfg.image_features) != tuple(IMAGE + view for view in CAMERAS):
            raise ValueError("SmolVLA checkpoint has the wrong input maps or camera order")
        if (cfg.chunk_size, cfg.n_action_steps, tuple(cfg.action_feature.shape)) != (PREDICT, SERVE, (7,)):
            raise ValueError("SmolVLA expects a 32×7 prediction and serves 16 steps")
        if cfg.adapt_to_pi_aloha or cfg.use_delta_joint_actions_aloha:
            raise ValueError("Cannot combine upstream Aloha motor transforms with applied increments")
        cfg.device = self.device
        cfg.vlm_model_name = str(processor)
        cfg.load_vlm_weights = False
        self.policy = SmolVLAPolicy.from_pretrained(model, config=cfg, strict=True, local_files_only=True)
        pipeline = json.loads((model / "policy_preprocessor.json").read_text())
        tokenizer = next(step for step in pipeline["steps"] if step.get("registry_name") == "tokenizer_processor")
        overrides = {"device_processor": {"device": self.device}}
        if "tokenizer_name" not in tokenizer.get("artifacts", {}):
            overrides["tokenizer_processor"] = {"tokenizer_name": str(processor)}
        self.preprocess, self.postprocess = make_pre_post_processors(
            cfg,
            pretrained_path=model,
            preprocessor_overrides=overrides,
            postprocessor_overrides={"device_processor": {"device": "cpu"}},
        )
        self.policy.eval()

    def reset(self, episode_id):
        self.policy.reset()

    def predict_actions(self, obs):
        import torch

        proprio = obs["proprio"]
        frame = {
            STATE: torch.tensor([*proprio["joint_pos"], proprio["gripper"]], dtype=torch.float32),
            "task": obs["instruction"],
        }
        for view in CAMERAS:
            prefix, is_goal = view.removeprefix("goal_"), view.startswith("goal_")
            frame[IMAGE + view] = jpeg_tensor(obs["goal" if is_goal else "images"][prefix], view)
        batch = self.preprocess(frame)
        with torch.inference_mode(), torch.autocast(
            device_type=self.device, dtype=torch.bfloat16,
            enabled=self.device == "cuda" and torch.cuda.is_bf16_supported(),
        ):
            normalized = self.policy.predict_action_chunk(batch)
        if tuple(normalized.shape) != (1, PREDICT, 7):
            raise ValueError("SmolVLA returned wrong chunk dimensions")
        actions = self.postprocess(normalized[:, :SERVE].float())
        if tuple(actions.shape) != (1, SERVE, 7) or not torch.isfinite(actions).all():
            raise ValueError("SmolVLA returned malformed or non-finite commands")
        return actions[0].float().cpu().tolist()


class SmolVLAEventPolicy(Policy):
    """Candidate entry point using the organiser's SDK and normal action formatter."""

    def __init__(self):
        self._lock = threading.Lock()
        self.backend = None
        self.episode = None
        self.actions = OrderedDict()

    def load(self):
        self.backend = None
        runner = SmolVLABackend()
        runner.load(Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights"))
        self.episode = None
        self.actions.clear()
        self.backend = runner

    def act(self, obs):
        with self._lock:
            if self.backend is None:
                raise RuntimeError("SmolVLA has not loaded")
            error = observation_error(obs)
            if error:
                raise ValueError(error)
            episode, step = obs["episode_id"], obs["step"]
            if episode != self.episode:
                self.backend.reset(episode)
                self.episode = episode
                self.actions.clear()
            if step in self.actions:
                return copy.deepcopy(self.actions[step])
            if self.actions and step < next(reversed(self.actions)):
                raise ValueError("Out-of-order uncached SmolVLA observation")
            action = format_actions(self.backend.predict_actions(obs), max_actions=SERVE)
            self.actions[step] = action
            return copy.deepcopy(action)
