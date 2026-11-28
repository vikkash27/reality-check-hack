"""Standalone UR12e MolmoAct2 action adapter, independent of the comparator."""

import base64
from io import BytesIO
import importlib
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from constants import REMOTE

TAG = "ur12e_command_increment"
HORIZON = 16


class MolmoPolicy:
    def __init__(self, expert_path):
        self.expert_path = Path(expert_path)
        self.model = None
        self.calls = []
        self.execute_prefix = int(os.environ.get("MOLMO_EXECUTE_PREFIX", HORIZON))
        if not 1 <= self.execute_prefix <= HORIZON:
            raise ValueError(
                "Execution prefix must be between one and the model horizon"
            )

    def load(self):
        started = time.monotonic()
        root = Path("/weights") / REMOTE / "snapshot"
        self.processor = AutoProcessor.from_pretrained(
            root, trust_remote_code=True, local_files_only=True, extra_special_tokens={}
        )
        self.model = (
            AutoModelForImageTextToText.from_pretrained(
                root,
                trust_remote_code=True,
                local_files_only=True,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .to("cuda")
            .eval()
        )
        self.model.requires_grad_(False)
        expert = self.model.model._require_action_expert().float()
        state = load_file(self.expert_path, device="cuda")
        expert.load_state_dict(state, strict=True)
        del state
        self.expert = expert
        expert.eval().requires_grad_(False)
        # Native context projections accept BF16 VLM KV tensors after this explicit cast.
        for projection in (expert.context_k_proj, expert.context_v_proj):
            projection.register_forward_pre_hook(
                lambda _module, args: (args[0].float(),)
            )

        def move(inputs, device):
            return {
                k: v.to(
                    device=device,
                    dtype=torch.bfloat16 if v.is_floating_point() else v.dtype,
                )
                if torch.is_tensor(v)
                else v
                for k, v in inputs.items()
            }

        self.model._move_inputs_to_device = move
        limits = [
            2 * np.pi,
            2 * np.pi,
            np.deg2rad(160),
            2 * np.pi,
            2 * np.pi,
            2 * np.pi,
        ]

        def stats(lo, hi):
            return dict(min=lo, max=hi, q01=lo, q99=hi)

        module = importlib.import_module(self.model.__class__.__module__)
        self.model._molmoact2_robot_stats = module._RobotStats(
            dict(
                format="molmoact2_norm_stats.v1",
                norm_mode="q01_q99",
                metadata_by_tag={
                    TAG: dict(
                        action_horizon=HORIZON,
                        n_action_steps=HORIZON,
                        setup_type="single ur12e robotic arm with robotiq gripper",
                        control_mode="commanded joint target increments radians and absolute gripper opening",
                        action_stats=stats([-0.05] * 6 + [0.0], [0.05] * 6 + [1.0]),
                        state_stats=stats([-x for x in limits] + [0.0], limits + [1.0]),
                    )
                },
            )
        )
        torch.cuda.synchronize()
        self.load_s = time.monotonic() - started

    def replace_expert(self, path):
        state = load_file(path, device="cuda")
        self.expert.load_state_dict(state, strict=True)
        self.expert._modulation_cache_key = None
        self.expert._modulation_cache_value = None
        del state
        torch.cuda.synchronize()

    @torch.inference_mode()
    def act(self, obs):
        started = time.monotonic()
        images = [
            Image.open(BytesIO(base64.b64decode(obs[phase][view]))).convert("RGB")
            for phase in ("images", "goal")
            for view in ("wrist", "left", "right")
        ]
        state = np.asarray(
            [*obs["proprio"]["joint_pos"], obs["proprio"]["gripper"]], np.float32
        )
        task = (
            "Images 1, 2, 3 are current wrist, left, right views. Images 4, 5, 6 are the desired completed scene from wrist, left, right. "
            + obs["instruction"]
        )
        output = self.model.predict_action(
            processor=self.processor,
            images=images,
            task=task,
            state=state,
            norm_tag=TAG,
            inference_action_mode="continuous",
            num_steps=10,
            n_action_steps=HORIZON,
            enable_cuda_graph=False,
            generator=torch.Generator(device="cuda").manual_seed(
                8831 + int(obs["step"])
            ),
        )
        actions = output.actions.detach().cpu().float().numpy().reshape(-1, 7)
        if actions.shape != (HORIZON, 7) or not np.isfinite(actions).all():
            raise ValueError("Malformed pretrained-model action chunk")
        if (
            abs(actions[:, :6]).max() > 0.050001
            or actions[:, 6].min() < 0
            or actions[:, 6].max() > 1
        ):
            raise ValueError("Action adapter violated UR12e boundaries")
        torch.cuda.synchronize()
        self.calls.append(time.monotonic() - started)
        actions = actions[: self.execute_prefix]
        return dict(
            type="action_chunk",
            actions=[
                dict(type="joint_delta", values=a[:6].tolist(), gripper=float(a[6]))
                for a in actions
            ],
        )
