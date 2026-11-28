"""Offline SmolVLA adaptation for commanded increments and absolute opening."""

import base64
import hashlib
import io
import json

import numpy as np
import torch
from lerobot.configs import PreTrainedConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from PIL import Image
from safetensors.torch import load_file

CAMERAS = ("wrist", "left", "right")
PROJECTIONS = ("model.action_in_proj.", "model.state_proj.", "model.action_out_proj.")
BASE_SHA = "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(root, device):
    base = root / "base"
    if digest(base / "model.safetensors") != BASE_SHA:
        raise ValueError("SmolVLA weight digest mismatch")
    config = PreTrainedConfig.from_pretrained(base)
    config.device = device
    config.vlm_model_name = str(root / "vlm")
    config.load_vlm_weights = False  # full policy snapshot supplies every tensor
    config.input_features["observation.state"].shape = (7,)
    config.output_features["action"].shape = (7,)
    config.chunk_size = config.n_action_steps = 16
    config.num_steps = 2
    config.resize_imgs_with_padding = (128, 128)
    model = SmolVLAPolicy(config)
    model.load_state_dict(load_file(str(base / "model.safetensors")), strict=True)
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith(PROJECTIONS))
    return model.to(device).eval()


def image_tiles(arrays):
    # Each camera retains its own slot. Upper half is live, lower half is goal.
    return [
        np.concatenate(
            [arrays["images." + prefix + camera][0] for prefix in ("", "goal_")], axis=1
        )
        for camera in CAMERAS
    ]


def batch(model, tiles, states, texts, stats):
    device = next(model.parameters()).device
    states = (np.asarray(states) - stats["state_mean"]) / stats["state_std"]
    tokenizer = model.model.vlm_with_expert.processor.tokenizer
    encoded = tokenizer(
        [s.strip() + "\n" for s in texts],
        padding="max_length",
        truncation=True,
        max_length=48,
        return_tensors="pt",
    )
    data = {
        "observation.state": torch.as_tensor(states, dtype=torch.float32),
        OBS_LANGUAGE_TOKENS: encoded.input_ids,
        OBS_LANGUAGE_ATTENTION_MASK: encoded.attention_mask.bool(),
    }
    for i, pics in enumerate(zip(*tiles), 1):
        data[f"observation.images.camera{i}"] = (
            torch.from_numpy(np.stack(pics)).float().div_(255)
        )
    return {k: v.to(device) for k, v in data.items()}


@torch.inference_mode()
def predict(model, tiles, state, text, stats):
    data = batch(model, [tiles], [state], [text], stats)
    noise = torch.randn((1, 16, 32), generator=torch.Generator().manual_seed(1729))
    out = model.predict_action_chunk(
        data, noise=noise.to(data["observation.state"].device)
    )
    raw = out[0].cpu().numpy() * stats["action_std"] + stats["action_mean"]
    if raw.shape != (16, 7) or not np.isfinite(raw).all():
        raise ValueError("invalid UR action")
    return np.clip(raw, [-0.05] * 6 + [0.0], [0.05] * 6 + [1.0])


def packet_input(packet):
    arrays = {}
    for key, prefix in (("images", ""), ("goal", "goal_")):
        for camera in CAMERAS:
            with Image.open(io.BytesIO(base64.b64decode(packet[key][camera]))) as im:
                img = im.convert("RGB").resize((192, 108), Image.Resampling.BILINEAR)
                arrays["images." + prefix + camera] = np.asarray(img).transpose(
                    2, 0, 1
                )[None]
    return (
        image_tiles(arrays),
        [*packet["proprio"]["joint_pos"], packet["proprio"]["gripper"]],
        packet["instruction"],
    )


def restore(root, export, device):
    report = json.loads((export / "export.json").read_bytes())
    file = export / "projection.safetensors"
    if digest(file) != report["projection_sha256"]:
        raise ValueError("adaptation digest mismatch")
    model = load(root, device)
    values = load_file(str(file))
    expected = {n for n, _ in model.named_parameters() if n.startswith(PROJECTIONS)}
    if set(values) != expected:
        raise ValueError("incomplete projection export")
    model.load_state_dict(values, strict=False)
    return model, {k: np.array(v, dtype=np.float32) for k, v in report["stats"].items()}
