"""Train the UR12e output projection for one step on a pinned local FLUX base.

One observation and one future RGB frame from each of three cameras exercise the
upstream history profile without the default 45-frame video padding. The output
is a projection overlay for the same base/config/seed, not a standalone policy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

from training.modal_pilot import PINNED_DATASET_SHA, PINNED_FLUX_BASE_SHA

UPSTREAM_REVISION = "aea7863fbbbda1e282fa7bde2054e290bf09b3f8"
CAMERAS = ("images.wrist", "images.left", "images.right")
MODALITY = "action_prediction_ur12e"
PROJECTION = f"dit.final_layer.{MODALITY}.linear.weight"
LEARNING_RATE = 1e-3


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _load_transition(window_path):
    import numpy as np
    import torch

    with np.load(window_path, allow_pickle=False) as data:
        batch = {}
        for key in CAMERAS:
            images = data[key]
            if (images.ndim != 5 or images.shape[:3] != (1, 17, 3)
                    or min(images.shape[-2:]) < 1 or images.dtype != np.uint8):
                raise ValueError(f"{key} must contain 17 uint8 RGB frames for one window")
            batch[key] = torch.from_numpy(images[:, :2].copy())

        state, action = data["state"], data["action"]
        if state.shape != (1, 7) or action.shape != (1, 16, 7):
            raise ValueError("Expected one seven-channel state and sixteen seven-channel actions")
        if not np.isfinite(state).all() or not np.isfinite(action).all():
            raise ValueError("State/action contains non-finite values")
        if (np.max(np.abs(action[..., :6])) > 0.050001
                or (action[..., 6] < 0).any() or (action[..., 6] > 1).any()):
            raise ValueError("Action must use bounded joint increments and absolute gripper opening")
        if data["task"].shape != (1,) or data["task"].dtype.kind != "U" or not data["task"][0].strip():
            raise ValueError("Expected one non-empty text instruction")
        state_tensor = torch.from_numpy(state.astype(np.float32))[:, None]
        batch.update(
            state=state_tensor,
            # The one-step history API requires this slot, even when past commands
            # are disabled and absolute parameterization never reads its values.
            command_history=state_tensor,
            action=torch.from_numpy(action[:, :1].astype(np.float32)),
            task=[str(data["task"][0])],
            window_seed=torch.as_tensor(data["window_seed"], dtype=torch.long).reshape(1),
        )
        bounds = {}
        for stream in ("state", "action"):
            quantiles = {}
            for key in ("q01", "q99"):
                values = data[f"{stream}_{key}"]
                if values.shape != (7,) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid {stream} {key}")
                quantiles[key] = values.tolist()
            if any(hi < lo for lo, hi in zip(quantiles["q01"], quantiles["q99"], strict=True)):
                raise ValueError(f"Reversed {stream} normalization bounds")
            bounds[f"{stream}_normalization"] = quantiles
    return batch, bounds


def _configure(weights_dir, bounds, seed):
    from flux_action.config import PolicyConfig

    paths = dict(
        trunk_weights=weights_dir / "flux-3-action-base.safetensors",
        video_vae_id=weights_dir / "video_vae.safetensors",
        text_encoder_id=weights_dir / "text_encoder",
    )
    for name, path in paths.items():
        if not (path.is_dir() if name == "text_encoder_id" else path.is_file()):
            raise FileNotFoundError(f"Missing staged FLUX {name}: {path}")
    config = PolicyConfig(
        **{k: str(v.resolve()) for k, v in paths.items()}, **bounds,
        action_dim=7, action_modality=MODALITY, gripper_flip_dims=(),
        action_parameterization="absolute", camera_keys=CAMERAS, camera_layout="grid",
        canvas_hw=(160, 192), chunk_size=1, n_action_steps=1, fps=20, video_position_fps=20,
        inference_profile="history", n_obs_steps=1, history_snapshots=1, condition_on_past_actions=False,
        text_fixed_length=80, augment=False, caption_dropout=0.0, vae_batch_windows=1,
        loss_reduction="modalities", action_loss_weight=1.0, video_loss_weight=0.0,
        attn_mode="torch", torch_dtype="bfloat16", head_init_seed=seed, inference_seed=seed,
        sampler="euler", num_inference_steps=1, guidance_scale=1.0, sampler_shift=1.0,
    )
    config.validate_training()
    config.validate_inference()
    return config


def _train_projection(policy, batch, measure):
    import torch

    policy.train()
    policy.requires_grad_(False)
    projection = policy.get_parameter(PROJECTION)
    projection.requires_grad_(True)
    initial = projection.detach().clone()
    optimizer = torch.optim.SGD([projection], lr=LEARNING_RATE)
    prepared = measure("encode", lambda: policy.prepare(batch))
    loss, info = measure("forward", lambda: policy(batch, prepared=prepared))
    numbers = {key: float(value) for key, value in info.items()}
    numbers["loss"] = float(loss.detach())
    if numbers["n_valid_windows"] != 1 or not all(math.isfinite(v) for v in numbers.values()):
        raise ValueError(f"Invalid training loss or window count: {numbers}")
    measure("backward", loss.backward)
    grad_norm = float(projection.grad.float().norm()) if projection.grad is not None else 0.0
    if not math.isfinite(grad_norm) or grad_norm <= 0:
        raise ValueError(f"Invalid UR12e output gradient norm: {grad_norm}")
    measure("optimizer_step", optimizer.step)
    update_norm = float((projection.detach().float() - initial.float()).norm())
    if not math.isfinite(update_norm) or update_norm <= 0:
        raise ValueError(f"Invalid UR12e output change: {update_norm}")
    return {
        **numbers, "gradient_l2": grad_norm, "parameter_change_l2": update_norm,
        "trainable_parameters": projection.numel(), "trainable_parameter_name": PROJECTION,
        "prepared_latent_shape": list(prepared.latents.shape),
    }


def _write_and_reload_projection(policy, path):
    import torch
    from safetensors.torch import load_file, save_file

    projection = policy.get_parameter(PROJECTION)
    trained = projection.detach().cpu().contiguous().clone()
    save_file({PROJECTION: trained}, str(path))
    restored = load_file(str(path))
    if restored.keys() != {PROJECTION} or not torch.equal(restored[PROJECTION], trained):
        raise ValueError("Saved UR12e projection failed exact tensor comparison")
    with torch.no_grad():
        projection.copy_(restored[PROJECTION])


def _align_attention_dtypes(video_vae):
    from flux_action.models.video_vae import Natten3D

    # In v13 autocast runs RMSNorm in FP32. Preserve its computation precision,
    # then return the normalized queries/keys in the packed QKV input dtype.
    def restore_input_dtype(module, inputs, normalized):
        return normalized.to(inputs[0].dtype)

    count = 0
    for attention in video_vae.module.modules():
        if isinstance(attention, Natten3D) and attention.qk_norm:
            attention.q_norm.register_forward_hook(restore_input_dtype)
            attention.k_norm.register_forward_hook(restore_input_dtype)
            count += 1
    return count


def run_pilot_step(weights_dir: Path, window_path: Path, output_dir: Path, *, seed: int = 42) -> dict:
    import torch

    os.environ["F3_NATTEN_BACKEND"] = "flex-fna"
    os.environ["HF_HUB_OFFLINE"] = "1"
    from flux_action.policy import FluxActionPolicy

    weights_dir, window_path, output_dir = map(Path, (weights_dir, window_path, output_dir))
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Real FLUX training pilot needs a BF16-capable CUDA GPU")
    if output_dir.exists():
        raise FileExistsError(f"Pilot output directory already exists: {output_dir}")
    torch.manual_seed(seed)
    batch, bounds = _load_transition(window_path)
    config = _configure(weights_dir, bounds, seed)
    output_dir.mkdir(parents=True, exist_ok=False)
    timings, memory = {}, {}

    def measure(stage, operation):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        print(json.dumps({"pilot_stage_started": stage}), flush=True)
        value = operation()
        torch.cuda.synchronize()
        timings[stage] = time.perf_counter() - start
        memory[stage] = {
            "cuda_allocated_peak_bytes": torch.cuda.max_memory_allocated(),
            "cuda_reserved_peak_bytes": torch.cuda.max_memory_reserved(),
            "process_rss_high_water_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if sys.platform == "darwin" else 1024),
        }
        print(json.dumps({"pilot_stage_completed": stage, "seconds": timings[stage], **memory[stage]}), flush=True)
        return value

    policy = measure("load", lambda: FluxActionPolicy(config).to("cuda"))
    aligned_layers = _align_attention_dtypes(policy.video_vae)
    result = _train_projection(policy, batch, measure)
    overlay = output_dir / "ur12e_projection.safetensors"
    _write_and_reload_projection(policy, overlay)
    observation = {key: batch[key][:, 0].to("cuda") for key in CAMERAS}
    observation.update(state=batch["state"][:, 0].to("cuda"), task=batch["task"])
    policy.eval()
    prediction = measure("inference_after_reload", lambda: policy.predict_action_chunk(observation))
    if tuple(prediction.shape) != (1, 1, 7) or not torch.isfinite(prediction).all():
        raise ValueError("Reloaded projection failed native finite seven-channel prediction")
    train_seconds = sum(timings[k] for k in ("encode", "forward", "backward", "optimizer_step"))
    inventory = weights_dir / "inventory.json"
    report = {
        "upstream_source_revision": UPSTREAM_REVISION, "expected_base_model_revision": PINNED_FLUX_BASE_SHA,
        "expected_dataset_revision": PINNED_DATASET_SHA, "window_sha256": _sha256(window_path),
        "weight_inventory_sha256": _sha256(inventory) if inventory.is_file() else None,
        "seed": seed, "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda, "natten_backend": "flex-fna", "optimizer": "SGD",
        "learning_rate": LEARNING_RATE, "steps": 1, "source_horizon": 16, "trained_horizon": 1,
        "source_action_index": 0, "source_frame_indices": [0, 1], "instruction": batch["task"][0],
        "label_provenance": "real_achieved_proxy_increments", "policy_config": config.to_dict(),
        "projection_file": overlay.name, "projection_sha256": _sha256(overlay),
        "projection_reload_verified": True, "prediction_after_reload": prediction.detach().cpu().tolist(),
        "stage_seconds": timings, "stage_memory": memory, "vae_qk_norm_aligned_layers": aligned_layers,
        "end_to_end_training_windows_per_second": 1 / train_seconds, **result,
    }
    # Presence of the report is the completion marker; never expose partial JSON.
    pending = output_dir / ".report.json.tmp"
    pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    pending.rename(output_dir / "report.json")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", required=True, type=Path)
    parser.add_argument("--window", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = run_pilot_step(args.weights_dir, args.window, args.output_dir, seed=args.seed)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
