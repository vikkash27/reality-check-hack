"""Offline UR12e action interface and real output-layer update."""

import hashlib
import importlib
import json
import resource
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import AutoModelForImageTextToText, AutoProcessor
from constants import MODEL_SHA, REMOTE

OUT = Path("/scratch/probe-output")
OUT.mkdir(parents=True, exist_ok=False)
ROOT = Path("/weights") / REMOTE / "snapshot"
SAMPLE = Path("/inputs/sample")
TAG = "ur12e_command_increment"
report = dict(model=MODEL_SHA, events=[])


def emit(kind, **data):
    report["events"].append(dict(kind=kind, **data))
    (OUT / "result.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(kind, json.dumps(data, allow_nan=False), flush=True)


def checksum(module):
    digest = hashlib.sha256()
    for name, param in module.state_dict().items():
        digest.update(name.encode())
        digest.update(
            param.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        )
    return digest.hexdigest()


def run():
    Path("/scratch/xdg/torch/kernels").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(8831)
    started = time.monotonic()
    emit(
        "RUNTIME",
        torch=torch.__version__,
        transformers=importlib.import_module("transformers").__version__,
        device=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
    )
    processor = AutoProcessor.from_pretrained(
        ROOT, trust_remote_code=True, local_files_only=True, extra_special_tokens={}
    )
    model = (
        AutoModelForImageTextToText.from_pretrained(
            ROOT,
            trust_remote_code=True,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .to("cuda")
        .eval()
    )
    model.requires_grad_(False)
    implementation = importlib.import_module(model.__class__.__module__)
    dtype = next(model.parameters()).dtype

    def move(inputs, device):
        result = {}
        for key, value in inputs.items():
            if torch.is_tensor(value):
                value = value.to(device)
                if value.is_floating_point():
                    value = value.to(dtype)
            result[key] = value
        return result

    model._move_inputs_to_device = move
    limits = [2 * np.pi, 2 * np.pi, np.deg2rad(160), 2 * np.pi, 2 * np.pi, 2 * np.pi]

    def stats(lo, hi):
        return dict(min=lo, max=hi, q01=lo, q99=hi)

    metadata = dict(
        action_horizon=4,
        n_action_steps=4,
        setup_type="single ur12e robotic arm with robotiq gripper",
        control_mode="commanded joint target increments radians and absolute gripper opening",
        camera_keys=[
            "current_wrist",
            "current_left",
            "current_right",
            "goal_wrist",
            "goal_left",
            "goal_right",
        ],
        action_stats=stats([-0.05] * 6 + [0.0], [0.05] * 6 + [1.0]),
        state_stats=stats([-x for x in limits] + [0.0], limits + [1.0]),
    )
    custom = dict(
        format="molmoact2_norm_stats.v1",
        norm_mode="q01_q99",
        metadata_by_tag={TAG: metadata},
    )
    model._molmoact2_robot_stats = implementation._RobotStats(custom)
    torch.cuda.synchronize()
    emit(
        "LOADED",
        seconds=time.monotonic() - started,
        parameters=sum(p.numel() for p in model.parameters()),
        dtype=str(dtype),
        weight_source=str(ROOT),
        custom_ur_stats=custom,
        compatibility_edits=[
            "instance floating input cast to model dtype",
            "explicit new UR12e stats object",
        ],
    )
    example = json.loads((SAMPLE / "sample.json").read_text())
    images = [
        Image.open(SAMPLE / f"{phase}-{view}.jpg").convert("RGB")
        for phase in ("images", "goal")
        for view in ("wrist", "left", "right")
    ]
    state = np.asarray(
        [*example["proprio"]["joint_pos"], example["proprio"]["gripper"]], np.float32
    )
    task = (
        "Images 1, 2, 3 are current wrist, left, right views. Images 4, 5, 6 show the desired completed scene from wrist, left, right cameras. "
        + example["instruction"]
    )

    def act(pictures):
        start = time.monotonic()
        output = model.predict_action(
            processor=processor,
            images=pictures,
            task=task,
            state=state,
            norm_tag=TAG,
            inference_action_mode="continuous",
            num_steps=10,
            n_action_steps=4,
            enable_cuda_graph=False,
            generator=torch.Generator(device="cuda").manual_seed(8831),
        )
        torch.cuda.synchronize()
        return output.actions.detach().cpu().float().numpy(), time.monotonic() - start

    with torch.inference_mode():
        cold, cold_s = act(images)
        warm, warm_s = act(images)
        repeat, repeat_s = act(images)
        swapped, swapped_s = act(images[:3] + images[3:][::-1])
    emit(
        "INFERRED",
        shape=list(cold.shape),
        cold_s=cold_s,
        warm_s=warm_s,
        warm_repeat_s=repeat_s,
        goal_swap_s=swapped_s,
        repeat_max_abs=float(np.max(abs(warm - repeat))),
        goal_camera_swap_max_abs=float(np.max(abs(warm - swapped))),
        actions=warm.tolist(),
        finite=bool(np.isfinite(warm).all()),
        joint_max=float(abs(warm[..., :6]).max()),
        grip_min=float(warm[..., 6].min()),
        grip_max=float(warm[..., 6].max()),
    )
    norm = model._get_robot_stats().normalize_state(state, TAG)
    state_text = implementation._build_discrete_state_string(
        norm, model.config.num_state_tokens
    )
    text = implementation._build_robot_text(
        task=task,
        style="robot_action",
        discrete_state_string=state_text,
        setup_type=metadata["setup_type"],
        control_mode=metadata["control_mode"],
        add_setup_tokens=True,
        add_control_tokens=True,
        num_images=6,
    )
    inputs = move(processor(text=text, images=images, return_tensors="pt"), "cuda")
    inputs = model._drop_trivial_attention_mask(inputs)
    expert = model.model._require_action_expert()
    with torch.no_grad():
        output = model.model(**inputs, use_cache=True)
        kv = [
            (k.detach(), v.detach())
            for k, v in model.model._extract_kv_states(output.past_key_values)
        ]
        attention = model.model._get_encoder_attention_mask(
            inputs["input_ids"], inputs.get("attention_mask")
        )
        context = expert.prepare_context(
            encoder_kv_states=kv,
            encoder_attention_mask=attention,
            batch_size=1,
            seq_len=4,
            device=torch.device("cuda"),
            dtype=dtype,
        )
    layer = expert.final_layer.linear
    layer.float().requires_grad_(True)
    before = checksum(layer)
    actions = np.asarray(example["actions"], np.float32)[:4]
    assert actions.shape == (4, 7) and np.isfinite(actions).all()
    assert (
        abs(actions[:, :6]).max() <= 0.050001
        and actions[:, 6].min() >= 0
        and actions[:, 6].max() <= 1
    )
    target = actions.copy()
    target[:, :6] /= 0.05
    target[:, 6] = target[:, 6] * 2 - 1
    padded = np.zeros((1, 4, 32), np.float32)
    padded[:, :, :7] = target
    desired = torch.as_tensor(padded, device="cuda", dtype=dtype)
    noise = torch.randn_like(desired)
    timestep = torch.full((1,), 0.5, device="cuda")
    mixed = 0.5 * noise + 0.5 * desired
    velocity = (desired - noise).float()
    hook = layer.register_forward_pre_hook(lambda _module, args: (args[0].float(),))
    optimizer = torch.optim.AdamW(layer.parameters(), lr=1e-4, weight_decay=0.0)
    losses = []
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        prediction = expert.forward_with_context(mixed, timestep, context=context)
        loss = (prediction[:, :, :7] - velocity[:, :, :7]).square().mean()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    after = checksum(layer)
    hook.remove()
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in layer.state_dict().items()},
        OUT / "action-output-update.safetensors",
    )
    emit(
        "UPDATED",
        parameter_count=sum(p.numel() for p in layer.parameters()),
        changed=before != after,
        before_sha256=before,
        after_sha256=after,
        loss=losses,
        teacher_sample=example,
        trainable="model.action_expert.final_layer.linear",
        steps=3,
        frozen="vision, language, action transformer, action input and modulation weights",
    )
    emit(
        "DONE",
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        host_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        total_s=time.monotonic() - started,
    )


try:
    run()
except Exception as exc:
    emit(
        "FAILED",
        error_type=type(exc).__name__,
        message=str(exc),
        traceback=traceback.format_exc(),
    )
    raise
