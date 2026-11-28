"""Bounded training of MolmoAct2's native action expert on verified robot windows."""

import argparse
import importlib
import json
from pathlib import Path
import resource
import time

import numpy as np
from PIL import Image
from safetensors.torch import save_file, load_file
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from constants import MODEL_SHA, REMOTE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--updates", type=int, default=96)
    parser.add_argument("--init-expert", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(model=MODEL_SHA, events=[])

    def record(kind, **details):
        event = dict(kind=kind, **details)
        report["events"].append(event)
        (args.output / "training.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(kind, json.dumps(details, allow_nan=False), flush=True)

    torch.manual_seed(8827)
    root = Path("/weights") / REMOTE / "snapshot"
    processor = AutoProcessor.from_pretrained(
        root, trust_remote_code=True, local_files_only=True, extra_special_tokens={}
    )
    model = (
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
    model.requires_grad_(False)
    code = importlib.import_module(model.__class__.__module__)
    expert = model.model._require_action_expert().float()
    if args.init_expert:
        expert.load_state_dict(load_file(args.init_expert, device="cuda"), strict=True)
    expert.requires_grad_(True)
    layers = sum(p.numel() for p in expert.parameters())
    limits = np.array(
        [2 * np.pi, 2 * np.pi, np.deg2rad(160), 2 * np.pi, 2 * np.pi, 2 * np.pi, 1.0],
        np.float32,
    )
    record(
        "LOADED",
        requested="B200 with H200 fallback",
        assigned=torch.cuda.get_device_name(),
        torch=torch.__version__,
        transformers=importlib.import_module("transformers").__version__,
        load_s=time.monotonic() - started,
        total_params=sum(p.numel() for p in model.parameters()),
        trainable_params=layers,
        precision="BF16 frozen VLM, FP32 native action expert and AdamW states",
        batch=1,
        gradient_accumulation=2,
    )
    cached = {"train": [], "dev": []}
    cache_start = time.monotonic()
    for split in cached:
        for path in sorted((args.data / split).glob("*/sample.json")):
            sample = json.loads(path.read_text())
            assert (
                sample["success"]
                and sample["frame"] >= 0
                and sample["partition"] == split
            )
            actions = np.asarray(sample["actions"], np.float32)
            assert actions.shape == (16, 7) and np.isfinite(actions).all()
            assert (
                abs(actions[:, :6]).max() <= 0.050001
                and actions[:, 6].min() >= 0
                and actions[:, 6].max() <= 1
            )
            normalized_state = (
                np.r_[sample["proprio"]["joint_pos"], sample["proprio"]["gripper"]]
                / limits
            )
            normalized_state[-1] = 2 * sample["proprio"]["gripper"] - 1
            state_text = code._build_discrete_state_string(
                np.clip(normalized_state, -1, 1), model.config.num_state_tokens
            )
            task = (
                "Images 1, 2, 3 are current wrist, left, right views. Images 4, 5, 6 are the desired completed scene from wrist, left, right. "
                + sample["instruction"]
            )
            text = code._build_robot_text(
                task=task,
                style="robot_action",
                discrete_state_string=state_text,
                setup_type="single ur12e robotic arm with robotiq gripper",
                control_mode="commanded joint target increments radians and absolute gripper opening",
                add_setup_tokens=True,
                add_control_tokens=True,
                num_images=6,
            )
            images = [
                Image.open(path.parent / f"{phase}-{view}.jpg").convert("RGB")
                for phase in ("images", "goal")
                for view in ("wrist", "left", "right")
            ]
            inputs = processor(text=text, images=images, return_tensors="pt")
            inputs = {
                k: v.to(
                    device="cuda",
                    dtype=torch.bfloat16 if v.is_floating_point() else v.dtype,
                )
                if torch.is_tensor(v)
                else v
                for k, v in inputs.items()
            }
            inputs = model._drop_trivial_attention_mask(inputs)
            with torch.no_grad():
                output = model.model(**inputs, use_cache=True)
                kv = [
                    (k.detach().float(), v.detach().float())
                    for k, v in model.model._extract_kv_states(output.past_key_values)
                ]
                mask = model.model._get_encoder_attention_mask(
                    inputs["input_ids"], inputs.get("attention_mask")
                )
            target = torch.zeros((1, 16, 32), device="cuda", dtype=torch.float32)
            target[0, :, :6] = torch.as_tensor(actions[:, :6] / 0.05, device="cuda")
            target[0, :, 6] = torch.as_tensor(actions[:, 6] * 2 - 1, device="cuda")
            cached[split].append(
                dict(
                    parent=sample["seed"],
                    job=sample["job"],
                    kv=kv,
                    mask=mask,
                    target=target,
                )
            )
            del output, inputs
    all_parents = {s: {r["parent"] for r in rows} for s, rows in cached.items()}
    assert not all_parents["train"] & all_parents["dev"]
    record(
        "DATA",
        counts={s: len(r) for s, r in cached.items()},
        parents={s: sorted(ids) for s, ids in all_parents.items()},
        cache_s=time.monotonic() - cache_start,
        jobs={s: sorted({r["job"] for r in rows}) for s, rows in cached.items()},
    )

    def loss_for(row, seed):
        generator = torch.Generator(device="cuda").manual_seed(seed)
        target = row["target"]
        noise = torch.randn(
            target.shape, device="cuda", dtype=torch.float32, generator=generator
        )
        noise[:, :, 7:] = 0
        timestep = torch.full((1,), 0.5, device="cuda")
        mixed = (target + noise) * 0.5
        predicted = expert(
            mixed,
            timestep,
            encoder_kv_states=row["kv"],
            encoder_attention_mask=row["mask"],
        )
        return (predicted[:, :, :7] - (target - noise)[:, :, :7]).square().mean()

    def score(rows):
        expert.eval()
        with torch.no_grad():
            return float(
                torch.stack([loss_for(r, 8100 + i) for i, r in enumerate(rows)]).mean()
            )

    initial_dev = score(cached["dev"])
    initial_train = score(cached["train"])
    original = expert.final_layer.linear.weight.detach().clone()
    optimizer = torch.optim.AdamW(expert.parameters(), lr=2e-5, weight_decay=0.001)
    losses = []
    fit_started = time.monotonic()
    optimizer.zero_grad(set_to_none=True)
    best_dev = initial_dev
    best_update = 0
    for step in range(args.updates):
        expert.train()
        row = cached["train"][step % len(cached["train"])]
        loss = loss_for(row, 9000 + step)
        (loss / 2).backward()
        if step % 2 == 1:
            torch.nn.utils.clip_grad_norm_(expert.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        if (step + 1) % 24 == 0:
            validation = score(cached["dev"])
            record(
                "UPDATE",
                examples=step + 1,
                optimizer_updates=(step + 1) // 2,
                last_loss=losses[-1],
                dev_loss=validation,
                examples_per_s=(step + 1) / (time.monotonic() - fit_started),
                peak_gpu_bytes=torch.cuda.max_memory_allocated(),
            )
            if validation < best_dev:
                best_dev = validation
                best_update = (step + 1) // 2
                save_file(
                    {
                        k: v.detach().cpu().contiguous()
                        for k, v in expert.state_dict().items()
                    },
                    args.output / "action-expert.safetensors",
                    metadata={
                        "base": MODEL_SHA,
                        "precision": "float32",
                        "update": str(best_update),
                    },
                )
    if best_update == 0:
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in expert.state_dict().items()},
            args.output / "last-action-expert.safetensors",
        )
        filename = "last-action-expert.safetensors"
    else:
        filename = "action-expert.safetensors"
    path = args.output / filename
    with path.open("rb") as f:
        digest = __import__("hashlib").file_digest(f, "sha256").hexdigest()
    record(
        "FINISHED",
        initial_train_loss=initial_train,
        final_train_loss=score(cached["train"]),
        initial_dev_loss=initial_dev,
        best_dev_loss=best_dev,
        final_dev_loss=score(cached["dev"]),
        best_update=best_update,
        optimizer_updates=args.updates // 2,
        trainable_params=layers,
        output_projection_max_change=float(
            (original - expert.final_layer.linear.weight).abs().max()
        ),
        file=filename,
        checkpoint_sha256=digest,
        checkpoint_bytes=path.stat().st_size,
        fit_s=time.monotonic() - fit_started,
        total_s=time.monotonic() - started,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        host_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        note="16-step windows from successful training parents only. Phase coverage and consumed frames are recorded in the dataset manifest.",
        initialization=str(args.init_expert) if args.init_expert else MODEL_SHA,
    )


if __name__ == "__main__":
    main()
