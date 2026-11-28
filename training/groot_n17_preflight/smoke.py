"""Private architecture smoke with public checkpoint and explicit processor adapter."""

import dataclasses
import json
import resource
import sys
import time
import traceback
from pathlib import Path

from adapter import normalized_state, normalized_targets

sys.path.insert(0, "/source")
root = Path("/weights")
out = Path("/artifacts")
out.mkdir(exist_ok=True)


def write(name, data):
    (out / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def main():
    import numpy as np
    import torch
    import transformers
    from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
    from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
    from PIL import Image
    from safetensors.torch import load_file, save_file
    from transformers import (
        Qwen3VLConfig,
        Qwen3VLForConditionalGeneration,
        Qwen3VLProcessor,
    )
    from transformers.feature_extraction_utils import BatchFeature

    started = time.monotonic()
    processor = Qwen3VLProcessor.from_pretrained(
        root / "public_qwen_processor", local_files_only=True
    )
    qwen_config = Qwen3VLConfig.from_pretrained(
        root / "public_qwen_processor", local_files_only=True
    )
    qwen_config._attn_implementation = "sdpa"

    def public_construct(cls, name, **kwargs):
        return cls(qwen_config).to(dtype=torch.bfloat16).eval()

    Qwen3VLForConditionalGeneration.from_pretrained = classmethod(public_construct)
    Qwen3VLProcessor.from_pretrained = classmethod(
        lambda cls, *args, **kwargs: processor
    )
    raw = json.loads((root / "checkpoint/config.json").read_text())
    raw.update(
        use_flash_attention=False,
        tune_llm=False,
        tune_visual=False,
        backbone_trainable_params_fp32=False,
    )
    fields = {f.name for f in dataclasses.fields(Gr00tN1d7Config)}
    config = Gr00tN1d7Config(**{k: v for k, v in raw.items() if k in fields})
    for key, value in raw.items():
        if key not in fields:
            setattr(config, key, value)
    with torch.device("cuda"):
        model = Gr00tN1d7(
            config, transformers_loading_kwargs={"local_files_only": True}
        )
    checkpoint = {}
    for shard in sorted((root / "checkpoint").glob("model-*.safetensors")):
        checkpoint.update(load_file(shard, device="cuda"))
    model.load_state_dict(checkpoint, strict=True, assign=True)
    del checkpoint
    model.to(dtype=torch.bfloat16).eval().requires_grad_(False)
    torch.cuda.synchronize()
    loaded = time.monotonic() - started
    print(
        "LOADED "
        + json.dumps(
            {
                "seconds": loaded,
                "params": sum(p.numel() for p in model.parameters()),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "gpu": torch.cuda.get_device_name(),
            }
        ),
        flush=True,
    )
    sample = np.load("/inputs/training-window.npz")
    info = json.loads(Path("/inputs/training-window.json").read_text())
    current, goals, state, actions = (
        sample[k] for k in ("images", "goal_images", "state", "action")
    )

    def make_input(swap=False):
        images = [
            Image.fromarray(x).resize((256, 256))
            for x in [*current, *(current if swap else goals)]
        ]
        content = [
            {
                "type": "text",
                "text": info["instruction"]
                + " Current cameras: wrist, left, right. Then goal cameras: wrist, left, right.",
            }
        ]
        content += [{"type": "image", "image": im} for im in images]
        text = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = processor(text=[text], images=images, return_tensors="pt").to("cuda")
        inputs = {
            k: v.to(dtype=torch.bfloat16) if v.is_floating_point() else v
            for k, v in inputs.items()
        }
        norm = normalized_state(state)
        inputs.update(
            state=torch.tensor(norm, device="cuda", dtype=torch.bfloat16),
            embodiment_id=torch.tensor([10], device="cuda", dtype=torch.long),
        )
        return inputs

    evidence = []
    outputs = []
    for case in ("cold", "warm", "goal_swap"):
        inputs = make_input(case == "goal_swap")
        torch.manual_seed(1729)
        begin = time.monotonic()
        with torch.inference_mode():
            result = model.get_action(inputs)["action_pred"]
        torch.cuda.synchronize()
        outputs.append(result.detach().float().cpu().numpy())
        evidence.append(
            {
                "case": case,
                "seconds": time.monotonic() - begin,
                "shape": list(result.shape),
                "finite": bool(torch.isfinite(result).all()),
                "min": float(result.min()),
                "max": float(result.max()),
            }
        )
        print("INFERRED " + json.dumps(evidence[-1]), flush=True)
    with torch.no_grad():
        features = model.backbone(BatchFeature(data=make_input()))
    features = BatchFeature(data={k: v.detach() for k, v in features.items()})
    target_np, mask_np = normalized_targets(actions)
    target = torch.tensor(target_np, device="cuda", dtype=torch.bfloat16)
    mask = torch.tensor(mask_np, device="cuda", dtype=torch.bfloat16)
    ai = BatchFeature(
        data={
            "state": make_input()["state"],
            "embodiment_id": torch.tensor([10], device="cuda"),
            "action": target,
            "action_mask": mask,
        }
    )
    parameter = model.action_head.action_decoder.layer2.b
    parameter.data = parameter.data.float()
    parameter.requires_grad_(True)
    before = parameter.detach().clone()
    optimizer = torch.optim.SGD([parameter], lr=0.001)
    torch.manual_seed(1729)
    begin = time.monotonic()
    with torch.enable_grad():
        loss = model.action_head(features, ai)["loss"]
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    change = (parameter - before).float()
    update = {
        "loss": float(loss),
        "changed_values": int((change != 0).sum()),
        "l2": float(change.norm()),
        "seconds": time.monotonic() - begin,
    }
    print("UPDATED " + json.dumps(update), flush=True)
    save_file(
        {"action_decoder_layer2_bias": parameter.detach().cpu().contiguous()},
        out / "smoke-updated-bias.safetensors",
    )
    np.savez(
        out / "outputs.npz", cold=outputs[0], warm=outputs[1], goal_swap=outputs[2]
    )
    report = {
        "model_load_s": loaded,
        "inference": evidence,
        "repeat_identical": bool(np.array_equal(outputs[0], outputs[1])),
        "goal_swap_l2": float(np.linalg.norm(outputs[0] - outputs[2])),
        "update": update,
        "trained_parameter": "action_head.action_decoder.layer2.b",
        "trainable_parameter_count": parameter.numel(),
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
        "peak_host_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "semantic_status": "Custom UR12e slot adapter and public Qwen processor uncalibrated; no robot execution",
    }
    write("report.json", report)
    print("RESULT " + json.dumps(report), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        report = {"error": repr(exc), "traceback": traceback.format_exc()}
        write("error.json", report)
        print("FAILED " + json.dumps(report), flush=True)
        raise
