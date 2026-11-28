"""One exact-v13 native Xiaomi action decode smoke. No UR actuation adapter."""

import json
import resource
import time
import traceback
from pathlib import Path

ROOT = Path("/weights/checkpoint")
OUT = Path("/scratch/evidence")
OUT.mkdir(parents=True, exist_ok=True)


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def main():
    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    report = {
        "runtime": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(),
        },
        "state_status": "Synthetic VLABench Cartesian/Euler/gripper schema, no mapping of UR12e proprioception",
        "attention": "eager",
        "cases": [],
    }
    print("START " + json.dumps(report), flush=True)
    begin = time.monotonic()
    processor = AutoProcessor.from_pretrained(
        ROOT, trust_remote_code=True, use_fast=False, local_files_only=True
    )
    report["processor_load_s"] = time.monotonic() - begin
    report["robot_types"] = processor.list_robot_types()
    print(
        "PROCESSOR "
        + json.dumps(
            {
                "seconds": report["processor_load_s"],
                "robot_types": report["robot_types"],
            }
        ),
        flush=True,
    )
    begin = time.monotonic()
    model = AutoModel.from_pretrained(
        ROOT,
        trust_remote_code=True,
        attn_implementation="eager",
        dtype=torch.bfloat16,
        device_map="cuda",
        local_files_only=True,
    )
    model.eval().requires_grad_(False)
    torch.cuda.synchronize()
    report["model_load_s"] = time.monotonic() - begin
    report["parameter_count"] = sum(p.numel() for p in model.parameters())
    print(
        "LOADED "
        + json.dumps(
            {"seconds": report["model_load_s"], "parameters": report["parameter_count"]}
        ),
        flush=True,
    )
    photo = np.load("/inputs/real-rgb-window.npz")
    instruction = json.loads(Path("/inputs/real-rgb-window.json").read_text())[
        "instruction"
    ]
    synthetic_state = np.zeros((1, 1, 60), np.float32)
    synthetic_state[0, 0, :7] = [0.45, 0.0, 0.30, 0.0, 0.0, 0.0, 0.04]
    report["raw_native_state"] = synthetic_state[0, 0, :7].tolist()
    outputs = {}

    def inputs_for(goals):
        images = [Image.fromarray(x).resize((256, 256)) for x in photo["images"]]
        labels = ["Current wrist camera", "Current left camera", "Current right camera"]
        if goals is not None:
            images += [
                Image.fromarray(x).resize((256, 256))
                for x in photo["images" if goals == "swapped" else "goal_images"]
            ]
            labels += ["Goal wrist camera", "Goal left camera", "Goal right camera"]
        content = []
        for image, label in zip(images, labels, strict=True):
            content += [
                {"type": "text", "text": label + "\n"},
                {"type": "image", "image": image},
            ]
        content += [
            {
                "type": "text",
                "text": "\nGenerate robot actions for the task:\n"
                + instruction
                + " /no_cot",
            }
        ]
        messages = [
            {"role": "user", "content": content},
            {"role": "assistant", "content": [{"type": "text", "text": "<cot></cot>"}]},
        ]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            state=synthetic_state,
            robot_type="vlabench_choice",
        )
        inputs = {
            k: v.to("cuda", dtype=model.dtype)
            if torch.is_tensor(v) and v.is_floating_point()
            else v.to("cuda")
            if torch.is_tensor(v)
            else v
            for k, v in inputs.items()
        }
        inputs["seed"] = 42
        return inputs

    for case, goals in [
        ("native_three_view", None),
        ("six_view_cold", "original"),
        ("six_view_warm", "original"),
        ("goal_swap", "swapped"),
    ]:
        begin = time.monotonic()
        inputs = inputs_for(goals)
        torch.cuda.synchronize()
        prepare = time.monotonic() - begin
        begin = time.monotonic()
        with torch.inference_mode():
            raw = model(**inputs).actions
        torch.cuda.synchronize()
        infer = time.monotonic() - begin
        begin = time.monotonic()
        decoded = processor.decode_action(raw, robot_type="vlabench_choice")
        torch.cuda.synchronize()
        decoded_cpu = decoded.float().cpu().numpy()
        if decoded_cpu.shape != (1, 10, 60) or not np.isfinite(decoded_cpu).all():
            raise ValueError("Native decoded action contract failed")
        outputs[case] = decoded_cpu
        measured = {
            "case": case,
            "prepare_s": prepare,
            "inference_s": infer,
            "decode_s": time.monotonic() - begin,
            "shape": list(decoded_cpu.shape),
            "first_seven": decoded_cpu[0, 0, :7].tolist(),
            "min_first_seven": decoded_cpu[0, :, :7].min(0).tolist(),
            "max_first_seven": decoded_cpu[0, :, :7].max(0).tolist(),
        }
        report["cases"].append(measured)
        print("INFERRED " + json.dumps(measured), flush=True)
    report.update(
        repeat_identical=bool(
            np.array_equal(outputs["six_view_cold"], outputs["six_view_warm"])
        ),
        goal_swap_l2=float(
            np.linalg.norm(outputs["six_view_cold"] - outputs["goal_swap"])
        ),
        peak_cuda_bytes=torch.cuda.max_memory_allocated(),
        peak_host_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        actuation_status="No decoded Cartesian or gripper output was sent to a robot or simulator controller",
    )
    np.savez(OUT / "decoded-actions.npz", **outputs)
    save("report.json", report)
    print("RESULT " + json.dumps(report), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        data = {"error": repr(error), "traceback": traceback.format_exc()}
        save("error.json", data)
        print("FAILED " + json.dumps(data), flush=True)
        raise
