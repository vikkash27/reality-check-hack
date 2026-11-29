"""Build a standalone, read-only SmolVLA inference snapshot from a LeRobot checkpoint."""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import math
from pathlib import Path
import shutil


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json_object(path):
    try:
        value = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return value if isinstance(value, dict) else None


def checkpoint_name(receipt, marker, step, manifest_sha, smoke_export):
    mode = "pipeline_smoke_excluded_from_production" if smoke_export else "training"
    if (receipt is None or receipt.get("state") != "completed" or type(receipt.get("exit_code")) is not int or receipt["exit_code"] != 0
            or receipt.get("mode") != mode or receipt.get("train_manifest_sha256") != manifest_sha
            or not isinstance(receipt.get("function_call"), str)
            or not receipt["function_call"].startswith("fc-")
            or not isinstance(receipt.get("gpus"), list) or len(receipt["gpus"]) != 1
            or not isinstance(receipt["gpus"][0], str)
            or not any(device in receipt["gpus"][0].upper().split() for device in ("H100", "L4", "A10", "A10G"))
            or type(receipt.get("last_committed_optimizer_step")) is not int
            or receipt["last_committed_optimizer_step"] < step):
        return None
    if (not marker or marker.get("optimizer_step") != step or not isinstance(marker.get("training_metadata"), dict)
            or marker["training_metadata"].get("step") != step
            or not isinstance(marker.get("files"), dict) or not marker["files"]):
        return None
    name = marker.get("checkpoint")
    if not isinstance(name, str) or not name.isdecimal() or int(name) != step:
        return None
    return name


def completed_checkpoint(run, step, manifest_sha, smoke_export):
    receipt = read_json_object(run / "receipt.json")
    marker = read_json_object(run / "committed-checkpoints" / f"{step:08d}.json")
    name = checkpoint_name(receipt, marker, step, manifest_sha, smoke_export)
    if name is None:
        return None
    directory = run / "output" / "checkpoints" / name
    if not directory.is_dir() or directory.is_symlink():
        return None
    return receipt, marker, directory


def complete_runtime_report(path, export_sha):
    report = read_json_object(path)
    if (not report or report.get("mode") != "non_promotable_offline_checkpoint_smoke"
            or report.get("model_export_sha256") != export_sha or report.get("chunk_actions") != 16
            or report.get("repeat_identical") is not True or report.get("device") not in {"cpu", "cuda"}
            or type(report.get("peak_rss_kib")) is not int or report["peak_rss_kib"] <= 0):
        return None
    timings = ("load_seconds", "first_act_seconds", "next_act_seconds_includes_memo_check")
    if any(type(report.get(key)) not in (int, float) or not math.isfinite(report[key]) or report[key] < 0
           for key in timings):
        return None
    return report


def publish_staged_release(staging, destination, result):
    if destination.exists():
        return False
    candidate = staging / ".READY.json.tmp"
    candidate.write_text(json.dumps(result, indent=2) + "\n")
    candidate.replace(staging / "READY.json")
    try:
        staging.rename(destination)
    except OSError as error:
        if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
            raise
        return False
    return True


def export(checkpoint, processor, run_receipt, output):
    receipt = json.loads(run_receipt.read_text())
    if receipt["state"] != "completed" or receipt.get("exit_code") != 0 or receipt["action_semantics"] != (
        "verified_applied_commanded_joint_increments_rad_and_absolute_gripper"
    ):
        raise ValueError("Require a saved checkpoint from the audited increment run")
    checkpoint = checkpoint.resolve()
    prefix = run_receipt.parent.resolve() / "output" / "checkpoints"
    if not checkpoint.is_relative_to(prefix) or not checkpoint.parent.name.isdecimal():
        raise ValueError("Checkpoint must be an immutable numbered run checkpoint")
    config = json.loads((checkpoint / "config.json").read_text())
    if (config["type"], config["chunk_size"], config["n_action_steps"]) != ("smolvla", 32, 16):
        raise ValueError("Unexpected SmolVLA policy export config")
    output.mkdir(parents=True, exist_ok=False)
    model = output / "policy"
    model.mkdir()
    local_proc = output / "processor"
    local_proc.mkdir()
    for name in ("model.safetensors", "config.json", "policy_preprocessor.json", "policy_postprocessor.json"):
        shutil.copy2(checkpoint / name, model / name)
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        config_path = model / name
        pipeline = json.loads(config_path.read_text())
        for step in pipeline["steps"]:
            if step.get("state_file"):
                state = Path(step["state_file"])
                if state.name != str(state):
                    raise ValueError(f"Nonlocal processor state file {state}")
                shutil.copy2(checkpoint / state, model / state)
            artifacts = step.get("artifacts", {})
            for relative in artifacts.values():
                source = checkpoint / relative
                target = model / relative
                if not source.resolve().is_relative_to(checkpoint) or not target.is_relative_to(model):
                    raise ValueError(f"Nonlocal processor artifact {relative}")
                if source.is_dir():
                    shutil.copytree(source, target, dirs_exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
            if step.get("registry_name") == "tokenizer_processor" and "tokenizer_name" not in artifacts:
                step["config"]["tokenizer_name"] = "/weights/processor"
        config_path.write_text(json.dumps(pipeline, indent=2) + "\n")
    config["vlm_model_name"] = "/weights/processor"
    config["load_vlm_weights"] = False
    config["push_to_hub"] = False
    (model / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for path in sorted(processor.iterdir()):
        if path.is_file() and (path.suffix in (".json", ".txt", ".md") or path.name == "LICENSE"):
            shutil.copy2(path, local_proc / path.name)
    attribution = output / "attribution.json"
    attribution.write_text(json.dumps({
        "lerobot/smolvla_base": {"revision": receipt["base_revision"], "license": "Apache-2.0"},
        "HuggingFaceTB/SmolVLM2-500M-Video-Instruct": {"revision": receipt["processor_revision"], "license": "Apache-2.0"},
    }, indent=2) + "\n")
    (output / "policy_config.json").write_text(json.dumps({
        "config_version": 1, "backend": "smolvla", "chunk_size": 16,
    }, indent=2) + "\n")
    summary = {
        "schema": "rc-smolvla-export-v1", "action_semantics": receipt["action_semantics"],
        "checkpoint_step": int(checkpoint.parent.name),
        "code_revision": receipt["code_revision"],
        "source_run": receipt["run_id"],
        "training_mode": receipt["mode"],
        "train_manifest_sha256": receipt["train_manifest_sha256"], "runtime_image": receipt["runtime_image"],
        "files": {str(path.relative_to(output)): digest(path) for path in sorted(output.rglob("*")) if path.is_file()},
    }
    (output / "smolvla_export.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "processor", "run_receipt", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.checkpoint, args.processor, args.run_receipt, args.output), indent=2))
