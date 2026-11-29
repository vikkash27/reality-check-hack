"""Run isolated SmolVLA training with the organiser's LeRobot runtime."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time

import modal

BASE_REVISION = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
PROCESSOR_REVISION = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
POLICY_IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
CAMERAS = ("wrist", "left", "right", "goal_wrist", "goal_left", "goal_right")
SEMANTICS = "post_action_absolute_commanded_joint_targets_rad_and_absolute_gripper"
PILOT = "g1-smolvla-pilot-native-20261129-v1"
DATA = Path("/data")
SOURCES = Path("/sources/pretrained/smolvla") / BASE_REVISION
PYTHON = "/opt/venv/bin/python"
SOURCE = Path(__file__).resolve()
DATA_VOLUME = modal.Volume.from_name("rc-data")
BASE_VOLUME = modal.Volume.from_name("reality-check-flux3-pilot")
APP = modal.App("rc-modular-smolvla-g1")
IMAGE = modal.Image.from_registry(
    POLICY_IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_dataset(root, manifest_sha, min_episodes, smoke):
    conversion = json.loads((root / "conversion.json").read_text())
    partition = conversion["partitions"]["train"]
    dataset = root / "train"
    manifest = dataset / "provenance/episodes.json"
    observed = digest(manifest)
    if observed != manifest_sha or observed != partition["manifest_sha256"]:
        raise ValueError(f"Train provenance SHA-256 mismatch: {observed}")
    if conversion["test_fixture"] or conversion["action_semantics"] != SEMANTICS:
        raise ValueError("Require actual episode labels with explicit commanded-target semantics")
    if conversion["fps"] != 20 or conversion["camera_order"] != list(CAMERAS[:3]):
        raise ValueError("Expected 20 Hz and wrist/left/right camera order")
    info = json.loads((dataset / "meta/info.json").read_text())
    if info["codebase_version"] != "v3.0" or info["fps"] != 20:
        raise ValueError("Expected 20 Hz LeRobot v3")
    if info["total_episodes"] != partition["episodes"] or info["total_frames"] != partition["frames"]:
        raise ValueError("Train partition sizes disagree with the conversion record")
    if not smoke and partition["episodes"] < min_episodes:
        raise ValueError(f"Need at least {min_episodes} audited training episodes")
    features = info["features"]
    for name in ("observation.state", "action"):
        if features[name]["shape"] != [7] or features[name]["dtype"] != "float32":
            raise ValueError(f"{name} must be seven float32 values")
    for name in CAMERAS:
        feature = features[f"observation.images.{name}"]
        if feature["dtype"] not in ("image", "video") or feature["shape"] not in ([360, 640, 3], [3, 360, 640]):
            raise ValueError(f"Invalid RGB stream: {name}")
    return dataset, partition, info


def prepare_base(base, processor, destination):
    destination.mkdir()
    for source in base.iterdir():
        if source.is_file():
            (destination / source.name).symlink_to(source)
    config_path = destination / "config.json"
    cfg = json.loads(config_path.read_text())
    config_path.unlink()
    cfg.update(
        device="cuda",
        push_to_hub=False,
        chunk_size=32,
        n_action_steps=16,
        resize_imgs_with_padding=[256, 256],
        scheduler_warmup_steps=100,
        scheduler_decay_steps=10000,
        vlm_model_name=str(processor),
        load_vlm_weights=False,
        input_features={
            "observation.state": {"type": "STATE", "shape": [7]},
            **{
                f"observation.images.{camera}": {"type": "VISUAL", "shape": [3, 360, 640]}
                for camera in CAMERAS
            },
        },
        output_features={"action": {"type": "ACTION", "shape": [7]}},
    )
    config_path.write_text(json.dumps(cfg, indent=2) + "\n")
    preprocessor = destination / "policy_preprocessor.json"
    processor_config = json.loads(preprocessor.read_text())
    tokenizers = [step for step in processor_config["steps"] if step.get("registry_name") == "tokenizer_processor"]
    if len(tokenizers) != 1:
        raise RuntimeError("Expected a single pinned SmolVLA tokenizer processor")
    tokenizers[0]["config"]["tokenizer_name"] = str(processor)
    preprocessor.unlink()
    preprocessor.write_text(json.dumps(processor_config, indent=2) + "\n")


def command(base, dataset, partition, output, *, batch, workers, steps, log, save):
    return [
        PYTHON, "-m", "torch.distributed.run", "--standalone", "--nnodes=1", "--nproc-per-node=4",
        "/opt/venv/bin/lerobot-train",
        f"--policy.path={base}", "--policy.push_to_hub=false",
        f"--dataset.root={dataset}", f"--dataset.repo_id={partition['repo_id']}", "--dataset.eval_split=0",
        "--accelerator.mixed_precision=bf16", f"--batch_size={batch}", f"--num_workers={workers}",
        f"--steps={steps}", f"--log_freq={log}", f"--save_freq={save}", "--env_eval_freq=0",
        "--eval_steps=0", "--trackio.enable=false", f"--output_dir={output}", "--job_name=rc-smolvla-g1",
        "--seed=20261129",
    ]


@APP.function(
    image=IMAGE,
    gpu="H100:4",
    cpu=16,
    memory=65536,
    timeout=8100,
    max_containers=1,
    volumes={"/data": DATA_VOLUME, "/sources": BASE_VOLUME.read_only()},
    block_network=True,
)
def train(run_id, dataset_path, manifest_sha, code_revision, min_episodes, smoke, max_seconds, steps, batch, workers):
    import importlib.metadata as md
    import torch

    root = DATA / dataset_path
    dataset, partition, info = verify_dataset(root, manifest_sha, min_episodes, smoke)
    if md.version("lerobot") != "0.7.0" or torch.cuda.device_count() != 4 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Smoke and training require LeRobot 0.7.0 and four visible bf16 CUDA devices")

    run = DATA / "training" / "g1-smolvla" / run_id
    run.mkdir(parents=True, exist_ok=False)
    base = Path("/tmp/g1-smolvla-base")
    prepare_base(SOURCES / "base", SOURCES / "processor", base)
    argv = command(base, dataset, partition, run / "output", batch=batch, workers=workers,
                   steps=steps, log=1 if smoke else 20, save=steps if smoke else 200)
    started = time.time()
    receipt = {
        "run_id": run_id, "dataset": dataset_path, "train_manifest_sha256": manifest_sha,
        "conversion_sha256": digest(root / "conversion.json"), "code_revision": code_revision,
        "launch_source_sha256": digest(SOURCE), "base_revision": BASE_REVISION,
        "processor_revision": PROCESSOR_REVISION, "runtime_image": POLICY_IMAGE,
        "torch": torch.__version__, "lerobot": md.version("lerobot"),
        "gpus": [torch.cuda.get_device_name(index) for index in range(4)],
        "mode": "pipeline_smoke_excluded_from_production" if smoke else "training",
        "episodes": info["total_episodes"], "frames": info["total_frames"], "global_batch": 4 * batch,
        "planned_steps": steps, "max_process_seconds": max_seconds, "command": argv,
        "state": "running", "started_at_unix": started,
    }
    receipt_path = run / "receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)
    DATA_VOLUME.commit()
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "1",
    }
    with (run / "train.log").open("wb") as log:
        process = subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + max_seconds
        import selectors
        import sys
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ)
        timed_out = False
        while selector.get_map():
            for key, _ in selector.select(1):
                output = os.read(key.fd, 65536)
                if output:
                    log.write(output)
                    log.flush()
                    sys.stdout.buffer.write(output)
                    sys.stdout.buffer.flush()
                else:
                    selector.unregister(key.fileobj)
            if time.monotonic() > deadline and process.poll() is None:
                timed_out = True
                os.killpg(process.pid, signal.SIGKILL)
        result = process.wait()
    receipt.update(state="completed" if result == 0 else ("timeout" if timed_out else "failed"),
                   exit_code=result, elapsed_seconds=round(time.time() - started, 2))
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    DATA_VOLUME.commit()
    print(json.dumps(receipt), flush=True)
    if result:
        raise RuntimeError(f"lerobot-train ended with {receipt['state']} ({result})")
    return receipt


@APP.local_entrypoint()
def main(run_id: str, dataset_path: str, manifest_sha: str, code_revision: str, smoke: bool = False,
         min_episodes: int = 1000, max_seconds: int = 3600, steps: int = 10000, batch: int = 8, workers: int = 4):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]+", run_id) or not re.fullmatch(r"[0-9a-f]{64}", manifest_sha):
        raise ValueError("Supply a fresh run id and the immutable train manifest SHA-256")
    if not re.fullmatch(r"[0-9a-f]{40}", code_revision):
        raise ValueError("Supply a full code commit")
    path = Path(dataset_path)
    if smoke:
        if dataset_path != PILOT:
            raise ValueError("The bounded pilot is restricted to the isolated pilot dataset")
        max_seconds, steps, batch, workers = 120, 5, 2, 2
    elif path.parts[:1] != ("demos",) or ".." in path.parts or min_episodes not in (1000, 3000):
        raise ValueError("Production requires the certified F snapshot under demos/ with a 1k or 3k floor")
    elif not 120 <= max_seconds <= 7200 or min(steps, batch, workers) < 1:
        raise ValueError("Training must be bounded to 120–7200 seconds with positive step and batch settings")
    call = train.spawn(run_id, dataset_path, manifest_sha, code_revision, min_episodes, smoke,
                       max_seconds, steps, batch, workers)
    print(json.dumps({"app": APP.app_id, "function_call": call.object_id, "run_id": run_id,
                      "receipt": f"rc-data:/training/g1-smolvla/{run_id}/receipt.json"}), flush=True)
