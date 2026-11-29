"""Run isolated SmolVLA training with the organiser's LeRobot runtime."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import selectors
import signal
import subprocess
import sys
import time

import modal

BASE_REVISION = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
PROCESSOR_REVISION = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
POLICY_IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
CAMERAS = ("wrist", "left", "right", "goal_wrist", "goal_left", "goal_right")
INCREMENTS = "verified_applied_commanded_joint_increments_rad_and_absolute_gripper"
PILOT = "g1-smolvla-pilot-native-increment-20261129-v1"
DATA = Path("/data")
SOURCES = Path("/sources/pretrained/smolvla") / BASE_REVISION
PYTHON = "/opt/venv/bin/python"
SOURCE = Path(__file__).resolve()
DATA_VOLUME = modal.Volume.from_name("rc-data")
BASE_VOLUME = modal.Volume.from_name("reality-check-flux3-pilot")
F_VOLUME_NAME = os.environ.get("G1_DATASET_VOLUME", "rc-modular-demos-20261129-f1")
F_VOLUME = modal.Volume.from_name(F_VOLUME_NAME)
APP = modal.App("rc-modular-smolvla-g1")
IMAGE = modal.Image.from_registry(
    POLICY_IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]
)
REPO = SOURCE.parents[2]
PROBE_IMAGE = (IMAGE
    .add_local_file(SOURCE.with_name("export.py"), "/g1/export.py")
    .add_local_file(SOURCE.with_name("runtime_check.py"), "/g1/runtime_check.py")
    .add_local_file(REPO / "policy/actions.py", "/g1/policy/actions.py")
    .add_local_file(REPO / "policy/backends/smolvla.py", "/g1/policy/backends/smolvla.py"))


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
    if conversion["test_fixture"] or conversion["action_semantics"] != INCREMENTS:
        raise ValueError("Require actual episode labels with replay-verified commanded increments")
    if conversion["fps"] != 20 or conversion["camera_order"] != list(CAMERAS[:3]):
        raise ValueError("Expected 20 Hz and wrist/left/right camera order")
    info = json.loads((dataset / "meta/info.json").read_text())
    if info["codebase_version"] != "v3.0" or info["fps"] != 20:
        raise ValueError("Expected 20 Hz LeRobot v3")
    if info["total_episodes"] != partition["episodes"] or info["total_frames"] != partition["frames"]:
        raise ValueError("Train partition sizes disagree with the conversion record")
    if not smoke and partition["episodes"] < min_episodes:
        raise ValueError(f"Need at least {min_episodes} audited training episodes")
    if digest(dataset / "meta/stats.json") != conversion["action_stats_sha256"]:
        raise ValueError("Train-only normalization statistics digest mismatch")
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


def cli_args(base, dataset, partition, output, *, batch, workers, steps, log, save):
    return [
        "/opt/venv/bin/lerobot-train",
        f"--policy.path={base}", "--policy.push_to_hub=false",
        f"--dataset.root={dataset}", f"--dataset.repo_id={partition['repo_id']}", "--dataset.eval_split=0",
        "--accelerator.mixed_precision=bf16", f"--batch_size={batch}", f"--num_workers={workers}",
        f"--steps={steps}", f"--log_freq={log}", f"--save_freq={save}", "--env_eval_freq=0",
        "--eval_steps=0", "--trackio.enable=false", f"--output_dir={output}", "--job_name=rc-smolvla-g1",
        "--seed=20261129",
    ]


@APP.function(
    image=IMAGE.add_local_file(SOURCE.with_name("dataset.py"), "/g1/dataset.py"),
    cpu=8,
    memory=32768,
    timeout=1800,
    max_containers=1,
    volumes={"/data": DATA_VOLUME, "/demos": F_VOLUME.read_only()},
    block_network=True,
)
def prepare(dataset_path, derivative_id, manifest_sha):
    source = Path("/demos") / dataset_path
    output = DATA / "datasets" / "g1-smolvla" / derivative_id
    subprocess.run([PYTHON, "/g1/dataset.py", str(source), str(output), manifest_sha], check=True)
    path = output / "conversion.json"
    lineage = json.loads(path.read_text())
    lineage["source_modal_volume"] = F_VOLUME_NAME
    lineage["source_modal_path"] = dataset_path
    path.write_text(json.dumps(lineage, indent=2) + "\n")
    DATA_VOLUME.commit()
    print(json.dumps({"derivative": str(output.relative_to(DATA)), "conversion_sha256": digest(path)}), flush=True)


def training_root(root, dataset, smoke):
    conversion = json.loads((root / "conversion.json").read_text())
    if smoke:
        return dataset, conversion
    if conversion.get("source_modal_volume") != F_VOLUME_NAME:
        raise ValueError("Derived dataset binds a different F source volume")
    source_path = Path(conversion["source_modal_path"])
    if source_path.is_absolute() or ".." in source_path.parts:
        raise ValueError("Invalid F source volume path")
    source = Path("/demos") / source_path
    if digest(source / "conversion.json") != conversion["source_conversion_sha256"]:
        raise ValueError("F source dataset changed after action derivation")
    if not conversion["uses_source_videos"]:
        return dataset, conversion
    overlay = Path("/tmp/g1-training-dataset")
    overlay.mkdir()
    for name in ("data", "meta", "provenance"):
        (overlay / name).symlink_to(dataset / name, target_is_directory=True)
    (overlay / "videos").symlink_to(source / "train/videos", target_is_directory=True)
    return overlay, conversion


@APP.function(
    image=IMAGE,
    gpu="H100:4",
    cpu=16,
    memory=65536,
    timeout=8100,
    max_containers=1,
    volumes={"/data": DATA_VOLUME, "/sources": BASE_VOLUME.read_only(), "/demos": F_VOLUME.read_only()},
    block_network=True,
)
def train(run_id, dataset_path, manifest_sha, code_revision, min_episodes, smoke, max_seconds, steps, batch, workers):
    import importlib.metadata as md
    import torch

    root = DATA / dataset_path
    dataset, partition, info = verify_dataset(root, manifest_sha, min_episodes, smoke)
    dataset, conversion = training_root(root, dataset, smoke)
    if md.version("lerobot") != "0.7.0" or torch.cuda.device_count() != 4 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Smoke and training require LeRobot 0.7.0 and four visible bf16 CUDA devices")

    run = DATA / "training" / "g1-smolvla" / run_id
    run.mkdir(parents=True, exist_ok=False)
    base = Path("/tmp/g1-smolvla-base")
    prepare_base(SOURCES / "base", SOURCES / "processor", base)
    argv = [
        PYTHON, "-m", "torch.distributed.run", "--rdzv-backend=static", "--master-addr=127.0.0.1",
        "--master-port=29671", "--nnodes=1", "--nproc-per-node=4",
        *cli_args(base, dataset, partition, run / "output", batch=batch, workers=workers,
                  steps=steps, log=1 if smoke else 20, save=steps if smoke else 200),
    ]
    started = time.time()
    receipt = {
        "run_id": run_id, "dataset": dataset_path, "train_manifest_sha256": manifest_sha,
        "conversion_sha256": digest(root / "conversion.json"), "code_revision": code_revision,
        "launch_source_sha256": digest(SOURCE), "base_revision": BASE_REVISION,
        "processor_revision": PROCESSOR_REVISION, "runtime_image": POLICY_IMAGE,
        "torch": torch.__version__, "lerobot": md.version("lerobot"),
        "action_semantics": INCREMENTS, "action_provenance_counts": conversion["action_provenance_counts"],
        "source_conversion_sha256": conversion["source_conversion_sha256"],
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
        "GLOO_SOCKET_IFNAME": "lo",
        "NCCL_SOCKET_IFNAME": "lo",
        "HF_HOME": "/tmp/g1-hf-cache",
    }
    with (run / "train.log").open("wb") as log:
        process = subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + max_seconds
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ)
        timed_out = False
        last_commit = time.monotonic()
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
            now = time.monotonic()
            if not smoke and now - last_commit >= 300:
                DATA_VOLUME.commit()
                last_commit = now
            if now > deadline and process.poll() is None:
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


@APP.function(
    image=PROBE_IMAGE, cpu=16, memory=32768, timeout=420, max_containers=1,
    volumes={"/data": DATA_VOLUME, "/sources": BASE_VOLUME.read_only()},
    block_network=True,
)
def smoke_cpu(run_id, manifest_sha, code_revision):
    root = DATA / PILOT
    dataset, partition, info = verify_dataset(root, manifest_sha, 1, True)
    run = DATA / "training" / "g1-smolvla" / run_id
    run.mkdir(parents=True, exist_ok=False)
    base = Path("/tmp/g1-smolvla-base")
    processor = SOURCES / "processor"
    prepare_base(SOURCES / "base", processor, base)
    output = run / "output"
    argv = [PYTHON, *cli_args(base, dataset, partition, output, batch=1, workers=0, steps=1, log=1, save=1)]
    argv = [arg for arg in argv if not arg.startswith("--accelerator.mixed_precision=")]
    argv.extend(("--policy.device=cpu", "--accelerator.mixed_precision=no"))
    receipt = {
        "run_id": run_id, "code_revision": code_revision, "train_manifest_sha256": manifest_sha,
        "mode": "cpu_pipeline_smoke_excluded_from_production", "action_semantics": INCREMENTS,
        "state": "running", "processor_revision": PROCESSOR_REVISION, "base_revision": BASE_REVISION,
        "runtime_image": POLICY_IMAGE, "dataset": PILOT, "frames": info["total_frames"], "command": argv,
    }
    path = run / "receipt.json"
    path.write_text(json.dumps(receipt, indent=2) + "\n")
    DATA_VOLUME.commit()
    start = time.monotonic()
    env = {
        **os.environ, "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8", "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": "/g1",
        "HF_HOME": "/tmp/g1-hf-cache",
    }
    try:
        with (run / "train.log").open("w") as log:
            process = subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=200, check=False)
        print((run / "train.log").read_text()[-6000:], flush=True)
        if process.returncode:
            raise RuntimeError(f"CPU CLI exited {process.returncode}")
        receipt.update(state="completed", training_seconds=round(time.monotonic() - start, 2))
        path.write_text(json.dumps(receipt, indent=2) + "\n")
        checkpoint = sorted((output / "checkpoints").glob("[0-9]*/pretrained_model"))[-1]
        weights = run / "offline-weights"
        subprocess.run([PYTHON, "/g1/export.py", str(checkpoint), str(processor), str(path), str(weights)],
                       env=env, check=True, timeout=90)
        with (run / "runtime.json").open("w") as report:
            subprocess.run([PYTHON, "/g1/runtime_check.py", str(weights), str(dataset)], env=env,
                           stdout=report, check=True, timeout=90)
        print((run / "runtime.json").read_text(), flush=True)
        return receipt
    except Exception:
        receipt["state"] = "failed"
        path.write_text(json.dumps(receipt, indent=2) + "\n")
        raise
    finally:
        DATA_VOLUME.commit()


@APP.local_entrypoint()
def main(run_id: str, dataset_path: str, manifest_sha: str, code_revision: str, smoke: bool = False,
         min_episodes: int = 1000, max_seconds: int = 3600, steps: int = 10000, batch: int = 8, workers: int = 4,
         prepare_only: bool = False, cpu_smoke: bool = False):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]+", run_id) or not re.fullmatch(r"[0-9a-f]{64}", manifest_sha):
        raise ValueError("Supply a fresh run id and the immutable train manifest SHA-256")
    if not re.fullmatch(r"[0-9a-f]{40}", code_revision):
        raise ValueError("Supply a full code commit")
    if cpu_smoke:
        if dataset_path != PILOT or smoke or prepare_only:
            raise ValueError("Use only the isolated increment pilot for the supplemental CPU smoke")
        call = smoke_cpu.spawn(run_id, manifest_sha, code_revision)
        print(json.dumps({"app": APP.app_id, "function_call": call.object_id, "run_id": run_id}), flush=True)
        return
    path = Path(dataset_path)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Dataset paths are relative to the pinned Modal volume")
    if prepare_only:
        if smoke or path.parts[:1] != ("demos",):
            raise ValueError("Prepare only the frozen F dataset under demos/")
        call = prepare.spawn(dataset_path, run_id, manifest_sha)
        print(json.dumps({"app": APP.app_id, "function_call": call.object_id,
                          "derived_dataset": f"rc-data:/datasets/g1-smolvla/{run_id}"}), flush=True)
        return
    if smoke:
        if dataset_path != PILOT:
            raise ValueError("The bounded pilot is restricted to the isolated pilot dataset")
        max_seconds, steps, batch, workers = 120, 5, 2, 2
    elif path.parts[:2] != ("datasets", "g1-smolvla") or min_episodes not in (1000, 3000):
        raise ValueError("Production requires the prepared F derivative under datasets/g1-smolvla with a 1k or 3k floor")
    elif not 120 <= max_seconds <= 7200 or min(steps, batch, workers) < 1:
        raise ValueError("Training must be bounded to 120–7200 seconds with positive step and batch settings")
    call = train.spawn(run_id, dataset_path, manifest_sha, code_revision, min_episodes, smoke,
                       max_seconds, steps, batch, workers)
    print(json.dumps({"app": APP.app_id, "function_call": call.object_id, "run_id": run_id,
                      "receipt": f"rc-data:/training/g1-smolvla/{run_id}/receipt.json"}), flush=True)
