"""Run isolated SmolVLA training with the organiser's LeRobot runtime."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import selectors
import signal
import subprocess
import sys
import tempfile
import threading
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
GPU_HOURLY_USD = {"H100": 3.95, "L4": 0.80, "A10": 1.10}
F_VOLUME = modal.Volume.from_name(F_VOLUME_NAME)
APP = modal.App("rc-modular-smolvla-g1")
IMAGE = modal.Image.from_registry(
    POLICY_IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]
)
PREPARE_IMAGE = PROBE_IMAGE = IMAGE
if modal.is_local():
    repo = SOURCE.parents[2]
    PREPARE_IMAGE = IMAGE.add_local_file(SOURCE.with_name("dataset.py"), "/g1/dataset.py")
    PROBE_IMAGE = (IMAGE
        .add_local_file(SOURCE.with_name("export.py"), "/g1/export.py")
        .add_local_file(SOURCE.with_name("runtime_check.py"), "/g1/runtime_check.py")
        .add_local_file(repo / "policy/actions.py", "/g1/policy/actions.py")
        .add_local_file(repo / "policy/backends/smolvla.py", "/g1/policy/backends/smolvla.py"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path, value):
    staged = path.with_name(f".{path.name}.tmp")
    staged.write_text(json.dumps(value, indent=2) + "\n")
    staged.replace(path)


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
    tokenizers[0]["config"]["tokenizer_name"] = "tokenizer"
    tokenizers[0]["artifacts"] = {"tokenizer_name": "tokenizer"}
    (destination / "tokenizer").symlink_to(processor, target_is_directory=True)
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
    image=PREPARE_IMAGE,
    cpu=8,
    memory=32768,
    timeout=1800,
    max_containers=1,
    volumes={"/data": DATA_VOLUME, "/demos": F_VOLUME.read_only()},
    block_network=True,
)
def prepare(dataset_path, derivative_id, manifest_sha, source_volume_name):
    source = Path("/demos") / dataset_path
    ready = source / "READY.json"
    ready_sha = digest(ready)
    certification = json.loads(ready.read_text())
    hashes = certification["files_sha256"]
    if (certification["status"] != "READY" or hashes["conversion.json"] != digest(source / "conversion.json")
            or hashes["train/provenance/episodes.json"] != manifest_sha):
        raise ValueError("F READY receipt does not match the conversion or train manifest")
    source_conversion = json.loads((source / "conversion.json").read_text())
    groups = source_conversion["split_certification"]
    if source_conversion["reload_verified"] is not True or any(
        groups[key] != 0 for key in ("held_out_combinations", "reserved_evaluation_seeds", "office_rooms")
    ):
        raise ValueError("F snapshot is missing replay proof or includes reserved evaluation groups")
    output = DATA / "datasets" / "g1-smolvla" / derivative_id
    subprocess.run([PYTHON, "/g1/dataset.py", str(source), str(output), manifest_sha], check=True)
    path = output / "conversion.json"
    lineage = json.loads(path.read_text())
    lineage["source_modal_volume"] = source_volume_name
    lineage["source_modal_path"] = dataset_path
    lineage["source_ready_sha256"] = ready_sha
    lineage["source_input_sha256"] = certification["input_sha256"]
    path.write_text(json.dumps(lineage, indent=2) + "\n")
    DATA_VOLUME.commit()
    print(json.dumps({"derivative": str(output.relative_to(DATA)), "conversion_sha256": digest(path)}), flush=True)


def training_root(root, dataset, smoke, source_volume_name):
    conversion = json.loads((root / "conversion.json").read_text())
    if smoke:
        return dataset, conversion
    if conversion.get("source_modal_volume") != source_volume_name:
        raise ValueError("Derived dataset binds a different F source volume")
    source_path = Path(conversion["source_modal_path"])
    if source_path.is_absolute() or ".." in source_path.parts:
        raise ValueError("Invalid F source volume path")
    source = Path("/demos") / source_path
    if (digest(source / "conversion.json") != conversion["source_conversion_sha256"]
            or digest(source / "READY.json") != conversion["source_ready_sha256"]):
        raise ValueError("F source dataset or its completion receipt changed after action derivation")
    if not conversion["uses_source_videos"]:
        return dataset, conversion
    overlay = Path("/tmp/g1-training-dataset")
    overlay.mkdir()
    for name in ("data", "meta", "provenance"):
        (overlay / name).symlink_to(dataset / name, target_is_directory=True)
    (overlay / "videos").symlink_to(source / "train/videos", target_is_directory=True)
    return overlay, conversion


def checkpoint_details(checkpoint):
    from safetensors import safe_open

    model = checkpoint / "pretrained_model"
    state = checkpoint / "training_state"
    configs = [
        model / "config.json", model / "train_config.json", model / "policy_preprocessor.json",
        model / "policy_postprocessor.json", state / "optimizer_param_groups.json",
        state / "scheduler_state.json", state / "training_step.json",
    ]
    for config in configs:
        json.loads(config.read_text())
    meta = json.loads((state / "training_step.json").read_text())
    step = int(checkpoint.name)
    if meta["step"] != step:
        raise ValueError("Checkpoint folder differs from recorded optimizer step")
    tensors = [model / "model.safetensors", state / "optimizer_state.safetensors", state / "rng_state.safetensors"]
    for path in tensors:
        with safe_open(path, framework="np") as handle:
            if not handle.keys():
                raise ValueError(f"Empty checkpoint artifact: {path.name}")
    return {
        "optimizer_step": step, "training_metadata": meta,
        "files": {str(path.relative_to(checkpoint)): path.stat().st_size for path in [*configs, *tensors]},
    }


def commit_checkpoint(run, previous_step, started, planned_steps):
    root = run / "output" / "checkpoints"
    last = root / "last"
    if not last.is_symlink():
        return previous_step
    checkpoint = last.resolve()
    if checkpoint.parent != root.resolve() or not checkpoint.name.isdecimal():
        raise ValueError("Latest checkpoint is not a numbered directory under this run")
    step = int(checkpoint.name)
    if step <= previous_step:
        return previous_step
    info = checkpoint_details(checkpoint)
    elapsed = time.time() - started
    info.update({"checkpoint": checkpoint.name, "elapsed_seconds": round(elapsed, 2),
                 "planned_steps": planned_steps, "committed_at_unix": time.time()})
    receipts = run / "committed-checkpoints"
    receipts.mkdir(exist_ok=True)
    atomic_json(receipts / f"{step:08d}.json", info)
    print(json.dumps(info), flush=True)
    return step


def resume_checkpoint(prior_run, dataset_path, manifest_sha, conversion_sha, batch, steps, stopped_call="", world_size=4):
    prior = json.loads((prior_run / "receipt.json").read_text())
    interrupted = stopped_call and prior.get("function_call") == stopped_call
    terminal = prior["state"] in {"timeout", "failed", "completed"} or (prior["state"] == "running" and interrupted)
    if prior["mode"] != "training" or not terminal:
        raise ValueError("Resume requires a terminal production attempt with a committed checkpoint")
    expected = (dataset_path, manifest_sha, conversion_sha, world_size * batch, POLICY_IMAGE, BASE_REVISION, PROCESSOR_REVISION)
    keys = ("dataset", "train_manifest_sha256", "conversion_sha256", "global_batch", "runtime_image",
            "base_revision", "processor_revision")
    if tuple(prior[key] for key in keys) != expected or len(prior["gpus"]) != world_size:
        raise ValueError("Resume dataset, batch, runtime or base pins changed")
    receipts = sorted((prior_run / "committed-checkpoints").glob("*.json"))
    if not receipts:
        raise ValueError("No committed checkpoint is available")
    receipt = json.loads(receipts[-1].read_text())
    checkpoint = prior_run / "output" / "checkpoints" / receipt["checkpoint"]
    if not checkpoint.name.isdecimal():
        raise ValueError("Invalid committed checkpoint step")
    details = checkpoint_details(checkpoint)
    if not all(receipt[key] == value for key, value in details.items()) or details["optimizer_step"] >= steps:
        raise ValueError("Checkpoint no longer matches its receipt or has reached the requested step")
    return checkpoint / "pretrained_model" / "train_config.json", details["optimizer_step"]


TRAIN_VOLUMES = {"/data": DATA_VOLUME, "/sources": BASE_VOLUME.read_only(), "/demos": F_VOLUME.read_only()}


@APP.function(
    image=IMAGE, gpu="H100:4", cpu=16, memory=65536, timeout=21600, max_containers=1,
    volumes=TRAIN_VOLUMES, block_network=True,
)
def train(*args):
    return run_training(*args, world_size=4)


@APP.function(
    image=IMAGE, gpu="H100", cpu=12, memory=49152, timeout=21600, max_containers=1,
    volumes=TRAIN_VOLUMES, block_network=True,
)
def train_single(*args):
    return run_training(*args, world_size=1)


@APP.function(
    image=IMAGE, gpu="L4", cpu=12, memory=49152, timeout=21600, max_containers=1,
    volumes=TRAIN_VOLUMES, block_network=True,
)
def train_single_l4(*args):
    return run_training(*args, world_size=1, gpu_kind="L4")


@APP.function(
    image=IMAGE, gpu="A10", cpu=12, memory=49152, timeout=21600, max_containers=1,
    volumes=TRAIN_VOLUMES, block_network=True,
)
def train_single_a10(*args):
    return run_training(*args, world_size=1, gpu_kind="A10")


def run_training(run_id, dataset_path, manifest_sha, code_revision, min_episodes, smoke, max_seconds, steps,
                 batch, workers, resume_run, stopped_call, source_volume_name, *, world_size, gpu_kind="H100"):
    import importlib.metadata as md
    import torch

    root = DATA / dataset_path
    dataset, partition, info = verify_dataset(root, manifest_sha, min_episodes, smoke)
    dataset, conversion = training_root(root, dataset, smoke, source_volume_name)
    if md.version("lerobot") != "0.7.0" or torch.cuda.device_count() != world_size or not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"Training requires LeRobot 0.7.0 and {world_size} visible bf16 CUDA devices")

    run = DATA / "training" / "g1-smolvla" / run_id
    run.mkdir(parents=True, exist_ok=False)
    base = Path("/tmp/g1-smolvla-base")
    prepare_base(SOURCES / "base", SOURCES / "processor", base)
    epoch_steps = math.ceil(info["total_frames"] / (world_size * batch))
    save_steps = steps if smoke else min(epoch_steps, 200)
    runner = [PYTHON]
    if world_size > 1:
        runner += ["-m", "torch.distributed.run", "--rdzv-backend=static", "--master-addr=127.0.0.1",
                   "--master-port=29671", "--nnodes=1", f"--nproc-per-node={world_size}"]
    first_step = 0
    if resume_run:
        config, first_step = resume_checkpoint(run.parent / resume_run, dataset_path, manifest_sha,
                                               digest(root / "conversion.json"), batch, steps, stopped_call, world_size)
        argv = [*runner, "/opt/venv/bin/lerobot-train", f"--config_path={config}", "--resume=true",
                f"--output_dir={run / 'output'}", f"--steps={steps}", f"--save_freq={save_steps}"]
    else:
        argv = [*runner, *cli_args(base, dataset, partition, run / "output", batch=batch, workers=workers,
                                      steps=steps, log=1 if smoke else 20, save=save_steps)]
    started = time.time()
    receipt = {
        "run_id": run_id, "dataset": dataset_path, "train_manifest_sha256": manifest_sha,
        "function_call": modal.current_function_call_id(),
        "conversion_sha256": digest(root / "conversion.json"), "code_revision": code_revision,
        "launch_source_sha256": digest(SOURCE), "base_revision": BASE_REVISION,
        "processor_revision": PROCESSOR_REVISION, "runtime_image": POLICY_IMAGE,
        "torch": torch.__version__, "lerobot": md.version("lerobot"),
        "action_semantics": INCREMENTS, "action_provenance_counts": conversion["action_provenance_counts"],
        "source_conversion_sha256": conversion["source_conversion_sha256"],
        "source_ready_sha256": conversion.get("source_ready_sha256"),
        "gpu_request": gpu_kind if world_size == 1 else f"{gpu_kind}:{world_size}",
        "gpus": [torch.cuda.get_device_name(index) for index in range(world_size)],
        "mode": "pipeline_smoke_excluded_from_production" if smoke else "training",
        "episodes": info["total_episodes"], "frames": info["total_frames"], "global_batch": world_size * batch,
        "planned_steps": steps, "max_process_seconds": max_seconds, "command": argv,
        "epoch_steps_estimate": epoch_steps, "checkpoint_interval_steps": save_steps,
        "resume_from_run": resume_run or None, "resume_from_optimizer_step": first_step,
        "resume_previous_call_confirmed_terminal": stopped_call or None,
        "gpu_hourly_usd": GPU_HOURLY_USD[gpu_kind] * world_size,
        "gpu_reservation_usd": round(max_seconds / 3600 * GPU_HOURLY_USD[gpu_kind] * world_size, 2),
        "state": "running", "started_at_unix": started,
    }
    receipt_path = run / "receipt.json"
    atomic_json(receipt_path, receipt)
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
    saved_step = first_step
    timed_out = threading.Event()
    try:
        with (run / "train.log").open("wb") as log, selectors.DefaultSelector() as selector:
            process = subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       start_new_session=True)

            def terminate():
                if process.poll() is None:
                    timed_out.set()
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

            watchdog = threading.Timer(max_seconds, terminate)
            watchdog.daemon = True
            watchdog.start()
            last_commit = time.monotonic()
            try:
                selector.register(process.stdout, selectors.EVENT_READ)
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
                    step = commit_checkpoint(run, saved_step, started, steps)
                    now = time.monotonic()
                    if step > saved_step or now - last_commit >= 180:
                        DATA_VOLUME.commit()
                        saved_step = step
                        last_commit = now
                result = process.wait(timeout=20)
            finally:
                terminate()
                watchdog.cancel()
                process.stdout.close()
        saved_step = commit_checkpoint(run, saved_step, started, steps)
        receipt.update(state="completed" if result == 0 else ("timeout" if timed_out.is_set() else "failed"),
                       exit_code=result)
        if result:
            raise RuntimeError(f"lerobot-train ended with {receipt['state']} ({result})")
    except Exception as error:
        if receipt["state"] == "running":
            receipt.update(state="timeout" if timed_out.is_set() else "failed", failure_type=type(error).__name__)
        raise
    finally:
        receipt["last_committed_optimizer_step"] = saved_step if saved_step > first_step else None
        receipt["elapsed_seconds"] = round(time.time() - started, 2)
        atomic_json(receipt_path, receipt)
        DATA_VOLUME.commit()
        print(json.dumps(receipt), flush=True)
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
    argv.append("--policy.device=cpu")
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
        receipt.update(state="completed", exit_code=0, training_seconds=round(time.monotonic() - start, 2))
        path.write_text(json.dumps(receipt, indent=2) + "\n")
        checkpoint = sorted((output / "checkpoints").glob("[0-9]*/pretrained_model"))[-1]
        weights = run / "offline-weights"
        subprocess.run([PYTHON, "/g1/export.py", str(checkpoint), str(processor), str(path), str(weights)],
                       env=env, check=True, timeout=90)
        with (run / "runtime.log").open("w") as log:
            subprocess.run([PYTHON, "/g1/runtime_check.py", str(weights), str(dataset),
                            "--report", str(run / "runtime.json")], env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=90)
        print((run / "runtime.json").read_text(), flush=True)
        return receipt
    except Exception:
        receipt["state"] = "failed"
        path.write_text(json.dumps(receipt, indent=2) + "\n")
        raise
    finally:
        DATA_VOLUME.commit()


@APP.function(
    image=PROBE_IMAGE, cpu=8, memory=24576, timeout=360, max_containers=1,
    volumes={"/data": DATA_VOLUME, "/sources": BASE_VOLUME.read_only()},
    block_network=True,
)
def export_model(export_id, source_run, checkpoint_step, manifest_sha, release_revision, smoke_export):
    sys.path.insert(0, "/g1")
    from export import completed_checkpoint, complete_runtime_report, publish_staged_release
    from safetensors import SafetensorError

    def skip(reason):
        result = {"state": "skipped", "reason": reason, "source_run": source_run,
                  "checkpoint_optimizer_step": checkpoint_step}
        print(json.dumps(result), flush=True)
        return result

    run = DATA / "training" / "g1-smolvla" / source_run
    selection = completed_checkpoint(run, checkpoint_step, manifest_sha, smoke_export)
    if selection is None:
        return skip("missing complete successful single-GPU training receipt or committed checkpoint")
    receipt, expected, checkpoint = selection
    try:
        details = checkpoint_details(checkpoint)
    except (FileNotFoundError, json.JSONDecodeError, KeyError, SafetensorError, ValueError):
        return skip("checkpoint is missing, incomplete, or invalid")
    if not all(expected.get(key) == value for key, value in details.items()):
        return skip("checkpoint changed after its commit receipt")
    destination = DATA / ("smoke-proofs" if smoke_export else "exports") / "g1-smolvla" / export_id
    if destination.exists():
        return skip("export path already exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{export_id}-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "staged"
        staging.mkdir()
        runtime_report = staging / "offline-runtime.json"
        try:
            with (staging / "export.json").open("w") as report:
                exported = subprocess.run([PYTHON, "/g1/export.py", str(checkpoint / "pretrained_model"),
                                           str(SOURCES / "processor"), str(run / "receipt.json"),
                                           str(staging / "weights")], stdout=report, check=False, timeout=150)
            if exported.returncode:
                return skip("export subprocess failed")
            with (staging / "offline-runtime.log").open("w") as log:
                env = {**os.environ, "OMP_NUM_THREADS": "6", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "PYTHONPATH": "/g1", "HF_HOME": "/tmp/g1-hf-cache"}
                runtime = subprocess.run([PYTHON, "/g1/runtime_check.py", str(staging / "weights"),
                                          str(DATA / PILOT / "train"), "--report", str(runtime_report)], env=env,
                                         stdout=log, stderr=subprocess.STDOUT, check=False, timeout=150)
        except subprocess.TimeoutExpired:
            return skip("export or offline runtime timed out")
        export_manifest = staging / "weights" / "smolvla_export.json"
        if not export_manifest.is_file():
            return skip("export subprocess produced no model manifest")
        export_sha = digest(export_manifest)
        report = complete_runtime_report(runtime_report, export_sha)
        if runtime.returncode or report is None:
            return skip("offline runtime failed or produced an incomplete report")
        result = {"state": "READY", "weights": str((destination / "weights").relative_to(DATA)),
                  "release_code_revision": release_revision, "training_code_revision": receipt["code_revision"],
                  "checkpoint_optimizer_step": checkpoint_step, "export_manifest_sha256": export_sha,
                  "offline_runtime": report, "production_eligible": not smoke_export}
        if not publish_staged_release(staging, destination, result):
            return skip("export path already exists")
    DATA_VOLUME.commit()
    print(json.dumps(result), flush=True)
    return result


def confirm_interrupted_call(prior_run):
    if not prior_run:
        return ""
    path = f"training/g1-smolvla/{prior_run}/receipt.json"
    receipt = json.loads(b"".join(DATA_VOLUME.read_file(path)))
    if receipt["state"] != "running":
        return ""
    key = receipt.get("function_call")
    if not key:
        raise ValueError("Interrupted attempt lacks a pinned Modal call")
    try:
        modal.FunctionCall.from_id(key).get(timeout=3)
    except (modal.exception.FunctionTimeoutError, modal.exception.RemoteError):
        pass
    except TimeoutError as error:
        raise ValueError("Modal still reports the prior training call as active") from error
    return key


@APP.local_entrypoint()
def main(run_id: str, dataset_path: str, manifest_sha: str, code_revision: str, smoke: bool = False,
         min_episodes: int = 1000, max_seconds: int = 3600, steps: int = 10000, batch: int = 8, workers: int = 4,
         prepare_only: bool = False, cpu_smoke: bool = False, resume_run: str = "",
         export_run: str = "", checkpoint_step: int = 0, single_gpu: bool = False, smoke_export: bool = False,
         gpu_kind: str = "H100"):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]+", run_id) or not re.fullmatch(r"[0-9a-f]{64}", manifest_sha):
        raise ValueError("Supply a fresh run id and the immutable train manifest SHA-256")
    if not re.fullmatch(r"[0-9a-f]{40}", code_revision):
        raise ValueError("Supply a full code commit")
    if resume_run and (not re.fullmatch(r"[a-z0-9][a-z0-9-]+", resume_run) or run_id == resume_run
                       or smoke or cpu_smoke or prepare_only):
        raise ValueError("Resume only an earlier production run into a fresh run directory")
    gpu_kind = gpu_kind.upper()
    if gpu_kind not in GPU_HOURLY_USD:
        raise ValueError("GPU kind must be H100, L4, or A10")
    if gpu_kind != "H100" and (not single_gpu or smoke or prepare_only or cpu_smoke or export_run):
        raise ValueError("L4 and A10 are single-device production recovery options")
    if smoke_export and not export_run:
        raise ValueError("Specify the saved smoke run to verify")
    if export_run:
        if (not re.fullmatch(r"[a-z0-9][a-z0-9-]+", export_run) or checkpoint_step < 1
                or resume_run or smoke or cpu_smoke or prepare_only):
            raise ValueError("Export one immutable production checkpoint into a new export path")
        sys.path.insert(0, str(SOURCE.parent))
        from export import checkpoint_name

        def read_committed(relative):
            try:
                result = json.loads(b"".join(DATA_VOLUME.read_file(f"training/g1-smolvla/{export_run}/{relative}")))
            except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
                return None
            return result if isinstance(result, dict) else None

        receipt = read_committed("receipt.json")
        committed = read_committed(f"committed-checkpoints/{checkpoint_step:08d}.json")
        if checkpoint_name(receipt, committed, checkpoint_step, manifest_sha, smoke_export) is None:
            print(json.dumps({"state": "skipped", "reason": "single-GPU success or complete checkpoint receipt absent"}))
            return
        call = export_model.spawn(run_id, export_run, checkpoint_step, manifest_sha, code_revision, smoke_export)
        prefix = "smoke-proofs" if smoke_export else "exports"
        print(json.dumps({"app": APP.app_id, "function_call": call.object_id,
                          "export": f"rc-data:/{prefix}/g1-smolvla/{run_id}"}), flush=True)
        return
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
        if smoke or not path.parts or path.parts[0] != "snapshots" or path.name != "dataset":
            raise ValueError("Prepare only the frozen F dataset under snapshots/")
        ready = b"".join(F_VOLUME.read_file(f"{dataset_path}/READY.json"))
        if not ready:
            raise ValueError("F snapshot does not have its completion receipt")
        call = prepare.spawn(dataset_path, run_id, manifest_sha, F_VOLUME_NAME)
        print(json.dumps({"app": APP.app_id, "function_call": call.object_id,
                          "derived_dataset": f"rc-data:/datasets/g1-smolvla/{run_id}"}), flush=True)
        return
    if smoke:
        if dataset_path != PILOT:
            raise ValueError("The bounded pilot is restricted to the isolated pilot dataset")
        max_seconds, steps, batch, workers = 120, 5, 8 if single_gpu else 2, 0
    elif path.parts[:2] != ("datasets", "g1-smolvla") or min_episodes not in (1000, 3000):
        raise ValueError("Production requires the prepared F derivative under datasets/g1-smolvla with a 1k or 3k floor")
    elif not 120 <= max_seconds <= 7200 or min(steps, batch, workers) < 1:
        raise ValueError("Training must be bounded to 120–7200 seconds with positive step and batch settings")
    else:
        prepared = json.loads(b"".join(DATA_VOLUME.read_file(f"{dataset_path}/conversion.json")))
        train_partition = prepared["partitions"]["train"]
        if (prepared["action_semantics"] != INCREMENTS or train_partition["episodes"] < min_episodes
                or train_partition["manifest_sha256"] != manifest_sha):
            raise ValueError("The committed action derivative does not match the requested production snapshot")
    single_workers = {"H100": train_single, "L4": train_single_l4, "A10": train_single_a10}
    worker = single_workers[gpu_kind] if single_gpu else train
    call = worker.spawn(run_id, dataset_path, manifest_sha, code_revision, min_episodes, smoke,
                        max_seconds, steps, batch, workers, resume_run, confirm_interrupted_call(resume_run), F_VOLUME_NAME)
    print(json.dumps({"app": APP.app_id, "function_call": call.object_id, "run_id": run_id,
                      "receipt": f"rc-data:/training/g1-smolvla/{run_id}/receipt.json"}), flush=True)
