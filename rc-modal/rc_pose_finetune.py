"""Separate bounded pose fine-tune app. Deploy independently of B's trainers."""
import json
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

app = modal.App("rc-support-pose-finetune-v1")
data = modal.Volume.from_name("rc-data", create_if_missing=False)
models = modal.Volume.from_name("rc-perception-models", create_if_missing=False)
support = modal.Volume.from_name("rc-pose-support-v1", create_if_missing=False)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy==2.2.6", "pillow==11.3.0")
    .env(
        {
            "PYTHONPATH": "/app",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "WANDB_DISABLED": "true",
            "YOLO_CONFIG_DIR": "/tmp/ultralytics",
        }
    )
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.9.1",
        "torchvision==0.24.1",
        index_url="https://download.pytorch.org/whl/cu128",
    )
    .pip_install("ultralytics==8.4.216", "opencv-python-headless==4.13.0.92")
    .pip_install("onnx==1.19.1", "onnxruntime==1.23.2")
    .run_commands(
        """python -c 'from ultralytics.utils.checks import check_font; check_font("Arial.ttf")'"""
    )
    .add_local_dir(
        ROOT / "training/modular_perception",
        "/app/training/modular_perception",
        ignore=["__pycache__"],
    )
    .add_local_file(
        ROOT / "data_pipeline/modular_perception/capture.py",
        "/app/data_pipeline/modular_perception/capture.py",
    )
    .add_local_file(
        ROOT / "docs/team/modular/lanes/V0/evidence/parent-split-certified68400-val2520-v1.json",
        "/app/parent_split.json",
    )
)
mounts = {
    "/data": data.with_mount_options(read_only=True),
    "/pose-data": support.with_mount_options(read_only=True),
    "/models": models,
}


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    volumes={**mounts, "/models": models.with_mount_options(read_only=True)},
    timeout=900,
    startup_timeout=900,
    retries=0,
    max_containers=1,
    scaledown_window=2,
)
def preflight_support_pose_v1(config):
    from training.modular_perception.pose_finetune import preflight

    return preflight(config)


@app.function(
    image=image,
    gpu="H100",
    cpu=(16, 16),
    memory=(65536, 65536),
    volumes=mounts,
    timeout=3600,
    startup_timeout=900,
    retries=0,
    max_containers=1,
    scaledown_window=2,
)
def train_support_pose_v1(config):
    import torch

    from training.modular_perception.pose_dispatch import execute_gpu

    count = torch.cuda.device_count()
    if count != 1:
        raise RuntimeError(f"Expected exactly one H100 before staging, got {count} devices")
    device = torch.cuda.get_device_properties(0)
    hardware = {
        "name": device.name,
        "memory_bytes": device.total_memory,
        "cuda_version": torch.version.cuda,
        "device_count": count,
    }
    print(json.dumps({"event": "support_pose_device", **hardware}), flush=True)
    if "H100" not in device.name or device.total_memory < 70 * 2**30:
        raise RuntimeError(f"Requested H100 differs from allocated CUDA device: {device.name}")
    return execute_gpu(config, models, hardware)


@app.function(
    image=image,
    cpu=(0.125, 0.125),
    memory=(1024, 1024),
    volumes=mounts,
    timeout=10800,
    startup_timeout=900,
    retries=0,
    max_containers=1,
    scaledown_window=2,
)
def dispatch_support_pose_v1(config):
    from training.modular_perception.pose_dispatch import dispatch

    return dispatch(config, models, support)
