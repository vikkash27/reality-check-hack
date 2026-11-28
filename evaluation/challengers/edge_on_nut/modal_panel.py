"""Run independent paired CPU physics shards, using the same bytes for every arm."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
import uuid

import modal

from .export import export


def run(output, bank, shards, only_shard=None):
    output.mkdir(parents=True, exist_ok=False)
    run_id = "dex16-edge-" + uuid.uuid4().hex[:10]
    pack = Path(os.environ["RC_ENGINE_DIR"]).resolve().parent
    weights = Path(os.environ["RC_WEIGHTS_DIR"]).resolve()
    with TemporaryDirectory() as tmp, modal.App(run_id).run(environment_name="main") as app:
        stage = Path(tmp)
        arms = ["shipping", "rgb", "candidate"]
        for arm in arms:
            export(stage / arm, arm)
        # Stage Python dependencies only, excluding prior experiment evidence or data.
        for folder in ("evaluation", "data_pipeline", "tools", "training", "rc_sdk"):
            for path in Path(folder).rglob("*.py"):
                target = stage / "repo" / path
                target.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(path, target)
        image = (modal.Image.debian_slim(python_version="3.11")
                 .apt_install("libosmesa6", "libgl1")
                 .pip_install("numpy==2.4.6", "pillow==13.0.0", "mujoco==4.0.1",
                              "opencv-python-headless==4.13.0.92")
                 .add_local_dir(pack / "engine", "/pack/engine",
                                ignore=["**/__pycache__/**", ".venv/**"])
                 .add_local_file(pack / "PUBLISHED_FROM", "/pack/PUBLISHED_FROM")
                 .add_local_dir(weights, "/weights").add_local_dir(stage, "/study"))
        image.build(app)
        (output / "launch.json").write_text(json.dumps(dict(
            app=app.app_id, id=run_id, image=image.object_id, cpu=2, memory_mib=3072,
            bank=bank, shards=shards, only_shard=only_shard, gpu=0), indent=2))
        env = dict(PYTHONPATH="/study/repo:/study/repo/rc_sdk", MUJOCO_GL="osmesa",
                   PYOPENGL_PLATFORM="osmesa", RC_ENGINE_DIR="/pack/engine",
                   RC_WEIGHTS_DIR="/weights", OPENBLAS_NUM_THREADS="1", LP_NUM_THREADS="2",
                   PYTHONDONTWRITEBYTECODE="1")
        def worker(job):
            arm, shard = job
            key = f"{arm}-{shard}"
            started = time.monotonic()
            sb = modal.Sandbox.create("python", "-u", "-m", "evaluation.challengers.edge_on_nut.bench",
                                      "/study/"+arm, arm, bank, "--shard", str(shard), "--shards", str(shards),
                                      app=app, image=image, cpu=2, memory=3072, timeout=1200,
                                      block_network=True, env=env)
            try:
                with (output / (key+".log")).open("w") as f:
                    for line in sb.stdout:
                        f.write(line)
                        f.flush()
                sb.wait(raise_on_termination=False)
                status = dict(id=sb.object_id, exit=sb.returncode, stderr=sb.stderr.read(),
                              wall_s=round(time.monotonic()-started, 2))
                (output / (key+".json")).write_text(json.dumps(status, indent=2))
                return status["exit"]
            finally:
                sb.terminate()
        indices = range(shards) if only_shard is None else (only_shard,)
        jobs = [(arm, i) for arm in arms for i in indices]
        with ThreadPoolExecutor(max_workers=min(6, len(jobs))) as pool:
            statuses = list(pool.map(worker, jobs))
        if any(statuses):
            raise RuntimeError(f"incomplete shards: {statuses}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("bank", choices=("diagnose", "fresh"))
    p.add_argument("--shards", type=int, default=2)
    p.add_argument("--only-shard", type=int)
    run(**vars(p.parse_args()))
