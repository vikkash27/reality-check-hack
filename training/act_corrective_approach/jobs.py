"""Run isolated CPU shards or matched GPU fits, retaining Modal usage per sandbox."""

import argparse
import concurrent.futures
import json
import subprocess
import tempfile
from pathlib import Path

import modal
from modal_proto import api_pb2

from .stage import HERE, SHARED, stage

VOLUME = "reality-check-flux3-pilot"
RUNTIME = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"


def usage(sid):
    import asyncio

    from modal.client import _Client

    async def fetch():
        client = await _Client.from_env()
        return await client.stub.SandboxGetResourceUsage(
            api_pb2.SandboxGetResourceUsageRequest(sandbox_id=sid)
        )

    r = asyncio.run(fetch())
    return {
        "cpu_core_s": r.cpu_core_nanosecs / 1e9,
        "gpu_s": r.gpu_nanosecs / 1e9,
        "memory_gib_s": r.mem_gib_nanosecs / 1e9,
        "gpu": r.gpu_type,
    }


def main(kind, run):
    if not run.isalnum():
        raise ValueError("Use an alphanumeric experiment ID")
    evidence = HERE / "evidence" / run / kind
    evidence.mkdir(parents=True, exist_ok=False)
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    with tempfile.TemporaryDirectory() as tmp:
        src = stage(Path(tmp) / "src")
        remote = f"/volume/runs/act-corrective-approach/{run}"
        base_env = {
            "PYTHONPATH": "/team:/sdk",
            "CORRECTION_SOURCE": "/team",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
        if kind == "collect":
            image = (
                modal.Image.debian_slim(python_version="3.11")
                .apt_install("git", "zstd", "libosmesa6", "libgl1", "libglib2.0-0")
                .pip_install(
                    "mujoco==4.0.1",
                    "numpy==2.4.6",
                    "pillow==13.0.0",
                    "opencv-python-headless==4.13.0.92",
                )
            )
            pack = SHARED / "contestant-pack"
            image = image.add_local_dir(
                pack / "engine",
                "/pack/engine",
                ignore=["**/__pycache__/**", ".venv/**", ".git/**"],
            )
            image = image.add_local_file(
                pack / "PUBLISHED_FROM", "/pack/PUBLISHED_FROM"
            )
            image = image.add_local_dir(
                SHARED / "flux-lead-data/pilot100/weights", "/weights"
            )
            image = image.add_local_dir(
                HERE.parents[1] / "rc_sdk/rc_sdk", "/sdk/rc_sdk"
            )
            base_env.update(
                RC_SAFETY_STOP="enforce",
                PC_TEACHER="/team/teacher",
                RC_WEIGHTS_DIR="/weights",
                RC_ENGINE_DIR="/pack/engine",
                MUJOCO_GL="osmesa",
                PYOPENGL_PLATFORM="osmesa",
                GALLIUM_DRIVER="llvmpipe",
                LP_NUM_THREADS="2",
            )
            seeds = sorted(map(int, json.loads((src / "cases.json").read_bytes())))
            tasks = {
                str(i): [
                    "python",
                    "-m",
                    "training.act_corrective_approach.shard",
                    remote + "/corrections",
                    *map(str, seeds[i::12]),
                ]
                for i in range(12)
            }
        else:
            image = modal.Image.from_registry(
                RUNTIME, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]
            )
            image = image.add_local_dir(SHARED / "flux-lead-data/pilot100/weights", "/calibration")
            tasks = {
                arm: [
                    "/opt/venv/bin/python",
                    "-m",
                    "training.act_corrective_approach.fit",
                    remote,
                    arm,
                ]
                for arm in ("control", "corrected")
            }
        image = image.add_local_dir(src, "/team").add_local_dir(
            HERE,
            "/team/training/act_corrective_approach",
            ignore=["evidence/**", "__pycache__/**"],
        )
        app = modal.App("dex12-corrective-" + kind + "-" + run)
        with modal.enable_output(), app.run(environment_name="main"):
            image.build(app)

            def execute(item):
                label, args = item
                sb = modal.Sandbox.create(
                    *args,
                    app=app,
                    image=image,
                    workdir="/team",
                    cpu=3,
                    gpu="RTX-PRO-6000" if kind == "fit" else None,
                    memory=12288 if kind == "fit" else 4096,
                    timeout=1500,
                    block_network=True,
                    env=base_env,
                    volumes={"/volume": volume},
                )
                record = {
                    "sandbox": sb.object_id,
                    "app": app.app_id,
                    "image": image.object_id,
                    "argv": args,
                    "code": subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], text=True
                    ).strip(),
                }
                file = evidence / (label + ".json")
                file.write_text(json.dumps(record, indent=2))
                output = sb.stdout.read()
                sb.wait(raise_on_termination=False)
                err = sb.stderr.read()
                record.update(
                    exit_code=sb.returncode,
                    stdout=output[-900:],
                    stderr=err[-1600:],
                    usage=usage(sb.object_id),
                )
                file.write_text(json.dumps(record, indent=2) + "\n")
                print(label, record, flush=True)
                return sb.returncode

            with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks)) as pool:
                codes = list(pool.map(execute, tasks.items()))
            if any(codes):
                raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("collect", "fit"))
    parser.add_argument("run")
    main(**vars(parser.parse_args()))
