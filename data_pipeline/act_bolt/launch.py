"""Run one private, CPU-only bounded dataset stage in the pinned participant image."""

import argparse
from pathlib import Path

import modal

IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
VOLUME = "reality-check-flux3-pilot"


def launch(stage, revision=None):
    if stage == "verify" and (
        not revision
        or len(revision) != 64
        or any(c not in "0123456789abcdef" for c in revision)
    ):
        raise ValueError("Supply the published release SHA256 for verification")
    here = Path(__file__).resolve().parent
    image = modal.Image.from_registry(
        IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]
    )
    image = image.add_local_dir(
        here,
        "/team/data_pipeline/act_bolt",
        ignore=["__pycache__", "*.pyc", "evidence"],
    )
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    with (
        modal.enable_output(),
        modal.App("dex12-act-bolt-data").run(environment_name="main") as app,
    ):
        sb = modal.Sandbox.create(
            "/opt/venv/bin/python",
            "-u",
            "-m",
            "data_pipeline.act_bolt." + stage,
            "/volume",
            *([revision] if stage == "verify" else []),
            app=app,
            image=image,
            workdir="/team",
            timeout=900,
            cpu=2,
            memory=6144,
            block_network=True,
            volumes={"/volume": volume},
            env={
                "HF_HUB_OFFLINE": "1",
                "OMP_NUM_THREADS": "2",
                "PYTHONDONTWRITEBYTECODE": "1",
            },
        )
        print("Sandbox", sb.object_id, flush=True)
        for line in sb.stdout:
            print(line, end="", flush=True)
        sb.wait(raise_on_termination=False)
        print(sb.stderr.read(), flush=True)
        if sb.returncode:
            raise SystemExit(sb.returncode)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "publish", "verify"])
    p.add_argument("--revision")
    args = p.parse_args()
    launch(args.stage, args.revision)
