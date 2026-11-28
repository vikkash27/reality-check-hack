"""Compare actual saved action experts on three declared development starts."""

import argparse
import json
from pathlib import Path
import time
import uuid

import modal
from .constants import IMAGE, VOLUME

p = argparse.ArgumentParser()
p.add_argument("pack", type=Path)
p.add_argument("sample", type=Path)
p.add_argument("cases", type=Path)
p.add_argument("out", type=Path)
p.add_argument("--old-run", required=True)
p.add_argument("--new-run", required=True)
p.add_argument("--old-sha", required=True)
p.add_argument("--new-sha", required=True)
args = p.parse_args()
for run in (args.old_run, args.new_run):
    if not run.startswith("molmoact2-fit-") or "/" in run:
        p.error("Expected immutable fit run IDs")
name = "molmoact2-dev-" + uuid.uuid4().hex[:12]
app = modal.App(name)
source = Path(__file__).parent
image = (
    modal.Image.from_registry(
        IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]
    )
    .add_local_dir(
        args.pack / "engine", "/engine", ignore=["**/__pycache__", "**/.venv"]
    )
    .add_local_dir(args.sample, "/inputs/sample")
    .add_local_file(args.cases, "/inputs/cases.json")
)
for file in ("constants.py", "runtime.py", "evaluate.py", "dev_evaluate.py"):
    image = image.add_local_file(source / file, "/probe/" + file)
weights = modal.Volume.from_name(VOLUME, environment_name="main").read_only()
checkpoints = modal.Volume.from_name(
    "reality-check-vla-candidates", environment_name="main"
).read_only()
args.out.mkdir(parents=True, exist_ok=False)
with modal.enable_output(), app.run(environment_name="main"):
    t = time.monotonic()
    box = modal.Sandbox.create(
        "sleep",
        "900",
        app=app,
        image=image,
        name=name,
        gpu="RTX-PRO-6000",
        cpu=8,
        memory=49152,
        timeout=900,
        block_network=True,
        env={
            "PYTHONPATH": "/engine",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "NVIDIA_DRIVER_CAPABILITIES": "all",
        },
        volumes={"/weights": weights, "/candidate": checkpoints},
    )
    record = dict(
        app=app.app_id,
        sandbox=box.object_id,
        old=args.old_run,
        new=args.new_run,
        run=name,
        image=IMAGE,
        network_blocked=True,
    )
    (args.out / "launch.json").write_text(json.dumps(record, indent=2) + "\n")
    try:
        command = box.exec(
            "python",
            "-u",
            "/probe/dev_evaluate.py",
            "/candidate/runs/" + args.old_run + "/action-expert.safetensors",
            "/candidate/runs/" + args.new_run + "/action-expert.safetensors",
            "/inputs/cases.json",
            "/scratch/dev-output",
            "--old-sha",
            args.old_sha,
            "--new-sha",
            args.new_sha,
            timeout=840,
        )
        with (args.out / "stdout.log").open("w") as log:
            for line in command.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
        status = command.wait()
        (args.out / "stderr.log").write_text(command.stderr.read())
        record.update(code=status, elapsed_s=time.monotonic() - t)
        (args.out / "launch.json").write_text(json.dumps(record, indent=2) + "\n")
        artifacts = args.out / "artifacts"
        artifacts.mkdir()
        report_path = artifacts / "report.json"
        report_path.write_bytes(
            box.filesystem.read_bytes("/scratch/dev-output/report.json")
        )
        report = json.loads(report_path.read_text())
        for row in report["paired"]:
            for arm in ("previous", "phase_aware"):
                destination = artifacts / "frames" / arm
                destination.mkdir(parents=True, exist_ok=True)
                for view in ("wrist", "left", "right"):
                    name = f"{row['seed']}-{view}.jpg"
                    remote = "/scratch/dev-output/frames/" + arm + "/" + name
                    box.filesystem.copy_to_local(remote, str(destination / name))
        print("ARTIFACTS_RETRIEVED", str(report_path), flush=True)
        if status:
            raise SystemExit((args.out / "stderr.log").read_text())
    finally:
        box.terminate()
