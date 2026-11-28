"""One exact-runtime RTX reload with paired fresh MuJoCo terminal trials."""

import argparse
import json
from pathlib import Path
import time
import uuid

import modal
from .constants import IMAGE, MODEL_SHA, VOLUME

parser = argparse.ArgumentParser()
parser.add_argument("pack", type=Path)
parser.add_argument("comparator", type=Path)
parser.add_argument("calibration", type=Path)
parser.add_argument("sample", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--fit-run", required=True)
parser.add_argument("--confirmation", action="store_true")
args = parser.parse_args()
if not args.fit_run.startswith("molmoact2-fit-") or "/" in args.fit_run:
    parser.error("Expected the immutable fit run ID")
source = Path(__file__).parent
run = "molmoact2-terminal-" + uuid.uuid4().hex[:12]
app = modal.App(run)
image = (
    modal.Image.from_registry(
        IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]
    )
    .add_local_dir(
        args.pack / "engine", "/engine", ignore=["**/__pycache__", "**/.venv"]
    )
    .add_local_dir(args.comparator, "/comparator", ignore=["**/__pycache__", "scripts"])
    .add_local_dir(args.calibration, "/calibration")
    .add_local_dir(args.sample, "/inputs/sample")
)
for name in ("constants.py", "runtime.py", "evaluate.py", "confirmation.py"):
    image = image.add_local_file(source / name, "/probe/" + name)
weights = modal.Volume.from_name(VOLUME, environment_name="main").read_only()
candidate = modal.Volume.from_name(
    "reality-check-vla-candidates", environment_name="main"
).read_only()
args.out.mkdir(parents=True, exist_ok=False)
with modal.enable_output(), app.run(environment_name="main"):
    started = time.monotonic()
    box = modal.Sandbox.create(
        "sleep",
        "900",
        app=app,
        image=image,
        name=run,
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
            "MOLMO_CONFIRMATION": "1" if args.confirmation else "0",
            "MOLMO_EXECUTE_PREFIX": "8" if args.confirmation else "16",
        },
        volumes={"/weights": weights, "/candidate": candidate},
    )
    record = dict(
        app=app.app_id,
        sandbox=box.object_id,
        run=run,
        image=IMAGE,
        model=MODEL_SHA,
        fit_run=args.fit_run,
        network_blocked=True,
    )
    (args.out / "launch.json").write_text(json.dumps(record, indent=2) + "\n")
    try:
        checkpoint = "/candidate/runs/" + args.fit_run + "/action-expert.safetensors"
        proc = box.exec(
            "python",
            "-u",
            "/probe/evaluate.py",
            checkpoint,
            "/scratch/terminal-output",
            timeout=840,
        )
        with (args.out / "stdout.log").open("w") as file:
            for line in proc.stdout:
                print(line, end="", flush=True)
                file.write(line)
                file.flush()
        status = proc.wait()
        (args.out / "stderr.log").write_text(proc.stderr.read())
        record.update(code=status, elapsed_s=time.monotonic() - started)
        (args.out / "launch.json").write_text(json.dumps(record, indent=2) + "\n")
        try:
            (args.out / "report.json").write_bytes(
                box.filesystem.read_bytes("/scratch/terminal-output/report.json")
            )
        except Exception as exc:
            print("Retrieval", type(exc).__name__, str(exc), flush=True)
        if status:
            raise SystemExit((args.out / "stderr.log").read_text())
    finally:
        box.terminate()
