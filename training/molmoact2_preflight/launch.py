"""One bounded offline RTX PRO 6000 preflight."""

import argparse
import json
import time
import uuid
from pathlib import Path
import modal
from .constants import IMAGE, MODEL_SHA, VOLUME

p = argparse.ArgumentParser()
p.add_argument("sample", type=Path)
p.add_argument("output", type=Path)
args = p.parse_args()
source = Path(__file__).parent
run = "molmoact2-probe-" + uuid.uuid4().hex[:12]
app = modal.App(run)
image = (
    modal.Image.from_registry(
        IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]
    )
    .add_local_file(source / "probe.py", "/probe/probe.py")
    .add_local_file(source / "constants.py", "/probe/constants.py")
    .add_local_dir(args.sample, "/inputs/sample")
)
volume = modal.Volume.from_name(VOLUME, environment_name="main").read_only()
args.output.mkdir(parents=True, exist_ok=False)
with modal.enable_output(), app.run(environment_name="main"):
    start = time.monotonic()
    box = modal.Sandbox.create(
        "sleep",
        "900",
        app=app,
        image=image,
        name=run,
        gpu="RTX-PRO-6000",
        cpu=4,
        memory=32768,
        timeout=900,
        block_network=True,
        env={"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        volumes={"/weights": volume},
    )
    record = dict(
        run=run,
        app=app.app_id,
        sandbox=box.object_id,
        image=IMAGE,
        model=MODEL_SHA,
        network_blocked=True,
    )
    (args.output / "launch.json").write_text(json.dumps(record, indent=2) + "\n")
    try:
        process = box.exec("python", "-u", "/probe/probe.py", timeout=840)
        with (args.output / "stdout.log").open("w") as log:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
        process.wait()
        (args.output / "stderr.log").write_text(process.stderr.read())
        record.update(code=process.returncode, elapsed_s=time.monotonic() - start)
        (args.output / "launch.json").write_text(json.dumps(record, indent=2) + "\n")
        for name in ("result.json", "action-output-update.safetensors"):
            try:
                (args.output / name).write_bytes(
                    box.filesystem.read_bytes("/scratch/probe-output/" + name)
                )
            except Exception as exc:
                print("No artifact", name, str(exc), flush=True)
        if process.returncode:
            raise SystemExit((args.output / "stderr.log").read_text())
    finally:
        box.terminate()
