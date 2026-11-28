"""One bounded GPU allocation for the explicit GR00T compatibility adapter."""

import json
import time
import uuid
from pathlib import Path

import modal

from .constants import IMAGE, ROOT, VOLUME

source = Path(__file__).parent
local = source.parents[1] / ".local/groot-n17"
run = "groot-n17-smoke-" + uuid.uuid4().hex[:12]
output = local / run
output.mkdir(exist_ok=False)
volume = modal.Volume.from_name(VOLUME, environment_name="main")
evidence_volume = modal.Volume.from_name(
    "reality-check-groot-n17-evidence", environment_name="main", create_if_missing=True
)
remote = "/experiments/groot-n17-preflight/" + run
app = modal.App(run)
image = (
    modal.Image.from_registry(
        IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]
    )
    .pip_install("transformers==4.57.3", "diffusers==0.35.1")
    .add_local_dir(local / "source/gr00t", "/source/gr00t")
    .add_local_file(source / "smoke.py", "/probe/smoke.py")
    .add_local_file(source / "adapter.py", "/probe/adapter.py")
    .add_local_file(local / "training-window.npz", "/inputs/training-window.npz")
    .add_local_file(local / "training-window.json", "/inputs/training-window.json")
)
with modal.enable_output(), app.run(environment_name="main"):
    started = time.monotonic()
    box = modal.Sandbox.create(
        "python",
        "-u",
        "/probe/smoke.py",
        app=app,
        image=image,
        gpu="RTX-PRO-6000",
        cpu=4,
        memory=16384,
        timeout=600,
        block_network=True,
        env={
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        volumes={
            "/weights": volume.with_mount_options(sub_path=ROOT, read_only=True),
            "/artifacts": evidence_volume.with_mount_options(sub_path=run),
        },
    )
    record = {
        "app": app.app_id,
        "sandbox": box.object_id,
        "run": run,
        "base_image": IMAGE,
        "development_overrides": ["transformers==4.57.3", "diffusers==0.35.1"],
        "remote": remote,
        "evidence_volume": "reality-check-groot-n17-evidence",
    }
    (output / "launch.json").write_text(json.dumps(record, indent=2) + "\n")
    try:
        with (output / "stdout.log").open("w") as stream:
            for line in box.stdout:
                print(line, end="", flush=True)
                stream.write(line)
                stream.flush()
        box.wait(raise_on_termination=False)
        (output / "stderr.log").write_text(box.stderr.read())
        record.update(exit=box.returncode, elapsed_s=time.monotonic() - started)
        (output / "launch.json").write_text(json.dumps(record, indent=2) + "\n")
        files = (
            ("report.json", "outputs.npz", "smoke-updated-bias.safetensors")
            if box.returncode == 0
            else ("error.json",)
        )
        for file in files:
            (output / file).write_bytes(
                b"".join(evidence_volume.read_file(run + "/" + file))
            )
    finally:
        box.terminate()
