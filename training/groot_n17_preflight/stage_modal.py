"""Stage public tensors with one CPU worker, preserving third-party notices."""

import json
from pathlib import Path

import modal

from .constants import ROOT, VOLUME

source = Path(__file__).parent
output = source.parents[1] / ".local/groot-n17/stage"
output.mkdir(parents=True, exist_ok=False)
app = modal.App("groot-n17-public-stage")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface-hub==0.34.4")
    .add_local_file(source / "stage.py", "/probe/stage.py")
    .add_local_file(source / "constants.py", "/probe/constants.py")
)
vol = modal.Volume.from_name(VOLUME, environment_name="main")
with modal.enable_output(), app.run(environment_name="main"):
    box = modal.Sandbox.create(
        "python",
        "-u",
        "/probe/stage.py",
        app=app,
        image=image,
        cpu=4,
        memory=4096,
        timeout=600,
        volumes={"/artifacts": vol},
    )
    record = {"app_id": app.app_id, "sandbox_id": box.object_id, "remote": ROOT}
    (output / "launch.json").write_text(json.dumps(record, indent=2) + "\n")
    with (output / "stdout.log").open("w") as out:
        for line in box.stdout:
            print(line, end="", flush=True)
            out.write(line)
            out.flush()
    box.wait(raise_on_termination=False)
    (output / "stderr.log").write_text(box.stderr.read())
    record["exit_code"] = box.returncode
    (output / "launch.json").write_text(json.dumps(record, indent=2) + "\n")
    if box.returncode:
        raise RuntimeError("Public snapshot staging failed")
    (output / "inventory.json").write_bytes(
        b"".join(vol.read_file(ROOT + "/inventory.json"))
    )
