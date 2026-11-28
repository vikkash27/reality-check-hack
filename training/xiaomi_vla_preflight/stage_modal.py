"""CPU-only immutable staging in the existing private team volume."""

import json
from pathlib import Path

import modal

from .constants import REMOTE, VOLUME

source = Path(__file__).parent
output = source.parents[1] / ".local/xiaomi-vla/stage"
output.mkdir(parents=True, exist_ok=False)
app = modal.App("xiaomi-vlabench-public-stage")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface-hub==0.34.4")
    .add_local_file(source / "stage.py", "/probe/stage.py")
    .add_local_file(source / "constants.py", "/probe/constants.py")
)
volume = modal.Volume.from_name(VOLUME, environment_name="main")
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
        volumes={"/artifacts": volume},
    )
    record = {"app": app.app_id, "sandbox": box.object_id, "remote": REMOTE}
    (output / "launch.json").write_text(json.dumps(record, indent=2) + "\n")
    with (output / "stdout.log").open("w") as stream:
        for line in box.stdout:
            print(line, end="", flush=True)
            stream.write(line)
            stream.flush()
    box.wait(raise_on_termination=False)
    (output / "stderr.log").write_text(box.stderr.read())
    record["exit"] = box.returncode
    (output / "launch.json").write_text(json.dumps(record, indent=2) + "\n")
    if box.returncode:
        raise RuntimeError("Snapshot staging failed")
    (output / "inventory.json").write_bytes(
        b"".join(volume.read_file(REMOTE + "/inventory.json"))
    )
