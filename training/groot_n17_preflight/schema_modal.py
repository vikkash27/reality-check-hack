"""CPU-only full checkpoint shape verification before a bounded recovery."""

import json
from pathlib import Path

import modal

from .constants import IMAGE, ROOT, VOLUME

source = Path(__file__).parent
local = source.parents[1] / ".local/groot-n17"
output = local / "schema"
output.mkdir(exist_ok=False)
volume = modal.Volume.from_name(VOLUME, environment_name="main")
app = modal.App("groot-n17-meta-schema")
image = (
    modal.Image.from_registry(
        IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]
    )
    .pip_install("transformers==4.57.3", "diffusers==0.35.1")
    .add_local_dir(local / "source/gr00t", "/source/gr00t")
    .add_local_file(source / "schema_probe.py", "/probe/schema_probe.py")
)
with modal.enable_output(), app.run(environment_name="main"):
    box = modal.Sandbox.create(
        "python",
        "-u",
        "/probe/schema_probe.py",
        app=app,
        image=image,
        cpu=4,
        memory=8192,
        timeout=120,
        block_network=True,
        env={
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        volumes={"/weights": volume.with_mount_options(sub_path=ROOT, read_only=True)},
    )
    box.wait(raise_on_termination=False)
    log = box.stdout.read()
    (output / "stdout.log").write_text(log)
    (output / "stderr.log").write_text(box.stderr.read())
    (output / "launch.json").write_text(
        json.dumps(
            {"app": app.app_id, "sandbox": box.object_id, "exit": box.returncode},
            indent=2,
        )
        + "\n"
    )
    print(log)
    if box.returncode:
        raise RuntimeError("CPU full-schema precheck failed")
