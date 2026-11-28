"""Offline CPU runtime compatibility probe, with no GPU allocation."""

import json
from pathlib import Path

import modal

from .constants import IMAGE

source = Path(__file__).parent
local = source.parents[1] / ".local/xiaomi-vla"
out = local / "runtime"
out.mkdir(exist_ok=False)
app = modal.App("xiaomi-vla-exact-runtime-import")
image = modal.Image.from_registry(
    IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]
)
for name in ("configuration_mibot.py", "modeling_mibot.py", "processing_mibot.py"):
    image = image.add_local_file(local / name, "/snapshot/" + name)
image = image.add_local_file(source / "runtime_probe.py", "/probe/runtime_probe.py")
with modal.enable_output(), app.run(environment_name="main"):
    box = modal.Sandbox.create(
        "python",
        "-u",
        "/probe/runtime_probe.py",
        app=app,
        image=image,
        cpu=2,
        memory=4096,
        timeout=120,
        block_network=True,
        env={"PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1"},
    )
    box.wait(raise_on_termination=False)
    log = box.stdout.read()
    (out / "stdout.log").write_text(log)
    (out / "stderr.log").write_text(box.stderr.read())
    (out / "launch.json").write_text(
        json.dumps(
            {
                "app": app.app_id,
                "sandbox": box.object_id,
                "exit": box.returncode,
                "image": IMAGE,
            },
            indent=2,
        )
        + "\n"
    )
    print(log)
