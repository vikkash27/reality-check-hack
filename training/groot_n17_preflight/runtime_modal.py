"""No-GPU exact v13 compatibility probe before model allocation."""

import json
from pathlib import Path

import modal

from .constants import IMAGE

source = Path(__file__).parent
root = source.parents[1]
out = root / ".local/groot-n17/runtime"
out.mkdir(exist_ok=False)
app = modal.App("groot-n17-judged-import")
image = (
    modal.Image.from_registry(
        IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]
    )
    .add_local_dir(root / ".local/groot-n17/source/gr00t", "/source/gr00t")
    .add_local_file(source / "runtime_probe.py", "/probe/runtime_probe.py")
)
with modal.enable_output(), app.run(environment_name="main"):
    box = modal.Sandbox.create(
        "python",
        "-u",
        "/probe/runtime_probe.py",
        app=app,
        image=image,
        cpu=2,
        memory=4096,
        block_network=True,
        timeout=120,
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
