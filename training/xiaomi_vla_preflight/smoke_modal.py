"""One bounded native offline Xiaomi GPU job, with no dependency changes."""

import json
import time
import uuid
from pathlib import Path

import modal

from .constants import IMAGE, REMOTE, VOLUME

source = Path(__file__).parent
local = source.parents[1] / ".local/xiaomi-vla"
run = "xiaomi-native-" + uuid.uuid4().hex[:12]
out = local / run
out.mkdir(exist_ok=False)
weights = modal.Volume.from_name(VOLUME, environment_name="main")
evidence = modal.Volume.from_name(
    "reality-check-xiaomi-vla-evidence", environment_name="main", create_if_missing=True
)
app = modal.App(run)
image = (
    modal.Image.from_registry(
        IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]
    )
    .add_local_file(source / "smoke.py", "/probe/smoke.py")
    .add_local_file(local / "real-rgb-window.npz", "/inputs/real-rgb-window.npz")
    .add_local_file(local / "real-rgb-window.json", "/inputs/real-rgb-window.json")
)
with modal.enable_output(), app.run(environment_name="main"):
    begin = time.monotonic()
    box = modal.Sandbox.create(
        "python",
        "-u",
        "/probe/smoke.py",
        app=app,
        image=image,
        gpu="RTX-PRO-6000",
        cpu=4,
        memory=20480,
        timeout=600,
        block_network=True,
        env={
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        volumes={
            "/weights": weights.with_mount_options(sub_path=REMOTE, read_only=True),
            "/scratch/evidence": evidence.with_mount_options(sub_path=run),
        },
    )
    record = {
        "app": app.app_id,
        "sandbox": box.object_id,
        "run": run,
        "image": IMAGE,
        "weight_path": REMOTE,
        "output_volume": "reality-check-xiaomi-vla-evidence",
        "network_blocked": True,
        "dependency_changes": [],
    }
    (out / "launch.json").write_text(json.dumps(record, indent=2) + "\n")
    try:
        with (out / "stdout.log").open("w") as log:
            for line in box.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
        box.wait(raise_on_termination=False)
        (out / "stderr.log").write_text(box.stderr.read())
        record.update(exit=box.returncode, elapsed_s=time.monotonic() - begin)
        (out / "launch.json").write_text(json.dumps(record, indent=2) + "\n")
        files = (
            ("report.json", "decoded-actions.npz")
            if box.returncode == 0
            else ("error.json",)
        )
        for name in files:
            (out / name).write_bytes(b"".join(evidence.read_file(run + "/" + name)))
    finally:
        box.terminate()
