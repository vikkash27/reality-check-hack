"""Native CPU audit with the exact judged image and staged tokenizer/config."""

import argparse
import json
from pathlib import Path

import modal

from .constants import IMAGE, REMOTE, VOLUME

parser = argparse.ArgumentParser()
parser.add_argument("--compat", action="store_true")
args = parser.parse_args()
source = Path(__file__).parent
out = source.parents[1] / (
    ".local/xiaomi-vla/compat-schema-tied"
    if args.compat
    else ".local/xiaomi-vla/native-schema"
)
out.mkdir(exist_ok=False)
app = modal.App("xiaomi-native-schema")
volume = modal.Volume.from_name(VOLUME, environment_name="main")
image = (
    modal.Image.from_registry(
        IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]
    )
    .add_local_file(source / "native_schema_probe.py", "/probe/native_schema_probe.py")
    .add_local_file(source / "compat.py", "/probe/compat.py")
)
with modal.enable_output(), app.run(environment_name="main"):
    box = modal.Sandbox.create(
        "python",
        "-u",
        "/probe/native_schema_probe.py",
        *(["--compat"] if args.compat else []),
        app=app,
        image=image,
        cpu=2,
        memory=4096,
        timeout=120,
        block_network=True,
        env={
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        volumes={
            "/weights": volume.with_mount_options(sub_path=REMOTE, read_only=True)
        },
    )
    box.wait(raise_on_termination=False)
    text = box.stdout.read()
    (out / "stdout.log").write_text(text)
    (out / "stderr.log").write_text(box.stderr.read())
    (out / "launch.json").write_text(
        json.dumps(
            {"app": app.app_id, "sandbox": box.object_id, "exit": box.returncode},
            indent=2,
        )
        + "\n"
    )
    print(text)
