"""Stage public assets online, then strict-load the same files in offline v13."""

import json
import sys
import uuid
from pathlib import Path

import modal

IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
ROOT = "pretrained/smolvla/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
VOLUME = "reality-check-flux3-pilot"


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).parent
    stage_image = modal.Image.debian_slim(python_version="3.12").pip_install(
        "huggingface-hub==0.34.4"
    )
    stage_image = stage_image.add_local_file(source / "stage.py", "/src/stage.py")
    runtime = modal.Image.from_registry(
        IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]
    )
    runtime = runtime.add_local_file(source / "smol_base.py", "/src/smol_base.py")
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    app = modal.App("rc-smolvla-stage-" + uuid.uuid4().hex[:8])
    with modal.enable_output(), app.run(environment_name="main"):
        for name, image, argv, mount in [
            ("stage", stage_image, ["python", "-u", "/src/stage.py"], volume),
            (
                "strict",
                runtime,
                ["/opt/venv/bin/python", "-u", "/src/smol_base.py", "/data/" + ROOT],
                volume.read_only(),
            ),
        ]:
            offline = name == "strict"
            box = modal.Sandbox.create(
                *argv,
                app=app,
                image=image,
                volumes={"/data": mount},
                cpu=4,
                memory=16384,
                block_network=offline,
                timeout=900,
                env={"HF_HUB_OFFLINE": str(int(offline)), "HF_HUB_DISABLE_XET": "1"},
            )
            receipt = {
                "app": app.app_id,
                "sandbox": box.object_id,
                "volume": VOLUME,
                "path": ROOT,
                "offline": offline,
            }
            (out / (name + ".json")).write_text(json.dumps(receipt, indent=2) + "\n")
            print(name, receipt, flush=True)
            with (out / (name + ".stdout")).open("w") as log:
                for line in box.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
            box.wait(raise_on_termination=False)
            stderr = box.stderr.read()
            (out / (name + ".stderr")).write_text(stderr)
            if box.returncode:
                raise RuntimeError(stderr[-4500:])
            if name == "stage":
                (out / "inventory.json").write_bytes(
                    b"".join(volume.read_file(ROOT + "/inventory.json"))
                )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
