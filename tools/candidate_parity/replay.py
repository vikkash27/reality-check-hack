"""One isolated, network-blocked AMD64 practice replay on the original eight public starts."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import uuid
import zipfile

import modal

from infra.modal.pilot import GPU
from tools.candidate_parity.gate import ROOT, build, digest, inventory
from tools.import_participant_pack import archive_members

ASSETS = "datasets/grey-kit/f895910e0de4ddba823f44e386f54636f150f8990271e810f84712f3b2a8a197"
HERE = Path(__file__).resolve().parent


def replay(pack, weights, output):
    config = json.loads((ROOT / "configs/participant_pack.json").read_text())
    if digest(pack.read_bytes()) != config["archive_sha256"]:
        raise ValueError("Participant pack archive differs")
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as temp:
        stage = Path(temp)
        participant = stage / "participant"
        verified = build(participant, weights)
        pilot = stage / "pilot"
        with zipfile.ZipFile(pack) as source:
            prefix = config["archive_root"]
            release = json.loads(source.read(prefix + "/runtime/release.json"))["image"]
            for member, parts in archive_members(source, prefix):
                if not member.is_dir() and parts[0] in {"engine", "runner", "checks"}:
                    path = pilot.joinpath(*parts)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(source.read(member))
        shutil.copyfile(ROOT / "infra/modal/worker.py", pilot / "worker.py")
        requirements = stage / "requirements.txt"
        subprocess.run(["uv", "export", "--project", str(pilot / "engine"), "--frozen", "--no-dev",
                        "--no-emit-project", "--no-header", "--output-file", str(requirements)],
                       stdout=subprocess.DEVNULL, check=True)
        inputs = output / "inputs.json"
        inputs.write_text(json.dumps(dict(submission=inventory(participant), weights=inventory(weights)),
                                     indent=2, sort_keys=True) + "\n")
        image_ref = release["repository"] + "@" + release["platform_digests"]["linux/amd64"]
        base = modal.Image.from_registry(image_ref, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
        image = (base.add_local_file(requirements, "/opt/engine-requirements.txt", copy=True)
                 .run_commands("mkdir -p /scratch/tmp /scratch/home",
                               "python -m pip install --disable-pip-version-check --require-hashes --no-deps "
                               "--target /opt/engine-deps -r /opt/engine-requirements.txt")
                 .add_local_dir(participant, "/submission")
                 .add_local_dir(pilot, "/pilot")
                 .add_local_file(inputs, "/gate/inputs.json")
                 .add_local_file(ROOT / "infra/modal/run88/probe.py", "/gate/run88_probe.py")
                 .add_local_file(HERE / "probe.py", "/gate/parity_probe.py"))
        app = modal.App("dex7-parity-" + uuid.uuid4().hex[:12])
        volume = modal.Volume.from_name("reality-check-flux3-pilot", create_if_missing=False)
        env = dict(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", NVIDIA_DRIVER_CAPABILITIES="all",
                   __EGL_VENDOR_LIBRARY_FILENAMES="/scratch/nvidia-egl.json",
                   HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
        with app.run(environment_name="main"):
            box = modal.Sandbox.create("/opt/venv/bin/python", "-u", "/gate/parity_probe.py", app=app,
                                       image=image, volumes={"/assets": volume.with_mount_options(
                                           sub_path=ASSETS, read_only=True)}, env=env, block_network=True,
                                       gpu=GPU, cpu=4, memory=12288, timeout=360)
            (output / "launch.json").write_text(json.dumps(dict(
                image=image_ref, pack=config["archive_sha256"], app_id=app.app_id, sandbox=box.object_id,
                block_network=True, verified=verified), indent=2) + "\n")
            try:
                with (output / "events.jsonl").open("x") as log:
                    for line in box.stdout:
                        key, value = line.split(" ", 1)
                        print(json.dumps([key, json.loads(value)]), file=log, flush=True)
                        print(key, flush=True)
                box.wait(raise_on_termination=False)
                if box.returncode:
                    raise RuntimeError(box.stderr.read())
            finally:
                box.terminate()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("pack", "weights", "output"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    replay(args.pack, args.weights, args.output)
