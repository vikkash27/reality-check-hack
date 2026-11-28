"""Run the archive slicer or native frame encoder in the private participant image."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
VOLUME = "reality-check-flux3-pilot"
ROOT = Path(__file__).resolve().parents[2]


def main(stage, run, source, gpu):
    with (
        TemporaryDirectory() as temp,
        modal.App("dex12-grasp-localisation").run() as app,
    ):
        code = Path(temp)
        dest = code / "training/flux_grasp_localisation"
        dest.mkdir(parents=True)
        (dest / "frames.py").write_bytes(
            Path(__file__).with_name("frames.py").read_bytes()
        )
        if stage == "encode":
            native = code / "training/nut_perception/native.py"
            native.parent.mkdir(parents=True)
            native.write_bytes(
                (ROOT / "training/nut_perception/native.py").read_bytes()
            )
            if (
                hashlib.sha256(native.read_bytes()).hexdigest()
                != "70ebefe0869cb83aa4a0591ef4d62edeb950ac1bab035083a2ce1c3361aba735"
            ):
                raise ValueError("Native encoder differs from revision 17e77e6")
            files = json.loads(
                (
                    ROOT / "infra/modal/evidence/flux-fit-v1/source_manifest.json"
                ).read_bytes()
            )
            for name, sha in files.items():
                if name.startswith("flux_action/"):
                    payload = (source / name).read_bytes()
                    if hashlib.sha256(payload).hexdigest() != sha:
                        raise ValueError("Changed native encoder source")
                    (code / name).parent.mkdir(parents=True, exist_ok=True)
                    (code / name).write_bytes(payload)
        image = modal.Image.from_registry(
            IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]
        ).add_local_dir(code, "/team")
        volume = modal.Volume.from_name(VOLUME, environment_name="main")
        start = time.time()
        sb = modal.Sandbox.create(
            "/opt/venv/bin/python",
            "-u",
            "-m",
            "training.flux_grasp_localisation.frames",
            stage,
            "/volume/runs/flux-grasp-localisation/" + run,
            app=app,
            image=image,
            workdir="/team",
            timeout=1200,
            block_network=True,
            volumes={"/volume": volume},
            gpu=gpu if stage == "encode" else None,
            cpu=2,
            memory=16384,
            env={"PYTHONPATH": "/team", "F3_NATTEN_BACKEND": "flex-fna"},
        )
        print(app.app_id, sb.object_id, flush=True)
        for line in sb.stdout:
            print(line, end="", flush=True)
        sb.wait()
        print(sb.stderr.read(), flush=True)
        print(
            json.dumps(
                {
                    "sandbox": sb.object_id,
                    "image": IMAGE,
                    "elapsed_s": time.time() - start,
                    "exit": sb.returncode,
                }
            )
        )
        if sb.returncode:
            raise SystemExit(sb.returncode)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["collect", "encode", "coarse"])
    cli.add_argument("run")
    cli.add_argument("--source", type=Path)
    cli.add_argument("--gpu", choices=["RTX-PRO-6000", "H100"], default="RTX-PRO-6000")
    a = cli.parse_args()
    main(a.stage, a.run, a.source, a.gpu)
